import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class RoformerAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=4, dropout_rate=0.1, init_cdr_weight=1.0):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.embed_dim = embed_dim

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.out = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.register_buffer(
            "inv_freq",
            1.0 / (10000 ** (torch.arange(0, self.head_dim, 1).float() / self.head_dim)))
        self.cdr_weight = nn.Parameter(torch.tensor(init_cdr_weight), requires_grad=True)

    def rotate_half(self, x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def apply_rotary_pos_emb(self, x, sin_pos, cos_pos):
        return (x * cos_pos) + (self.rotate_half(x) * sin_pos)

    def forward(self, x, cdr_mask=None):
        batch_size, seq_len, _ = x.size()
        device = x.device
        pos = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        sinusoid = torch.einsum('i,j->ij', pos, self.inv_freq)
        sin_pos, cos_pos = sinusoid.sin(), sinusoid.cos()
        sin_pos = sin_pos.unsqueeze(0).unsqueeze(0)
        cos_pos = cos_pos.unsqueeze(0).unsqueeze(0)

        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        Q_rot = self.apply_rotary_pos_emb(Q, sin_pos, cos_pos)
        K_rot = self.apply_rotary_pos_emb(K, sin_pos, cos_pos)

        attn_scores = torch.matmul(Q_rot, K_rot.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if cdr_mask is not None:
            attn_scores = attn_scores * (1 + cdr_mask * self.cdr_weight)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(self.dropout(attn_weights), V)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.embed_dim)
        return self.out(attn_output)

class GlobalAttention(nn.Module):
    def __init__(self, antigen_embed_dim, hidden_dim=500, num_heads=2):
        super().__init__()
        self.fc_antigen = nn.Linear(antigen_embed_dim, hidden_dim)
        self.position_enc = PositionalEncoding(hidden_dim)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, antigen_features):
        x = self.fc_antigen(antigen_features)
        x = self.position_enc(x)
        x = x.permute(1, 0, 2)
        attn_output, _ = self.self_attn(x, x, x)
        attn_output = attn_output.permute(1, 0, 2)
        attn_output = self.layer_norm(attn_output + x.permute(1, 0, 2))
        return attn_output

class CrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=4, dropout_rate=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout_rate)

    def forward(self, query, key, value):
        query = query.permute(1, 0, 2)
        key = key.permute(1, 0, 2)
        value = value.permute(1, 0, 2)
        attn_output, _ = self.attention(query, key, value)
        attn_output = attn_output.permute(1, 0, 2)
        return attn_output

class MultimodalFusionLayer(nn.Module):
    def __init__(self, input_dim_light, input_dim_heavy, input_dim_antigen, hidden_dim=512, num_heads=8):
        super().__init__()
        self.fc_light = nn.Linear(input_dim_light, hidden_dim)
        self.fc_heavy = nn.Linear(input_dim_heavy, hidden_dim)
        self.fc_antigen = nn.Linear(input_dim_antigen, hidden_dim)

        self.cross_attention_light = CrossAttention(embed_dim=hidden_dim, num_heads=num_heads)
        self.cross_attention_heavy = CrossAttention(embed_dim=hidden_dim, num_heads=num_heads)
        self.cross_attention_antigen = CrossAttention(embed_dim=hidden_dim, num_heads=num_heads)

        self.pool = nn.AdaptiveMaxPool1d(1)

        self.fc_fusion = nn.Linear(hidden_dim * 4, hidden_dim)
        self.attention_weights = nn.Parameter(torch.ones(4))
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, light_chain, heavy_chain, antigen):
        light_chain = self.fc_light(light_chain)
        heavy_chain = self.fc_heavy(heavy_chain)
        antigen = self.fc_antigen(antigen)

        light_to_antigen = self.cross_attention_light(light_chain, antigen, antigen)
        heavy_to_antigen = self.cross_attention_heavy(heavy_chain, antigen, antigen)
        antigen_to_light = self.cross_attention_antigen(antigen, light_chain, light_chain)
        antigen_to_heavy = self.cross_attention_antigen(antigen, heavy_chain, heavy_chain)

        light_pooled = self.pool(light_to_antigen.transpose(1, 2)).squeeze(-1)
        heavy_pooled = self.pool(heavy_to_antigen.transpose(1, 2)).squeeze(-1)
        antigen_to_light_pooled = self.pool(antigen_to_light.transpose(1, 2)).squeeze(-1)
        antigen_to_heavy_pooled = self.pool(antigen_to_heavy.transpose(1, 2)).squeeze(-1)

        combined_features = torch.cat([
            light_pooled * self.attention_weights[0],
            heavy_pooled * self.attention_weights[1],
            antigen_to_light_pooled * self.attention_weights[2],
            antigen_to_heavy_pooled * self.attention_weights[3]
        ], dim=-1)
        fused_features = self.fc_fusion(combined_features)
        fused_features = self.layer_norm(fused_features)
        return fused_features

class AffinityPredictorCNNWithAttention(nn.Module):
    def __init__(self, input_dim, num_filters=32, num_heads=16, dropout_rate=0.2):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(input_dim, num_filters, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_filters),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(num_filters, num_filters * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_filters * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(num_filters * 2, num_filters * 4, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_filters * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate)
        )
        self.self_attention = nn.MultiheadAttention(num_filters * 4, num_heads)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)

        self.fc_layers = nn.Sequential(
            nn.Linear(num_filters * 4, num_filters * 2),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Dropout(dropout_rate),
            nn.Linear(num_filters * 2, num_filters),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Dropout(dropout_rate),
            nn.Linear(num_filters, num_filters // 2),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Dropout(dropout_rate),
            nn.Linear(num_filters // 2, 2)
        )

    def forward(self, fused_features):
        if len(fused_features.shape) == 2:
            fused_features = fused_features.unsqueeze(2)

        x = self.conv1(fused_features)
        x = self.conv2(x)
        x = self.conv3(x)

        x = x.permute(2, 0, 1)
        attn_output, _ = self.self_attention(x, x, x)
        attn_output = attn_output.permute(1, 2, 0)
        x = self.avg_pool(attn_output).squeeze(-1)

        output = self.fc_layers(x)
        mean = output[..., 0]
        variance = output[..., 1]
        return mean, variance

class CombinedModel(nn.Module):
    def __init__(self, cdr_boundaries_light, cdr_boundaries_heavy, num_heads=2, 
                 embed_dim=532, antigen_embed_dim=500, hidden_dim=256):
        super().__init__()
        self.cdr_boundaries_light = cdr_boundaries_light
        self.cdr_boundaries_heavy = cdr_boundaries_heavy
        self.roformer_light = RoformerAttention(embed_dim, num_heads)
        self.roformer_heavy = RoformerAttention(embed_dim, num_heads)
        self.global_attention = GlobalAttention(antigen_embed_dim)
        self.fusion = MultimodalFusionLayer(
            input_dim_light=embed_dim,
            input_dim_heavy=embed_dim,
            input_dim_antigen=antigen_embed_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads
        )
        self.affinity_predictor = AffinityPredictorCNNWithAttention(
            input_dim=hidden_dim,
            num_filters=32,
            num_heads=16,
            dropout_rate=0.2
        )

    def create_cdr_mask(self, batch_size, num_heads, seq_length, cdr_boundaries, device):
        mask = torch.zeros(seq_length, seq_length, dtype=torch.float32, device=device)
        for cdr in cdr_boundaries:
            for pos in cdr:
                if pos.isdigit():
                    pos_index = int(pos)
                    mask[pos_index, pos_index] = 1
        mask = mask.unsqueeze(0).unsqueeze(0)
        mask = mask.expand(batch_size, num_heads, seq_length, seq_length)
        return mask

    def forward(self, antibody_light, antibody_heavy, antigen):
        if antibody_light.dim() == 4:
            antibody_light = antibody_light.squeeze(1)
        if antibody_heavy.dim() == 4:
            antibody_heavy = antibody_heavy.squeeze(1)
        if antigen.dim() == 4:
            antigen = antigen.squeeze(1)

        batch_size = antibody_heavy.size(0)
        seq_length_heavy = antibody_heavy.size(1)
        seq_length_light = antibody_light.size(1)

        cdr_mask_heavy = self.create_cdr_mask(
            batch_size,
            self.roformer_heavy.num_heads,
            seq_length_heavy,
            self.cdr_boundaries_heavy,
            antibody_heavy.device
        )
        cdr_mask_light = self.create_cdr_mask(
            batch_size,
            self.roformer_light.num_heads,
            seq_length_light,
            self.cdr_boundaries_light,
            antibody_light.device
        )

        light_cdr = self.roformer_light(antibody_light, cdr_mask_light)
        heavy_cdr = self.roformer_heavy(antibody_heavy, cdr_mask_heavy)
        antigen_global = self.global_attention(antigen)
        fused_features = self.fusion(light_cdr, heavy_cdr, antigen_global)
        prob, variance = self.affinity_predictor(fused_features)
        return prob, variance