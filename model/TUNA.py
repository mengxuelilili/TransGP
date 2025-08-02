import os
import torch
import torch.nn as nn
from torch.optim import Adam
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import (
    balanced_accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)
from sklearn.calibration import calibration_curve


# ------------ ✅ 定义 VanillaRFFLayer ------------
class VanillaRFFLayer(nn.Module):
    def __init__(self, in_features, RFFs, out_targets=1, gp_cov_momentum=0.999,
                 gp_ridge_penalty=1e-6, likelihood="bernoulli", random_seed=None):
        super().__init__()
        self.in_features = in_features
        self.out_targets = out_targets
        self.RFFs = RFFs
        self.ridge_penalty = gp_ridge_penalty
        self.momentum = gp_cov_momentum
        self.likelihood = likelihood

        if random_seed is not None:
            torch.manual_seed(random_seed)

        self.W = nn.Parameter(torch.randn(in_features, RFFs) * 0.1)
        self.b = nn.Parameter(torch.randn(RFFs) * 0.1)
        self.coeffs = nn.Parameter(torch.randn(RFFs, out_targets) * 0.1)

        self.register_buffer("precision_matrix", torch.eye(RFFs) * self.ridge_penalty)

    def forward(self, x, update_precision=False, get_var=False):
        # 处理二维输入 [batch_size, features]
        z = torch.cos(x @ self.W + self.b)
        output = z @ self.coeffs

        if update_precision:
            with torch.no_grad():
                cov = z.T @ z
                cov = cov / x.shape[0]
                self.precision_matrix = (
                    self.momentum * self.precision_matrix
                    + (1 - self.momentum) * (cov + self.ridge_penalty * torch.eye(self.RFFs, device=x.device))
                )

        if get_var:
            var = torch.sum(z @ torch.linalg.inv(self.precision_matrix) * z, dim=1, keepdim=True)
            return output, var
        return output


# ------------ ✅ 计算 ECE 和 RUCE ------------
def compute_ece(probs, labels, n_bins=10):
    prob_true, prob_pred = calibration_curve(labels, probs, n_bins=n_bins)
    bin_size = 1.0 / n_bins
    return np.sum(np.abs(prob_true - prob_pred) * bin_size)

def compute_ruce(probs, labels, n_bins=10):
    prob_true, prob_pred = calibration_curve(labels, probs, n_bins=n_bins)
    return np.sum((prob_true - prob_pred) ** 2) / n_bins


# ------------ ✅ 主模型 ------------
class ProteinInteractionNet(nn.Module):
    def __init__(self, hid_dim, dropout, gp_layer, device):
        super().__init__()
        # 添加独立的序列处理层
        self.heavy_encoder = nn.Sequential(
            nn.Linear(576, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128)
        )
        
        self.light_encoder = nn.Sequential(
            nn.Linear(576, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128)
        )
        
        self.antigen_encoder = nn.Sequential(
            nn.Linear(480, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128)
        )
        
        # 注意力机制
        self.attention = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
            nn.Softmax(dim=1)
        )
        
        # 合并后的网络
        self.fc1 = nn.Linear(128*3, hid_dim)
        self.fc2 = nn.Linear(hid_dim, hid_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.gp = gp_layer
        self.device = device

    def encode_sequence(self, x, encoder):
        # x shape: [batch_size, seq_len, features]
        batch_size, seq_len, features = x.shape
        x = x.reshape(-1, features)  # [batch_size*seq_len, features]
        x = encoder(x)  # [batch_size*seq_len, 128]
        x = x.reshape(batch_size, seq_len, -1)  # [batch_size, seq_len, 128]
        
        # 应用注意力
        attn_weights = self.attention(x)  # [batch_size, seq_len, 1]
        x = torch.sum(x * attn_weights, dim=1)  # [batch_size, 128]
        return x

    def forward(self, heavy, light, antigen, last_epoch, train):
        # 分别编码不同序列
        heavy_encoded = self.encode_sequence(heavy, self.heavy_encoder)
        light_encoded = self.encode_sequence(light, self.light_encoder)
        antigen_encoded = self.encode_sequence(antigen, self.antigen_encoder)
        
        # 拼接编码后的特征
        x = torch.cat([heavy_encoded, light_encoded, antigen_encoded], dim=1)
        
        # 通过全连接层
        x = self.dropout(self.relu(self.fc1(x)))
        out = self.dropout(self.relu(self.fc2(x)))
        
        if train:
            return self.gp(out, update_precision=last_epoch)
        else:
            if last_epoch:
                return self.gp(out, update_precision=False, get_var=True)
            else:
                return self.gp(out, update_precision=False, get_var=False)

    def __call__(self, data, last_epoch, train):
        heavy, light, antigen, labels = data
        if train:
            logit = self.forward(heavy, light, antigen, last_epoch, train=True)
            probs = torch.sigmoid(logit.squeeze())
            loss = nn.BCELoss()(probs, labels.float().squeeze())
            return loss
        else:
            result = self.forward(heavy, light, antigen, last_epoch, train=False)
            if isinstance(result, tuple):
                logit, var = result
            else:
                logit = result; var = None
            probs = torch.sigmoid(logit.squeeze())
            loss = nn.BCELoss()(probs, labels.float().squeeze())
            return loss, labels.cpu().numpy(), probs.detach().cpu().numpy()


# ------------ ✅ 指标计算 ------------
def compute_metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp + 1e-8)
    return {
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred),
        "Specificity": specificity,
        "ECE": compute_ece(y_prob, y_true),
        "RUCE": compute_ruce(y_prob, y_true),
    }


# ------------ ✅ 主训练流程 ------------
def run_cross_validation(data_path, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = torch.load(data_path)
    total = raw['label'].shape[0]
    kf = KFold(n_splits=min(5, total), shuffle=True, random_state=42)

    hid_dim = config['model']['hid_dim']
    dropout = config['model']['dropout']
    gp_conf = config['model']['gp_layer']

    for fold, (tr_idx, va_idx) in enumerate(kf.split(np.arange(total))):
        print(f"\n--- Fold {fold+1}/{kf.n_splits} ---")
        gp_layer = VanillaRFFLayer(
            in_features=hid_dim,
            RFFs=gp_conf['rffs'],
            out_targets=gp_conf['out_targets'],
            gp_cov_momentum=gp_conf['gp_cov_momentum'],
            gp_ridge_penalty=gp_conf['gp_ridge_penalty'],
            likelihood=gp_conf['likelihood_function'],
            random_seed=config['other']['random_seed']
        ).to(device)

        model = ProteinInteractionNet(hid_dim, dropout, gp_layer, device).to(device)
        optimizer = Adam(model.parameters(), lr=config['training']['lr'], weight_decay=config['training']['weight_decay'])

        best_f1 = 0.0
        best_model = None

        for epoch in range(1, config['training']['epochs']+1):
            model.train()
            h, l, a, y = [raw[k][tr_idx].to(device) for k in ('heavy','light','antigen','label')]
            
            # 检查输入维度
            print(f"Epoch {epoch} - Heavy shape: {h.shape}, Light shape: {l.shape}, Antigen shape: {a.shape}")
            
            loss = model((h,l,a,y), last_epoch=(epoch==config['training']['epochs']), train=True)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            if epoch % 10 == 0 or epoch == config['training']['epochs']:
                print(f"Epoch {epoch}/{config['training']['epochs']} | Loss: {loss.item():.4f}")

        # 验证阶段
        model.eval()
        with torch.no_grad():
            h_v, l_v, a_v, y_v = [raw[k][va_idx].to(device) for k in ('heavy','light','antigen','label')]
            val_loss, y_true, y_prob = model((h_v,l_v,a_v,y_v), last_epoch=True, train=False)
        y_pred = (y_prob >= 0.5).astype(int)
        metrics = compute_metrics(y_true, y_pred, y_prob)
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")
        if metrics['F1'] > best_f1:
            best_f1 = metrics['F1']
            best_model = model.state_dict()
            torch.save(best_model, f"TUNA_best_fold{fold+1}.pt")
            print("✅ Saved new best model.")


# ------------ ✅ 配置和启动 ------------
if __name__ == "__main__":
    config = {
        'model': {
            'hid_dim': 512,
            'dropout': 0.2,
            'gp_layer': {
                'rffs': 1024,
                'out_targets': 1,
                'gp_cov_momentum': 0.999,
                'gp_ridge_penalty': 1e-6,
                'likelihood_function': 'bernoulli'
            }
        },
        'training': {
            'lr': 1e-3,
            'weight_decay': 1e-4,
            'epochs': 50
        },
        'other': {
            'random_seed': 42
        }
    }
    run_cross_validation("/tmp/AbAg/data/train3_xin.pt", config)