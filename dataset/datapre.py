# import os
# import torch
# import pandas as pd
# from antiberty import AntiBERTyRunner
# import esm
# from igfold import IgFoldRunner
# from sklearn.preprocessing import StandardScaler
# import torch.nn.utils.rnn as rnn_utils
# import torch.nn.functional as F
# import logging
# import tempfile
# from functools import lru_cache

# # 配置日志
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# logger = logging.getLogger(__name__)

# # 确定设备
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # 读取 CSV 文件
# def load_data_from_csv(file_path):
#     data = pd.read_csv(file_path)
#     antibody_sequences_a = data['antibody_seq_a'].tolist()  # 轻链序列
#     antibody_sequences_b = data['antibody_seq_b'].tolist()  # 重链序列
#     antigen_sequences = data['antigen_seq'].tolist()  # 抗原序列
#     ant_binding = data['ANT_Binding'].tolist()  # 是否结合（高亲和力为1低亲和力为0）
#     return antibody_sequences_a, antibody_sequences_b, antigen_sequences, ant_binding

# # PWAA 编码序列
# def pwaa_encode_sequence(sequences, L=None):
#     pwaa_features = []
#     for seq in sequences:
#         seq_length = len(seq)
#         if L is None:
#             L = seq_length // 2
#         one_hot = torch.zeros((seq_length, 20), device=device)
#         for i, aa in enumerate(seq):
#             index = ord(aa) - ord('A')
#             if 0 <= index < 20:
#                 one_hot[i, index] = 1
#         weights = torch.tensor([(j + abs(j) / L) for j in range(-L, L + 1)], device=device)
#         weights = weights / (L * (L + 1))
#         if len(weights) > seq_length:
#             weights = weights[:seq_length]
#         elif len(weights) < seq_length:
#             weights = torch.cat([weights, torch.zeros(seq_length - len(weights), device=device)])
#         weighted_feature = one_hot * weights.unsqueeze(1)
#         pwaa_features.append(weighted_feature)
#     pwaa_tensor = rnn_utils.pad_sequence(pwaa_features, batch_first=True)
#     return pwaa_tensor.to(device)

# # 使用 ESM 处理抗原序列
# def process_antigen_sequences(antigen_sequences, esm_model, alphabet):
#     embeddings = []
#     for antigen_seq in antigen_sequences:
#         tokens = alphabet.encode(antigen_seq)
#         tokens_tensor = torch.tensor(tokens, device=device).unsqueeze(0)
#         with torch.no_grad():
#             results = esm_model(tokens_tensor, repr_layers=[11])
#         embedding = results['representations'][11].squeeze(0)
#         embeddings.append(embedding)
#     embeddings_padded = rnn_utils.pad_sequence(embeddings, batch_first=True)
#     return embeddings_padded.to(device)

# # 使用 AntiBERTy 处理抗体序列
# def process_antibody_sequences(antibody_sequences_a, antibody_sequences_b, antiberty_model):
#     MAX_LENGTH = 265
#     embeddings_a = []
#     embeddings_b = []
#     for heavy_seq, light_seq in zip(antibody_sequences_a, antibody_sequences_b):
#         light_seq = light_seq[:MAX_LENGTH]
#         heavy_seq = heavy_seq[:MAX_LENGTH]
#         embedding_a, _ = antiberty_model.embed([light_seq], return_attention=True)
#         embedding_b, _ = antiberty_model.embed([heavy_seq], return_attention=True)
#         embeddings_a.append(embedding_a[0].clone().detach())
#         embeddings_b.append(embedding_b[0].clone().detach())
#     embeddings_a_padded = rnn_utils.pad_sequence(embeddings_a, batch_first=True)
#     embeddings_b_padded = rnn_utils.pad_sequence(embeddings_b, batch_first=True)
#     return embeddings_a_padded.to(device), embeddings_b_padded.to(device)

# # 使用 IgFold 预测抗体结构并获取结构嵌入
# def process_igfold_features(antibody_sequences_a, antibody_sequences_b, igfold_model):
#     igfold_features = []
#     max_length = 0  # 用于记录最大序列长度

#     # 首先计算最大序列长度
#     for heavy_seq, light_seq in zip(antibody_sequences_a, antibody_sequences_b):
#         max_length = max(max_length, len(heavy_seq), len(light_seq))

#     # 生成嵌入并填充到最大长度
#     for heavy_seq, light_seq in zip(antibody_sequences_a, antibody_sequences_b):
#         sequences = {
#             "H": heavy_seq,
#             "L": light_seq
#         }
#         try:
#             emb = igfold_model.embed(sequences=sequences)
#             structure_emb = emb.structure_embs.detach().cpu().float()
#             # 确保结构嵌入是3维的 [1, seq_len, features]
#             if len(structure_emb.shape) == 4:
#                 structure_emb = structure_emb.squeeze(0)  # 去除多余的维度
#             # 填充到最大长度
#             padding = (0, 0, 0, max_length - structure_emb.size(1))
#             structure_emb = F.pad(structure_emb, padding, "constant", 0)
#             igfold_features.append(structure_emb)
#         except Exception as e:
#             logger.warning(f"Failed to generate IgFold features for sequences {heavy_seq} and {light_seq}: {e}")
#             # 如果生成失败，使用虚拟嵌入
#             dummy_emb = torch.zeros((1, max_length, 64), device=device)
#             igfold_features.append(dummy_emb)
    
#     igfold_tensors = rnn_utils.pad_sequence(igfold_features, batch_first=True)
#     return igfold_tensors.to(device)

# # 准备数据集并加入 IgFold 结构数据
# def prepare_dataset(file_path, antiberty_model, esm_model, alphabet, igfold_model, device):
#     # 加载数据
#     antibody_sequences_a, antibody_sequences_b, antigen_sequences, ant_binding = load_data_from_csv(file_path)
    
#     # 生成抗体嵌入
#     embeddings_a, embeddings_b = process_antibody_sequences(antibody_sequences_a, antibody_sequences_b, antiberty_model)
#     pwaa_a = pwaa_encode_sequence(antibody_sequences_a, L=3)
#     pwaa_b = pwaa_encode_sequence(antibody_sequences_b, L=3)
    
#     # 获取 IgFold 结构嵌入
#     igfold_tensors = process_igfold_features(antibody_sequences_a, antibody_sequences_b, igfold_model)
    
#     # 确保所有张量都是3维的 [batch, seq_len, features]
#     if len(igfold_tensors.shape) == 4:
#         igfold_tensors = igfold_tensors.squeeze(1)  # 去除多余的维度
    
#     # 确保序列长度一致
#     max_seq_len = max(pwaa_a.size(1), embeddings_a.size(1), igfold_tensors.size(1))
    
#     # 对序列长度进行填充
#     if pwaa_a.size(1) < max_seq_len:
#         pwaa_a = F.pad(pwaa_a, (0, 0, 0, max_seq_len - pwaa_a.size(1)), "constant", 0)
#     if embeddings_a.size(1) < max_seq_len:
#         embeddings_a = F.pad(embeddings_a, (0, 0, 0, max_seq_len - embeddings_a.size(1)), "constant", 0)
#     if igfold_tensors.size(1) < max_seq_len:
#         igfold_tensors = F.pad(igfold_tensors, (0, 0, 0, max_seq_len - igfold_tensors.size(1)), "constant", 0)
    
#     # 确保特征维度一致
#     pwaa_feat_dim = pwaa_a.size(2)
#     antiberty_feat_dim = embeddings_a.size(2)
#     igfold_feat_dim = igfold_tensors.size(2)
    
#     # 融合 PWAA 特征、抗体嵌入和 IgFold 结构嵌入
#     embeddings_a_fused = torch.cat([
#         pwaa_a, 
#         embeddings_a[:, :, :pwaa_feat_dim] if antiberty_feat_dim > pwaa_feat_dim else embeddings_a,
#         igfold_tensors[:, :, :pwaa_feat_dim] if igfold_feat_dim > pwaa_feat_dim else igfold_tensors
#     ], dim=2)
    
#     # 对重链做同样的处理
#     if pwaa_b.size(1) < max_seq_len:
#         pwaa_b = F.pad(pwaa_b, (0, 0, 0, max_seq_len - pwaa_b.size(1)), "constant", 0)
#     if embeddings_b.size(1) < max_seq_len:
#         embeddings_b = F.pad(embeddings_b, (0, 0, 0, max_seq_len - embeddings_b.size(1)), "constant", 0)
    
#     embeddings_b_fused = torch.cat([
#         pwaa_b,
#         embeddings_b[:, :, :pwaa_feat_dim] if antiberty_feat_dim > pwaa_feat_dim else embeddings_b,
#         igfold_tensors[:, :, :pwaa_feat_dim] if igfold_feat_dim > pwaa_feat_dim else igfold_tensors
#     ], dim=2)
    
#     # 生成抗原嵌入并融合 PWAA 特征
#     antigen_embeddings = process_antigen_sequences(antigen_sequences, esm_model, alphabet)
#     pwaa_antigen = pwaa_encode_sequence(antigen_sequences, L=3)
    
#     # 确保抗原序列长度一致
#     max_antigen_len = max(pwaa_antigen.size(1), antigen_embeddings.size(1))
#     if pwaa_antigen.size(1) < max_antigen_len:
#         pwaa_antigen = F.pad(pwaa_antigen, (0, 0, 0, max_antigen_len - pwaa_antigen.size(1)), "constant", 0)
#     if antigen_embeddings.size(1) < max_antigen_len:
#         antigen_embeddings = F.pad(antigen_embeddings, (0, 0, 0, max_antigen_len - antigen_embeddings.size(1)), "constant", 0)
    
#     antigen_embed_dim = torch.cat((pwaa_antigen, antigen_embeddings), dim=2)
    
#     # 标签
#     ant_binding_tensor = torch.tensor(ant_binding, dtype=torch.float32, device=device)
    
#     return embeddings_a_fused, embeddings_b_fused, antigen_embed_dim, ant_binding_tensor

# # 保存数据集
# def save_dataset(data, train_path):
#     torch.save({
#         'light': data[0],
#         'heavy': data[1],
#         'antigen': data[2],
#         'label': data[3]
#     }, train_path)
#     print(f"数据集已保存到 {train_path}")
# # # 保存数据集
# # def save_dataset(data, test_path):
# #     torch.save({
# #         'light': data[0],
# #         'heavy': data[1],
# #         'antigen': data[2],
# #         'label': data[3]
# #     }, test_path)
# #     print(f"数据集已保存到 {test_path}")

# # 主函数
# if __name__ == "__main__":
#     file_path = '/tmp/AbAg/data/final_dataset_train2_new.csv'  # 数据文件路径
#     train_path = '/tmp/AbAg/data/train2_xin.pt'  # 保存路径
#     # file_path = '/tmp/AbAg/data/pairs_seq_benchmark1.csv'  # 数据文件路径
#     # test_path = '/tmp/AbAg/data/pairs_seq_benchmarkxin.pt'  # 保存路径
    
#     # 初始化模型
#     antiberty_model = AntiBERTyRunner()
#     esm_model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
#     esm_model = esm_model.to(device)
#     igfold_model = IgFoldRunner()  # 初始化 IgFold 模型
    
#     # 准备数据集
#     light, heavy, antigen, label = prepare_dataset(file_path, antiberty_model, esm_model, alphabet, igfold_model, device)
    
#     # 保存数据集
#     save_dataset((light, heavy, antigen, label), train_path)
#     # # 保存数据集
#     # save_dataset((light, heavy, antigen, label), test_path)

# #目前用这些编码
# import os
# import torch
# import pandas as pd
# from antiberty import AntiBERTyRunner
# import esm
# from igfold import IgFoldRunner
# from sklearn.preprocessing import StandardScaler
# import torch.nn.utils.rnn as rnn_utils
# import torch.nn.functional as F
# import logging
# import tempfile
# from functools import lru_cache

# # 配置日志
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# logger = logging.getLogger(__name__)

# # 确定设备
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # 读取 CSV 文件
# def load_data_from_csv(file_path):
#     data = pd.read_csv(file_path)
#     antibody_sequences_a = data['antibody_seq_a'].tolist()  # 轻链序列
#     antibody_sequences_b = data['antibody_seq_b'].tolist()  # 重链序列
#     antigen_sequences = data['antigen_seq'].tolist()  # 抗原序列
#     ant_binding = data['ANT_Binding'].tolist()  # 是否结合（高亲和力为1低亲和力为0）
#     return antibody_sequences_a, antibody_sequences_b, antigen_sequences, ant_binding
# # # 读取 CSV 文件
# # def load_data_from_csv(file_path):
# #     data = pd.read_csv(file_path)
# #     antibody_sequences_a = data['antibody_seq_a'].tolist()  # 轻链序列
# #     antibody_sequences_b = data['antibody_seq_b'].tolist()  # 重链序列
# #     antigen_sequences = data['antigen_seq'].tolist()  # 抗原序列
# #     return antibody_sequences_a, antibody_sequences_b, antigen_sequences

# # 使用 ESM 处理抗原序列
# def process_antigen_sequences(antigen_sequences, esm_model, alphabet):
#     embeddings = []
#     for antigen_seq in antigen_sequences:
#         tokens = alphabet.encode(antigen_seq)
#         tokens_tensor = torch.tensor(tokens, device=device).unsqueeze(0)
#         with torch.no_grad():
#             results = esm_model(tokens_tensor, repr_layers=[11])
#         embedding = results['representations'][11].squeeze(0)
#         embeddings.append(embedding)
#     embeddings_padded = rnn_utils.pad_sequence(embeddings, batch_first=True)
#     return embeddings_padded.to(device)

# # 使用 AntiBERTy 处理抗体序列
# def process_antibody_sequences(antibody_sequences_a, antibody_sequences_b, antiberty_model):
#     MAX_LENGTH = 265
#     embeddings_a = []
#     embeddings_b = []
#     for heavy_seq, light_seq in zip(antibody_sequences_a, antibody_sequences_b):
#         light_seq = light_seq[:MAX_LENGTH]
#         heavy_seq = heavy_seq[:MAX_LENGTH]
#         embedding_a, _ = antiberty_model.embed([light_seq], return_attention=True)
#         embedding_b, _ = antiberty_model.embed([heavy_seq], return_attention=True)
#         embeddings_a.append(embedding_a[0].clone().detach())
#         embeddings_b.append(embedding_b[0].clone().detach())
#     embeddings_a_padded = rnn_utils.pad_sequence(embeddings_a, batch_first=True)
#     embeddings_b_padded = rnn_utils.pad_sequence(embeddings_b, batch_first=True)
#     return embeddings_a_padded.to(device), embeddings_b_padded.to(device)

# # 使用 IgFold 预测抗体结构并获取结构嵌入
# def process_igfold_features(antibody_sequences_a, antibody_sequences_b, igfold_model):
#     igfold_features = []
#     max_length = 0  # 用于记录最大序列长度

#     # 首先计算最大序列长度
#     for heavy_seq, light_seq in zip(antibody_sequences_a, antibody_sequences_b):
#         max_length = max(max_length, len(heavy_seq), len(light_seq))

#     # 生成嵌入并填充到最大长度
#     for heavy_seq, light_seq in zip(antibody_sequences_a, antibody_sequences_b):
#         sequences = {
#             "H": heavy_seq,
#             "L": light_seq
#         }
#         try:
#             emb = igfold_model.embed(sequences=sequences)
#             structure_emb = emb.structure_embs.detach().cpu().float()
#             # 确保结构嵌入是3维的 [1, seq_len, features]
#             if len(structure_emb.shape) == 4:
#                 structure_emb = structure_emb.squeeze(0)  # 去除多余的维度
#             # 填充到最大长度
#             padding = (0, 0, 0, max_length - structure_emb.size(1))
#             structure_emb = F.pad(structure_emb, padding, "constant", 0)
#             igfold_features.append(structure_emb)
#         except Exception as e:
#             logger.warning(f"Failed to generate IgFold features for sequences {heavy_seq} and {light_seq}: {e}")
#             # 如果生成失败，使用虚拟嵌入
#             dummy_emb = torch.zeros((1, max_length, 64), device=device)
#             igfold_features.append(dummy_emb)
    
#     igfold_tensors = rnn_utils.pad_sequence(igfold_features, batch_first=True)
#     return igfold_tensors.to(device)

# # 归一化处理
# def normalize_embeddings(embeddings):
#     scaler = StandardScaler()
#     embeddings_np = embeddings.cpu().numpy().reshape(-1, embeddings.size(-1))
#     normalized_embeddings_np = scaler.fit_transform(embeddings_np)
#     normalized_embeddings = torch.tensor(normalized_embeddings_np, device=device).reshape_as(embeddings)
#     return normalized_embeddings

# # 准备数据集并加入 IgFold 结构数据
# def prepare_dataset(file_path, antiberty_model, esm_model, alphabet, igfold_model, device):
#     # 加载数据
#     # antibody_sequences_a, antibody_sequences_b, antigen_sequences = load_data_from_csv(file_path)
#     antibody_sequences_a, antibody_sequences_b, antigen_sequences, ant_binding = load_data_from_csv(file_path)
    
#     # 生成抗体嵌入
#     embeddings_a, embeddings_b = process_antibody_sequences(antibody_sequences_a, antibody_sequences_b, antiberty_model)
    
#     # 获取 IgFold 结构嵌入
#     igfold_tensors = process_igfold_features(antibody_sequences_a, antibody_sequences_b, igfold_model)
    
#     # 确保所有张量都是3维的 [batch, seq_len, features]
#     if len(igfold_tensors.shape) == 4:
#         igfold_tensors = igfold_tensors.squeeze(1)  # 去除多余的维度
    
#     # 确保序列长度一致
#     max_seq_len = max(embeddings_a.size(1), igfold_tensors.size(1))
    
#     # 对序列长度进行填充
#     if embeddings_a.size(1) < max_seq_len:
#         embeddings_a = F.pad(embeddings_a, (0, 0, 0, max_seq_len - embeddings_a.size(1)), "constant", 0)
#     if igfold_tensors.size(1) < max_seq_len:
#         igfold_tensors = F.pad(igfold_tensors, (0, 0, 0, max_seq_len - igfold_tensors.size(1)), "constant", 0)
    
#     # 确保特征维度一致
#     antiberty_feat_dim = embeddings_a.size(2)
#     igfold_feat_dim = igfold_tensors.size(2)
    
#     # 融合 PWAA 特征、抗体嵌入和 IgFold 结构嵌入
#     embeddings_a_fused = torch.cat([
#         embeddings_a[:, :, :antiberty_feat_dim] if antiberty_feat_dim > igfold_feat_dim else embeddings_a,
#         igfold_tensors[:, :, :igfold_feat_dim] if igfold_feat_dim > antiberty_feat_dim else igfold_tensors
#     ], dim=2)
    
#     # 对重链做同样的处理
#     if embeddings_b.size(1) < max_seq_len:
#         embeddings_b = F.pad(embeddings_b, (0, 0, 0, max_seq_len - embeddings_b.size(1)), "constant", 0)
    
#     embeddings_b_fused = torch.cat([
#         embeddings_b[:, :, :antiberty_feat_dim] if antiberty_feat_dim > igfold_feat_dim else embeddings_b,
#         igfold_tensors[:, :, :igfold_feat_dim] if igfold_feat_dim > antiberty_feat_dim else igfold_tensors
#     ], dim=2)
    
#     # 生成抗原嵌入并融合 PWAA 特征
#     antigen_embeddings = process_antigen_sequences(antigen_sequences, esm_model, alphabet)

    
#     # 归一化处理
#     embeddings_a_fused = normalize_embeddings(embeddings_a_fused)
#     embeddings_b_fused = normalize_embeddings(embeddings_b_fused)
#     antigen_embeddings = normalize_embeddings(antigen_embeddings)
    
#     # # 标签
#     ant_binding_tensor = torch.tensor(ant_binding, dtype=torch.float32, device=device)
    
#     return embeddings_a_fused, embeddings_b_fused, antigen_embeddings, ant_binding_tensor
#     # return embeddings_a_fused, embeddings_b_fused, antigen_embeddings


# # # # 保存数据集
# # def save_dataset(data, train_path):
# #     torch.save({
# #         'light': data[0],
# #         'heavy': data[1],
# #         'antigen': data[2],
# #         'label': data[3]
# #     }, train_path)
# #     print(f"数据集已保存到 {train_path}")
# # 保存测试数据集
# def save_dataset(data, test_path):
#     torch.save({
#         'light': data[0],
#         'heavy': data[1],
#         'antigen': data[2],
#         'label': data[3]
#     }, test_path)
#     print(f"数据集已保存到 {test_path}")
# # # 保存测试数据集
# # def save_dataset(data, test_path):
# #     torch.save({
# #         'light': data[0],
# #         'heavy': data[1],
# #         'antigen': data[2],
# #     }, test_path)
# #     print(f"数据集已保存到 {test_path}")

# # 主函数
# if __name__ == "__main__":
#     # file_path = '/tmp/AbAg/data/final_dataset_train2_new.csv'  # 数据文件路径
#     # train_path = '/tmp/AbAg/data/train3_xin.pt'  # 保存路径
#     file_path = '/tmp/AbAg/data/pairs_seq_skempi1.csv'  # 数据文件路径
#     test_path = '/tmp/AbAg/data/skempi.pt'  # 保存路径
    
#     # 初始化模型
#     antiberty_model = AntiBERTyRunner()
#     esm_model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
#     esm_model = esm_model.to(device)
#     igfold_model = IgFoldRunner()  # 初始化 IgFold 模型
    
#     # 准备数据集
#     light, heavy, antigen, label = prepare_dataset(file_path, antiberty_model, esm_model, alphabet, igfold_model, device)
#     # light, heavy, antigen = prepare_dataset(file_path, antiberty_model, esm_model, alphabet, igfold_model, device)
     
#      # 保存数据集
#     #save_dataset((light, heavy, antigen, label), train_path)
#     # # 保存数据集
#     save_dataset((light, heavy, antigen, label), test_path)
#     # save_dataset((light, heavy, antigen), test_path)

#针对序列长度过长的skempi数据集进行处理
# import os
# import torch
# import pandas as pd
# from antiberty import AntiBERTyRunner
# import esm
# from igfold import IgFoldRunner
# from sklearn.preprocessing import StandardScaler
# import torch.nn.utils.rnn as rnn_utils
# import torch.nn.functional as F
# import logging
# import tempfile
# from functools import lru_cache

# # 配置日志
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# logger = logging.getLogger(__name__)

# # 确定设备
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # 读取 CSV 文件
# def load_data_from_csv(file_path):
#     data = pd.read_csv(file_path)
#     antibody_sequences_a = data['antibody_seq_a'].tolist()  # 轻链序列
#     antibody_sequences_b = data['antibody_seq_b'].tolist()  # 重链序列
#     antigen_sequences = data['antigen_seq'].tolist()  # 抗原序列
#     ant_binding = data['ANT_Binding'].tolist()  # 是否结合（高亲和力为1低亲和力为0）
#     return antibody_sequences_a, antibody_sequences_b, antigen_sequences, ant_binding

# # 使用 ESM 处理抗原序列
# def process_antigen_sequences(antigen_sequences, esm_model, alphabet):
#     embeddings = []
#     for antigen_seq in antigen_sequences:
#         tokens = alphabet.encode(antigen_seq)
#         tokens_tensor = torch.tensor(tokens, device=device).unsqueeze(0)
#         with torch.no_grad():
#             results = esm_model(tokens_tensor, repr_layers=[11])
#         embedding = results['representations'][11].squeeze(0)
#         embeddings.append(embedding)
#     embeddings_padded = rnn_utils.pad_sequence(embeddings, batch_first=True)
#     return embeddings_padded.to(device)

# # 为AntiBERTy模型实现分块处理长序列
# def process_long_sequence_with_antiberty(sequence, antiberty_model, block_size=510, overlap=50):
#     """
#     分块处理长序列，适用于AntiBERTy模型
#     使用重叠窗口处理，以保留块之间的连续性信息
#     """
#     # 输入检查
#     if not isinstance(sequence, str) or len(sequence) == 0:
#         logger.error(f"Invalid sequence: {sequence}")
#         raise ValueError("Sequence must be a non-empty string")
    
#     seq_len = len(sequence)
#     if seq_len <= block_size:
#         # 序列长度不超过限制，直接处理
#         try:
#             embedding, _ = antiberty_model.embed([sequence], return_attention=True)
#             return embedding[0].clone().detach()
#         except Exception as e:
#             logger.error(f"Failed to process sequence: {e}")
#             return torch.zeros((seq_len, 768), device=device)  # AntiBERTy默认嵌入维度是768
    
#     # 计算需要的块数和重叠区域
#     stride = block_size - overlap
#     if stride <= 0:
#         raise ValueError("Block size must be greater than overlap")
    
#     num_blocks = (seq_len - overlap + stride - 1) // stride
#     if num_blocks <= 0:
#         logger.error(f"Invalid number of blocks: {num_blocks} for seq_len {seq_len}")
#         return torch.zeros((seq_len, 768), device=device)
    
#     # 初始化结果张量
#     all_embeddings = []
    
#     # 处理每个块
#     for i in range(num_blocks):
#         start = i * stride
#         end = min(start + block_size, seq_len)
        
#         # 确保不会出现负长度
#         if start >= end:
#             logger.warning(f"Skipping invalid block: start={start}, end={end}")
#             continue
        
#         # 提取当前块
#         block = sequence[start:end]
        
#         try:
#             # 使用AntiBERTy处理当前块
#             block_embedding, _ = antiberty_model.embed([block], return_attention=True)
#             block_embedding = block_embedding[0].clone().detach()
            
#             # 去除特殊标记的嵌入（[CLS]和[SEP]）
#             if block_embedding.size(0) > (end - start):
#                 # 减去特殊标记的嵌入
#                 block_embedding = block_embedding[1:1+(end-start)]
            
#             # 调整嵌入长度以匹配块长度
#             if block_embedding.size(0) != (end - start):
#                 logger.warning(f"Embedding length mismatch: expected {end-start}, got {block_embedding.size(0)}")
#                 # 填充或截断以匹配长度
#                 if block_embedding.size(0) < (end - start):
#                     padding = (0, 0, 0, (end - start) - block_embedding.size(0))
#                     block_embedding = F.pad(block_embedding, padding, "constant", 0)
#                 else:
#                     block_embedding = block_embedding[:(end-start)]
            
#             all_embeddings.append((start, end, block_embedding))
#         except Exception as e:
#             logger.warning(f"Failed to process block {i} (positions {start}-{end}): {e}")
#             # 如果处理失败，创建一个全零的嵌入
#             dummy_emb = torch.zeros((end - start, 768), device=device)  # AntiBERTy默认嵌入维度是768
#             all_embeddings.append((start, end, dummy_emb))
    
#     # 如果没有成功处理任何块，返回全零嵌入
#     if not all_embeddings:
#         logger.error("Failed to process any blocks, returning zero embeddings")
#         return torch.zeros((seq_len, 768), device=device)
    
#     # 合并所有块的嵌入
#     # 创建完整序列长度的张量
#     combined_embedding = torch.zeros((seq_len, all_embeddings[0][2].size(1)), device=device)
#     overlap_weights = torch.zeros(seq_len, device=device)
    
#     # 对每个位置，计算所有包含该位置的块的加权平均
#     for start, end, emb in all_embeddings:
#         # 确保块长度有效
#         block_len = end - start
#         if block_len <= 0:
#             continue
        
#         # 计算重叠区域的权重（线性衰减）
#         weight = torch.ones(block_len, device=device)
        
#         # 对重叠区域应用衰减权重
#         if start > 0 and start < seq_len:
#             overlap_left = min(overlap, start)
#             weight[:overlap_left] = torch.linspace(0.5, 1.0, overlap_left, device=device)
        
#         if end < seq_len:
#             overlap_right = min(overlap, seq_len - end)
#             weight[-overlap_right:] = torch.linspace(1.0, 0.5, overlap_right, device=device)
        
#         # 应用权重并累加到结果中
#         combined_embedding[start:end] += emb * weight.unsqueeze(1)
#         overlap_weights[start:end] += weight
    
#     # 对每个位置进行归一化
#     valid_positions = overlap_weights > 0
#     if valid_positions.any():
#         combined_embedding[valid_positions] /= overlap_weights[valid_positions].unsqueeze(1)
    
#     return combined_embedding

# # 使用 AntiBERTy 处理抗体序列
# def process_antibody_sequences(antibody_sequences_a, antibody_sequences_b, antiberty_model, block_size=512, overlap=50):
#     embeddings_a = []
#     embeddings_b = []
#     for heavy_seq, light_seq in zip(antibody_sequences_a, antibody_sequences_b):
#         # 检查序列是否有效
#         if not isinstance(heavy_seq, str) or not isinstance(light_seq, str):
#             logger.warning("Invalid sequence found, skipping or using zero embeddings")
#             # 使用零嵌入作为占位符
#             max_len = max(len(heavy_seq) if isinstance(heavy_seq, str) else 0, 
#                           len(light_seq) if isinstance(light_seq, str) else 0)
#             dummy_emb = torch.zeros((max_len, 768), device=device)  # AntiBERTy默认嵌入维度是768
#             embeddings_a.append(dummy_emb)
#             embeddings_b.append(dummy_emb)
#             continue
        
#         # 使用分块处理长序列
#         embedding_a = process_long_sequence_with_antiberty(light_seq, antiberty_model, block_size, overlap)
#         embedding_b = process_long_sequence_with_antiberty(heavy_seq, antiberty_model, block_size, overlap)
        
#         embeddings_a.append(embedding_a)
#         embeddings_b.append(embedding_b)
    
#     # 确保至少有一个有效的嵌入
#     if not embeddings_a or not embeddings_b:
#         raise ValueError("No valid embeddings generated for antibody sequences")
    
#     embeddings_a_padded = rnn_utils.pad_sequence(embeddings_a, batch_first=True)
#     embeddings_b_padded = rnn_utils.pad_sequence(embeddings_b, batch_first=True)
#     return embeddings_a_padded.to(device), embeddings_b_padded.to(device)

# # 分块处理长序列，适用于IgFold模型
# def process_long_sequence_with_igfold(heavy_seq, light_seq, igfold_model, block_size=510):
#     """分块处理长序列，适用于IgFold模型"""
#     # 输入检查
#     heavy_seq = heavy_seq if isinstance(heavy_seq, str) else ""
#     light_seq = light_seq if isinstance(light_seq, str) else ""
    
#     heavy_len, light_len = len(heavy_seq), len(light_seq)
#     all_embeddings = []
    
#     # 处理重链
#     for i in range(0, heavy_len, block_size):
#         block = heavy_seq[i:i+block_size]
#         sequences = {"H": block, "L": ""}  # 临时只处理重链块
#         try:
#             emb = igfold_model.embed(sequences=sequences)
#             block_emb = emb.structure_embs.detach().cpu().float()
#             # 确保结构嵌入是3维的 [1, seq_len, features]
#             if len(block_emb.shape) == 4:
#                 block_emb = block_emb.squeeze(0)
#             all_embeddings.append(block_emb)
#         except Exception as e:
#             logger.warning(f"Failed to process block of heavy chain: {e}")
    
#     # 处理轻链
#     for i in range(0, light_len, block_size):
#         block = light_seq[i:i+block_size]
#         sequences = {"H": "", "L": block}  # 临时只处理轻链块
#         try:
#             emb = igfold_model.embed(sequences=sequences)
#             block_emb = emb.structure_embs.detach().cpu().float()
#             # 确保结构嵌入是3维的 [1, seq_len, features]
#             if len(block_emb.shape) == 4:
#                 block_emb = block_emb.squeeze(0)
#             all_embeddings.append(block_emb)
#         except Exception as e:
#             logger.warning(f"Failed to process block of light chain: {e}")
    
#     # 合并分块嵌入（简单拼接，可根据需要改为平均或其他聚合方式）
#     if all_embeddings:
#         # 确保所有嵌入的特征维度一致
#         feature_dim = all_embeddings[0].size(2)
#         padded_embeddings = []
#         for emb in all_embeddings:
#             if emb.size(2) != feature_dim:
#                 logger.warning(f"Feature dimension mismatch: expected {feature_dim}, got {emb.size(2)}")
#                 # 调整特征维度以匹配
#                 if emb.size(2) > feature_dim:
#                     emb = emb[:, :, :feature_dim]
#                 else:
#                     padding = (0, feature_dim - emb.size(2))
#                     emb = F.pad(emb, padding, "constant", 0)
#             padded_embeddings.append(emb)
        
#         combined_emb = torch.cat(padded_embeddings, dim=1)
#         return combined_emb
#     else:
#         # 处理全部分块失败的情况
#         return torch.zeros((1, max(heavy_len, light_len), 64), device=device)

# # 使用 IgFold 预测抗体结构并获取结构嵌入
# def process_igfold_features(antibody_sequences_a, antibody_sequences_b, igfold_model, block_size=510):
#     igfold_features = []
    
#     for heavy_seq, light_seq in zip(antibody_sequences_a, antibody_sequences_b):
#         try:
#             # 使用分块处理长序列
#             structure_emb = process_long_sequence_with_igfold(heavy_seq, light_seq, igfold_model, block_size)
#             igfold_features.append(structure_emb)
#         except Exception as e:
#             logger.warning(f"Failed to generate IgFold features: {e}")
#             # 如果生成失败，使用虚拟嵌入
#             max_len = max(len(heavy_seq) if isinstance(heavy_seq, str) else 0, 
#                           len(light_seq) if isinstance(light_seq, str) else 0)
#             dummy_emb = torch.zeros((1, max_len, 64), device=device)
#             igfold_features.append(dummy_emb)
    
#     # 动态计算最大长度并进行填充
#     if not igfold_features:
#         raise ValueError("No valid IgFold features generated")
    
#     max_length = max(feat.size(1) for feat in igfold_features)
#     igfold_tensors = []
#     for feat in igfold_features:
#         padding = (0, 0, 0, max_length - feat.size(1))
#         padded_feat = F.pad(feat, padding, "constant", 0)
#         igfold_tensors.append(padded_feat)
    
#     igfold_tensors = rnn_utils.pad_sequence(igfold_tensors, batch_first=True)
#     return igfold_tensors.to(device)

# # 归一化处理
# def normalize_embeddings(embeddings):
#     scaler = StandardScaler()
#     embeddings_np = embeddings.cpu().numpy().reshape(-1, embeddings.size(-1))
#     normalized_embeddings_np = scaler.fit_transform(embeddings_np)
#     normalized_embeddings = torch.tensor(normalized_embeddings_np, device=device).reshape_as(embeddings)
#     return normalized_embeddings

# # 准备数据集并加入 IgFold 结构数据
# def prepare_dataset(file_path, antiberty_model, esm_model, alphabet, igfold_model, device, 
#                     antiberty_block_size=510, antiberty_overlap=50, igfold_block_size=510):
#     # 加载数据
#     antibody_sequences_a, antibody_sequences_b, antigen_sequences, ant_binding = load_data_from_csv(file_path)
    
#     # 生成抗体嵌入，使用分块处理
#     embeddings_a, embeddings_b = process_antibody_sequences(
#         antibody_sequences_a, 
#         antibody_sequences_b, 
#         antiberty_model, 
#         antiberty_block_size, 
#         antiberty_overlap
#     )
    
#     # 获取 IgFold 结构嵌入，使用分块处理
#     igfold_tensors = process_igfold_features(antibody_sequences_a, antibody_sequences_b, igfold_model, igfold_block_size)
    
#     # 确保所有张量都是3维的 [batch, seq_len, features]
#     if len(igfold_tensors.shape) == 4:
#         igfold_tensors = igfold_tensors.squeeze(1)  # 去除多余的维度
    
#     # 动态计算最大序列长度
#     max_seq_len = max(embeddings_a.size(1), embeddings_b.size(1), igfold_tensors.size(1))
    
#     # 对序列长度进行填充
#     if embeddings_a.size(1) < max_seq_len:
#         embeddings_a = F.pad(embeddings_a, (0, 0, 0, max_seq_len - embeddings_a.size(1)), "constant", 0)
#     if embeddings_b.size(1) < max_seq_len:
#         embeddings_b = F.pad(embeddings_b, (0, 0, 0, max_seq_len - embeddings_b.size(1)), "constant", 0)
#     if igfold_tensors.size(1) < max_seq_len:
#         igfold_tensors = F.pad(igfold_tensors, (0, 0, 0, max_seq_len - igfold_tensors.size(1)), "constant", 0)
    
#     # 确保特征维度一致
#     antiberty_feat_dim = embeddings_a.size(2)
#     igfold_feat_dim = igfold_tensors.size(2)
    
#     # 融合特征
#     embeddings_a_fused = torch.cat([
#         embeddings_a,
#         igfold_tensors
#     ], dim=2)
    
#     embeddings_b_fused = torch.cat([
#         embeddings_b,
#         igfold_tensors
#     ], dim=2)
    
#     # 生成抗原嵌入
#     antigen_embeddings = process_antigen_sequences(antigen_sequences, esm_model, alphabet)
    
#     # 归一化处理
#     embeddings_a_fused = normalize_embeddings(embeddings_a_fused)
#     embeddings_b_fused = normalize_embeddings(embeddings_b_fused)
#     antigen_embeddings = normalize_embeddings(antigen_embeddings)
    
#     # 标签
#     ant_binding_tensor = torch.tensor(ant_binding, dtype=torch.float32, device=device)
#     return embeddings_a_fused, embeddings_b_fused, antigen_embeddings, ant_binding_tensor

# # 保存测试数据集
# def save_dataset(data, test_path):
#     torch.save({
#         'light': data[0],
#         'heavy': data[1],
#         'antigen': data[2],
#         'label': data[3]
#     }, test_path)
#     print(f"数据集已保存到 {test_path}")

# # 主函数
# if __name__ == "__main__":
#     file_path = '/tmp/AbAg/data/pairs_seq_skempi1.csv'  # 数据文件路径
#     test_path = '/tmp/AbAg/data/skempi.pt'  # 保存路径
    
#     # 初始化模型
#     antiberty_model = AntiBERTyRunner()
#     esm_model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
#     esm_model = esm_model.to(device)
#     igfold_model = IgFoldRunner()  # 初始化 IgFold 模型
    
#     try:
#         # 准备数据集，设置分块参数
#         light, heavy, antigen, label = prepare_dataset(
#             file_path, 
#             antiberty_model, 
#             esm_model, 
#             alphabet, 
#             igfold_model, 
#             device,
#             antiberty_block_size=510,  # AntiBERTy分块大小
#             antiberty_overlap=50,      # AntiBERTy重叠区域大小
#             igfold_block_size=510      # IgFold分块大小
#         )
        
#         # 保存数据集
#         save_dataset((light, heavy, antigen, label), test_path)
#     except Exception as e:
#         logger.error(f"Failed to prepare dataset: {e}")
#         raise

import os
import torch
import pandas as pd
from antiberty import AntiBERTyRunner
import esm
from igfold import IgFoldRunner
from sklearn.preprocessing import StandardScaler
import torch.nn.utils.rnn as rnn_utils
import torch.nn.functional as F
import logging
import tempfile
from functools import lru_cache

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 确定设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 读取 CSV 文件
def load_data_from_csv(file_path):
    data = pd.read_csv(file_path)
    antibody_sequences_a = data['antibody_seq_a'].tolist()  # 轻链序列
    antibody_sequences_b = data['antibody_seq_b'].tolist()  # 重链序列
    antigen_sequences = data['antigen_seq'].tolist()  # 抗原序列
    ant_binding = data['ANT_Binding'].tolist()  # 是否结合（高亲和力为1低亲和力为0）
    return antibody_sequences_a, antibody_sequences_b, antigen_sequences, ant_binding

# 使用 ESM 处理抗原序列
def process_antigen_sequences(antigen_sequences, esm_model, alphabet):
    embeddings = []
    for antigen_seq in antigen_sequences:
        tokens = alphabet.encode(antigen_seq)
        tokens_tensor = torch.tensor(tokens, device=device).unsqueeze(0)
        with torch.no_grad():
            results = esm_model(tokens_tensor, repr_layers=[11])
        embedding = results['representations'][11].squeeze(0)
        embeddings.append(embedding)
    embeddings_padded = rnn_utils.pad_sequence(embeddings, batch_first=True)
    return embeddings_padded.to(device)

# 使用 AntiBERTy 处理抗体序列（修改：截断超过512长度的序列）
def process_antibody_sequences(antibody_sequences_a, antibody_sequences_b, antiberty_model):
    MAX_LENGTH = 510  # 设置最大长度为512
    embeddings_a = []
    embeddings_b = []
    for heavy_seq, light_seq in zip(antibody_sequences_a, antibody_sequences_b):
        # 截断序列到最大长度
        light_seq = light_seq[:MAX_LENGTH]
        heavy_seq = heavy_seq[:MAX_LENGTH]
        embedding_a, _ = antiberty_model.embed([light_seq], return_attention=True)
        embedding_b, _ = antiberty_model.embed([heavy_seq], return_attention=True)
        embeddings_a.append(embedding_a[0].clone().detach())
        embeddings_b.append(embedding_b[0].clone().detach())
    embeddings_a_padded = rnn_utils.pad_sequence(embeddings_a, batch_first=True)
    embeddings_b_padded = rnn_utils.pad_sequence(embeddings_b, batch_first=True)
    return embeddings_a_padded.to(device), embeddings_b_padded.to(device)

# 使用 IgFold 预测抗体结构并获取结构嵌入（修改：截断超过512长度的序列）
def process_igfold_features(antibody_sequences_a, antibody_sequences_b, igfold_model):
    igfold_features = []
    MAX_LENGTH = 512  # 设置最大长度为512

    for heavy_seq, light_seq in zip(antibody_sequences_a, antibody_sequences_b):
        # 截断序列到最大长度
        heavy_seq = heavy_seq[:MAX_LENGTH]
        light_seq = light_seq[:MAX_LENGTH]
        
        sequences = {
            "H": heavy_seq,
            "L": light_seq
        }
        try:
            emb = igfold_model.embed(sequences=sequences)
            structure_emb = emb.structure_embs.detach().cpu().float()
            # 确保结构嵌入是3维的 [1, seq_len, features]
            if len(structure_emb.shape) == 4:
                structure_emb = structure_emb.squeeze(0)  # 去除多余的维度
            # 填充到最大长度
            padding = (0, 0, 0, MAX_LENGTH - structure_emb.size(1))
            structure_emb = F.pad(structure_emb, padding, "constant", 0)
            igfold_features.append(structure_emb)
        except Exception as e:
            logger.warning(f"Failed to generate IgFold features for sequences {heavy_seq} and {light_seq}: {e}")
            # 如果生成失败，使用虚拟嵌入
            dummy_emb = torch.zeros((1, MAX_LENGTH, 64), device=device)
            igfold_features.append(dummy_emb)
    
    igfold_tensors = rnn_utils.pad_sequence(igfold_features, batch_first=True)
    return igfold_tensors.to(device)

# 归一化处理
def normalize_embeddings(embeddings):
    scaler = StandardScaler()
    embeddings_np = embeddings.cpu().numpy().reshape(-1, embeddings.size(-1))
    normalized_embeddings_np = scaler.fit_transform(embeddings_np)
    normalized_embeddings = torch.tensor(normalized_embeddings_np, device=device).reshape_as(embeddings)
    return normalized_embeddings

# 准备数据集并加入 IgFold 结构数据
def prepare_dataset(file_path, antiberty_model, esm_model, alphabet, igfold_model, device):
    antibody_sequences_a, antibody_sequences_b, antigen_sequences, ant_binding = load_data_from_csv(file_path)
    
    # 生成抗体嵌入
    embeddings_a, embeddings_b = process_antibody_sequences(antibody_sequences_a, antibody_sequences_b, antiberty_model)
    # 获取 IgFold 结构嵌入
    igfold_tensors = process_igfold_features(antibody_sequences_a, antibody_sequences_b, igfold_model)
    
    # 确保所有张量都是3维的 [batch, seq_len, features]
    if len(igfold_tensors.shape) == 4:
        igfold_tensors = igfold_tensors.squeeze(1)  # 去除多余的维度
    
    # 确保序列长度一致（现在最大长度为512）
    max_seq_len = 512
    # 对序列长度进行填充
    if embeddings_a.size(1) < max_seq_len:
        embeddings_a = F.pad(embeddings_a, (0, 0, 0, max_seq_len - embeddings_a.size(1)), "constant", 0)
    if igfold_tensors.size(1) < max_seq_len:
        igfold_tensors = F.pad(igfold_tensors, (0, 0, 0, max_seq_len - igfold_tensors.size(1)), "constant", 0)
    
    # 确保特征维度一致
    antiberty_feat_dim = embeddings_a.size(2)
    igfold_feat_dim = igfold_tensors.size(2)
    
    # 融合 PWAA 特征、抗体嵌入和 IgFold 结构嵌入
    embeddings_a_fused = torch.cat([
        embeddings_a[:, :, :antiberty_feat_dim] if antiberty_feat_dim > igfold_feat_dim else embeddings_a,
        igfold_tensors[:, :, :igfold_feat_dim] if igfold_feat_dim > antiberty_feat_dim else igfold_tensors
    ], dim=2)
    
    # 对重链做同样的处理
    if embeddings_b.size(1) < max_seq_len:
        embeddings_b = F.pad(embeddings_b, (0, 0, 0, max_seq_len - embeddings_b.size(1)), "constant", 0)
    
    embeddings_b_fused = torch.cat([
        embeddings_b[:, :, :antiberty_feat_dim] if antiberty_feat_dim > igfold_feat_dim else embeddings_b,
        igfold_tensors[:, :, :igfold_feat_dim] if igfold_feat_dim > antiberty_feat_dim else igfold_tensors
    ], dim=2)
    
    # 生成抗原嵌入并融合特征
    antigen_embeddings = process_antigen_sequences(antigen_sequences, esm_model, alphabet)
    # 归一化处理
    embeddings_a_fused = normalize_embeddings(embeddings_a_fused)
    embeddings_b_fused = normalize_embeddings(embeddings_b_fused)
    antigen_embeddings = normalize_embeddings(antigen_embeddings)
    
    # 标签
    ant_binding_tensor = torch.tensor(ant_binding, dtype=torch.float32, device=device)
    return embeddings_a_fused, embeddings_b_fused, antigen_embeddings, ant_binding_tensor

# 保存测试数据集
def save_dataset(data, test_path):
    torch.save({
        'light': data[0],
        'heavy': data[1],
        'antigen': data[2],
        'label': data[3]
    }, test_path)
    print(f"数据集已保存到 {test_path}")

# 主函数
if __name__ == "__main__":
    file_path = '/tmp/AbAg/data/pairs_seq_skempi1.csv'  # 数据文件路径
    test_path = '/tmp/AbAg/data/skempi.pt'  # 保存路径
    
    # 初始化模型
    antiberty_model = AntiBERTyRunner()
    esm_model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
    esm_model = esm_model.to(device)
    igfold_model = IgFoldRunner()  
    
    # 准备数据集
    light, heavy, antigen, label = prepare_dataset(file_path, antiberty_model, esm_model, alphabet, igfold_model, device)
    
    # 保存数据集
    save_dataset((light, heavy, antigen, label), test_path)