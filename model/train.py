# import matplotlib.pyplot as plt
# import torch
# import torch.nn as nn
# import numpy as np
# from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
# from torch.utils.data import Dataset, DataLoader
# from sklearn.model_selection import train_test_split
# from sklearn.model_selection import KFold, ParameterGrid
# from transbnn import CombinedModel  # 确保这个路径是正确的
# import torch.optim as optim
# from scipy.stats import pearsonr, norm
# # import pickle

# def pad_collate(batch, max_len):
#     padded_seqs = []
#     for seq in batch:
#         if seq.dim() != 2 and seq.dim() != 3:
#             raise ValueError("序列必须是2D或3D张量")
#         if seq.dim() == 2:  # 如果是 2D 张量，添加 batch 维度
#             seq = seq.unsqueeze(0)
#         seq_len = seq.shape[1]  # 获取序列的实际长度
#         if seq_len < max_len:
#             pad_len = max_len - seq_len
#             padding = torch.zeros((seq.shape[0], pad_len, seq.shape[2]), device=seq.device)
#             padded_seqs.append(torch.cat([seq, padding], dim=1))  # 在序列后添加填充
#         elif seq_len > max_len:
#             padded_seqs.append(seq[:, :max_len, :])
#         else:
#             padded_seqs.append(seq)
#     return torch.stack(padded_seqs)

# # 自定义数据集类
# class CustomDataset(Dataset):
#     def __init__(self, light_chains, heavy_chains, antigen, delta_g):
#         self.light_chains = light_chains
#         self.heavy_chains = heavy_chains
#         self.antigen = antigen
#         self.delta_g = delta_g

#     def __len__(self):
#         return len(self.delta_g)

#     def __getitem__(self, idx):
#         if idx >= len(self):
#             raise IndexError("Index out of range")
#         return (self.light_chains[idx], self.heavy_chains[idx], self.antigen[idx], self.delta_g[idx])

# def getCDRPos(_loop, cdr_scheme='chothia'):
#     # ASSUMES SEQUENCES ARE NUMBERED IN CHOTHIA SCHEME
#     if cdr_scheme == 'chothia':
#         CDRS = {'L1F': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14',
#                         '15', '16', '17', '18', '19', '20', '21', '22', '23'],
#                 'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D', '30E', '30F',
#                        '30G', '30H', '30I', '31', '32', '33', '34'],
#                 'L2F': ['35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47',
#                         '48', '49'],
#                 'L2': ['50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
#                 'L3F': ['57', '58', '59', '60', '61', '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72',
#                         '73', '74', '75',
#                         '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88'],
#                 'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F',
#                        '95G', '95H', '95I', '95J', '96', '97'],
#                 'L4F': ['98', '99', '100', '101', '102', '103', '104', '105', '106', '106A', '107'],

#                 'H1F': ['0', '1', '2', '3', '4', '5', '6', '6A', '7', '8', '9', '10', '11', '12', '13', '14', '15',
#                         '16', '17', '18', '19',
#                         '20', '21', '22', '23', '24', '25'],
#                 'H1': ['26', '27', '28', '29', '30', '31', '31A', '31B', '31C', '31D', '31E', '31F', '31G', '31H',
#                        '31I', '31J', '32'],
#                 'H2F': ['33', '34', '35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49', '50', '51'],
#                 'H2': ['52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K', '52L', '52M',
#                        '52N', '52O', '53', '54', '55', '56'],
#                 'H3F': ['57', '58', '59', '59A', '60', '60A', '61', '62', '63', '64', '64A', '65', '66', '67', '68',
#                         '69', '70', '71', '72', '73', '74', '75', '76', '76A', '76B', '76C', '76D', '76E', '76F', '76G',
#                         '76H', '76I', '77', '78', '79', '80', '81', '82', '82A', '82B', '82C', '83',
#                         '84', '85', '86', '87', '88', '89', '90', '91', '92', '93', '94'],
#                 'H3': ['95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D',
#                        '100E', '100F', '100G', '100H', '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P',
#                        '100Q', '100R', '100S', '100T', '100U', '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
#                 'H4F': ['103', '104', '105', '106', '107', '108', '109', '110', '111', '112', '113']}
#     return CDRS[_loop]

# def calculate_prediction_interval(mean, variance, confidence_level=0.95):
#     z_score = norm.ppf(1 - (1 - confidence_level) / 2)
#     lower = mean - z_score * torch.sqrt(variance)
#     upper = mean + z_score * torch.sqrt(variance)
#     return lower, upper, z_score

# # 在 evaluate_regression_calibration 函数中使用
# def evaluate_regression_calibration(mean, variance, y_true, confidence_level=0.95):
#     lower, upper, z_score = calculate_prediction_interval(mean, variance, confidence_level)
#     coverage = ((y_true >= lower) & (y_true <= upper)).float().mean().item()
#     avg_width = (upper - lower).mean().item()

#     quantiles = torch.linspace(0.05, 0.95, 19)
#     ece = 0
#     for q in quantiles:
#         q_pred = mean + norm.ppf(q) * torch.sqrt(variance)
#         q_true = torch.quantile(y_true, q)
#         ece += torch.abs(q_pred - q_true).mean().item()
#     ece /= len(quantiles)

#     return coverage, avg_width, ece


# class ModelTrainer:
#     def __init__(self, model, train_loader, val_loader, params, device):
#         self.model = model
#         self.train_loader = train_loader
#         self.val_loader = val_loader
#         self.params = params
#         self.device = device
#         self.train_losses = []

#     def train(self):
#         model = self.model
#         train_loader = self.train_loader
#         val_loader = self.val_loader
#         lr = self.params['lr']
#         patience = self.params['patience']

#         model.to(self.device)
#         criterion = lambda mean, var, target: 0.5 * torch.mean(torch.log(var) + (target - mean) ** 2 / var)
#         optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-7)
#         scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
#         best_val_mse = np.inf
#         best_model_wts = None
#         counter = 0

#         for epoch in range(1, 81):
#             model.train()
#             total_loss = 0.0
#             for X_a_train, X_b_train, antigen_train, y_train in train_loader:
#                 X_a_train, X_b_train, antigen_train, y_train = (
#                     X_a_train.to(self.device),
#                     X_b_train.to(self.device),
#                     antigen_train.to(self.device),
#                     y_train.to(self.device),
#                 )

#                 max_len = max(X_a_train.shape[1], X_b_train.shape[1], antigen_train.shape[1])
#                 light_chain = pad_collate(X_a_train, max_len)
#                 heavy_chain = pad_collate(X_b_train, max_len)
#                 antigen = pad_collate(antigen_train, max_len)
#                 optimizer.zero_grad()
#                 mean, variance = model(light_chain, heavy_chain, antigen)
#                 mean = mean.squeeze()
#                 y_train = y_train.squeeze()

#                 loss = criterion(mean, variance.squeeze(), y_train)

#                 total_loss += loss.item()
#                 loss.backward()
#                 torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#                 optimizer.step()

#             scheduler.step()
#             avg_train_loss = total_loss / len(train_loader)

#             self.train_losses.append(avg_train_loss)

#             model.eval()
#             val_mse, val_rmse, val_mae, val_r2, val_pearson, val_coverage, val_avg_width, val_ece = self.validate(val_loader)

#             if val_mse < best_val_mse:
#                 best_val_mse = val_mse
#                 best_model_wts = model.state_dict()
#                 counter = 0
#             else:
#                 counter += 1
#                 if counter >= patience:
#                     print("Early stopping!")
#                     break

#             print(f'Epoch {epoch}: Train Loss={avg_train_loss:.4f}, Val MSE={val_mse:.4f}, Val RMSE={val_rmse:.4f}, '
#                   f'Val MAE={val_mae:.4f}, Val R2={val_r2:.4f}, Val Pearson={val_pearson:.4f}, '
#                   f'Val Coverage={val_coverage:.4f}, Val Avg Width={val_avg_width:.4f}, Val ECE={val_ece:.4f}')

#         if best_model_wts is not None:
#             torch.save(best_model_wts, 'best_model_train_L3.1_state_dict.pth')
#         if best_model_wts is not None:
#             model.load_state_dict(best_model_wts)

#         return model

#     def validate(self, loader):
#         all_labels = []
#         all_affinity_output_mean = []
#         all_affinity_output_variance = []
#         val_errors = []

#         with torch.no_grad():
#             for data in loader:
#                 X_a_test, X_b_test, antigen_test, y_test = data
#                 X_a_test, X_b_test, antigen_test, y_test = (
#                     X_a_test.to(self.device),
#                     X_b_test.to(self.device),
#                     antigen_test.to(self.device),
#                     y_test.to(self.device),
#                 )

#                 max_len = max(X_a_test.shape[1], X_b_test.shape[1], antigen_test.shape[1])
#                 light_chain_test = pad_collate(X_a_test, max_len)
#                 heavy_chain_test = pad_collate(X_b_test, max_len)
#                 antigen_test = pad_collate(antigen_test, max_len)

#                 mean, variance = self.model(light_chain_test, heavy_chain_test, antigen_test)
#                 mean = mean.squeeze()
#                 all_labels.extend(y_test.cpu().numpy())
#                 all_affinity_output_mean.extend(mean.cpu().detach().numpy())
#                 all_affinity_output_variance.extend(variance.cpu().detach().numpy())

#                 errors = torch.abs(mean - y_test).cpu().detach().numpy()
#                 val_errors.extend(errors)

#         all_labels = torch.tensor(all_labels)
#         all_affinity_output_mean = torch.tensor(all_affinity_output_mean)
#         all_affinity_output_variance = torch.tensor(all_affinity_output_variance)

#         mse = mean_squared_error(all_labels.numpy(), all_affinity_output_mean.numpy())
#         rmse = np.sqrt(mse)
#         mae = mean_absolute_error(all_labels.numpy(), all_affinity_output_mean.numpy())
#         r2 = r2_score(all_labels.numpy(), all_affinity_output_mean.numpy())
#         pearson, _ = pearsonr(all_labels.numpy().flatten(), all_affinity_output_mean.numpy().flatten())

#         coverage, avg_width, ece = evaluate_regression_calibration(all_affinity_output_mean, all_affinity_output_variance, all_labels)

#         plt.figure()
#         plt.hist(np.abs(all_labels.numpy() - all_affinity_output_mean.numpy()), bins=50, edgecolor='k')
#         plt.title('Validation Error Distribution')
#         plt.xlabel('Error')
#         plt.ylabel('Frequency')
#         plt.savefig('validation_error_distribution.png')
#         plt.close()

#         plt.figure()
#         plt.scatter(all_affinity_output_mean.numpy(), all_labels.numpy())
#         plt.plot([-1, 2], [-1, 2], 'r--')
#         plt.xlabel('Predicted Affinity')
#         plt.ylabel('True Affinity')
#         plt.title('Prediction vs True Values')
#         plt.savefig('prediction_vs_true.png')
#         plt.close()

#         plt.figure()
#         plt.scatter(all_affinity_output_mean.numpy(), all_labels.numpy())
#         lower, upper, z_score = calculate_prediction_interval(all_affinity_output_mean, all_affinity_output_variance)
#         # 调整 yerr 的形状
#         yerr = z_score * torch.sqrt(all_affinity_output_variance).numpy().squeeze()
#         plt.errorbar(all_affinity_output_mean.numpy(), all_labels.numpy(),
#                  yerr=yerr, fmt='none', ecolor='red')
#         plt.title('Prediction Intervals')
#         plt.savefig('prediction_intervals.png')
#         plt.close()

#         return mse, rmse, mae, r2, pearson, coverage, avg_width, ece


# # 加载数据
# train_data = torch.load("/tmp/AbAg/data/train3.1_data_xin.pt")
# test_data = torch.load("/tmp/AbAg/data/pairs_seq_benchmark1.1_test.pt")
# embed_dim = 532
# antigen_embed_dim = 500
# num_heads = 2

# # 设置参数网格
# params_grid = {
#     'lr': [1e-3, 5e-4, 1e-4],
#     'batch_size': [16, 32],
#     'dropout_rate': [0.1, 0.2],
#     'num_heads': [2, 4],
#     'patience': [10]
# }


# # 网格搜索函数
# def perform_grid_search(train_data, test_data, params_grid):
#     best_score = (np.inf, np.inf, np.inf, 0.0, 0.0)  # (MSE, RMSE, MAE, R2, Pearson)
#     best_params = None
#     best_model = None

#     # 划分训练集和验证集
#     X_a_train, X_a_val, X_b_train, X_b_val, antigen_train, antigen_val, y_train, y_val = train_test_split(
#         train_data['X_a_train'], train_data['X_b_train'], train_data['antigen_train'], train_data['y_train'],
#         test_size=0.3, random_state=42
#     )

#     for params in ParameterGrid(params_grid):
#         # 创建训练集
#         train_dataset = CustomDataset(X_a_train, X_b_train, antigen_train, y_train)
#         train_loader = DataLoader(train_dataset, batch_size=params['batch_size'], shuffle=True)

#         # 创建验证集
#         val_dataset = CustomDataset(X_a_val, X_b_val, antigen_val, y_val)
#         val_loader = DataLoader(val_dataset, batch_size=params['batch_size'], shuffle=False)

#         # 测试集保持不变，用于在每个折中评估模型
#         test_loader = DataLoader(
#             CustomDataset(test_data['X_a_test'], test_data['X_b_test'], test_data['antigen_test'],
#                           test_data['y_test']),
#             batch_size=params['batch_size'], shuffle=False)

#         cdr_boundaries_heavy = [
#             getCDRPos('H1', cdr_scheme='chothia'),
#             getCDRPos('H2', cdr_scheme='chothia'),
#             getCDRPos('H3', cdr_scheme='chothia')
#         ]

#         cdr_boundaries_light = [
#             getCDRPos('L1', cdr_scheme='chothia'),
#             getCDRPos('L2', cdr_scheme='chothia'),
#             getCDRPos('L3', cdr_scheme='chothia')
#         ]

#         # 创建模型
#         model = CombinedModel(cdr_boundaries_light, cdr_boundaries_heavy, params['num_heads'], embed_dim, antigen_embed_dim)
#         device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#         trainer = ModelTrainer(model, train_loader, val_loader, params, device)
#         trained_model = trainer.train()

#         # 在验证集上评估模型
#         val_mse, val_rmse, val_mae, val_r2, val_pearson, val_coverage, val_avg_width, val_ece = trainer.validate(val_loader)
#         print(
#             f'Validation Score: MSE={val_mse:.4f}, RMSE={val_rmse:.4f}, MAE={val_mae:.4f}, R2={val_r2:.4f}, Pearson={val_pearson:.4f}, '
#             f'Coverage={val_coverage:.4f}, Avg Width={val_avg_width:.4f}, ECE={val_ece:.4f}')

#         # 保存最佳模型
#         current_score = (val_mse, val_rmse, val_mae, val_r2, val_pearson)
#         if (current_score[0] < best_score[0] and
#                 current_score[1] < best_score[1] and
#                 current_score[2] < best_score[2] and
#                 current_score[3] > best_score[3] and
#                 current_score[4] > best_score[4]):
#             best_score = current_score
#             best_params = params
#             best_model = trained_model

#         # 测试集评估
#         test_mse, test_rmse, test_mae, test_r2, test_pearson, test_coverage, test_avg_width, test_ece = trainer.validate(test_loader)
#         print(
#             f'Test Score: MSE={test_mse:.4f}, RMSE={test_rmse:.4f}, MAE={test_mae:.4f}, R2={test_r2:.4f}, Pearson={test_pearson:.4f}, '
#             f'Coverage={test_coverage:.4f}, Avg Width={test_avg_width:.4f}, ECE={test_ece:.4f}')

#         # 绘制测试误差分布直方图
#         plt.figure(figsize=(10, 6))
#         all_labels = []
#         all_affinity_output_mean = []
#         with torch.no_grad():
#             for data in test_loader:
#                 X_a_test, X_b_test, antigen_test, y_test = data
#                 X_a_test, X_b_test, antigen_test, y_test = (
#                     X_a_test.to(device),
#                     X_b_test.to(device),
#                     antigen_test.to(device),
#                     y_test.to(device),
#                 )
#                 max_len = max(X_a_test.shape[1], X_b_test.shape[1], antigen_test.shape[1])
#                 light_chain_test = pad_collate(X_a_test, max_len)
#                 heavy_chain_test = pad_collate(X_b_test, max_len)
#                 antigen_test = pad_collate(antigen_test, max_len)
#                 mean, _ = trained_model(light_chain_test, heavy_chain_test, antigen_test)
#                 mean = mean.squeeze()
#                 all_labels.extend(y_test.cpu().numpy())
#                 all_affinity_output_mean.extend(mean.cpu().detach().numpy())
#         all_labels = np.array(all_labels)
#         all_affinity_output_mean = np.array(all_affinity_output_mean)
#         plt.hist(np.abs(all_labels - all_affinity_output_mean), bins=50, edgecolor='k')
#         plt.title('Test Error Distribution')
#         plt.xlabel('Absolute Error')
#         plt.ylabel('Frequency')
#         plt.savefig('test_error_distribution.png')
#         plt.close()

#     return best_score, best_params, best_model


# # 执行网格搜索
# best_score, best_params, best_model = perform_grid_search(train_data, test_data, params_grid)
# print(f"Best Score: {best_score}")
# print(f"Best Params: {best_params}")

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score
from torch.utils.data import Dataset, DataLoader
from transbnn import CombinedModel  # 确保这个路径是正确的
import torch.optim as optim
from scipy.stats import norm
from itertools import product


def pad_collate(batch, max_len):
    padded_seqs = []
    for seq in batch:
        if seq.dim() != 2 and seq.dim() != 3:
            raise ValueError("序列必须是2D或3D张量")
        if seq.dim() == 2:  # 如果是 2D 张量，添加 batch 维度
            seq = seq.unsqueeze(0)
        seq_len = seq.shape[1]  # 获取序列的实际长度
        if seq_len < max_len:
            pad_len = max_len - seq_len
            padding = torch.zeros((seq.shape[0], pad_len, seq.shape[2]), device=seq.device)
            padded_seqs.append(torch.cat([seq, padding], dim=1))  # 在序列后添加填充
        elif seq_len > max_len:
            padded_seqs.append(seq[:, :max_len, :])
        else:
            padded_seqs.append(seq)
    return torch.stack(padded_seqs)

# 自定义数据集类
class CustomDataset(Dataset):
    def __init__(self, light_chains, heavy_chains, antigen, ant_binding):
        self.light_chains = light_chains
        self.heavy_chains = heavy_chains
        self.antigen = antigen
        self.ant_binding = ant_binding

    def __len__(self):
        return len(self.ant_binding)

    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError("Index out of range")
        return (self.light_chains[idx], self.heavy_chains[idx], self.antigen[idx], self.ant_binding[idx])

    
def getCDRPos(_loop, cdr_scheme='chothia'):
    # ASSUMES SEQUENCES ARE NUMBERED IN CHOTHIA SCHEME
    if cdr_scheme == 'chothia':
        CDRS = {'L1F': ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14',
                        '15', '16', '17', '18', '19', '20', '21', '22', '23'],
                'L1': ['24', '25', '26', '27', '28', '29', '30', '30A', '30B', '30C', '30D', '30E', '30F',
                       '30G', '30H', '30I', '31', '32', '33', '34'],
                'L2F': ['35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47',
                        '48', '49'],
                'L2': ['50', '51', '51A', '52', '52A', '52B', '52C', '52D', '53', '54', '55', '56'],
                'L3F': ['57', '58', '59', '60', '61', '62', '63', '64', '65', '66', '67', '68', '69', '70', '71', '72',
                        '73', '74', '75',
                        '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88'],
                'L3': ['89', '90', '91', '92', '93', '94', '95', '95A', '95B', '95C', '95D', '95E', '95F',
                       '95G', '95H', '95I', '95J', '96', '97'],
                'L4F': ['98', '99', '100', '101', '102', '103', '104', '105', '106', '106A', '107'],

                'H1F': ['0', '1', '2', '3', '4', '5', '6', '6A', '7', '8', '9', '10', '11', '12', '13', '14', '15',
                        '16', '17', '18', '19',
                        '20', '21', '22', '23', '24', '25'],
                'H1': ['26', '27', '28', '29', '30', '31', '31A', '31B', '31C', '31D', '31E', '31F', '31G', '31H',
                       '31I', '31J', '32'],
                'H2F': ['33', '34', '35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49', '50', '51'],
                'H2': ['52', '52A', '52B', '52C', '52D', '52E', '52F', '52G', '52H', '52I', '52J', '52K', '52L', '52M',
                       '52N', '52O', '53', '54', '55', '56'],
                'H3F': ['57', '58', '59', '59A', '60', '60A', '61', '62', '63', '64', '64A', '65', '66', '67', '68',
                        '69', '70', '71', '72', '73', '74', '75', '76', '76A', '76B', '76C', '76D', '76E', '76F', '76G',
                        '76H', '76I', '77', '78', '79', '80', '81', '82', '82A', '82B', '82C', '83',
                        '84', '85', '86', '87', '88', '89', '90', '91', '92', '93', '94'],
                'H3': ['95', '96', '97', '98', '99', '100', '100A', '100B', '100C', '100D',
                       '100E', '100F', '100G', '100H', '100I', '100J', '100K', '100L', '100M', '100N', '100O', '100P',
                       '100Q', '100R', '100S', '100T', '100U', '100V', '100W', '100X', '100Y', '100Z', '101', '102'],
                'H4F': ['103', '104', '105', '106', '107', '108', '109', '110', '111', '112', '113']}
    return CDRS[_loop]


def evaluate_classification(mean_probs, y_true):
    y_pred = (mean_probs > 0.5).float()
    accuracy = accuracy_score(y_true.cpu().numpy(), y_pred.cpu().numpy())
    auc = roc_auc_score(y_true.cpu().numpy(), mean_probs.cpu().numpy())
    f1 = f1_score(y_true.cpu().numpy(), y_pred.cpu().numpy(), zero_division=0)
    precision = precision_score(y_true.cpu().numpy(), y_pred.cpu().numpy(), zero_division=0)
    recall = recall_score(y_true.cpu().numpy(), y_pred.cpu().numpy(), zero_division=0)

    return accuracy, auc, f1, precision, recall

# 定义 Focal Loss
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.4, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        else:
            return F_loss

class TemperatureScaling(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, mean, variance):
        return mean, variance * self.temperature

class ModelTrainer:
    def __init__(self, model, train_loader, val_loader, test_loader, params, device):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.params = params
        self.device = device
        self.train_losses = []
        self.temperature_scaler = TemperatureScaling().to(device)
        self.optimizer_scaler = optim.Adam([self.temperature_scaler.temperature], lr=0.0001)

    def train(self):
        model = self.model
        train_loader = self.train_loader
        val_loader = self.val_loader
        lr = self.params['lr']
        patience = self.params['patience']
        weight_decay = self.params.get('weight_decay', 1e-7)

        model.to(self.device)
        # 使用 Focal Loss
        criterion = FocalLoss(alpha=0.4, gamma=2)
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.1)
        best_val_loss = np.inf
        best_model_wts = None
        counter = 0

        for epoch in range(1, 81):
            model.train()
            total_loss = 0.0
            for X_a_train, X_b_train, antigen_train, y_train in train_loader:
                X_a_train, X_b_train, antigen_train, y_train = (
                    X_a_train.to(self.device),
                    X_b_train.to(self.device),
                    antigen_train.to(self.device),
                    y_train.to(self.device),
                )

                max_len = max(X_a_train.shape[1], X_b_train.shape[1], antigen_train.shape[1])
                light_chain = pad_collate(X_a_train, max_len)
                heavy_chain = pad_collate(X_b_train, max_len)
                antigen = pad_collate(antigen_train, max_len)
                optimizer.zero_grad()
                prob, variance = model(light_chain, heavy_chain, antigen)
                prob = prob.squeeze()
                y_train = y_train.squeeze().float()

                calibrated_mean, calibrated_variance = self.temperature_scaler(prob, variance)
                loss = criterion(calibrated_mean, y_train)

                total_loss += loss.item()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                self.optimizer_scaler.step()

            avg_train_loss = total_loss / len(train_loader)
            self.train_losses.append(avg_train_loss)

            model.eval()
            val_accuracy, val_auc, val_f1, val_precision, val_recall = self.validate(val_loader)
            val_loss = -val_auc  # 以AUC为优化指标
            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_wts = model.state_dict()
                counter = 0
            else:
                counter += 1
                if counter >= patience:
                    print("Early stopping!")
                    break

            print(f'Epoch {epoch}: Train Loss={avg_train_loss:.4f}, Val Accuracy={val_accuracy:.4f}, Val AUC={val_auc:.4f}, '
                  f'Val F1={val_f1:.4f}, Val Precision={val_precision:.4f},Val Rrecall={val_recall:.4f}')

        if best_model_wts:
            torch.save(best_model_wts, 'best_model_train_L3.2_state_dict.pth')
            model.load_state_dict(best_model_wts)
        return model

    def validate(self, loader):
        all_labels = []
        all_probs = []
        all_variance = []

        with torch.no_grad():
            for data in loader:
                X_a_test, X_b_test, antigen_test, y_test = data
                X_a_test, X_b_test, antigen_test, y_test = (
                    X_a_test.to(self.device),
                    X_b_test.to(self.device),
                    antigen_test.to(self.device),
                    y_test.to(self.device),
                )

                max_len = max(X_a_test.shape[1], X_b_test.shape[1], antigen_test.shape[1])
                light_chain_test = pad_collate(X_a_test, max_len)
                heavy_chain_test = pad_collate(X_b_test, max_len)
                antigen_test = pad_collate(antigen_test, max_len)

                prob, variance = self.model(light_chain_test, heavy_chain_test, antigen_test)
                calibrated_mean, calibrated_variance = self.temperature_scaler(prob, variance)
                calibrated_mean = calibrated_mean.squeeze()
                all_labels.extend(y_test.cpu().numpy())
                all_probs.extend(calibrated_mean.cpu().detach().numpy())
                all_variance.extend(calibrated_variance.cpu().detach().numpy())

        all_labels = torch.tensor(all_labels).float()
        all_probs = torch.tensor(all_probs)
        all_variance = torch.tensor(all_variance)

        # 检查并处理 NaN 值
        all_probs = torch.nan_to_num(all_probs)
        all_labels = torch.nan_to_num(all_labels)

        accuracy, auc, f1, precision, recall = evaluate_classification(all_probs, all_labels)

        # 计算ECE
        ece = self.calculate_ece(all_probs, all_labels)

        print(f'Validation ECE: {ece:.4f}')

        return accuracy, auc, f1, precision, recall

    def test(self):
        model = self.model
        test_loader = self.test_loader
        model.eval()
        all_labels = []
        all_probs = []
        all_variance = []

        with torch.no_grad():
            for data in test_loader:
                X_a_test, X_b_test, antigen_test, y_test = data
                X_a_test, X_b_test, antigen_test, y_test = (
                    X_a_test.to(self.device),
                    X_b_test.to(self.device),
                    antigen_test.to(self.device),
                    y_test.to(self.device),
                )

                max_len = max(X_a_test.shape[1], X_b_test.shape[1], antigen_test.shape[1])
                light_chain_test = pad_collate(X_a_test, max_len)
                heavy_chain_test = pad_collate(X_b_test, max_len)
                antigen_test = pad_collate(antigen_test, max_len)

                prob, variance = self.model(light_chain_test, heavy_chain_test, antigen_test)
                calibrated_mean, calibrated_variance = self.temperature_scaler(prob, variance)
                calibrated_mean = calibrated_mean.squeeze()
                all_labels.extend(y_test.cpu().numpy())
                all_probs.extend(calibrated_mean.cpu().detach().numpy())
                all_variance.extend(calibrated_variance.cpu().detach().numpy())

        all_labels = torch.tensor(all_labels).float()
        all_probs = torch.tensor(all_probs)
        all_variance = torch.tensor(all_variance)

        # 检查并处理 NaN 值
        all_probs = torch.nan_to_num(all_probs)
        all_labels = torch.nan_to_num(all_labels)

        accuracy, auc, f1, precision, recall = evaluate_classification(all_probs, all_labels)

        # 计算ECE
        ece = self.calculate_ece(all_probs, all_labels)

        print(f'Test ECE: {ece:.4f}')

        print(f'Test Accuracy={accuracy:.4f}, Test AUC={auc:.4f}, Test F1={f1:.4f}, '
              f'Test Precision={precision:.4f}, Test Recall={recall:.4f}')
        return accuracy, auc, f1, precision, recall, ece

    def calculate_ece(self, probs, labels, n_bins=15):
        bin_boundaries = torch.linspace(0, 1, n_bins + 1)
        bin_indices = torch.bucketize(probs, bin_boundaries)
        bin_confidences = torch.zeros(n_bins)
        bin_accuracies = torch.zeros(n_bins)
        bin_counts = torch.zeros(n_bins)

        for bin_idx in range(n_bins):
            mask = bin_indices == bin_idx + 1
            if torch.any(mask):
                bin_confidences[bin_idx] = probs[mask].mean()
                bin_accuracies[bin_idx] = (labels[mask].float().mean())
                bin_counts[bin_idx] = mask.sum()

        ece = torch.sum(torch.abs(bin_confidences - bin_accuracies) * bin_counts / probs.shape[0])
        return ece.item()

def perform_grid_search(train_data, val_data, test_data, params_grid):
    best_auc = 0.0
    best_params = None
    best_model = None

    def ParameterGrid(grid):
        keys = grid.keys()
        values = grid.values()
        for instance in product(*values):  # 直接使用 product
            yield dict(zip(keys, instance))

    for params in ParameterGrid(params_grid):
        train_dataset = CustomDataset(train_data['X_a_train'], train_data['X_b_train'], train_data['antigen_train'], train_data['y_train'])
        train_loader = DataLoader(train_dataset, batch_size=params['batch_size'], shuffle=True)

        val_dataset = CustomDataset(val_data['X_a_val'], val_data['X_b_val'], val_data['antigen_val'], val_data['y_val'])
        val_loader = DataLoader(val_dataset, batch_size=params['batch_size'], shuffle=False)

        test_dataset = CustomDataset(test_data['X_a_test'], test_data['X_b_test'], test_data['antigen_test'], test_data['y_test'])
        test_loader = DataLoader(test_dataset, batch_size=params['batch_size'], shuffle=False)

        cdr_boundaries_heavy = [
            getCDRPos('H1', cdr_scheme='chothia'),
            getCDRPos('H2', cdr_scheme='chothia'),
            getCDRPos('H3', cdr_scheme='chothia')
        ]

        cdr_boundaries_light = [
            getCDRPos('L1', cdr_scheme='chothia'),
            getCDRPos('L2', cdr_scheme='chothia'),
            getCDRPos('L3', cdr_scheme='chothia')
        ]

        # 这里假设 CombinedModel 已经正确定义
        model = CombinedModel(cdr_boundaries_light, cdr_boundaries_heavy, params['num_heads'], 532, 500)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        trainer = ModelTrainer(model, train_loader, val_loader, test_loader, params, device)
        trained_model = trainer.train()

        val_accuracy, val_auc, val_f1, val_precision, val_recall = trainer.validate(val_loader)
        print(
            f'Validation Score: Accuracy={val_accuracy:.4f}, AUC={val_auc:.4f}, F1={val_f1:.4f}, '
            f'Precision={val_precision:.4f},Recall={val_recall:.4f}')
        if val_auc > best_auc:
            best_auc = val_auc
            best_params = params
            best_model = trained_model

    print("Testing the best model...")
    trainer = ModelTrainer(best_model, None, None, test_loader, best_params, device)
    test_accuracy, test_auc, test_f1, test_precision, test_recall, test_ece = trainer.test()
    return best_auc, best_params, best_model, test_accuracy, test_auc, test_f1, test_precision,test_recall, test_ece

if __name__ == "__main__":
    # 确定设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 加载数据
    train_data = torch.load("/tmp/AbAg/data/train2_xin.pt")
    val_data = torch.load("/tmp/AbAg/data/pairs_seq_benchmarkxin.pt")
    test_data = torch.load("/tmp/AbAg/data/pairs_seq_skempixin.pt")
    # # 计算正负样本的数量
    # pos_samples = (train_data['y_train'] == 1).sum().item()
    # neg_samples = (train_data['y_train'] == 0).sum().item()
    # pos_weight = torch.tensor([neg_samples / pos_samples], device=device)
    # 定义参数网格
    params_grid = {
        'lr': [1e-3, 1e-4, 5e-5],
        'batch_size': [16, 32, 64],
        'dropout_rate': [0.1, 0.2],
        'num_heads': [2, 4],
        'patience': [10],
        'weight_decay': [1e-7, 1e-6, 1e-5]
    }

    # 执行网格搜索
    best_auc, best_params, best_model, test_accuracy, test_auc, test_f1, test_precision, test_recall, test_ece = perform_grid_search(
        train_data, val_data, test_data, params_grid)
    print(f"最佳AUC: {best_auc}")
    print(f"最佳参数: {best_params}")

    # 将测试指标保存到文件中
    with open('test_metrics.txt', 'w') as f:
        f.write(f'Test Accuracy: {test_accuracy:.4f}\n')
        f.write(f'Test AUC: {test_auc:.4f}\n')
        f.write(f'Test F1: {test_f1:.4f}\n')
        f.write(f'Test Precision: {test_precision:.4f}\n')  # 保存精确率
        f.write(f'Test Recall: {test_recall:.4f}\n')  # 保存召回率
        f.write(f'Test ECE: {test_ece:.4f}\n')  # 保存ECE