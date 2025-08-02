# import torch
# import numpy as np
# import torch.nn.functional as F
# from sklearn.model_selection import KFold
# from sklearn.metrics import f1_score, balanced_accuracy_score, precision_score, recall_score
# from sklearn.calibration import calibration_curve
# import logging

# # 设置日志
# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# class FC_Layer(torch.nn.Module):
#     def __init__(self, n_in, n_out, sigma_prior1=1.0):
#         super(FC_Layer, self).__init__()
#         torch.manual_seed(123)
#         self.register_buffer("sigma_prior1", torch.tensor([sigma_prior1]))
#         self.register_buffer("mean_prior1", torch.tensor([0.0]))
        
#         self.input_dim = n_in
#         self.output_dim = n_out
        
#         self.register_buffer("pi2log", torch.log(torch.tensor([2.0 * 3.1415927410125732])))
#         self.register_buffer("pilog", torch.log(torch.tensor([3.1415927410125732])))

#         self.weight_means = torch.nn.Parameter(torch.zeros((n_in, n_out)).uniform_(-0.1, 0.1).float())
#         self.weight_rhos = torch.nn.Parameter(torch.zeros((n_in, n_out)).uniform_(-3, -2).float())

#         self.bias_means = torch.nn.Parameter(torch.zeros((n_out)).uniform_(-0.1, 0.1).float())
#         self.bias_rhos = torch.nn.Parameter(torch.zeros((n_out)).uniform_(-3, -2).float())

#     def forward(self, x, sample=True, random_seed=None):
#         if random_seed is not None:
#             torch.manual_seed(random_seed)

#         if sample:
#             weight_epsilons = torch.randn_like(self.weight_means)
#             bias_epsilons = torch.randn_like(self.bias_means)
#             weight_stds = self.softplus(self.weight_rhos)
#             bias_stds = self.softplus(self.bias_rhos)

#             weight_sample = self.weight_means + weight_epsilons * weight_stds
#             bias_sample = self.bias_means + bias_epsilons * bias_stds

#             output = torch.mm(x, weight_sample) + bias_sample
#             kl_loss = -self.log_gaussian(self.mean_prior1, self.sigma_prior1,
#                                        weight_sample).sum()
#             kl_loss = kl_loss - self.log_gaussian(self.mean_prior1, self.sigma_prior1,
#                                                 bias_sample).sum()

#             kl_loss = kl_loss + self.log_gaussian(self.weight_means, weight_stds,
#                                                 weight_sample).sum()
#             kl_loss = kl_loss + self.log_gaussian(self.bias_means, bias_stds,
#                                                 bias_sample).sum()
#         else:
#             kl_loss = 0
#             output = torch.mm(x, self.weight_means) + self.bias_means
#         return output, kl_loss

#     def softplus(self, x):
#         return torch.log(1 + torch.exp(x))

#     def log_gaussian(self, mean, sigma, x):
#         return -0.5 * self.pi2log - torch.log(sigma) - 0.5 * (x - mean) ** 2 / (sigma ** 2)


# class SequenceFeatureExtractor(torch.nn.Module):
#     """处理3D序列特征的编码器"""
#     def __init__(self, input_dim, hidden_dim=128):
#         super().__init__()
#         self.conv1 = torch.nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1)
#         self.conv2 = torch.nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
#         self.pool = torch.nn.AdaptiveAvgPool1d(1)
        
#     def forward(self, x):
#         # x形状: [batch_size, seq_len, input_dim]
#         x = x.permute(0, 2, 1)  # 转换为[batch_size, input_dim, seq_len]
#         x = F.relu(self.conv1(x))
#         x = F.relu(self.conv2(x))
#         x = self.pool(x)  # [batch_size, hidden_dim, 1]
#         return x.squeeze(-1)  # [batch_size, hidden_dim]


# class BayesRegressionNN(torch.nn.Module):
#     def __init__(self, sigma1_prior=1.0, n1_size=60, n2_size=30):
#         super().__init__()
#         torch.manual_seed(123)
        
#         # 序列特征提取器
#         self.heavy_extractor = SequenceFeatureExtractor(576)
#         self.light_extractor = SequenceFeatureExtractor(576)
#         self.antigen_extractor = SequenceFeatureExtractor(480)
        
#         # 主网络
#         self.bnorm_x = torch.nn.BatchNorm1d(128*3, affine=False)  # 3个提取器各128维
#         self.n1_x = FC_Layer(128*3, n1_size, sigma1_prior)
#         self.bnorm_2 = torch.nn.BatchNorm1d(n1_size, affine=False)
#         self.n2 = FC_Layer(n1_size, n2_size, sigma1_prior)
#         self.bnorm_3 = torch.nn.BatchNorm1d(n2_size, affine=False)
#         self.n3 = FC_Layer(n2_size, 1, sigma1_prior)
        
#         self.register_buffer("train_mean", torch.zeros((1, 128*3)))
#         self.register_buffer("train_std", torch.zeros((1, 128*3)))
#         self.activate_scaling = False
#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         self.to(self.device)  # 初始化时就将模型移到正确设备

#     def set_scaling_factors(self, x):
#         self.activate_scaling = True
#         self.train_mean = torch.mean(x, dim=0, keepdim=True).to(self.device)
#         self.train_std = torch.std(x, dim=0, keepdim=True).to(self.device)

#     def extract_features(self, heavy, light, antigen):
#         """处理3D序列数据"""
#         heavy = heavy.to(self.device)
#         light = light.to(self.device)
#         antigen = antigen.to(self.device)
        
#         heavy_feat = self.heavy_extractor(heavy)
#         light_feat = self.light_extractor(light)
#         antigen_feat = self.antigen_extractor(antigen)
#         return torch.cat([heavy_feat, light_feat, antigen_feat], dim=1)

#     def forward(self, heavy, light, antigen, sample=True, random_seed=None):
#         # 特征提取
#         x = self.extract_features(heavy, light, antigen)
#         x = self.scale_data(x)
        
#         # 主网络
#         x, kl_loss_x = self.n1_x(x, sample, random_seed)
#         x = F.elu(self.bnorm_2(x))
#         x, kl_loss2 = self.n2(x, sample, random_seed)
#         x = F.elu(self.bnorm_3(x))
#         x, kl_loss3 = self.n3(x, sample, random_seed)
#         net_kl_loss = kl_loss_x + kl_loss2 + kl_loss3
#         return torch.sigmoid(x).flatten(), net_kl_loss

#     def negloglik(self, ypred, ytrue, kl_loss):
#         loss = F.binary_cross_entropy(ypred, ytrue, reduction='sum')
#         return (loss + kl_loss) / ypred.shape[0]

#     def scale_data(self, x):
#         if self.activate_scaling:
#             x = (x - self.train_mean) / (self.train_std + 1e-6)
#         return x

#     def predict(self, heavy, light, antigen, num_samples=20):
#         with torch.no_grad():
#             self.eval()
#             predictions = []
#             for _ in range(num_samples):
#                 pred, _ = self.forward(heavy, light, antigen, sample=True)
#                 predictions.append(pred.cpu().numpy())
            
#             predictions = np.array(predictions)
#             mean_pred = np.mean(predictions, axis=0)
#             std_pred = np.std(predictions, axis=0)
#             return mean_pred, std_pred


#     def calculate_ECE(self, y_true, y_pred, n_bins=10):
#         try:
#             prob_true, prob_pred = calibration_curve(y_true, y_pred, n_bins=n_bins)
#             bin_counts = np.histogram(y_pred, bins=n_bins)[0]
#             # 确保prob_true和prob_pred长度与bin_counts一致
#             prob_true = prob_true[:len(bin_counts)]
#             prob_pred = prob_pred[:len(bin_counts)]
#             ece = np.sum(np.abs(prob_true - prob_pred) * (bin_counts / len(y_pred)))
#             return ece
#         except Exception as e:
#             logger.warning(f"ECE计算错误: {str(e)}，返回默认值0")
#             return 0.0

#     def calculate_RUCE(self, y_true, y_pred, std_dev):
#         """
#         改进的RUCE计算：
#         1. 使用log比例缩放误差和不确定性
#         2. 添加鲁棒性处理（中位数+异常值过滤）
#         3. 限制输出范围在合理区间
#         """
#         try:
#             abs_errors = np.abs(y_true - y_pred)
#             relative_errors = abs_errors / (std_dev + 1e-6)
            
#             # 使用log变换压缩尺度
#             log_errors = np.log1p(relative_errors)
            
#             # 基于中位数和MAD的异常值过滤
#             median = np.median(log_errors)
#             mad = 1.4826 * np.median(np.abs(log_errors - median))
#             valid_mask = np.abs(log_errors - median) < 3 * mad
            
#             # 计算归一化RUCE (限制在0-5之间)
#             normalized_ruce = min(np.exp(np.median(log_errors[valid_mask])) - 1, 1.0) if np.sum(valid_mask) > 0 else 0.0
            
#             return float(normalized_ruce)
#         except Exception as e:
#             logger.warning(f"RUCE计算错误: {str(e)}，返回默认值0")
#             return 0.0

#     def load_data(self, x_path):
#         """加载3D序列数据"""
#         data = torch.load(x_path)
#         logger.info(f"数据键: {list(data.keys())}")
        
#         heavy = data['heavy'].float()  # [N, 265, 576]
#         light = data['light'].float()  # [N, 265, 576]
#         antigen = data['antigen'].float()  # [N, 1676, 480]
#         y = data['label'].float()  # [N]
        
#         logger.info(f"heavy形状: {heavy.shape}")
#         logger.info(f"light形状: {light.shape}")
#         logger.info(f"antigen形状: {antigen.shape}")
#         logger.info(f"标签分布: 0-{(y == 0).sum().item()}, 1-{(y == 1).sum().item()}")
        
#         return heavy, light, antigen, y

#     def train_model(self, x_path, epochs=40, minibatch=32, 
#                    lr=0.002, num_samples=5, random_seed=123):
#         # 加载数据
#         try:
#             heavy, light, antigen, y = self.load_data(x_path)
#             logger.info("数据加载成功")
#         except Exception as e:
#             logger.error(f"数据加载失败: {str(e)}", exc_info=True)
#             raise
        
#         # 提取特征并设置缩放因子
#         with torch.no_grad():
#             self.eval()
#             features = self.extract_features(heavy[:100], light[:100], antigen[:100])
#             self.set_scaling_factors(features)
        
#         # 创建k-fold分割
#         kfold = KFold(n_splits=5, shuffle=True, random_state=random_seed)
#         fold_results = []
        
#         for fold, (train_idx, val_idx) in enumerate(kfold.split(heavy)):
#             logger.info(f"\n开始训练 Fold {fold + 1}/5")
            
#             # 分割数据
#             heavy_train, heavy_val = heavy[train_idx], heavy[val_idx]
#             light_train, light_val = light[train_idx], light[val_idx]
#             antigen_train, antigen_val = antigen[train_idx], antigen[val_idx]
#             y_train, y_val = y[train_idx], y[val_idx]
            
#             # 初始化优化器
#             optimizer = torch.optim.Adam(self.parameters(), lr=lr)
            
#             # 训练循环
#             for epoch in range(epochs):
#                 self.train()
#                 epoch_loss = 0
                
#                 # 小批量训练
#                 permutation = torch.randperm(len(train_idx))
#                 for i in range(0, len(train_idx), minibatch):
#                     batch_idx = permutation[i:i+minibatch]
                    
#                     h_batch = heavy_train[batch_idx].to(self.device)
#                     l_batch = light_train[batch_idx].to(self.device)
#                     a_batch = antigen_train[batch_idx].to(self.device)
#                     y_batch = y_train[batch_idx].to(self.device)
                    
#                     # 多次采样前向传播
#                     loss = 0
#                     for _ in range(num_samples):
#                         y_pred, kl_loss = self.forward(h_batch, l_batch, a_batch)
#                         loss += self.negloglik(y_pred, y_batch, kl_loss / len(train_idx))
                    
#                     # 反向传播
#                     optimizer.zero_grad()
#                     loss.backward()
#                     optimizer.step()
#                     epoch_loss += loss.item()
                
#                 # 验证
#                 self.eval()
#                 with torch.no_grad():
#                     val_pred_mean, val_pred_std = self.predict(
#                         heavy_val.to(self.device),
#                         light_val.to(self.device),
#                         antigen_val.to(self.device)
#                     )
                    
#                     # 确保标签和预测都在CPU上
#                     y_val_cpu = y_val.cpu().numpy() if y_val.is_cuda else y_val.numpy()
                    
#                     # 计算指标
#                     y_pred_class = (val_pred_mean > 0.7).astype(int)
#                     try:
#                         f1 = f1_score(y_val_cpu, y_pred_class)
#                         bal_acc = balanced_accuracy_score(y_val_cpu, y_pred_class)
#                         precision = precision_score(y_val_cpu, y_pred_class)
#                         recall = recall_score(y_val_cpu, y_pred_class)
#                         # ece = self.calculate_ECE(y_val_cpu, val_pred_mean)
#                         # ruce = self.calculate_RUCE(y_val_cpu, val_pred_mean, val_pred_std)
#                                 # 计算校准指标
#                         ece = self.calculate_ECE(y_val_cpu, val_pred_mean)
#                         ruce = self.calculate_ECE(y_val_cpu, val_pred_mean)
#                         logger.info(
#                             f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f} | "
#                             f"Val F1: {f1:.4f} | Bal Acc: {bal_acc:.4f} | "
#                             f"Precision: {precision:.4f} | Recall: {recall:.4f} | "
#                             f"ECE: {ece:.4f} | RUCE: {ruce:.4f}"
#                         )
#                     except Exception as e:
#                         logger.error(f"指标计算错误: {str(e)}")
#                         continue
            
#             # 存储fold结果
#             fold_results.append({
#                 'f1': f1,
#                 'balanced_accuracy': bal_acc,
#                 'precision': precision,
#                 'recall': recall,
#                 'ece': ece,
#                 'ruce': ruce
#             })
        
#         # 打印最终结果
#         logger.info("\n所有Fold的最终结果:")
#         for metric in fold_results[0].keys():
#             avg_score = np.mean([fold[metric] for fold in fold_results])
#             logger.info(f"平均 {metric}: {avg_score:.4f}")
        
#         return fold_results


# if __name__ == "__main__":
#     try:
#         # 初始化模型
#         model = BayesRegressionNN()
#         logger.info("模型初始化完成")
        
#         # 数据路径
#         x_path = "/tmp/AbAg/data/train3_xin.pt"
#         logger.info(f"准备从 {x_path} 加载数据")
        
#         # 训练模型
#         results = model.train_model(x_path, minibatch=16)  # 减小batch size以适应3D数据
#         logger.info("训练完成")
        
#     except Exception as e:
#         logger.error(f"程序运行出错: {str(e)}", exc_info=True)
#         raise

import torch
import numpy as np
import torch.nn.functional as F
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score, balanced_accuracy_score, precision_score, recall_score
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix
import logging
import os

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FC_Layer(torch.nn.Module):
    def __init__(self, n_in, n_out, sigma_prior1=1.0):
        super(FC_Layer, self).__init__()
        torch.manual_seed(123)
        self.register_buffer("sigma_prior1", torch.tensor([sigma_prior1]))
        self.register_buffer("mean_prior1", torch.tensor([0.0]))
        
        self.input_dim = n_in
        self.output_dim = n_out
        
        self.register_buffer("pi2log", torch.log(torch.tensor([2.0 * 3.1415927410125732])))
        self.register_buffer("pilog", torch.log(torch.tensor([3.1415927410125732])))

        self.weight_means = torch.nn.Parameter(torch.zeros((n_in, n_out)).uniform_(-0.1, 0.1).float())
        self.weight_rhos = torch.nn.Parameter(torch.zeros((n_in, n_out)).uniform_(-3, -2).float())

        self.bias_means = torch.nn.Parameter(torch.zeros((n_out)).uniform_(-0.1, 0.1).float())
        self.bias_rhos = torch.nn.Parameter(torch.zeros((n_out)).uniform_(-3, -2).float())

    def forward(self, x, sample=True, random_seed=None):
        if random_seed is not None:
            torch.manual_seed(random_seed)

        if sample:
            weight_epsilons = torch.randn_like(self.weight_means)
            bias_epsilons = torch.randn_like(self.bias_means)
            weight_stds = self.softplus(self.weight_rhos)
            bias_stds = self.softplus(self.bias_rhos)

            weight_sample = self.weight_means + weight_epsilons * weight_stds
            bias_sample = self.bias_means + bias_epsilons * bias_stds

            output = torch.mm(x, weight_sample) + bias_sample
            kl_loss = -self.log_gaussian(self.mean_prior1, self.sigma_prior1,
                                       weight_sample).sum()
            kl_loss = kl_loss - self.log_gaussian(self.mean_prior1, self.sigma_prior1,
                                                bias_sample).sum()

            kl_loss = kl_loss + self.log_gaussian(self.weight_means, weight_stds,
                                                weight_sample).sum()
            kl_loss = kl_loss + self.log_gaussian(self.bias_means, bias_stds,
                                                bias_sample).sum()
        else:
            kl_loss = 0
            output = torch.mm(x, self.weight_means) + self.bias_means
        return output, kl_loss

    def softplus(self, x):
        return torch.log(1 + torch.exp(x))

    def log_gaussian(self, mean, sigma, x):
        return -0.5 * self.pi2log - torch.log(sigma) - 0.5 * (x - mean) ** 2 / (sigma ** 2)


class SequenceFeatureExtractor(torch.nn.Module):
    """处理3D序列特征的编码器"""
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.conv1 = torch.nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = torch.nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.pool = torch.nn.AdaptiveAvgPool1d(1)
        
    def forward(self, x):
        # x形状: [batch_size, seq_len, input_dim]
        x = x.permute(0, 2, 1)  # 转换为[batch_size, input_dim, seq_len]
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)  # [batch_size, hidden_dim, 1]
        return x.squeeze(-1)  # [batch_size, hidden_dim]


class BayesRegressionNN(torch.nn.Module):
    def __init__(self, sigma1_prior=1.0, n1_size=60, n2_size=30):
        super().__init__()
        torch.manual_seed(123)
        
        # 序列特征提取器
        self.heavy_extractor = SequenceFeatureExtractor(576)
        self.light_extractor = SequenceFeatureExtractor(576)
        self.antigen_extractor = SequenceFeatureExtractor(480)
        
        # 主网络
        self.bnorm_x = torch.nn.BatchNorm1d(128*3, affine=False)  # 3个提取器各128维
        self.n1_x = FC_Layer(128*3, n1_size, sigma1_prior)
        self.bnorm_2 = torch.nn.BatchNorm1d(n1_size, affine=False)
        self.n2 = FC_Layer(n1_size, n2_size, sigma1_prior)
        self.bnorm_3 = torch.nn.BatchNorm1d(n2_size, affine=False)
        self.n3 = FC_Layer(n2_size, 1, sigma1_prior)
        
        self.register_buffer("train_mean", torch.zeros((1, 128*3)))
        self.register_buffer("train_std", torch.zeros((1, 128*3)))
        self.activate_scaling = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)  # 初始化时就将模型移到正确设备
        
        # 创建模型保存目录
        self.model_dir = "saved_models"
        os.makedirs(self.model_dir, exist_ok=True)

    def set_scaling_factors(self, x):
        self.activate_scaling = True
        self.train_mean = torch.mean(x, dim=0, keepdim=True).to(self.device)
        self.train_std = torch.std(x, dim=0, keepdim=True).to(self.device)

    def extract_features(self, heavy, light, antigen):
        """处理3D序列数据"""
        heavy = heavy.to(self.device)
        light = light.to(self.device)
        antigen = antigen.to(self.device)
        
        heavy_feat = self.heavy_extractor(heavy)
        light_feat = self.light_extractor(light)
        antigen_feat = self.antigen_extractor(antigen)
        return torch.cat([heavy_feat, light_feat, antigen_feat], dim=1)

    def forward(self, heavy, light, antigen, sample=True, random_seed=None):
        # 特征提取
        x = self.extract_features(heavy, light, antigen)
        x = self.scale_data(x)
        
        # 主网络
        x, kl_loss_x = self.n1_x(x, sample, random_seed)
        x = F.elu(self.bnorm_2(x))
        x, kl_loss2 = self.n2(x, sample, random_seed)
        x = F.elu(self.bnorm_3(x))
        x, kl_loss3 = self.n3(x, sample, random_seed)
        net_kl_loss = kl_loss_x + kl_loss2 + kl_loss3
        return torch.sigmoid(x).flatten(), net_kl_loss

    def negloglik(self, ypred, ytrue, kl_loss):
        loss = F.binary_cross_entropy(ypred, ytrue, reduction='sum')
        return (loss + kl_loss) / ypred.shape[0]

    def scale_data(self, x):
        if self.activate_scaling:
            x = (x - self.train_mean) / (self.train_std + 1e-6)
        return x

    def predict(self, heavy, light, antigen, num_samples=20):
        with torch.no_grad():
            self.eval()
            predictions = []
            for _ in range(num_samples):
                pred, _ = self.forward(heavy, light, antigen, sample=True)
                predictions.append(pred.cpu().numpy())
            
            predictions = np.array(predictions)
            mean_pred = np.mean(predictions, axis=0)
            std_pred = np.std(predictions, axis=0)
            return mean_pred, std_pred

    def calculate_ECE(self, y_true, y_pred, n_bins=10):
        try:
            prob_true, prob_pred = calibration_curve(y_true, y_pred, n_bins=n_bins)
            bin_counts = np.histogram(y_pred, bins=n_bins)[0]
            prob_true = prob_true[:len(bin_counts)]
            prob_pred = prob_pred[:len(bin_counts)]
            ece = np.sum(np.abs(prob_true - prob_pred) * (bin_counts / len(y_pred)))
            return ece
        except Exception as e:
            logger.warning(f"ECE计算错误: {str(e)}，返回默认值0")
            return 0.0

    def calculate_RUCE(self, y_true, y_pred, std_dev):
        try:
            abs_errors = np.abs(y_true - y_pred)
            relative_errors = abs_errors / (std_dev + 1e-6)
            log_errors = np.log1p(relative_errors)
            median = np.median(log_errors)
            mad = 1.4826 * np.median(np.abs(log_errors - median))
            valid_mask = np.abs(log_errors - median) < 3 * mad
            normalized_ruce = min(np.exp(np.median(log_errors[valid_mask])) - 1, 1.0) if np.sum(valid_mask) > 0 else 0.0
            return float(normalized_ruce)
        except Exception as e:
            logger.warning(f"RUCE计算错误: {str(e)}，返回默认值0")
            return 0.0

    def calculate_specificity(self, y_true, y_pred):
        """计算特异性(真阴性率)"""
        try:
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            specificity = tn / (tn + fp)
            return specificity
        except Exception as e:
            logger.warning(f"特异性计算错误: {str(e)}，返回默认值0")
            return 0.0

    def load_data(self, x_path):
        """加载3D序列数据"""
        data = torch.load(x_path)
        logger.info(f"数据键: {list(data.keys())}")
        
        heavy = data['heavy'].float()  # [N, 265, 576]
        light = data['light'].float()  # [N, 265, 576]
        antigen = data['antigen'].float()  # [N, 1676, 480]
        y = data['label'].float()  # [N]
        
        logger.info(f"heavy形状: {heavy.shape}")
        logger.info(f"light形状: {light.shape}")
        logger.info(f"antigen形状: {antigen.shape}")
        logger.info(f"标签分布: 0-{(y == 0).sum().item()}, 1-{(y == 1).sum().item()}")
        
        return heavy, light, antigen, y

    def save_model(self, path, fold=None, epoch=None):
        """保存模型状态"""
        if fold is not None and epoch is not None:
            path = os.path.join(self.model_dir, f"model_fold{fold}_epoch{epoch}.pt")
        torch.save({
            'model_state_dict': self.state_dict(),
            'train_mean': self.train_mean,
            'train_std': self.train_std
        }, path)
        logger.info(f"模型已保存到 {path}")

    def load_model(self, path):
        """加载模型状态"""
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.train_mean = checkpoint['train_mean'].to(self.device)
        self.train_std = checkpoint['train_std'].to(self.device)
        self.activate_scaling = True
        logger.info(f"模型已从 {path} 加载")

    def train_model(self, x_path, epochs=50, minibatch=32, 
                   lr=0.002, num_samples=5, random_seed=123):
        # 加载数据
        try:
            heavy, light, antigen, y = self.load_data(x_path)
            logger.info("数据加载成功")
        except Exception as e:
            logger.error(f"数据加载失败: {str(e)}", exc_info=True)
            raise
        
        # 提取特征并设置缩放因子
        with torch.no_grad():
            self.eval()
            features = self.extract_features(heavy[:100], light[:100], antigen[:100])
            self.set_scaling_factors(features)
        
        # 创建k-fold分割
        kfold = KFold(n_splits=5, shuffle=True, random_state=random_seed)
        fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(heavy)):
            logger.info(f"\n开始训练 Fold {fold + 1}/5")
            
            # 分割数据
            heavy_train, heavy_val = heavy[train_idx], heavy[val_idx]
            light_train, light_val = light[train_idx], light[val_idx]
            antigen_train, antigen_val = antigen[train_idx], antigen[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # 初始化优化器
            optimizer = torch.optim.Adam(self.parameters(), lr=lr)
            
            # 初始化最佳指标跟踪
            best_f1 = 0.0
            best_epoch = 0
            
            # 训练循环
            for epoch in range(epochs):
                self.train()
                epoch_loss = 0
                
                # 小批量训练
                permutation = torch.randperm(len(train_idx))
                for i in range(0, len(train_idx), minibatch):
                    batch_idx = permutation[i:i+minibatch]
                    
                    h_batch = heavy_train[batch_idx].to(self.device)
                    l_batch = light_train[batch_idx].to(self.device)
                    a_batch = antigen_train[batch_idx].to(self.device)
                    y_batch = y_train[batch_idx].to(self.device)
                    
                    # 多次采样前向传播
                    loss = 0
                    for _ in range(num_samples):
                        y_pred, kl_loss = self.forward(h_batch, l_batch, a_batch)
                        loss += self.negloglik(y_pred, y_batch, kl_loss / len(train_idx))
                    
                    # 反向传播
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item()
                
                # 验证
                self.eval()
                with torch.no_grad():
                    val_pred_mean, val_pred_std = self.predict(
                        heavy_val.to(self.device),
                        light_val.to(self.device),
                        antigen_val.to(self.device)
                    )
                    
                    y_val_cpu = y_val.cpu().numpy() if y_val.is_cuda else y_val.numpy()
                    
                    # 计算指标
                    y_pred_class = (val_pred_mean > 0.7).astype(int)
                    try:
                        f1 = f1_score(y_val_cpu, y_pred_class)
                        bal_acc = balanced_accuracy_score(y_val_cpu, y_pred_class)
                        precision = precision_score(y_val_cpu, y_pred_class)
                        recall = recall_score(y_val_cpu, y_pred_class)
                        specificity = self.calculate_specificity(y_val_cpu, y_pred_class)
                        ece = self.calculate_ECE(y_val_cpu, val_pred_mean)
                        ruce = self.calculate_RUCE(y_val_cpu, val_pred_mean, val_pred_std)
                        
                        logger.info(
                            f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f} | "
                            f"Val F1: {f1:.4f} | Bal Acc: {bal_acc:.4f} | "
                            f"Precision: {precision:.4f} | Recall: {recall:.4f} | "
                            f"Specificity: {specificity:.4f} | "
                            f"ECE: {ece:.4f} | RUCE: {ruce:.4f}"
                        )
                        
                        # 保存最佳模型
                        if f1 > best_f1:
                            best_f1 = f1
                            best_epoch = epoch
                            self.save_model(f"best_model_fold{fold}.pt")
                            logger.info(f"新的最佳F1分数: {best_f1:.4f}, 保存模型")
                            
                    except Exception as e:
                        logger.error(f"指标计算错误: {str(e)}")
                        continue
            
            # 加载最佳模型以备后续使用
            self.load_model(f"best_model_fold{fold}.pt")
            
            # 存储fold结果
            fold_results.append({
                'f1': best_f1,
                'balanced_accuracy': bal_acc,
                'precision': precision,
                'recall': recall,
                'specificity': specificity,
                'ece': ece,
                'ruce': ruce,
                'best_epoch': best_epoch
            })
        
        # 打印最终结果
        logger.info("\n所有Fold的最终结果:")
        for metric in fold_results[0].keys():
            if metric == 'best_epoch':
                continue
            avg_score = np.mean([fold[metric] for fold in fold_results])
            logger.info(f"平均 {metric}: {avg_score:.4f}")
        
        # 保存最终模型
        self.save_model("final_model.pt")
        logger.info("最终模型已保存")
        
        return fold_results


if __name__ == "__main__":
    try:
        # 初始化模型
        model = BayesRegressionNN()
        logger.info("模型初始化完成")
        
        # 数据路径
        x_path = "/tmp/AbAg/data/train3_xin.pt"
        logger.info(f"准备从 {x_path} 加载数据")
        
        # 训练模型
        results = model.train_model(x_path, minibatch=16)
        logger.info("训练完成")
        
    except Exception as e:
        logger.error(f"程序运行出错: {str(e)}", exc_info=True)
        raise