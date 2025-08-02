# import torch
# import numpy as np
# import torch.nn.functional as F
# from sklearn.metrics import (f1_score, balanced_accuracy_score, 
#                             precision_score, recall_score, confusion_matrix)
# from sklearn.calibration import calibration_curve
# import logging
# import os

# from VBnn import FC_Layer, SequenceFeatureExtractor

# # 设置日志
# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# class BayesRegressionNN(torch.nn.Module):
#     def __init__(self, sigma1_prior=1.0, n1_size=60, n2_size=30):
#         super().__init__()
#         torch.manual_seed(123)
        
#         # 序列特征提取器
#         self.heavy_extractor = SequenceFeatureExtractor(576)
#         self.light_extractor = SequenceFeatureExtractor(576)
#         self.antigen_extractor = SequenceFeatureExtractor(480)
        
#         # 主网络
#         self.bnorm_x = torch.nn.BatchNorm1d(128*3, affine=False)
#         self.n1_x = FC_Layer(128*3, n1_size, sigma1_prior)
#         self.bnorm_2 = torch.nn.BatchNorm1d(n1_size, affine=False)
#         self.n2 = FC_Layer(n1_size, n2_size, sigma1_prior)
#         self.bnorm_3 = torch.nn.BatchNorm1d(n2_size, affine=False)
#         self.n3 = FC_Layer(n2_size, 1, sigma1_prior)
        
#         self.register_buffer("train_mean", torch.zeros((1, 128*3)))
#         self.register_buffer("train_std", torch.zeros((1, 128*3)))
#         self.activate_scaling = False
#         self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         self.to(self.device)

#     def forward(self, heavy, light, antigen, sample=True, random_seed=None):
#         """定义forward方法，与训练脚本保持一致"""
#         # 特征提取
#         x = self.extract_features(heavy, light, antigen)
#         x = self.scale_data(x)
        
#         # 主网络
#         x, kl_loss_x = self.n1_x(x, sample, random_seed)
#         x = F.elu(self.bnorm_2(x))
#         x, kl_loss2 = self.n2(x, sample, random_seed)
#         x = F.elu(self.bnorm_3(x))
#         x, kl_loss3 = self.n3(x, sample, random_seed)
#         return torch.sigmoid(x).flatten(), kl_loss_x + kl_loss2 + kl_loss3

#     def extract_features(self, heavy, light, antigen):
#         """处理3D序列数据"""
#         heavy = heavy.to(self.device)
#         light = light.to(self.device)
#         antigen = antigen.to(self.device)
        
#         heavy_feat = self.heavy_extractor(heavy)
#         light_feat = self.light_extractor(light)
#         antigen_feat = self.antigen_extractor(antigen)
#         return torch.cat([heavy_feat, light_feat, antigen_feat], dim=1)

#     def scale_data(self, x):
#         if self.activate_scaling:
#             x = (x - self.train_mean) / (self.train_std + 1e-6)
#         return x

#     def load_model(self, model_path):
#         """加载保存的模型"""
#         checkpoint = torch.load(model_path, map_location=self.device)
#         self.load_state_dict(checkpoint['model_state_dict'])
#         self.train_mean = checkpoint['train_mean'].to(self.device)
#         self.train_std = checkpoint['train_std'].to(self.device)
#         self.activate_scaling = True
#         logger.info(f"模型已从 {model_path} 加载")

#     def predict(self, heavy, light, antigen, num_samples=20, threshold=0.7):
#         """预测新数据"""
#         with torch.no_grad():
#             self.eval()
#             predictions = []
#             for _ in range(num_samples):
#                 pred, _ = self.forward(heavy, light, antigen, sample=True)
#                 predictions.append(pred.cpu().numpy())
            
#             predictions = np.array(predictions)
#             mean_pred = np.mean(predictions, axis=0)
#             std_pred = np.std(predictions, axis=0)
#             class_pred = (mean_pred > threshold).astype(int)
#             return mean_pred, std_pred, class_pred

#     def evaluate(self, heavy, light, antigen, y_true, threshold=0.7):
#         """评估模型性能"""
#         y_pred_prob, y_pred_std, y_pred_class = self.predict(
#             heavy, light, antigen, threshold=threshold
#         )
        
#         y_true = y_true.cpu().numpy() if torch.is_tensor(y_true) else y_true
        
#         metrics = {
#             'f1': f1_score(y_true, y_pred_class),
#             'balanced_accuracy': balanced_accuracy_score(y_true, y_pred_class),
#             'precision': precision_score(y_true, y_pred_class),
#             'recall': recall_score(y_true, y_pred_class),
#             'specificity': self._calculate_specificity(y_true, y_pred_class),
#             'ece': self._calculate_ece(y_true, y_pred_prob),
#             'ruce': self._calculate_ruce(y_true, y_pred_prob, y_pred_std)
#         }
        
#         # 打印评估结果
#         logger.info("\n评估结果:")
#         for metric, value in metrics.items():
#             logger.info(f"{metric}: {value:.4f}")
            
#         # 打印混淆矩阵
#         cm = confusion_matrix(y_true, y_pred_class)
#         logger.info("\n混淆矩阵:")
#         logger.info(f"True Negatives: {cm[0,0]}")
#         logger.info(f"False Positives: {cm[0,1]}")
#         logger.info(f"False Negatives: {cm[1,0]}")
#         logger.info(f"True Positives: {cm[1,1]}")
        
#         return metrics

#     def _calculate_specificity(self, y_true, y_pred):
#         """计算特异性(真阴性率)"""
#         tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
#         return tn / (tn + fp)

#     def _calculate_ece(self, y_true, y_pred, n_bins=10):
#         """计算预期校准误差"""
#         try:
#             prob_true, prob_pred = calibration_curve(y_true, y_pred, n_bins=n_bins)
#             bin_counts = np.histogram(y_pred, bins=n_bins)[0]
#             prob_true = prob_true[:len(bin_counts)]
#             prob_pred = prob_pred[:len(bin_counts)]
#             return np.sum(np.abs(prob_true - prob_pred) * (bin_counts / len(y_pred)))
#         except Exception as e:
#             logger.warning(f"ECE计算错误: {str(e)}")
#             return 0.0

#     def _calculate_ruce(self, y_true, y_pred, std_dev):
#         """计算相对不确定性校准误差"""
#         try:
#             abs_errors = np.abs(y_true - y_pred)
#             relative_errors = abs_errors / (std_dev + 1e-6)
#             log_errors = np.log1p(relative_errors)
#             median = np.median(log_errors)
#             mad = 1.4826 * np.median(np.abs(log_errors - median))
#             valid_mask = np.abs(log_errors - median) < 3 * mad
#             normalized_ruce = min(np.exp(np.median(log_errors[valid_mask])) - 1, 1.0) 
#             return float(normalized_ruce) if np.sum(valid_mask) > 0 else 0.0
#         except Exception as e:
#             logger.warning(f"RUCE计算错误: {str(e)}")
#             return 0.0

# def load_data(data_path):
#     """加载测试数据"""
#     data = torch.load(data_path)
#     logger.info(f"数据键: {list(data.keys())}")
    
#     heavy = data['heavy'].float()
#     light = data['light'].float()
#     antigen = data['antigen'].float()
#     y = data['label'].float()
    
#     logger.info(f"heavy形状: {heavy.shape}")
#     logger.info(f"light形状: {light.shape}")
#     logger.info(f"antigen形状: {antigen.shape}")
#     logger.info(f"标签分布: 0-{(y == 0).sum().item()}, 1-{(y == 1).sum().item()}")
    
#     return heavy, light, antigen, y

# if __name__ == "__main__":
#     try:
#         # 初始化模型
#         model = BayesRegressionNN()
        
#         # 模型路径和数据路径
#         model_path = "best_model_fold4.pt"  # 或使用 best_model_foldX.pt
#         test_data_path = "/tmp/AbAg/data/skempi.pt"  # 替换为你的测试数据路径
        
#         # 加载模型
#         model.load_model(model_path)
#         logger.info("模型加载完成")
        
#         # 加载测试数据
#         heavy_test, light_test, antigen_test, y_test = load_data(test_data_path)
#         logger.info("测试数据加载完成")
        
#         # 评估模型
#         metrics = model.evaluate(
#             heavy_test.to(model.device),
#             light_test.to(model.device),
#             antigen_test.to(model.device),
#             y_test
#         )
        
#         # 可选: 保存评估结果
#         import json
#         with open("evaluation_results.json", "w") as f:
#             json.dump(metrics, f, indent=4)
#         logger.info("评估结果已保存到 evaluation_results.json")
        
#     except Exception as e:
#         logger.error(f"推理过程中出错: {str(e)}", exc_info=True)
import torch
import numpy as np
import torch.nn.functional as F
from sklearn.metrics import (f1_score, balanced_accuracy_score, 
                            precision_score, recall_score, confusion_matrix)
import logging
import os

from VBnn import FC_Layer, SequenceFeatureExtractor

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BayesRegressionNN(torch.nn.Module):
    def __init__(self, sigma1_prior=1.0, n1_size=60, n2_size=30):
        super().__init__()
        torch.manual_seed(123)
        
        # 序列特征提取器
        self.heavy_extractor = SequenceFeatureExtractor(576)
        self.light_extractor = SequenceFeatureExtractor(576)
        self.antigen_extractor = SequenceFeatureExtractor(480)
        
        # 主网络
        self.bnorm_x = torch.nn.BatchNorm1d(128*3, affine=False)
        self.n1_x = FC_Layer(128*3, n1_size, sigma1_prior)
        self.bnorm_2 = torch.nn.BatchNorm1d(n1_size, affine=False)
        self.n2 = FC_Layer(n1_size, n2_size, sigma1_prior)
        self.bnorm_3 = torch.nn.BatchNorm1d(n2_size, affine=False)
        self.n3 = FC_Layer(n2_size, 1, sigma1_prior)
        
        self.register_buffer("train_mean", torch.zeros((1, 128*3)))
        self.register_buffer("train_std", torch.zeros((1, 128*3)))
        self.activate_scaling = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, heavy, light, antigen, sample=True, random_seed=None):
        """定义forward方法，与训练脚本保持一致"""
        # 特征提取
        x = self.extract_features(heavy, light, antigen)
        x = self.scale_data(x)
        
        # 主网络
        x, kl_loss_x = self.n1_x(x, sample, random_seed)
        x = F.elu(self.bnorm_2(x))
        x, kl_loss2 = self.n2(x, sample, random_seed)
        x = F.elu(self.bnorm_3(x))
        x, kl_loss3 = self.n3(x, sample, random_seed)
        return torch.sigmoid(x).flatten(), kl_loss_x + kl_loss2 + kl_loss3

    def extract_features(self, heavy, light, antigen):
        """处理3D序列数据"""
        heavy = heavy.to(self.device)
        light = light.to(self.device)
        antigen = antigen.to(self.device)
        
        heavy_feat = self.heavy_extractor(heavy)
        light_feat = self.light_extractor(light)
        antigen_feat = self.antigen_extractor(antigen)
        return torch.cat([heavy_feat, light_feat, antigen_feat], dim=1)

    def scale_data(self, x):
        if self.activate_scaling:
            x = (x - self.train_mean) / (self.train_std + 1e-6)
        return x

    def load_model(self, model_path):
        """加载保存的模型"""
        checkpoint = torch.load(model_path, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.train_mean = checkpoint['train_mean'].to(self.device)
        self.train_std = checkpoint['train_std'].to(self.device)
        self.activate_scaling = True
        logger.info(f"模型已从 {model_path} 加载")

    def predict(self, heavy, light, antigen, num_samples=20, threshold=0.7):
        """预测新数据"""
        with torch.no_grad():
            self.eval()
            predictions = []
            for _ in range(num_samples):
                pred, _ = self.forward(heavy, light, antigen, sample=True)
                predictions.append(pred.cpu().numpy())
            
            predictions = np.array(predictions)
            mean_pred = np.mean(predictions, axis=0)
            std_pred = np.std(predictions, axis=0)
            class_pred = (mean_pred > threshold).astype(int)
            return mean_pred, std_pred, class_pred

    def evaluate(self, heavy, light, antigen, y_true, threshold=0.7):
        """评估模型性能"""
        y_pred_prob, y_pred_std, y_pred_class = self.predict(
            heavy, light, antigen, threshold=threshold
        )
        
        y_true = y_true.cpu().numpy() if torch.is_tensor(y_true) else y_true
        
        metrics = {
            'f1': f1_score(y_true, y_pred_class),
            'balanced_accuracy': balanced_accuracy_score(y_true, y_pred_class),
            'precision': precision_score(y_true, y_pred_class),
            'recall': recall_score(y_true, y_pred_class),
            'specificity': self._calculate_specificity(y_true, y_pred_class),
            'ece': self._calculate_ece(y_true, y_pred_prob),
            'ruce': self._calculate_ruce(y_true, y_pred_prob, y_pred_std)
        }
        
        # 打印评估结果
        logger.info("\n评估结果:")
        for metric, value in metrics.items():
            logger.info(f"{metric}: {value:.4f}")
            
        # 打印混淆矩阵
        cm = confusion_matrix(y_true, y_pred_class)
        logger.info("\n混淆矩阵:")
        logger.info(f"True Negatives: {cm[0,0]}")
        logger.info(f"False Positives: {cm[0,1]}")
        logger.info(f"False Negatives: {cm[1,0]}")
        logger.info(f"True Positives: {cm[1,1]}")
        
        return metrics

    def _calculate_specificity(self, y_true, y_pred):
        """计算特异性(真阴性率)"""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        return tn / (tn + fp + 1e-6)  # 添加小常数防止除以零

    def _calculate_ece(self, y_true, y_pred, n_bins=10):
        """改进的ECE计算方法"""
        try:
            y_true = np.asarray(y_true)
            y_pred = np.asarray(y_pred)
            
            if len(y_true) == 0 or len(y_pred) == 0:
                logger.warning("空数据输入，无法计算ECE")
                return 0.0
                
            y_pred = np.clip(y_pred, 1e-6, 1-1e-6)
            
            # 使用等宽分箱
            bin_edges = np.linspace(0, 1, n_bins + 1)
            bin_indices = np.digitize(y_pred, bin_edges) - 1
            bin_indices = np.clip(bin_indices, 0, n_bins-1)
            
            ece = 0.0
            bin_info = []
            for i in range(n_bins):
                mask = (bin_indices == i)
                if np.sum(mask) > 0:
                    bin_probs = y_pred[mask]
                    bin_labels = y_true[mask]
                    bin_acc = np.mean(bin_labels)
                    bin_conf = np.mean(bin_probs)
                    bin_weight = len(bin_probs) / len(y_pred)
                    ece += bin_weight * np.abs(bin_acc - bin_conf)
                    bin_info.append({
                        'bin': i,
                        'count': len(bin_probs),
                        'accuracy': bin_acc,
                        'confidence': bin_conf,
                        'diff': np.abs(bin_acc - bin_conf)
                    })
            
            # 打印分箱信息用于调试
            logger.info("\nECE分箱信息:")
            for info in bin_info:
                logger.info(f"Bin {info['bin']}: Count={info['count']} | "
                          f"Acc={info['accuracy']:.3f} | Conf={info['confidence']:.3f} | "
                          f"Diff={info['diff']:.3f}")
            
            return float(ece)
        except Exception as e:
            logger.warning(f"ECE计算错误: {str(e)}")
            return 0.0

    def _calculate_ruce(self, y_true, y_pred, std_dev):
        """计算相对不确定性校准误差"""
        try:
            abs_errors = np.abs(y_true - y_pred)
            relative_errors = abs_errors / (std_dev + 1e-6)
            log_errors = np.log1p(relative_errors)
            median = np.median(log_errors)
            mad = 1.4826 * np.median(np.abs(log_errors - median))
            valid_mask = np.abs(log_errors - median) < 3 * mad
            normalized_ruce = min(np.exp(np.median(log_errors[valid_mask])) - 1, 1.0) 
            return float(normalized_ruce) if np.sum(valid_mask) > 0 else 0.0
        except Exception as e:
            logger.warning(f"RUCE计算错误: {str(e)}")
            return 0.0

def load_data(data_path):
    """加载测试数据"""
    data = torch.load(data_path)
    logger.info(f"数据键: {list(data.keys())}")
    
    heavy = data['heavy'].float()
    light = data['light'].float()
    antigen = data['antigen'].float()
    y = data['label'].float()
    
    logger.info(f"heavy形状: {heavy.shape}")
    logger.info(f"light形状: {light.shape}")
    logger.info(f"antigen形状: {antigen.shape}")
    logger.info(f"标签分布: 0-{(y == 0).sum().item()}, 1-{(y == 1).sum().item()}")
    
    return heavy, light, antigen, y

if __name__ == "__main__":
    try:
        # 初始化模型
        model = BayesRegressionNN()
        
        # 模型路径和数据路径
        model_path = "best_model_fold4.pt"
        test_data_path = "/tmp/AbAg/data/skempi.pt"
        
        # 加载模型
        model.load_model(model_path)
        logger.info("模型加载完成")
        
        # 加载测试数据
        heavy_test, light_test, antigen_test, y_test = load_data(test_data_path)
        logger.info("测试数据加载完成")
        
        # 评估模型
        metrics = model.evaluate(
            heavy_test.to(model.device),
            light_test.to(model.device),
            antigen_test.to(model.device),
            y_test
        )
        
        # 保存评估结果
        import json
        with open("evaluation_results.json", "w") as f:
            json.dump(metrics, f, indent=4)
        logger.info("评估结果已保存到 evaluation_results.json")
        
    except Exception as e:
        logger.error(f"推理过程中出错: {str(e)}", exc_info=True)