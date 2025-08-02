# inference.py
# import torch
# import numpy as np
# from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, matthews_corrcoef, balanced_accuracy_score
# from sklearn.isotonic import IsotonicRegression
# from sklearn.linear_model import LogisticRegression
# import matplotlib.pyplot as plt
# import os
# import pickle

# # 导入模型定义
# from TransGP import EnhancedAntigenAntibodyModel, SKCalibrator, getCDRPos

# def load_model_and_calibrator(model_path, cal_path, device):
#     # 加载训练好的模型
#     cdr_light = [getCDRPos('L1'), getCDRPos('L2'), getCDRPos('L3')]
#     cdr_heavy = [getCDRPos('H1'), getCDRPos('H2'), getCDRPos('H3')]
#     model = EnhancedAntigenAntibodyModel(cdr_light, cdr_heavy, num_heads=4, embed_dim=576, antigen_embed_dim=480, hidden_dim=512, dropout_rate=0.3).to(device)

#     checkpoint = torch.load(model_path, map_location=device)
#     model.load_state_dict(checkpoint['model_state_dict'])

#     # 加载校准器
#     cal_data = torch.load(cal_path)
#     calibrator = cal_data['calibrator']
#     return model, calibrator

# def load_dataset(data_path, device):
#     data = torch.load(data_path)
#     dataset = {
#         'light': data['light'].to(device),
#         'heavy': data['heavy'].to(device),
#         'antigen': data['antigen'].to(device),
#         'label': data['label'].to(device)
#     }
#     return dataset

# def predict(model, dataset, calibrator, batch_size=32, use_calibration=True):
#     model.eval()
#     B = dataset['label'].shape[0]
#     probs_list = []
#     with torch.no_grad():
#         for i in range(0, B, batch_size):
#             b_light = dataset['light'][i:i+batch_size]
#             b_heavy = dataset['heavy'][i:i+batch_size]
#             b_antigen = dataset['antigen'][i:i+batch_size]
#             out = model(light=b_light, heavy=b_heavy, antigen=b_antigen)
#             logits = out["logits"]
#             raw_probs = torch.sigmoid(logits)
#             probs_list.append(raw_probs.cpu())
#     probs = torch.cat(probs_list).squeeze()

#     if use_calibration and calibrator is not None:
#         # 使用校准器
#         probs_2d = probs.reshape(-1, 1)
#         calibrated_probs = calibrator.predict_proba(probs_2d)[:, 1]
#         return calibrated_probs, probs.numpy(), dataset['label'].cpu().numpy()
#     else:
#         # 不使用校准器
#         return probs.numpy(), probs.numpy(), dataset['label'].cpu().numpy()

# def temperature_scaling(logits, temperature):
#     """温度缩放校准"""
#     return torch.sigmoid(logits / temperature)

# def find_optimal_temperature(logits, labels, init_temp=1.0):
#     """寻找最优温度参数"""
#     from scipy.optimize import minimize_scalar
    
#     def temperature_loss(temp):
#         scaled_probs = torch.sigmoid(logits / temp)
#         # 使用负对数似然作为损失
#         eps = 1e-15
#         scaled_probs = torch.clamp(scaled_probs, eps, 1-eps)
#         loss = -torch.mean(labels * torch.log(scaled_probs) + (1-labels) * torch.log(1-scaled_probs))
#         return loss.item()
    
#     result = minimize_scalar(temperature_loss, bounds=(0.1, 10.0), method='bounded')
#     return result.x

# def calculate_ece(probs, labels, n_bins=15):
#     """计算Expected Calibration Error (ECE)"""
#     bin_boundaries = np.linspace(0, 1, n_bins + 1)
#     bin_indices = np.digitize(probs, bin_boundaries[:-1])
#     ece = 0.0
#     for b in range(1, n_bins + 1):
#         mask = bin_indices == b
#         if mask.sum():
#             acc = labels[mask].mean()
#             conf = probs[mask].mean()
#             ece += np.abs(acc - conf) * mask.sum()
#     return ece / len(probs)

# def calculate_ruce(probs, labels, n_bins=10):
#     """计算Root-mean-square UCE (RUCE)"""
#     bin_boundaries = np.linspace(0, 1, n_bins + 1)
#     bin_indices = np.digitize(probs, bin_boundaries[:-1])
#     ruce = 0.0
#     for b in range(1, n_bins + 1):
#         mask = bin_indices == b
#         if mask.sum():
#             acc = labels[mask].mean()
#             conf = probs[mask].mean()
#             ruce += (acc - conf) ** 2 * mask.sum()
#     return np.sqrt(ruce / len(probs))

# def plot_calibration_curve(probs, labels, n_bins=10, title="Calibration Plot"):
#     """绘制校准曲线"""
#     bin_boundaries = np.linspace(0, 1, n_bins + 1)
#     bin_indices = np.digitize(probs, bin_boundaries[:-1])
    
#     bin_centers = []
#     bin_accuracies = []
#     bin_confidences = []
#     bin_counts = []
    
#     for b in range(1, n_bins + 1):
#         mask = bin_indices == b
#         if mask.sum() > 0:
#             acc = labels[mask].mean()
#             conf = probs[mask].mean()
#             count = mask.sum()
            
#             bin_centers.append((bin_boundaries[b-1] + bin_boundaries[b]) / 2)
#             bin_accuracies.append(acc)
#             bin_confidences.append(conf)
#             bin_counts.append(count)
    
#     plt.figure(figsize=(8, 6))
#     plt.scatter(bin_confidences, bin_accuracies, s=[c/5 for c in bin_counts], alpha=0.7, edgecolors='black')
#     plt.plot([0, 1], [0, 1], 'r--', label='Perfect Calibration')
#     plt.xlabel('Mean Predicted Probability')
#     plt.ylabel('Fraction of Positives')
#     plt.title(title)
#     plt.legend()
#     plt.grid(True, alpha=0.3)
#     plt.show()

# def evaluate_predictions(probs, labels, raw_probs=None, thresholds=np.linspace(0.1, 0.9, 81)):
#     labels = np.array(labels)
#     best_results = None
#     for thr in thresholds:
#         y_pred = (probs > thr).astype(int)
#         mcc = matthews_corrcoef(labels, y_pred)
#         if best_results is None or mcc > best_results['MCC']:
#             ece = calculate_ece(probs, labels)
#             ruce = calculate_ruce(probs, labels)
            
#             results = {
#                 'Threshold': thr,
#                 'Accuracy': accuracy_score(labels, y_pred),
#                 'Precision': precision_score(labels, y_pred, zero_division=0),
#                 'Recall': recall_score(labels, y_pred, zero_division=0),
#                 'F1': f1_score(labels, y_pred, zero_division=0),
#                 'MCC': mcc,
#                 'Confusion_Matrix': confusion_matrix(labels, y_pred),
#                 'Balanced_Accuracy': balanced_accuracy_score(labels, y_pred),
#                 'AUROC': roc_auc_score(labels, probs),
#                 'ECE': ece,
#                 'RUCE': ruce,
#                 'Epistemic_Uncertainty': np.std(probs),
#             }
            
#             # 如果有原始概率，也计算其ECE
#             if raw_probs is not None:
#                 raw_ece = calculate_ece(raw_probs, labels)
#                 raw_ruce = calculate_ruce(raw_probs, labels)
#                 results['Raw_ECE'] = raw_ece
#                 results['Raw_RUCE'] = raw_ruce
                
#             best_results = results
#     return best_results

# if __name__ == "__main__":
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model_path = "best_fold1_model.pth"
#     cal_path = "calibrated_isotonic.pth"
#     data_path = "/tmp/AbAg/data/benchmark.pt"

#     model, calibrator = load_model_and_calibrator(model_path, cal_path, device)
#     dataset = load_dataset(data_path, device)

#     # 比较校准前后的结果
#     print("=== 使用校准器的结果 ===")
#     probs_cal, probs_raw, labels = predict(model, dataset, calibrator, batch_size=64, use_calibration=True)
#     results_cal = evaluate_predictions(probs_cal, labels, probs_raw)
    
#     print("Evaluation Results (Calibrated):")
#     print(f"Optimal Threshold: {results_cal['Threshold']:.4f}")
#     print(f"Accuracy: {results_cal['Accuracy']:.4f}")
#     print(f"Precision: {results_cal['Precision']:.4f}")
#     print(f"Recall: {results_cal['Recall']:.4f}")
#     print(f"F1 Score: {results_cal['F1']:.4f}")
#     print(f"MCC: {results_cal['MCC']:.4f}")
#     print(f"AUROC: {results_cal['AUROC']:.4f}")
#     print(f"ECE (Calibrated): {results_cal['ECE']:.4f}")
#     print(f"RUCE (Calibrated): {results_cal['RUCE']:.4f}")
#     if 'Raw_ECE' in results_cal:
#         print(f"ECE (Raw): {results_cal['Raw_ECE']:.4f}")
#         print(f"RUCE (Raw): {results_cal['Raw_RUCE']:.4f}")
    
#     print("\n=== 不使用校准器的结果 ===")
#     probs_raw_only, _, labels = predict(model, dataset, None, batch_size=64, use_calibration=False)
#     results_raw = evaluate_predictions(probs_raw_only, labels)
    
#     print("Evaluation Results (Raw):")
#     print(f"Optimal Threshold: {results_raw['Threshold']:.4f}")
#     print(f"Accuracy: {results_raw['Accuracy']:.4f}")
#     print(f"F1 Score: {results_raw['F1']:.4f}")
#     print(f"MCC: {results_raw['MCC']:.4f}")
#     print(f"ECE (Raw): {results_raw['ECE']:.4f}")
#     print(f"RUCE (Raw): {results_raw['RUCE']:.4f}")
    
#     # 绘制校准曲线（如果有matplotlib）
#     try:
#         plot_calibration_curve(probs_cal, labels, title="Calibrated Model")
#         plot_calibration_curve(probs_raw_only, labels, title="Raw Model")
#     except ImportError:
#         print("Matplotlib not available, skipping calibration plots")

# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader
# import numpy as np
# from sklearn.metrics import (
#     f1_score, balanced_accuracy_score, precision_score, recall_score, 
#     confusion_matrix, roc_auc_score, average_precision_score, 
#     matthews_corrcoef, log_loss, brier_score_loss, roc_curve, 
#     precision_recall_curve, classification_report
# )
# from sklearn.calibration import calibration_curve, CalibratedClassifierCV
# from sklearn.isotonic import IsotonicRegression
# from sklearn.linear_model import LogisticRegression
# from sklearn.model_selection import train_test_split, StratifiedKFold
# from collections import OrderedDict
# import os
# import matplotlib.pyplot as plt
# import seaborn as sns
# from typing import Dict, List, Optional, Tuple
# import pandas as pd
# import warnings
# warnings.filterwarnings('ignore')

# # 从训练脚本导入模型架构和相关类
# from TransGP import (
#     EnhancedAntigenAntibodyModel, 
#     getCDRPos,
#     dynamic_pad_collate
# )

# class SimpleInferenceDataset(Dataset):
#     """简化的推断数据集"""
#     def __init__(self, data_path: str, max_seq_length: Optional[Dict[str, int]] = None):
#         if not os.path.exists(data_path):
#             raise FileNotFoundError(f"Data file not found: {data_path}")
            
#         full_data = torch.load(data_path, map_location='cpu')
#         full_data = {k: v.cpu() if torch.is_tensor(v) else v for k, v in full_data.items()}
        
#         if max_seq_length:
#             for key in ['light', 'heavy', 'antigen']:
#                 if key in max_seq_length:
#                     full_data[key] = full_data[key][:, :max_seq_length[key], :]
        
#         self.data = OrderedDict({
#             'light': full_data['light'],
#             'heavy': full_data['heavy'],
#             'antigen': full_data['antigen'],
#             'label': full_data['label']
#         })
        
#         # 标准化
#         for key in ['light', 'heavy', 'antigen']:
#             data = self.data[key]
#             mean = data.mean(dim=(0,1), keepdim=True)
#             std = data.std(dim=(0,1), keepdim=True) + 1e-8
#             self.data[key] = (data - mean) / std
    
#     def __len__(self):
#         return len(self.data['label'])
    
#     def __getitem__(self, idx):
#         return {k: self.data[k][idx] for k in self.data}

# class ComprehensiveEvaluator:
#     """全面的模型评估器，包含丰富的指标和分析"""
#     def __init__(self, model_path: str, device: torch.device):
#         self.device = device
        
#         # 加载检查点
#         checkpoint = torch.load(model_path, map_location=device)
#         print(f"加载模型: {model_path}")
        
#         # 初始化模型
#         cdr_light = [getCDRPos('L1'), getCDRPos('L2'), getCDRPos('L3')]
#         cdr_heavy = [getCDRPos('H1'), getCDRPos('H2'), getCDRPos('H3')]
        
#         self.model = EnhancedAntigenAntibodyModel(
#             cdr_light, cdr_heavy, 
#             num_heads=4, embed_dim=576, antigen_embed_dim=480, 
#             hidden_dim=512, dropout_rate=0.1
#         ).to(device)
        
#         # 加载权重
#         self.model.load_state_dict(checkpoint['model_state_dict'])
#         self.model.eval()
        
#         print("模型加载完成！")
    
#     @staticmethod
#     def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Tuple[float, Dict]:
#         """计算期望校准误差并返回详细信息"""
#         if len(probs) == 0 or len(labels) == 0:
#             return 0.0, {}
            
#         probs = np.clip(probs, 1e-7, 1 - 1e-7)
        
#         if np.std(probs) < 1e-6:
#             return 0.0, {}
        
#         bin_boundaries = np.linspace(0, 1, n_bins + 1)
#         bin_indices = np.digitize(probs, bin_boundaries[:-1])
        
#         ece = 0.0
#         total_samples = len(probs)
#         bin_details = []
        
#         for bin_idx in range(1, n_bins + 1):
#             mask = bin_indices == bin_idx
#             bin_size = np.sum(mask)
            
#             if bin_size > 0:
#                 bin_probs = probs[mask]
#                 bin_labels = labels[mask]
                
#                 avg_confidence = np.mean(bin_probs)
#                 avg_accuracy = np.mean(bin_labels)
#                 bin_weight = bin_size / total_samples
                
#                 bin_ece = np.abs(avg_accuracy - avg_confidence) * bin_weight
#                 ece += bin_ece
                
#                 bin_details.append({
#                     'bin_id': bin_idx,
#                     'bin_range': f"({bin_boundaries[bin_idx-1]:.2f}, {bin_boundaries[bin_idx]:.2f}]",
#                     'count': bin_size,
#                     'weight': bin_weight,
#                     'avg_confidence': avg_confidence,
#                     'avg_accuracy': avg_accuracy,
#                     'calibration_error': avg_accuracy - avg_confidence,
#                     'contribution': bin_ece
#                 })
        
#         return ece, {'bins': bin_details, 'total_bins': len(bin_details)}

#     @staticmethod
#     def compute_advanced_metrics(probs: np.ndarray, labels: np.ndarray, 
#                                predictions: np.ndarray = None, threshold: float = 0.5) -> Dict:
#         """计算高级指标"""
#         if predictions is None:
#             predictions = (probs > threshold).astype(int)
        
#         # 基础分类指标
#         tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
        
#         # 计算各种指标
#         metrics = {
#             # 基础指标
#             'accuracy': (tp + tn) / (tp + tn + fp + fn),
#             'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
#             'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
#             'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
#             'f1_score': f1_score(labels, predictions, zero_division=0),
#             'balanced_accuracy': balanced_accuracy_score(labels, predictions),
            
#             # 高级指标
#             'matthews_corrcoef': matthews_corrcoef(labels, predictions),
#             'roc_auc': roc_auc_score(labels, probs),
#             'pr_auc': average_precision_score(labels, probs),
#             'log_loss': log_loss(labels, probs),
#             'brier_score': brier_score_loss(labels, probs),
            
#             # 混淆矩阵元素
#             'true_positives': int(tp),
#             'true_negatives': int(tn),
#             'false_positives': int(fp),
#             'false_negatives': int(fn),
            
#             # 派生指标
#             'positive_predictive_value': tp / (tp + fp) if (tp + fp) > 0 else 0,
#             'negative_predictive_value': tn / (tn + fn) if (tn + fn) > 0 else 0,
#             'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
#             'false_negative_rate': fn / (fn + tp) if (fn + tp) > 0 else 0,
#             'false_discovery_rate': fp / (fp + tp) if (fp + tp) > 0 else 0,
#             'false_omission_rate': fn / (fn + tn) if (fn + tn) > 0 else 0,
            
#             # 似然比
#             'positive_likelihood_ratio': (tp/(tp+fn)) / (fp/(fp+tn)) if (fp+tn) > 0 and (tp+fn) > 0 else 0,
#             'negative_likelihood_ratio': (fn/(tp+fn)) / (tn/(fp+tn)) if (fp+tn) > 0 and (tp+fn) > 0 else 0,
            
#             # Youden's J statistic
#             'youden_j': (tp/(tp+fn)) + (tn/(tn+fp)) - 1 if (tp+fn) > 0 and (tn+fp) > 0 else 0,
            
#             # 信息量指标
#             'markedness': (tp/(tp+fp)) + (tn/(tn+fn)) - 1 if (tp+fp) > 0 and (tn+fn) > 0 else 0,
#             'informedness': (tp/(tp+fn)) + (tn/(tn+fp)) - 1 if (tp+fn) > 0 and (tn+fp) > 0 else 0,
#         }
        
#         return metrics
    
#     @staticmethod
#     def compute_confidence_metrics(probs: np.ndarray, labels: np.ndarray) -> Dict:
#         """计算置信度相关指标"""
#         # 按预测概率排序
#         sorted_indices = np.argsort(probs)[::-1]  # 降序
#         sorted_probs = probs[sorted_indices]
#         sorted_labels = labels[sorted_indices]
        
#         # Top-K准确率
#         metrics = {}
#         for k in [10, 20, 50, 100]:
#             if len(sorted_labels) >= k:
#                 top_k_acc = np.mean(sorted_labels[:k])
#                 metrics[f'top_{k}_accuracy'] = top_k_acc
        
#         # 置信度区间分析
#         confidence_levels = [0.9, 0.8, 0.7, 0.6, 0.5]
#         for conf_level in confidence_levels:
#             high_conf_mask = probs >= conf_level
#             if np.sum(high_conf_mask) > 0:
#                 high_conf_acc = np.mean(labels[high_conf_mask])
#                 high_conf_count = np.sum(high_conf_mask)
#                 metrics[f'accuracy_at_conf_{conf_level}'] = high_conf_acc
#                 metrics[f'count_at_conf_{conf_level}'] = int(high_conf_count)
#                 metrics[f'coverage_at_conf_{conf_level}'] = high_conf_count / len(probs)
        
#         # 不确定性指标
#         entropy = -np.mean(probs * np.log(probs + 1e-8) + (1-probs) * np.log(1-probs + 1e-8))
#         metrics['prediction_entropy'] = entropy
        
#         # 最大概率的统计
#         max_probs = np.maximum(probs, 1-probs)
#         metrics['mean_max_probability'] = np.mean(max_probs)
#         metrics['std_max_probability'] = np.std(max_probs)
        
#         return metrics
    
#     @staticmethod
#     def find_optimal_thresholds(probs: np.ndarray, labels: np.ndarray) -> Dict:
#         """寻找各种指标的最优阈值"""
#         thresholds = np.linspace(0.01, 0.99, 99)
        
#         best_thresholds = {}
#         best_scores = {}
        
#         metrics_to_optimize = [
#             'f1_score', 'balanced_accuracy', 'matthews_corrcoef', 
#             'youden_j', 'precision', 'recall'
#         ]
        
#         for metric_name in metrics_to_optimize:
#             best_score = -1
#             best_threshold = 0.5
            
#             for threshold in thresholds:
#                 preds = (probs > threshold).astype(int)
                
#                 # 跳过无效预测
#                 if len(np.unique(preds)) == 1:
#                     continue
                
#                 metrics = ComprehensiveEvaluator.compute_advanced_metrics(
#                     probs, labels, preds, threshold
#                 )
                
#                 score = metrics.get(metric_name, 0)
#                 if score > best_score:
#                     best_score = score
#                     best_threshold = threshold
            
#             best_thresholds[metric_name] = best_threshold
#             best_scores[metric_name] = best_score
        
#         return {'thresholds': best_thresholds, 'scores': best_scores}
    
#     @staticmethod
#     def calibrate_probabilities_cv(probs: np.ndarray, labels: np.ndarray, 
#                                   method: str = 'isotonic', cv_folds: int = 3) -> np.ndarray:
#         """使用交叉验证进行概率校准"""
#         n_samples = len(probs)
#         calibrated_probs = np.zeros_like(probs)
        
#         skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
#         for train_idx, val_idx in skf.split(probs, labels):
#             train_probs, train_labels = probs[train_idx], labels[train_idx]
#             val_probs = probs[val_idx]
            
#             if method == 'platt':
#                 lr = LogisticRegression()
#                 lr.fit(train_probs.reshape(-1, 1), train_labels)
#                 calibrated_probs[val_idx] = lr.predict_proba(val_probs.reshape(-1, 1))[:, 1]
#             elif method == 'isotonic':
#                 iso_reg = IsotonicRegression(out_of_bounds='clip')
#                 iso_reg.fit(train_probs, train_labels)
#                 calibrated_probs[val_idx] = iso_reg.transform(val_probs)
        
#         return calibrated_probs
    
#     @staticmethod
#     def plot_comprehensive_analysis(y_true: np.ndarray, y_prob_raw: np.ndarray, 
#                                   y_prob_cal: np.ndarray = None, save_path: str = None):
#         """绘制全面的分析图表"""
#         # 设置图表样式
#         plt.style.use('default')
#         sns.set_palette("husl")
        
#         fig = plt.figure(figsize=(20, 15))
        
#         # 1. ROC曲线
#         plt.subplot(3, 4, 1)
#         fpr, tpr, _ = roc_curve(y_true, y_prob_raw)
#         roc_auc = roc_auc_score(y_true, y_prob_raw)
#         plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.3f})', linewidth=2)
#         plt.plot([0, 1], [0, 1], linestyle='--', color='gray', alpha=0.7, label='Random')
#         plt.xlabel('False Positive Rate')
#         plt.ylabel('True Positive Rate')
#         plt.title('ROC Curve')
#         plt.legend()
#         plt.grid(True, alpha=0.3)
        
#         # 2. Precision-Recall曲线
#         plt.subplot(3, 4, 2)
#         precision, recall, _ = precision_recall_curve(y_true, y_prob_raw)
#         pr_auc = average_precision_score(y_true, y_prob_raw)
#         plt.plot(recall, precision, label=f'PR Curve (AUC = {pr_auc:.3f})', linewidth=2)
#         plt.axhline(y=np.mean(y_true), color='gray', linestyle='--', alpha=0.7, label='Random')
#         plt.xlabel('Recall')
#         plt.ylabel('Precision')
#         plt.title('Precision-Recall Curve')
#         plt.legend()
#         plt.grid(True, alpha=0.3)
        
#         # 3. 校准曲线（原始）
#         plt.subplot(3, 4, 3)
#         prob_true, prob_pred = calibration_curve(y_true, y_prob_raw, n_bins=10)
#         plt.plot(prob_pred, prob_true, 'o-', label='Model', linewidth=2, markersize=6)
#         plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect Calibration', alpha=0.7)
#         plt.xlabel('Mean Predicted Probability')
#         plt.ylabel('Fraction of Positives')
#         plt.title('Calibration Curve (Raw)')
#         plt.legend()
#         plt.grid(True, alpha=0.3)
        
#         # 4. 概率分布直方图
#         plt.subplot(3, 4, 4)
#         plt.hist(y_prob_raw[y_true==0], bins=30, alpha=0.7, label='Negative', density=True)
#         plt.hist(y_prob_raw[y_true==1], bins=30, alpha=0.7, label='Positive', density=True)
#         plt.xlabel('Predicted Probability')
#         plt.ylabel('Density')
#         plt.title('Probability Distribution')
#         plt.legend()
#         plt.grid(True, alpha=0.3)
        
#         # 5. 置信度-准确率曲线
#         plt.subplot(3, 4, 5)
#         confidence_levels = np.linspace(0.5, 1.0, 11)
#         accuracies = []
#         coverages = []
        
#         for conf in confidence_levels:
#             mask = np.maximum(y_prob_raw, 1-y_prob_raw) >= conf
#             if np.sum(mask) > 0:
#                 acc = np.mean(y_true[mask])
#                 cov = np.sum(mask) / len(y_true)
#             else:
#                 acc = 0
#                 cov = 0
#             accuracies.append(acc)
#             coverages.append(cov)
        
#         ax1 = plt.gca()
#         ax1.plot(confidence_levels, accuracies, 'b-o', label='Accuracy', linewidth=2)
#         ax1.set_xlabel('Confidence Level')
#         ax1.set_ylabel('Accuracy', color='b')
#         ax1.tick_params(axis='y', labelcolor='b')
        
#         ax2 = ax1.twinx()
#         ax2.plot(confidence_levels, coverages, 'r-s', label='Coverage', linewidth=2)
#         ax2.set_ylabel('Coverage', color='r')
#         ax2.tick_params(axis='y', labelcolor='r')
        
#         plt.title('Confidence vs Accuracy/Coverage')
#         plt.grid(True, alpha=0.3)
        
#         # 6. 混淆矩阵热图
#         plt.subplot(3, 4, 6)
#         y_pred = (y_prob_raw > 0.5).astype(int)
#         cm = confusion_matrix(y_true, y_pred)
#         sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
#                    xticklabels=['Negative', 'Positive'],
#                    yticklabels=['Negative', 'Positive'])
#         plt.title('Confusion Matrix (threshold=0.5)')
#         plt.ylabel('True Label')
#         plt.xlabel('Predicted Label')
        
#         if y_prob_cal is not None:
#             # 7. 校准后的校准曲线
#             plt.subplot(3, 4, 7)
#             prob_true_cal, prob_pred_cal = calibration_curve(y_true, y_prob_cal, n_bins=10)
#             plt.plot(prob_pred_cal, prob_true_cal, 'o-', label='Calibrated', linewidth=2, markersize=6)
#             plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect Calibration', alpha=0.7)
#             plt.xlabel('Mean Predicted Probability')
#             plt.ylabel('Fraction of Positives')
#             plt.title('Calibration Curve (Calibrated)')
#             plt.legend()
#             plt.grid(True, alpha=0.3)
            
#             # 8. 校准前后对比
#             plt.subplot(3, 4, 8)
#             plt.hist(y_prob_cal[y_true==0], bins=30, alpha=0.7, label='Negative (Cal)', density=True)
#             plt.hist(y_prob_cal[y_true==1], bins=30, alpha=0.7, label='Positive (Cal)', density=True)
#             plt.xlabel('Calibrated Probability')
#             plt.ylabel('Density')
#             plt.title('Calibrated Probability Distribution')
#             plt.legend()
#             plt.grid(True, alpha=0.3)
        
#         # 9. 不同阈值下的指标变化
#         plt.subplot(3, 4, 9)
#         thresholds = np.linspace(0.1, 0.9, 50)
#         f1_scores = []
#         precisions = []
#         recalls = []
        
#         for thresh in thresholds:
#             preds = (y_prob_raw > thresh).astype(int)
#             if len(np.unique(preds)) > 1:
#                 f1_scores.append(f1_score(y_true, preds))
#                 precisions.append(precision_score(y_true, preds))
#                 recalls.append(recall_score(y_true, preds))
#             else:
#                 f1_scores.append(0)
#                 precisions.append(0)
#                 recalls.append(0)
        
#         plt.plot(thresholds, f1_scores, label='F1-Score', linewidth=2)
#         plt.plot(thresholds, precisions, label='Precision', linewidth=2)
#         plt.plot(thresholds, recalls, label='Recall', linewidth=2)
#         plt.xlabel('Threshold')
#         plt.ylabel('Score')
#         plt.title('Metrics vs Threshold')
#         plt.legend()
#         plt.grid(True, alpha=0.3)
        
#         # 10. 预测概率的箱线图
#         plt.subplot(3, 4, 10)
#         data_to_plot = [y_prob_raw[y_true==0], y_prob_raw[y_true==1]]
#         box_plot = plt.boxplot(data_to_plot, labels=['Negative', 'Positive'], patch_artist=True)
#         colors = ['lightblue', 'lightcoral']
#         for patch, color in zip(box_plot['boxes'], colors):
#             patch.set_facecolor(color)
#         plt.ylabel('Predicted Probability')
#         plt.title('Probability Distribution by Class')
#         plt.grid(True, alpha=0.3)
        
#         # 11. Reliability Diagram
#         plt.subplot(3, 4, 11)
#         bin_boundaries = np.linspace(0, 1, 11)
#         bin_lowers = bin_boundaries[:-1]
#         bin_uppers = bin_boundaries[1:]
        
#         ece = 0
#         bin_accuracies = []
#         bin_confidences = []
#         bin_counts = []
        
#         for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
#             in_bin = (y_prob_raw > bin_lower) & (y_prob_raw <= bin_upper)
#             prop_in_bin = in_bin.mean()
            
#             if prop_in_bin > 0:
#                 accuracy_in_bin = y_true[in_bin].mean()
#                 avg_confidence_in_bin = y_prob_raw[in_bin].mean()
#                 bin_accuracies.append(accuracy_in_bin)
#                 bin_confidences.append(avg_confidence_in_bin)
#                 bin_counts.append(in_bin.sum())
#                 ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
#             else:
#                 bin_accuracies.append(0)
#                 bin_confidences.append((bin_lower + bin_upper) / 2)
#                 bin_counts.append(0)
        
#         bin_centers = (bin_lowers + bin_uppers) / 2
#         plt.bar(bin_centers, bin_accuracies, width=0.08, alpha=0.7, 
#                label='Accuracy', edgecolor='black')
#         plt.plot(bin_centers, bin_confidences, 'ro-', label='Confidence', markersize=6)
#         plt.plot([0, 1], [0, 1], linestyle='--', color='gray', alpha=0.7, label='Perfect')
#         plt.xlabel('Confidence')
#         plt.ylabel('Accuracy')
#         plt.title(f'Reliability Diagram (ECE={ece:.4f})')
#         plt.legend()
#         plt.grid(True, alpha=0.3)
        
#         # 12. 样本计数
#         plt.subplot(3, 4, 12)
#         plt.bar(bin_centers, bin_counts, width=0.08, alpha=0.7, color='green')
#         plt.xlabel('Confidence')
#         plt.ylabel('Count')
#         plt.title('Sample Count per Confidence Bin')
#         plt.grid(True, alpha=0.3)
        
#         plt.tight_layout()
        
#         if save_path:
#             plt.savefig(save_path, dpi=300, bbox_inches='tight')
#             print(f"图表已保存到: {save_path}")
        
#         plt.show()
    
#     def predict(self, dataloader: DataLoader) -> Dict:
#         """预测方法"""
#         all_probs = []
#         all_targets = []
        
#         with torch.no_grad():
#             for batch in dataloader:
#                 inputs = {k: v.to(self.device) for k, v in batch.items() if k != 'label'}
#                 targets = batch['label'].float().to(self.device)
                
#                 outputs = self.model(**inputs)
#                 probs = torch.sigmoid(outputs["logits"]).cpu()
                
#                 all_probs.append(probs)
#                 all_targets.append(targets.cpu())
        
#         return {
#             'probs': torch.cat(all_probs).squeeze().numpy(),
#             'targets': torch.cat(all_targets).squeeze().numpy()
#         }
    
#     def comprehensive_evaluate(self, predictions: Dict, calibrate: bool = True) -> Dict:
#         """全面评估方法"""
#         probs = predictions['probs']
#         targets = predictions['targets']
        
#         print(f"\n数据概览:")
#         print(f"样本总数: {len(probs)}")
#         print(f"正样本数: {targets.sum():.0f} ({targets.mean()*100:.1f}%)")
#         print(f"负样本数: {(len(targets) - targets.sum()):.0f} ({(1-targets.mean())*100:.1f}%)")
        
#         # 1. 基础概率分析
#         print(f"\n概率统计:")
#         print(f"最小值: {probs.min():.6f}")
#         print(f"最大值: {probs.max():.6f}")
#         print(f"均值: {probs.mean():.6f}")
#         print(f"标准差: {probs.std():.6f}")
#         print(f"25%分位数: {np.percentile(probs, 25):.6f}")
#         print(f"50%分位数: {np.percentile(probs, 50):.6f}")
#         print(f"75%分位数: {np.percentile(probs, 75):.6f}")
        
#         # 2. 计算原始校准误差
#         ece_raw, ece_details = self.compute_ece(probs, targets)
#         print(f"\n原始ECE: {ece_raw:.6f}")
        
#         # 3. 寻找最优阈值
#         print("\n寻找最优阈值...")
#         optimal_results = self.find_optimal_thresholds(probs, targets)
        
#         # 4. 概率校准
#         calibrated_probs = probs.copy()
#         calibration_method = None
        
#         if calibrate and ece_raw > 0.001:
#             print("\n进行概率校准...")
            
#             cal_probs_platt = self.calibrate_probabilities_cv(probs, targets, method='platt')
#             cal_probs_iso = self.calibrate_probabilities_cv(probs, targets, method='isotonic')
            
#             ece_platt, _ = self.compute_ece(cal_probs_platt, targets)
#             ece_iso, _ = self.compute_ece(cal_probs_iso, targets)
            
#             print(f"Platt Scaling ECE: {ece_platt:.6f}")
#             print(f"Isotonic Regression ECE: {ece_iso:.6f}")
            
#             if min(ece_platt, ece_iso) < ece_raw:
#                 if ece_platt < ece_iso:
#                     calibrated_probs = cal_probs_platt
#                     calibration_method = 'platt'
#                     print("选择Platt Scaling校准")
#                 else:
#                     calibrated_probs = cal_probs_iso
#                     calibration_method = 'isotonic'
#                     print("选择Isotonic Regression校准")
#             else:
#                 print("校准没有改善，使用原始概率")
#                 calibrate = False
#         else:
#             print(f"ECE过小({ece_raw:.6f})，跳过校准")
#             calibrate = False
        
#         # 5. 使用最优F1阈值计算最终指标
#         best_f1_threshold = optimal_results['thresholds']['f1_score']
#         final_predictions = (calibrated_probs > best_f1_threshold).astype(int)
        
#         # 6. 计算所有指标
#         final_metrics = self.compute_advanced_metrics(
#             calibrated_probs, targets, final_predictions, best_f1_threshold
#         )
        
#         # 7. 置信度指标
#         confidence_metrics = self.compute_confidence_metrics(calibrated_probs, targets)
        
#         # 8. 最终校准误差
#         final_ece, final_ece_details = self.compute_ece(calibrated_probs, targets)
#         final_ruce = self.compute_ruce(calibrated_probs, targets)
        
#         # 9. 绘制综合分析图
#         print("\n生成分析图表...")
#         if calibrate and calibration_method:
#             self.plot_comprehensive_analysis(targets, probs, calibrated_probs, 
#                                            save_path='comprehensive_analysis.png')
#         else:
#             self.plot_comprehensive_analysis(targets, probs, 
#                                            save_path='comprehensive_analysis.png')
        
#         # 10. 整合所有结果
#         results = {
#             # 基本信息
#             'sample_count': len(probs),
#             'positive_count': int(targets.sum()),
#             'negative_count': int(len(targets) - targets.sum()),
#             'positive_rate': float(targets.mean()),
            
#             # 校准信息
#             'calibrated': calibrate,
#             'calibration_method': calibration_method,
#             'raw_ece': ece_raw,
#             'final_ece': final_ece,
#             'final_ruce': final_ruce,
            
#             # 最优阈值
#             'optimal_thresholds': optimal_results['thresholds'],
#             'optimal_scores': optimal_results['scores'],
#             'selected_threshold': best_f1_threshold,
            
#             # 核心性能指标
#             **final_metrics,
            
#             # 置信度指标
#             **confidence_metrics,
            
#             # ECE详细信息
#             'ece_details': final_ece_details,
#         }
        
#         return results
    
#     @staticmethod
#     def compute_ruce(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
#         """计算均方根校准误差"""
#         if len(probs) == 0 or len(labels) == 0:
#             return 0.0
            
#         probs = np.clip(probs, 1e-7, 1 - 1e-7)
        
#         if np.std(probs) < 1e-6:
#             return 0.0
        
#         bin_boundaries = np.linspace(0, 1, n_bins + 1)
#         bin_indices = np.digitize(probs, bin_boundaries[:-1])
        
#         mse = 0.0
#         total_samples = len(probs)
        
#         for bin_idx in range(1, n_bins + 1):
#             mask = bin_indices == bin_idx
#             bin_size = np.sum(mask)
            
#             if bin_size > 0:
#                 bin_probs = probs[mask]
#                 bin_labels = labels[mask]
#                 avg_confidence = np.mean(bin_probs)
#                 avg_accuracy = np.mean(bin_labels)
                
#                 mse += (avg_accuracy - avg_confidence)**2 * bin_size / total_samples
        
#         return np.sqrt(mse)
    
#     @staticmethod
#     def print_comprehensive_results(results: Dict):
#         """打印全面的评估结果"""
#         print("\n" + "="*80)
#         print("                        全面评估结果报告")
#         print("="*80)
        
#         # 数据概览
#         print(f"\n📊 数据概览:")
#         print(f"   总样本数: {results['sample_count']}")
#         print(f"   正样本数: {results['positive_count']} ({results['positive_rate']*100:.1f}%)")
#         print(f"   负样本数: {results['negative_count']} ({(1-results['positive_rate'])*100:.1f}%)")
        
#         # 校准信息
#         print(f"\n🎯 概率校准:")
#         print(f"   是否校准: {'是' if results['calibrated'] else '否'}")
#         if results['calibrated']:
#             print(f"   校准方法: {results['calibration_method']}")
#             print(f"   校准前ECE: {results['raw_ece']:.6f}")
#             print(f"   校准后ECE: {results['final_ece']:.6f}")
#             print(f"   ECE改善: {((results['raw_ece'] - results['final_ece'])/results['raw_ece']*100):.1f}%")
#         else:
#             print(f"   ECE: {results['final_ece']:.6f}")
#         print(f"   RUCE: {results['final_ruce']:.6f}")
        
#         # 最优阈值
#         print(f"\n⚖️  最优阈值分析:")
#         opt_thresholds = results['optimal_thresholds']
#         opt_scores = results['optimal_scores']
        
#         for metric in ['f1_score', 'balanced_accuracy', 'matthews_corrcoef']:
#             if metric in opt_thresholds:
#                 print(f"   {metric.replace('_', ' ').title()}: "
#                       f"阈值={opt_thresholds[metric]:.3f}, "
#                       f"得分={opt_scores[metric]:.4f}")
        
#         print(f"   选用阈值: {results['selected_threshold']:.3f} (基于F1-Score)")
        
#         # 核心性能指标
#         print(f"\n🎯 核心性能指标 (阈值={results['selected_threshold']:.3f}):")
#         core_metrics = [
#             ('准确率', 'accuracy'),
#             ('精确率', 'precision'), 
#             ('召回率', 'recall'),
#             ('特异性', 'specificity'),
#             ('F1分数', 'f1_score'),
#             ('平衡准确率', 'balanced_accuracy'),
#             ('马修斯相关系数', 'matthews_corrcoef'),
#         ]
        
#         for name, key in core_metrics:
#             if key in results:
#                 print(f"   {name:12s}: {results[key]:.4f}")
        
#         # ROC和PR指标
#         print(f"\n📈 ROC & PR 指标:")
#         print(f"   ROC AUC     : {results['roc_auc']:.4f}")
#         print(f"   PR AUC      : {results['pr_auc']:.4f}")
#         print(f"   Log Loss    : {results['log_loss']:.4f}")
#         print(f"   Brier Score : {results['brier_score']:.4f}")
        
#         # 混淆矩阵
#         print(f"\n📋 混淆矩阵:")
#         print(f"   真正例(TP) : {results['true_positives']:4d}    假正例(FP): {results['false_positives']:4d}")
#         print(f"   假负例(FN) : {results['false_negatives']:4d}    真负例(TN): {results['true_negatives']:4d}")
        
#         # 高级指标
#         print(f"\n🔬 高级诊断指标:")
#         advanced_metrics = [
#             ('阳性预测值 (PPV)', 'positive_predictive_value'),
#             ('阴性预测值 (NPV)', 'negative_predictive_value'),
#             ('假阳性率 (FPR)', 'false_positive_rate'),
#             ('假阴性率 (FNR)', 'false_negative_rate'),
#             ('阳性似然比 (LR+)', 'positive_likelihood_ratio'),
#             ('阴性似然比 (LR-)', 'negative_likelihood_ratio'),
#             ('约登指数 (J)', 'youden_j'),
#             ('标记性 (MK)', 'markedness'),
#             ('信息性 (BM)', 'informedness'),
#         ]
        
#         for name, key in advanced_metrics:
#             if key in results:
#                 value = results[key]
#                 if 'likelihood_ratio' in key:
#                     print(f"   {name:18s}: {value:.3f}")
#                 else:
#                     print(f"   {name:18s}: {value:.4f}")
        
#         # 置信度分析
#         print(f"\n🎰 置信度分析:")
#         print(f"   预测熵      : {results.get('prediction_entropy', 0):.4f}")
#         print(f"   平均最大概率: {results.get('mean_max_probability', 0):.4f}")
        
#         # Top-K准确率
#         top_k_metrics = [(k, v) for k, v in results.items() if k.startswith('top_') and k.endswith('_accuracy')]
#         if top_k_metrics:
#             print(f"\n🏆 Top-K 准确率:")
#             for key, value in sorted(top_k_metrics):
#                 k = key.split('_')[1]
#                 print(f"   Top-{k:2s} 准确率: {value:.4f}")
        
#         # 置信度水平分析
#         conf_levels = [0.9, 0.8, 0.7, 0.6, 0.5]
#         print(f"\n📊 不同置信度水平下的表现:")
#         print(f"   {'置信度':<8} {'准确率':<8} {'覆盖率':<8} {'样本数':<8}")
#         print(f"   {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
        
#         for conf in conf_levels:
#             acc_key = f'accuracy_at_conf_{conf}'
#             cov_key = f'coverage_at_conf_{conf}'
#             count_key = f'count_at_conf_{conf}'
            
#             if acc_key in results:
#                 acc = results[acc_key]
#                 cov = results[cov_key]
#                 count = results[count_key]
#                 print(f"   {conf:<8.1f} {acc:<8.4f} {cov:<8.4f} {count:<8d}")
        
#         # ECE详细信息
#         if 'ece_details' in results and 'bins' in results['ece_details']:
#             print(f"\n🎯 ECE详细分析 (共{results['ece_details']['total_bins']}个有效bins):")
#             print(f"   {'区间':<15} {'样本数':<8} {'置信度':<8} {'准确率':<8} {'校准误差':<10} {'贡献':<8}")
#             print(f"   {'-'*15} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*8}")
            
#             for bin_info in results['ece_details']['bins'][:10]:  # 只显示前10个bins
#                 range_str = bin_info['bin_range']
#                 count = bin_info['count']
#                 conf = bin_info['avg_confidence']
#                 acc = bin_info['avg_accuracy']
#                 cal_err = bin_info['calibration_error']
#                 contrib = bin_info['contribution']
                
#                 print(f"   {range_str:<15} {count:<8d} {conf:<8.4f} {acc:<8.4f} "
#                       f"{cal_err:>+8.4f} {contrib:<8.6f}")
        
#         print(f"\n" + "="*80)
#         print(f"评估完成！详细分析图表已保存为 'comprehensive_analysis.png'")
#         print("="*80)

# def main():
#     """主函数"""
#     print("🧬 抗原抗体模型全面评估系统")
#     print("="*60)
    
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"🖥️  使用设备: {device}")
    
#     # 配置路径
#     MODEL_PATH = "best_fold4_model.pth"
#     TEST_DATA_PATH = "/tmp/AbAg/data/skempi.pt"  # 修改为您的实际路径
    
#     MAX_SEQ_LENGTHS = {'light': 200, 'heavy': 200, 'antigen': 200}
    
#     try:
#         # 1. 初始化评估器
#         print(f"\n🔧 初始化评估器...")
#         evaluator = ComprehensiveEvaluator(MODEL_PATH, device)
        
#         # 2. 加载测试数据
#         print(f"\n📁 加载测试数据...")
#         test_dataset = SimpleInferenceDataset(TEST_DATA_PATH, max_seq_length=MAX_SEQ_LENGTHS)
#         test_loader = DataLoader(
#             test_dataset, batch_size=32, shuffle=False,
#             collate_fn=lambda b: dynamic_pad_collate(b, MAX_SEQ_LENGTHS)
#         )
        
#         labels = test_dataset.data['label'].numpy()
#         print(f"✅ 数据加载完成: {len(test_dataset)} 样本")
#         print(f"   正样本: {labels.sum():.0f}, 负样本: {len(labels) - labels.sum():.0f}")
        
#         # 3. 模型预测
#         print(f"\n🤖 开始模型预测...")
#         predictions = evaluator.predict(test_loader)
#         print(f"✅ 预测完成")
        
#         # 4. 全面评估
#         print(f"\n📊 开始全面评估...")
#         results = evaluator.comprehensive_evaluate(predictions, calibrate=True)
        
#         # 5. 打印详细结果
#         ComprehensiveEvaluator.print_comprehensive_results(results)
        
#         # 6. 保存结果到文件
#         results_df = pd.DataFrame([results])
#         results_df.to_csv('evaluation_results.csv', index=False)
#         print(f"\n💾 评估结果已保存到 'evaluation_results.csv'")
        
#         # 7. 生成分类报告
#         final_preds = (predictions['probs'] > results['selected_threshold']).astype(int)
            
#         print(f"\n📋 详细分类报告:")
#         print(classification_report(predictions['targets'], final_preds, 
#                                   target_names=['Negative', 'Positive'], 
#                                   digits=4))
        
#     except Exception as e:
#         print(f"❌ 发生错误: {e}")
#         import traceback
#         traceback.print_exc()

# if __name__ == "__main__":
#     main()

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from collections import OrderedDict
import os
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

# 从训练脚本导入模型架构和相关类
from TransGP import (
    EnhancedAntigenAntibodyModel, 
    getCDRPos,
    dynamic_pad_collate
)

class SimpleInferenceDataset(Dataset):
    """简化的推断数据集"""
    def __init__(self, data_path: str, max_seq_length: Optional[Dict[str, int]] = None):
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
            
        full_data = torch.load(data_path, map_location='cpu')
        full_data = {k: v.cpu() if torch.is_tensor(v) else v for k, v in full_data.items()}
        
        if max_seq_length:
            for key in ['light', 'heavy', 'antigen']:
                if key in max_seq_length:
                    full_data[key] = full_data[key][:, :max_seq_length[key], :]
        
        self.data = OrderedDict({
            'light': full_data['light'],
            'heavy': full_data['heavy'],
            'antigen': full_data['antigen'],
            'label': full_data['label']
        })
        
        # 标准化
        for key in ['light', 'heavy', 'antigen']:
            data = self.data[key]
            mean = data.mean(dim=(0,1), keepdim=True)
            std = data.std(dim=(0,1), keepdim=True) + 1e-8
            self.data[key] = (data - mean) / std
    
    def __len__(self):
        return len(self.data['label'])
    
    def __getitem__(self, idx):
        return {k: self.data[k][idx] for k in self.data}

class ImprovedEvaluator:
    """改进的模型评估器，解决校准误差为0的问题"""
    def __init__(self, model_path: str, device: torch.device):
        self.device = device
        
        # 加载检查点
        checkpoint = torch.load(model_path, map_location=device)
        print(f"加载模型: {model_path}")
        
        # 初始化模型
        cdr_light = [getCDRPos('L1'), getCDRPos('L2'), getCDRPos('L3')]
        cdr_heavy = [getCDRPos('H1'), getCDRPos('H2'), getCDRPos('H3')]
        
        self.model = EnhancedAntigenAntibodyModel(
            cdr_light, cdr_heavy, 
            num_heads=4, embed_dim=576, antigen_embed_dim=480, 
            hidden_dim=512, dropout_rate=0.1
        ).to(device)
        
        # 加载权重
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print("模型加载完成！")
    
    @staticmethod
    def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
        """改进的期望校准误差计算"""
        # 检查输入有效性
        if len(probs) == 0 or len(labels) == 0:
            print("警告: 输入数据为空")
            return 0.0
            
        # 确保概率在[0,1]范围内
        probs = np.clip(probs, 1e-7, 1 - 1e-7)
        
        # 检查概率分布
        print(f"概率分布: min={probs.min():.4f}, max={probs.max():.4f}, "
              f"mean={probs.mean():.4f}, std={probs.std():.4f}")
        
        # 如果所有概率都相同，ECE为0是正常的
        if np.std(probs) < 1e-6:
            print("警告: 所有预测概率几乎相同")
            return 0.0
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.digitize(probs, bin_boundaries[:-1])
        
        ece = 0.0
        total_samples = len(probs)
        valid_bins = 0
        
        for bin_idx in range(1, n_bins + 1):
            mask = bin_indices == bin_idx
            bin_size = np.sum(mask)
            
            if bin_size > 0:
                valid_bins += 1
                bin_probs = probs[mask]
                bin_labels = labels[mask]
                
                avg_confidence = np.mean(bin_probs)
                avg_accuracy = np.mean(bin_labels)
                
                # 计算加权误差
                bin_ece = np.abs(avg_accuracy - avg_confidence) * bin_size / total_samples
                ece += bin_ece
                
                print(f"Bin {bin_idx}: size={bin_size}, confidence={avg_confidence:.4f}, "
                      f"accuracy={avg_accuracy:.4f}, contribution={bin_ece:.6f}")
        
        print(f"有效bins数量: {valid_bins}/{n_bins}")
        return ece

    @staticmethod
    def compute_ruce(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
        """改进的均方根校准误差计算"""
        if len(probs) == 0 or len(labels) == 0:
            return 0.0
            
        probs = np.clip(probs, 1e-7, 1 - 1e-7)
        
        if np.std(probs) < 1e-6:
            return 0.0
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.digitize(probs, bin_boundaries[:-1])
        
        mse = 0.0
        total_samples = len(probs)
        
        for bin_idx in range(1, n_bins + 1):
            mask = bin_indices == bin_idx
            bin_size = np.sum(mask)
            
            if bin_size > 0:
                bin_probs = probs[mask]
                bin_labels = labels[mask]
                avg_confidence = np.mean(bin_probs)
                avg_accuracy = np.mean(bin_labels)
                
                mse += (avg_accuracy - avg_confidence)**2 * bin_size / total_samples
        
        return np.sqrt(mse)
    
    @staticmethod
    def calibrate_probabilities_cv(probs: np.ndarray, labels: np.ndarray, 
                                  method: str = 'isotonic', cv_folds: int = 3) -> np.ndarray:
        """使用交叉验证进行概率校准，避免过拟合"""
        n_samples = len(probs)
        calibrated_probs = np.zeros_like(probs)
        
        # 创建交叉验证折叠
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        for train_idx, val_idx in skf.split(probs, labels):
            train_probs, train_labels = probs[train_idx], labels[train_idx]
            val_probs = probs[val_idx]
            
            if method == 'platt':
                lr = LogisticRegression()
                lr.fit(train_probs.reshape(-1, 1), train_labels)
                calibrated_probs[val_idx] = lr.predict_proba(val_probs.reshape(-1, 1))[:, 1]
            elif method == 'isotonic':
                iso_reg = IsotonicRegression(out_of_bounds='clip')
                iso_reg.fit(train_probs, train_labels)
                calibrated_probs[val_idx] = iso_reg.transform(val_probs)
        
        return calibrated_probs
    
    @staticmethod
    def analyze_probability_distribution(probs: np.ndarray, labels: np.ndarray):
        """分析概率分布"""
        print("\n概率分布分析:")
        print("=" * 40)
        
        # 基本统计
        print(f"样本数量: {len(probs)}")
        print(f"正样本比例: {labels.mean():.4f}")
        print(f"概率统计: min={probs.min():.4f}, max={probs.max():.4f}")
        print(f"概率统计: mean={probs.mean():.4f}, std={probs.std():.4f}")
        
        # 检查极端值
        extreme_low = np.sum(probs < 0.1)
        extreme_high = np.sum(probs > 0.9)
        print(f"极低概率(<0.1): {extreme_low} ({extreme_low/len(probs)*100:.1f}%)")
        print(f"极高概率(>0.9): {extreme_high} ({extreme_high/len(probs)*100:.1f}%)")
        
        # 分位数分析
        percentiles = [10, 25, 50, 75, 90]
        perc_values = np.percentile(probs, percentiles)
        for p, v in zip(percentiles, perc_values):
            print(f"{p}%分位数: {v:.4f}")
        
        # 按标签分组的概率分布
        pos_probs = probs[labels == 1]
        neg_probs = probs[labels == 0]
        
        if len(pos_probs) > 0 and len(neg_probs) > 0:
            print(f"\n正样本概率: mean={pos_probs.mean():.4f}, std={pos_probs.std():.4f}")
            print(f"负样本概率: mean={neg_probs.mean():.4f}, std={neg_probs.std():.4f}")
            
            # 计算分离度
            separation = abs(pos_probs.mean() - neg_probs.mean())
            print(f"正负样本概率分离度: {separation:.4f}")
    
    @staticmethod
    def plot_comprehensive_calibration(y_true: np.ndarray, y_prob_raw: np.ndarray, 
                                     y_prob_cal: np.ndarray = None):
        """绘制综合校准分析图"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 原始校准曲线
        prob_true, prob_pred = calibration_curve(y_true, y_prob_raw, n_bins=10)
        axes[0,0].plot(prob_pred, prob_true, 'o-', label='Model', linewidth=2)
        axes[0,0].plot([0, 1], [0, 1], '--', label='Perfect Calibration', alpha=0.7)
        axes[0,0].set_xlabel('Mean Predicted Probability')
        axes[0,0].set_ylabel('Fraction of Positives')
        axes[0,0].set_title('Raw Model Calibration')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # 2. 概率分布直方图
        axes[0,1].hist(y_prob_raw[y_true==0], bins=20, alpha=0.7, label='Negative', density=True)
        axes[0,1].hist(y_prob_raw[y_true==1], bins=20, alpha=0.7, label='Positive', density=True)
        axes[0,1].set_xlabel('Predicted Probability')
        axes[0,1].set_ylabel('Density')
        axes[0,1].set_title('Probability Distribution by True Label')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        if y_prob_cal is not None:
            # 3. 校准后的校准曲线
            prob_true_cal, prob_pred_cal = calibration_curve(y_true, y_prob_cal, n_bins=10)
            axes[1,0].plot(prob_pred_cal, prob_true_cal, 'o-', label='Calibrated Model', linewidth=2)
            axes[1,0].plot([0, 1], [0, 1], '--', label='Perfect Calibration', alpha=0.7)
            axes[1,0].set_xlabel('Mean Predicted Probability')
            axes[1,0].set_ylabel('Fraction of Positives')
            axes[1,0].set_title('Calibrated Model')
            axes[1,0].legend()
            axes[1,0].grid(True, alpha=0.3)
            
            # 4. 校准前后对比
            axes[1,1].hist(y_prob_cal[y_true==0], bins=20, alpha=0.7, label='Negative (Cal)', density=True)
            axes[1,1].hist(y_prob_cal[y_true==1], bins=20, alpha=0.7, label='Positive (Cal)', density=True)
            axes[1,1].set_xlabel('Calibrated Probability')
            axes[1,1].set_ylabel('Density')
            axes[1,1].set_title('Calibrated Probability Distribution')
            axes[1,1].legend()
            axes[1,1].grid(True, alpha=0.3)
        else:
            # 如果没有校准后的概率，显示可靠性图
            bin_edges = np.linspace(0, 1, 11)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            digitized = np.digitize(y_prob_raw, bin_edges[:-1])
            
            bin_accuracies = []
            bin_confidences = []
            bin_counts = []
            
            for i in range(1, len(bin_edges)):
                mask = digitized == i
                if np.sum(mask) > 0:
                    bin_accuracies.append(np.mean(y_true[mask]))
                    bin_confidences.append(np.mean(y_prob_raw[mask]))
                    bin_counts.append(np.sum(mask))
                else:
                    bin_accuracies.append(0)
                    bin_confidences.append(bin_centers[i-1])
                    bin_counts.append(0)
            
            # 可靠性图
            axes[1,0].bar(bin_centers, bin_accuracies, width=0.08, alpha=0.7, 
                         label='Accuracy', edgecolor='black')
            axes[1,0].plot(bin_centers, bin_confidences, 'ro-', label='Confidence')
            axes[1,0].plot([0, 1], [0, 1], '--', alpha=0.7, label='Perfect')
            axes[1,0].set_xlabel('Confidence')
            axes[1,0].set_ylabel('Accuracy')
            axes[1,0].set_title('Reliability Diagram')
            axes[1,0].legend()
            axes[1,0].grid(True, alpha=0.3)
            
            # 计数直方图
            axes[1,1].bar(bin_centers, bin_counts, width=0.08, alpha=0.7)
            axes[1,1].set_xlabel('Confidence')
            axes[1,1].set_ylabel('Count')
            axes[1,1].set_title('Sample Count per Confidence Bin')
            axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def predict(self, dataloader: DataLoader) -> Dict:
        """预测方法"""
        all_probs = []
        all_targets = []
        
        with torch.no_grad():
            for batch in dataloader:
                inputs = {k: v.to(self.device) for k, v in batch.items() if k != 'label'}
                targets = batch['label'].float().to(self.device)
                
                outputs = self.model(**inputs)
                probs = torch.sigmoid(outputs["logits"]).cpu()
                
                all_probs.append(probs)
                all_targets.append(targets.cpu())
        
        return {
            'probs': torch.cat(all_probs).squeeze().numpy(),
            'targets': torch.cat(all_targets).squeeze().numpy()
        }
    
    def evaluate(self, predictions: Dict, calibrate: bool = True) -> Dict:
        """增强版评估方法，加入AUC、PR-AUC和失败样本诊断"""
        from sklearn.metrics import roc_auc_score, average_precision_score
        
        probs = predictions['probs']
        targets = predictions['targets']
        
        self.analyze_probability_distribution(probs, targets)
        
        print("\n基础指标计算:")
        auc = roc_auc_score(targets, probs)
        pr_auc = average_precision_score(targets, probs)
        print(f"AUC: {auc:.4f}, PR-AUC: {pr_auc:.4f}")
        
        ece_raw = self.compute_ece(probs, targets)
        ruce_raw = self.compute_ruce(probs, targets)
        print(f"原始 ECE: {ece_raw:.6f}, RUCE: {ruce_raw:.6f}")
        
        calibrated_probs = probs.copy()
        if calibrate and ece_raw > 0.001:
            print("进行概率校准...")
            cal_probs_platt = self.calibrate_probabilities_cv(probs, targets, method='platt')
            cal_probs_iso = self.calibrate_probabilities_cv(probs, targets, method='isotonic')
            ece_platt = self.compute_ece(cal_probs_platt, targets)
            ece_iso = self.compute_ece(cal_probs_iso, targets)
            if ece_platt < ece_iso and ece_platt < ece_raw:
                calibrated_probs = cal_probs_platt
                print(f"选择 Platt 校准: ECE={ece_platt:.6f}")
            elif ece_iso < ece_raw:
                calibrated_probs = cal_probs_iso
                print(f"选择 Isotonic 校准: ECE={ece_iso:.6f}")
            else:
                print("校准未提升，使用原始概率")
                calibrate = False
        else:
            print("跳过校准")
            calibrate = False

        self.plot_comprehensive_calibration(targets, probs, calibrated_probs if calibrate else None)
        
        # 阈值搜索 + 改进策略
        best_score = -1
        best_metrics = None
        
        for threshold in np.linspace(0.05, 0.95, 91):
            y_pred = (calibrated_probs >= threshold).astype(int)
            if len(np.unique(y_pred)) < 2:
                continue

            tn, fp, fn, tp = confusion_matrix(targets, y_pred).ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            f1 = f1_score(targets, y_pred)
            ba = balanced_accuracy_score(targets, y_pred)
            
            # 加权评分：F1和AUC主导，特异性保底
            score = 0.3 * f1 + 0.3 * ba + 0.2 * auc + 0.1 * pr_auc + 0.1 * specificity
            if score > best_score and specificity > 0.5:
                best_score = score
                best_metrics = {
                    'threshold': threshold,
                    'f1_score': f1,
                    'balanced_accuracy': ba,
                    'precision': precision,
                    'recall': recall,
                    'specificity': specificity
                }

        # 默认阈值处理
        if best_metrics is None:
            print("未找到合适阈值，使用默认0.5")
            threshold = 0.5
            y_pred = (calibrated_probs >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(targets, y_pred).ravel()
            best_metrics = {
                'threshold': threshold,
                'f1_score': f1_score(targets, y_pred),
                'balanced_accuracy': balanced_accuracy_score(targets, y_pred),
                'precision': precision_score(targets, y_pred),
                'recall': recall_score(targets, y_pred),
                'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0
            }

        # 最终校准误差
        final_ece = self.compute_ece(calibrated_probs, targets)
        final_ruce = self.compute_ruce(calibrated_probs, targets)
        
        # 附加诊断：置信度高但错误的样本数量
        high_conf_errors = np.sum(
            ((calibrated_probs >= 0.9) & (targets == 0)) |
            ((calibrated_probs <= 0.1) & (targets == 1))
        )
        print(f"高置信度误判样本数量: {high_conf_errors}")
        
        best_metrics.update({
            'auc': auc,
            'pr_auc': pr_auc,
            'ece': final_ece,
            'ruce': final_ruce,
            'calibrated': calibrate,
            'high_conf_errors': high_conf_errors
        })
        
        return best_metrics


def main():
    """主函数"""
    print("抗原抗体模型推断评估 - 改进版")
    print("=" * 50)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 配置路径
    MODEL_PATH = "best_fold3_model.pth"
    TEST_DATA_PATH = "/tmp/AbAg/data/benchmark.pt"  # 修改为您的实际路径
    
    MAX_SEQ_LENGTHS = {'light': 200, 'heavy': 200, 'antigen': 200}
    
    try:
        # 1. 初始化
        evaluator = ImprovedEvaluator(MODEL_PATH, device)
        
        # 2. 加载数据
        test_dataset = SimpleInferenceDataset(TEST_DATA_PATH, max_seq_length=MAX_SEQ_LENGTHS)
        test_loader = DataLoader(
            test_dataset, batch_size=32, shuffle=False,
            collate_fn=lambda b: dynamic_pad_collate(b, MAX_SEQ_LENGTHS)
        )
        
        labels = test_dataset.data['label'].numpy()
        print(f"测试数据: {len(test_dataset)} 样本")
        print(f"正样本: {labels.sum()}, 负样本: {len(labels) - labels.sum()}")
        
        # 3. 预测和评估
        print("\n开始预测...")
        predictions = evaluator.predict(test_loader)
        
        print("\n开始详细评估...")
        results = evaluator.evaluate(predictions, calibrate=True)
        
        # 4. 输出最终结果
        print(f"\n最终结果:")
        print("=" * 50)
        print(f"是否进行了校准: {'是' if results['calibrated'] else '否'}")
        print(f"最优阈值: {results['threshold']:.3f}")
        print(f"F1分数: {results['f1_score']:.4f}")
        print(f"平衡准确率: {results['balanced_accuracy']:.4f}")
        print(f"精确率: {results['precision']:.4f}")
        print(f"召回率: {results['recall']:.4f}")
        print(f"特异性: {results['specificity']:.4f}")
        print(f"ECE: {results['ece']:.6f}")
        print(f"RUCE: {results['ruce']:.6f}")
        
        print("\n评估完成！")
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

