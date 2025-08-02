import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report, f1_score, balanced_accuracy_score,
    precision_score, recall_score, roc_auc_score
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import StratifiedKFold
import pandas as pd
from collections import OrderedDict
import os
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# 从您的脚本导入必要的类
from TransGP import (
    EnhancedAntigenAntibodyModel, 
    getCDRPos,
    dynamic_pad_collate
)

# 设置中文字体支持（可选）
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置绘图风格
plt.style.use('default')
sns.set_palette("husl")

class SimpleInferenceDataset(Dataset):
    """简化的推断数据集（复制自您的脚本）"""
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

class ComprehensivePlotter:
    """综合性绘图类，用于生成学术论文中的各种评估图表"""
    
    def __init__(self, model_path: str, device: torch.device, save_dir: str = "./plots"):
        self.device = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # 加载模型
        self._load_model(model_path)
        
        # 设置绘图参数
        self.figure_size = (10, 8)
        self.dpi = 300
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
    def _load_model(self, model_path: str):
        """加载训练好的模型"""
        checkpoint = torch.load(model_path, map_location=self.device)
        print(f"加载模型: {model_path}")
        
        # 初始化模型架构
        cdr_light = [getCDRPos('L1'), getCDRPos('L2'), getCDRPos('L3')]
        cdr_heavy = [getCDRPos('H1'), getCDRPos('H2'), getCDRPos('H3')]
        
        self.model = EnhancedAntigenAntibodyModel(
            cdr_light, cdr_heavy, 
            num_heads=4, embed_dim=576, antigen_embed_dim=480, 
            hidden_dim=512, dropout_rate=0.1
        ).to(self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print("模型加载完成！")
    
    def predict(self, dataloader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """获取模型预测结果"""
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
        
        probs = torch.cat(all_probs).squeeze().numpy()
        targets = torch.cat(all_targets).squeeze().numpy()
        
        return probs, targets
    
    def plot_roc_curve(self, y_true: np.ndarray, y_prob: np.ndarray, save_name: str = "roc_curve"):
        """绘制ROC曲线"""
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=self.figure_size, dpi=self.dpi)
        plt.plot(fpr, tpr, color=self.colors[0], lw=3, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', alpha=0.8)
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=14, fontweight='bold')
        plt.ylabel('True Positive Rate', fontsize=14, fontweight='bold')
        plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right", fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # 标注最优阈值点
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds[optimal_idx]
        plt.plot(fpr[optimal_idx], tpr[optimal_idx], 'ro', markersize=8, 
                label=f'Optimal threshold = {optimal_threshold:.3f}')
        plt.legend(loc="lower right", fontsize=12)
        
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        plt.savefig(f"{self.save_dir}/{save_name}.pdf", bbox_inches='tight')
        plt.show()
        
        return roc_auc, optimal_threshold
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_prob: np.ndarray, 
                                  save_name: str = "precision_recall_curve"):
        """绘制精确率-召回率曲线"""
        precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        average_precision = average_precision_score(y_true, y_prob)
        baseline = np.sum(y_true) / len(y_true)
        
        plt.figure(figsize=self.figure_size, dpi=self.dpi)
        plt.plot(recall, precision, color=self.colors[1], lw=3,
                label=f'PR curve (AP = {average_precision:.4f})')
        plt.axhline(y=baseline, color='gray', linestyle='--', lw=2, alpha=0.8,
                   label=f'Random classifier (AP = {baseline:.4f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=14, fontweight='bold')
        plt.ylabel('Precision', fontsize=14, fontweight='bold')
        plt.title('Precision-Recall Curve', fontsize=16, fontweight='bold')
        plt.legend(loc="lower left", fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # 标注F1最优点
        f1_scores = 2 * recall * precision / (recall + precision + 1e-8)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
        plt.plot(recall[optimal_idx], precision[optimal_idx], 'ro', markersize=8,
                label=f'Best F1 threshold = {optimal_threshold:.3f}')
        plt.legend(loc="lower left", fontsize=12)
        
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        plt.savefig(f"{self.save_dir}/{save_name}.pdf", bbox_inches='tight')
        plt.show()
        
        return average_precision, optimal_threshold
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, 
                            threshold: float, save_name: str = "confusion_matrix"):
        """绘制混淆矩阵"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(12, 8), dpi=self.dpi)  # 增加图形大小
        ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Negative', 'Positive'],
                    yticklabels=['Negative', 'Positive'],
                    cbar_kws={'label': 'Count'})
        
        plt.xlabel('Predicted Label', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=16, fontweight='bold')
        plt.title(f'Confusion Matrix (Threshold = {threshold:.3f})', 
                fontsize=18, fontweight='bold')
        
        # 添加性能指标
        tn, fp, fn, tp = cm.ravel()
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics_text = f'Accuracy: {accuracy:.3f}\nPrecision: {precision:.3f}\n'
        metrics_text += f'Recall: {recall:.3f}\nSpecificity: {specificity:.3f}\nF1-Score: {f1:.3f}'
        
        # 调整文字位置和样式
        plt.text(2.5, 0.5, metrics_text, fontsize=14, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8),
                verticalalignment='center')
        
        # 调整布局，留出右侧空间
        plt.tight_layout(rect=[0, 0, 0.85, 1])  # 右侧留出15%空间
        plt.savefig(f"{self.save_dir}/{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        plt.savefig(f"{self.save_dir}/{save_name}.pdf", bbox_inches='tight')
        plt.show()
    
    def plot_calibration_curve(self, y_true: np.ndarray, y_prob: np.ndarray,
                             save_name: str = "calibration_curve"):
        """绘制校准曲线"""
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
        
        plt.figure(figsize=self.figure_size, dpi=self.dpi)
        plt.plot(prob_pred, prob_true, 'o-', color=self.colors[2], lw=3, 
                markersize=8, label='Model')
        plt.plot([0, 1], [0, 1], '--', color='gray', lw=2, alpha=0.8, 
                label='Perfect calibration')
        
        plt.xlabel('Mean Predicted Probability', fontsize=14, fontweight='bold')
        plt.ylabel('Fraction of Positives', fontsize=14, fontweight='bold')
        plt.title('Calibration Curve', fontsize=16, fontweight='bold')
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # 计算校准误差
        ece = np.mean(np.abs(prob_true - prob_pred))
        plt.text(0.05, 0.95, f'ECE = {ece:.4f}', fontsize=12, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8),
                transform=plt.gca().transAxes)
        
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        plt.savefig(f"{self.save_dir}/{save_name}.pdf", bbox_inches='tight')
        plt.show()
    
    def plot_probability_distribution(self, y_true: np.ndarray, y_prob: np.ndarray,
                                    save_name: str = "probability_distribution"):
        """绘制预测概率分布"""
        pos_probs = y_prob[y_true == 1]
        neg_probs = y_prob[y_true == 0]
        
        plt.figure(figsize=self.figure_size, dpi=self.dpi)
        
        # 绘制直方图
        plt.hist(neg_probs, bins=30, alpha=0.7, label=f'Negative (n={len(neg_probs)})', 
                color=self.colors[3], density=True, edgecolor='black', linewidth=0.5)
        plt.hist(pos_probs, bins=30, alpha=0.7, label=f'Positive (n={len(pos_probs)})', 
                color=self.colors[4], density=True, edgecolor='black', linewidth=0.5)
        
        # 添加均值线
        plt.axvline(neg_probs.mean(), color=self.colors[3], linestyle='--', linewidth=2,
                   label=f'Negative mean = {neg_probs.mean():.3f}')
        plt.axvline(pos_probs.mean(), color=self.colors[4], linestyle='--', linewidth=2,
                   label=f'Positive mean = {pos_probs.mean():.3f}')
        
        plt.xlabel('Predicted Probability', fontsize=14, fontweight='bold')
        plt.ylabel('Density', fontsize=14, fontweight='bold')
        plt.title('Distribution of Predicted Probabilities', fontsize=16, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        plt.savefig(f"{self.save_dir}/{save_name}.pdf", bbox_inches='tight')
        plt.show()
    
    def plot_threshold_analysis(self, y_true: np.ndarray, y_prob: np.ndarray,
                              save_name: str = "threshold_analysis"):
        """绘制阈值分析图"""
        thresholds = np.linspace(0.01, 0.99, 99)
        
        precisions = []
        recalls = []
        f1_scores = []
        specificities = []
        accuracies = []
        
        for threshold in thresholds:
            y_pred = (y_prob >= threshold).astype(int)
            
            if len(np.unique(y_pred)) < 2:
                precisions.append(0)
                recalls.append(0)
                f1_scores.append(0)
                specificities.append(0)
                accuracies.append(0)
                continue
            
            cm = confusion_matrix(y_true, y_pred)
            tn, fp, fn, tp = cm.ravel()
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            accuracy = (tp + tn) / (tp + tn + fp + fn)
            
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
            specificities.append(specificity)
            accuracies.append(accuracy)
        
        plt.figure(figsize=(12, 8), dpi=self.dpi)
        
        plt.plot(thresholds, precisions, label='Precision', color=self.colors[0], lw=2)
        plt.plot(thresholds, recalls, label='Recall', color=self.colors[1], lw=2)
        plt.plot(thresholds, f1_scores, label='F1-Score', color=self.colors[2], lw=2)
        plt.plot(thresholds, specificities, label='Specificity', color=self.colors[3], lw=2)
        plt.plot(thresholds, accuracies, label='Accuracy', color=self.colors[4], lw=2)
        
        # 标注最佳F1阈值
        best_f1_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_f1_idx]
        plt.axvline(best_threshold, color='red', linestyle='--', alpha=0.7,
                   label=f'Best F1 threshold = {best_threshold:.3f}')
        
        plt.xlabel('Threshold', fontsize=14, fontweight='bold')
        plt.ylabel('Score', fontsize=14, fontweight='bold')
        plt.title('Performance Metrics vs Threshold', fontsize=16, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.xlim([0, 1])
        plt.ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        plt.savefig(f"{self.save_dir}/{save_name}.pdf", bbox_inches='tight')
        plt.show()
        
        return best_threshold
    
    def plot_cross_validation_results(self, cv_results: Dict, save_name: str = "cv_results"):
        """绘制交叉验证结果（如果有的话）"""
        if not cv_results:
            print("没有交叉验证结果可绘制")
            return
        
        metrics = ['auc', 'f1_score', 'precision', 'recall', 'specificity']
        metric_names = ['AUC', 'F1-Score', 'Precision', 'Recall', 'Specificity']
        
        fig, axes = plt.subplots(1, len(metrics), figsize=(20, 4), dpi=self.dpi)
        
        for i, (metric, name) in enumerate(zip(metrics, metric_names)):
            if metric in cv_results:
                values = cv_results[metric]
                axes[i].boxplot(values, patch_artist=True, 
                              boxprops=dict(facecolor=self.colors[i % len(self.colors)]))
                axes[i].set_title(f'{name}\nMean: {np.mean(values):.3f} ± {np.std(values):.3f}')
                axes[i].set_ylabel('Score')
                axes[i].grid(True, alpha=0.3)
        
        plt.suptitle('Cross-Validation Results', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/{save_name}.png", dpi=self.dpi, bbox_inches='tight')
        plt.savefig(f"{self.save_dir}/{save_name}.pdf", bbox_inches='tight')
        plt.show()
    
    def create_comprehensive_report(self, y_true: np.ndarray, y_prob: np.ndarray, 
                                  model_name: str = "Enhanced Antigen-Antibody Model"):
        """生成综合性评估报告和所有图表"""
        print(f"正在为 {model_name} 生成综合评估报告...")
        print("=" * 60)
        
        # 1. ROC曲线
        print("1. 绘制ROC曲线...")
        roc_auc, roc_threshold = self.plot_roc_curve(y_true, y_prob)
        
        # 2. PR曲线
        print("2. 绘制精确率-召回率曲线...")
        pr_auc, pr_threshold = self.plot_precision_recall_curve(y_true, y_prob)
        
        # 3. 阈值分析
        print("3. 进行阈值分析...")
        best_threshold = self.plot_threshold_analysis(y_true, y_prob)
        
        # 4. 混淆矩阵（使用最佳阈值）
        print("4. 绘制混淆矩阵...")
        y_pred_best = (y_prob >= best_threshold).astype(int)
        self.plot_confusion_matrix(y_true, y_pred_best, best_threshold)
        
        # 5. 校准曲线
        print("5. 绘制校准曲线...")
        self.plot_calibration_curve(y_true, y_prob)
        
        # 6. 概率分布
        print("6. 绘制概率分布...")
        self.plot_probability_distribution(y_true, y_prob)
        
        # 7. 生成性能摘要
        print("7. 生成性能摘要...")
        self._generate_performance_summary(y_true, y_prob, best_threshold, 
                                         roc_auc, pr_auc, model_name)
        
        print(f"\n所有图表已保存到: {self.save_dir}")
        print("报告生成完成！")
    
    def _generate_performance_summary(self, y_true: np.ndarray, y_prob: np.ndarray, 
                                    threshold: float, roc_auc: float, pr_auc: float,
                                    model_name: str):
        """生成性能摘要表格"""
        y_pred = (y_prob >= threshold).astype(int)
        
        # 计算所有指标
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        metrics = {
            'Model': model_name,
            'Threshold': f'{threshold:.3f}',
            'AUC-ROC': f'{roc_auc:.4f}',
            'AUC-PR': f'{pr_auc:.4f}',
            'Accuracy': f'{(tp + tn) / (tp + tn + fp + fn):.4f}',
            'Precision': f'{tp / (tp + fp) if (tp + fp) > 0 else 0:.4f}',
            'Recall': f'{tp / (tp + fn) if (tp + fn) > 0 else 0:.4f}',
            'Specificity': f'{tn / (tn + fp) if (tn + fp) > 0 else 0:.4f}',
            'F1-Score': f'{f1_score(y_true, y_pred):.4f}',
            'Balanced Accuracy': f'{balanced_accuracy_score(y_true, y_pred):.4f}',
            'True Positives': str(tp),
            'True Negatives': str(tn),
            'False Positives': str(fp),
            'False Negatives': str(fn)
        }
        
        # 保存为CSV
        df = pd.DataFrame([metrics])
        df.to_csv(f"{self.save_dir}/performance_summary.csv", index=False)
        
        # 打印摘要
        print("\n性能摘要:")
        print("-" * 40)
        for key, value in metrics.items():
            print(f"{key:18}: {value}")


def main():
    """主函数"""
    print("抗原抗体模型可视化评估")
    print("=" * 50)
    
    # 设置设备和路径
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    MODEL_PATH = "best_fold3_model.pth"
    TEST_DATA_PATH = "/tmp/AbAg/data/skempi.pt"  # 修改为您的实际路径
    SAVE_DIR = "./evaluationskempi_plots"
    
    MAX_SEQ_LENGTHS = {'light': 200, 'heavy': 200, 'antigen': 200}
    
    try:
        # 1. 初始化绘图器
        plotter = ComprehensivePlotter(MODEL_PATH, device, SAVE_DIR)
        
        # 2. 加载测试数据
        print("\n加载测试数据...")
        test_dataset = SimpleInferenceDataset(TEST_DATA_PATH, max_seq_length=MAX_SEQ_LENGTHS)
        test_loader = DataLoader(
            test_dataset, batch_size=32, shuffle=False,
            collate_fn=lambda b: dynamic_pad_collate(b, MAX_SEQ_LENGTHS)
        )
        
        labels = test_dataset.data['label'].numpy()
        print(f"测试数据: {len(test_dataset)} 样本")
        print(f"正样本: {labels.sum()}, 负样本: {len(labels) - labels.sum()}")
        
        # 3. 获取预测结果
        print("\n获取模型预测...")
        y_prob, y_true = plotter.predict(test_loader)
        
        # 4. 生成所有图表和报告
        print("\n开始生成可视化报告...")
        plotter.create_comprehensive_report(y_true, y_prob, "Enhanced Antigen-Antibody Model")
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()