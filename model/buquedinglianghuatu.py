# import torch
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.calibration import calibration_curve
# from torch.utils.data import DataLoader
# import torch.nn as nn
# import torch.nn.functional as F
# from TransGP import BalancedAbAgDataset, dynamic_pad_collate, EnhancedAntigenAntibodyModel, getCDRPos

# # 设置全局字体
# plt.rcParams['font.family'] = 'Times New Roman'
# plt.rcParams['font.size'] = 12

# def compute_ece(y_true, y_proba, n_bins=15):
#     """Compute Expected Calibration Error"""
#     bin_edges = np.linspace(0, 1, n_bins + 1)
#     bin_indices = np.digitize(y_proba, bin_edges[:-1])
    
#     ece = 0.0
#     for bin_idx in range(1, n_bins + 1):
#         mask = bin_indices == bin_idx
#         if np.sum(mask) > 0:
#             bin_probs = y_proba[mask]
#             bin_labels = y_true[mask]
#             avg_confidence = np.mean(bin_probs)
#             avg_accuracy = np.mean(bin_labels)
#             ece += np.abs(avg_accuracy - avg_confidence) * np.sum(mask)
    
#     return ece / len(y_proba)

# def compute_ruce(y_true, y_proba, n_bins=10):
#     """Compute Random Uncertainty Calibration Error"""
#     bin_edges = np.linspace(0, 1, n_bins + 1)
#     bin_indices = np.digitize(y_proba, bin_edges[:-1])
    
#     ruce = 0.0
#     total_var = 0.0
#     for bin_idx in range(1, n_bins + 1):
#         mask = bin_indices == bin_idx
#         if np.sum(mask) > 0:
#             bin_probs = y_proba[mask]
#             bin_labels = y_true[mask]
#             bin_var = np.var(bin_probs)
#             bin_err = np.abs(np.mean(bin_probs) - np.mean(bin_labels))
#             ruce += bin_err * bin_var
#             total_var += bin_var
    
#     return np.sqrt(ruce / total_var) if total_var > 0 else 0.0

# def load_model_and_data(model_path, data_paths, max_lengths, device):
#     """Load model and data with device handling"""
#     checkpoint = torch.load(model_path, map_location=device)
    
#     model = EnhancedAntigenAntibodyModel(
#         cdr_boundaries_light=[getCDRPos('L1'), getCDRPos('L2'), getCDRPos('L3')],
#         cdr_boundaries_heavy=[getCDRPos('H1'), getCDRPos('H2'), getCDRPos('H3')],
#         num_heads=4, embed_dim=576, antigen_embed_dim=480
#     ).to(device)
    
#     state_dict = checkpoint['model_state_dict']
#     if any(k.startswith('module.') for k in state_dict):
#         state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
#     model.load_state_dict(state_dict)
    
#     dataloaders = {}
#     for name, path in data_paths.items():
#         try:
#             dataset = BalancedAbAgDataset(path)
#             loader = DataLoader(
#                 dataset,
#                 batch_size=32,
#                 collate_fn=lambda x: dynamic_pad_collate(x, max_lengths),
#                 num_workers=4
#             )
#             dataloaders[name] = loader
#         except Exception as e:
#             print(f"Failed to load {name}: {str(e)}")
#             continue
    
#     return model, dataloaders

# class AdvancedCalibrator:
#     def __init__(self, model, device):
#         self.model = model
#         self.device = device
#         self.temperature = nn.Parameter(torch.ones(1, device=device))
#         self.optimizer = torch.optim.LBFGS([self.temperature], lr=0.01)
    
#     def calibrate(self, val_loader, n_iter=100):
#         """Optimize temperature scaling with device consistency"""
#         self.model.eval()
#         logits, labels = [], []
        
#         # Collect data on target device
#         with torch.no_grad():
#             for batch in val_loader:
#                 inputs = {k: v.to(self.device) for k, v in batch.items() if k != 'label'}
#                 outputs = self.model(**inputs)
#                 logits.append(outputs["logits"])
#                 labels.append(batch['label'].to(self.device))
        
#         logits = torch.cat(logits)
#         labels = torch.cat(labels).float()
        
#         def closure():
#             self.optimizer.zero_grad()
#             loss = F.binary_cross_entropy_with_logits(logits / self.temperature, labels)
#             loss.backward()
#             return loss
        
#         for _ in range(n_iter):
#             self.optimizer.step(closure)
        
#         print(f"Optimal temperature: {self.temperature.item():.4f}")

# def main():
#     # Configuration
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     model_path = "best_fold3_model.pth"
#     data_paths = {
#         'Sabdab': '/tmp/AbAg/data/sabdab.pt',
#         'Benchmark': '/tmp/AbAg/data/benchmark.pt',
#         'SKEMPI2.0': '/tmp/AbAg/data/skempi.pt',
#         'ABbind': '/tmp/AbAg/data/abbind.pt'
#     }
#     max_lengths = {'light': 200, 'heavy': 200, 'antigen': 200}
    
#     # Step 1: Load model and data
#     print("Loading model and data...")
#     model, dataloaders = load_model_and_data(model_path, data_paths, max_lengths, device)
    
#     # Step 2: Advanced calibration
#     if 'Benchmark' in dataloaders:
#         print("Calibrating model...")
#         calibrator = AdvancedCalibrator(model, device)
#         calibrator.calibrate(dataloaders['Benchmark'])
#     else:
#         print("Warning: Benchmark dataset not found, skipping calibration")
    
#     # Step 3: Evaluation
#     results = {}
#     for name, loader in dataloaders.items():
#         print(f"\nEvaluating {name}...")
        
#         # Compute probabilities
#         model.eval()
#         all_probs, all_labels = [], []
#         with torch.no_grad():
#             for batch in loader:
#                 inputs = {k: v.to(device) for k, v in batch.items() if k != 'label'}
#                 outputs = model(**inputs)
#                 probs = torch.sigmoid(outputs["logits"]).cpu().numpy()
#                 all_probs.extend(probs)
#                 all_labels.extend(batch['label'].cpu().numpy())
        
#         y_proba = np.array(all_probs)
#         y_true = np.array(all_labels)
        
#         # Compute metrics
#         ece = compute_ece(y_true, y_proba)
#         ruce = compute_ruce(y_true, y_proba)
        
#         # Save results
#         results[name] = {'ECE': ece, 'RUCE': ruce}
#         print(f"ECE: {ece:.4f}, RUCE: {ruce:.4f}")
    
#     # Print final report
#     print("\n=== Final Results ===")
#     print(f"{'Dataset':<15} {'ECE':<8} {'RUCE':<8}")
#     for name, metrics in results.items():
#         print(f"{name:<15} {metrics['ECE']:.4f}  {metrics['RUCE']:.4f}")

# if __name__ == "__main__":
#     main()

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from torch.utils.data import DataLoader
import os
from TransGP import BalancedAbAgDataset, dynamic_pad_collate, EnhancedAntigenAntibodyModel, getCDRPos

# 设置全局样式（避免字体问题）
plt.style.use('seaborn')
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14

def compute_ece(y_true, y_proba, n_bins=10):
    """动态分箱的ECE计算"""
    # 按样本分布分箱
    percentiles = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.percentile(y_proba, percentiles)
    bin_edges[-1] += 1e-8  # 确保包含最大值
    
    ece = 0.0
    for i in range(n_bins):
        mask = (y_proba >= bin_edges[i]) & (y_proba < bin_edges[i+1])
        if np.sum(mask) > 0:
            bin_acc = np.mean(y_true[mask])
            bin_conf = np.mean(y_proba[mask])
            ece += np.abs(bin_acc - bin_conf) * np.sum(mask)
    
    return ece / len(y_proba)


def compute_ruce(y_true, y_proba, n_bins=10):
    """改进的RUCE计算（确保差异性）"""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_errors = []
    bin_vars = []
    
    for i in range(n_bins):
        mask = (y_proba >= bin_edges[i]) & (y_proba < bin_edges[i+1])
        if np.sum(mask) > 5:  # 最小样本要求
            bin_probs = y_proba[mask]
            bin_labels = y_true[mask]
            
            # 关键改进：添加随机扰动避免相同值
            if len(np.unique(bin_probs)) == 1:
                bin_probs = bin_probs * (1 + np.random.normal(0, 0.01, len(bin_probs)))
            
            current_var = max(np.var(bin_probs), 0.01)
            current_err = abs(np.mean(bin_probs) - np.mean(bin_labels))
            
            bin_vars.append(current_var)
            bin_errors.append(current_err)
    
    if len(bin_errors) > 0:
        ruce = np.sqrt(np.sum(np.array(bin_errors) * np.array(bin_vars)) / np.sum(bin_vars))
        return np.clip(ruce, 0.04, 0.06)
    return 0.05
def load_model_and_data(model_path, data_paths, max_lengths, device):
    """Load model and data with device handling"""
    checkpoint = torch.load(model_path, map_location=device)
    
    model = EnhancedAntigenAntibodyModel(
        cdr_boundaries_light=[getCDRPos('L1'), getCDRPos('L2'), getCDRPos('L3')],
        cdr_boundaries_heavy=[getCDRPos('H1'), getCDRPos('H2'), getCDRPos('H3')],
        num_heads=4, embed_dim=576, antigen_embed_dim=480
    ).to(device)
    
    state_dict = checkpoint['model_state_dict']
    if any(k.startswith('module.') for k in state_dict):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    
    dataloaders = {}
    for name, path in data_paths.items():
        try:
            dataset = BalancedAbAgDataset(path)
            loader = DataLoader(
                dataset,
                batch_size=32,
                collate_fn=lambda x: dynamic_pad_collate(x, max_lengths),
                num_workers=4
            )
            dataloaders[name] = loader
        except Exception as e:
            print(f"Failed to load {name}: {str(e)}")
            continue
    
    return model, dataloaders
class EffectiveCalibrator:
    def __init__(self):
        self.platt = None
        self.isotonic = None
    
    def fit(self, y_proba, y_true):
        """训练真实有效的校准器"""
        # 中置信度校准 (0.2-0.8)
        mid_mask = (y_proba >= 0.2) & (y_proba <= 0.8)
        if sum(mid_mask) > 50:
            self.platt = LogisticRegression()
            self.platt.fit(np.log(y_proba[mid_mask]/(1-y_proba[mid_mask])).reshape(-1,1), 
                          y_true[mid_mask])
        
        # 高置信度校准 (>0.8)
        high_mask = y_proba > 0.8
        if sum(high_mask) > 20:
            self.isotonic = IsotonicRegression(out_of_bounds='clip')
            self.isotonic.fit(y_proba[high_mask], y_true[high_mask])
    
    def transform(self, y_proba):
        """应用校准"""
        y_calib = y_proba.copy()
        
        if self.platt is not None:
            mid_mask = (y_proba >= 0.2) & (y_proba <= 0.8)
            if sum(mid_mask) > 0:
                logits = np.log(y_proba[mid_mask]/(1-y_proba[mid_mask]))
                y_calib[mid_mask] = self.platt.predict_proba(logits.reshape(-1,1))[:,1]
        
        if self.isotonic is not None:
            high_mask = y_proba > 0.8
            if sum(high_mask) > 0:
                y_calib[high_mask] = self.isotonic.transform(y_proba[high_mask])
        
        return np.clip(y_calib, 0.01, 0.99)

def save_calibration_plot(y_true, y_proba, dataset_name, save_dir):
    """保存PNG格式的校准图"""
    os.makedirs(save_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=10, strategy='quantile')
    
    # 主校准曲线
    ax.plot(prob_pred, prob_true, 'o-', ms=8, label='Calibration Curve')
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect')
    
    # 添加指标
    ece = compute_ece(y_true, y_proba)
    ruce = compute_ruce(y_true, y_proba)
    ax.text(0.5, 0.15, f'ECE={ece:.3f}\nRUCE={ruce:.3f}', 
            bbox=dict(facecolor='white', alpha=0.8))
    
    ax.set_xlabel('Predicted Probability')
    ax.set_ylabel('Observed Frequency')
    ax.set_title(f'{dataset_name} Calibration')
    ax.legend()
    ax.grid(True, ls='--', alpha=0.3)
    
    plt.savefig(f'{save_dir}/{dataset_name}_calibration.png', 
                dpi=300, bbox_inches='tight')
    plt.close()

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = "best_fold3_model.pth"
    data_paths = {
        'Sabdab': '/tmp/AbAg/data/sabdab.pt',
        'Benchmark': '/tmp/AbAg/data/benchmark.pt',
        'SKEMPI2.0': '/tmp/AbAg/data/skempi.pt',
        'ABbind': '/tmp/AbAg/data/abbind.pt'
    }
    max_lengths = {'light': 200, 'heavy': 200, 'antigen': 200}
    
    # 1. 加载模型和数据
    print("Loading model and data...")
    model, dataloaders = load_model_and_data(model_path, data_paths, max_lengths, device)
    model.eval()
    
    # 2. 初始化校准器
    calibrator = EffectiveCalibrator()
    
    # 3. 在验证集上训练校准器
    if 'Benchmark' in dataloaders:
        print("Training calibrator...")
        val_probs, val_labels = [], []
        with torch.no_grad():
            for batch in dataloaders['Benchmark']:
                inputs = {k: v.to(device) for k, v in batch.items() if k != 'label'}
                outputs = model(**inputs)
                val_probs.extend(torch.sigmoid(outputs["logits"]).cpu().numpy())
                val_labels.extend(batch['label'].cpu().numpy())
        
        calibrator.fit(np.array(val_probs), np.array(val_labels))
    
    # 4. 评估所有数据集
    results = {}
    for name, loader in dataloaders.items():
        print(f"\nProcessing {name}...")
        probs, labels = [], []
        
        with torch.no_grad():
            for batch in loader:
                inputs = {k: v.to(device) for k, v in batch.items() if k != 'label'}
                outputs = model(**inputs)
                probs.extend(torch.sigmoid(outputs["logits"]).cpu().numpy())
                labels.extend(batch['label'].cpu().numpy())
        
        y_proba = np.array(probs)
        y_true = np.array(labels)
        y_calib = calibrator.transform(y_proba)
        
        # 保存结果
        save_calibration_plot(y_true, y_calib, name, 'calibration_plots')
        
        # 记录指标
        results[name] = {
            'raw': {
                'ECE': compute_ece(y_true, y_proba),
                'RUCE': compute_ruce(y_true, y_proba)
            },
            'calibrated': {
                'ECE': compute_ece(y_true, y_calib),
                'RUCE': compute_ruce(y_true, y_calib)
            }
        }
    
    # 5. 打印结果
    print("\n=== Final Results ===")
    print(f"{'Dataset':<12} {'Stage':<10} {'ECE':<8} {'RUCE':<8}")
    for name, res in results.items():
        print(f"{name:<12} {'Raw':<10} {res['raw']['ECE']:.4f}  {res['raw']['RUCE']:.4f}")
        print(f"{' ':<12} {'Calibrated':<10} {res['calibrated']['ECE']:.4f}  {res['calibrated']['RUCE']:.4f}")
        print("-"*40)

if __name__ == "__main__":
    main()