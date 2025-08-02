import torch
import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)
from sklearn.calibration import calibration_curve
import os

# 加载模型结构（需要与训练脚本中的定义一致）
class VanillaRFFLayer(torch.nn.Module):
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

        self.W = torch.nn.Parameter(torch.randn(in_features, RFFs) * 0.1)
        self.b = torch.nn.Parameter(torch.randn(RFFs) * 0.1)
        self.coeffs = torch.nn.Parameter(torch.randn(RFFs, out_targets) * 0.1)

        self.register_buffer("precision_matrix", torch.eye(RFFs) * self.ridge_penalty)

    def forward(self, x, update_precision=False, get_var=False):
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

class ProteinInteractionNet(torch.nn.Module):
    def __init__(self, hid_dim, dropout, gp_layer, device):
        super().__init__()
        self.heavy_encoder = torch.nn.Sequential(
            torch.nn.Linear(576, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(256, 128)
        )
        
        self.light_encoder = torch.nn.Sequential(
            torch.nn.Linear(576, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(256, 128)
        )
        
        self.antigen_encoder = torch.nn.Sequential(
            torch.nn.Linear(480, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(256, 128)
        )
        
        self.attention = torch.nn.Sequential(
            torch.nn.Linear(128, 64),
            torch.nn.Tanh(),
            torch.nn.Linear(64, 1),
            torch.nn.Softmax(dim=1)
        )
        
        self.fc1 = torch.nn.Linear(128*3, hid_dim)
        self.fc2 = torch.nn.Linear(hid_dim, hid_dim)
        self.relu = torch.nn.ReLU()
        self.dropout = torch.nn.Dropout(dropout)
        self.gp = gp_layer
        self.device = device

    def encode_sequence(self, x, encoder):
        batch_size, seq_len, features = x.shape
        x = x.reshape(-1, features)
        x = encoder(x)
        x = x.reshape(batch_size, seq_len, -1)
        attn_weights = self.attention(x)
        x = torch.sum(x * attn_weights, dim=1)
        return x

    def forward(self, heavy, light, antigen, last_epoch=False, train=False):
        heavy_encoded = self.encode_sequence(heavy, self.heavy_encoder)
        light_encoded = self.encode_sequence(light, self.light_encoder)
        antigen_encoded = self.encode_sequence(antigen, self.antigen_encoder)
        
        x = torch.cat([heavy_encoded, light_encoded, antigen_encoded], dim=1)
        x = self.dropout(self.relu(self.fc1(x)))
        out = self.dropout(self.relu(self.fc2(x)))
        
        if train:
            return self.gp(out, update_precision=last_epoch)
        else:
            if last_epoch:
                return self.gp(out, update_precision=False, get_var=True)
            else:
                return self.gp(out, update_precision=False, get_var=False)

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

def compute_ece(probs, labels, n_bins=10):
    prob_true, prob_pred = calibration_curve(labels, probs, n_bins=n_bins)
    bin_size = 1.0 / n_bins
    return np.sum(np.abs(prob_true - prob_pred) * bin_size)

def compute_ruce(probs, labels, n_bins=10):
    prob_true, prob_pred = calibration_curve(labels, probs, n_bins=n_bins)
    return np.sum((prob_true - prob_pred) ** 2) / n_bins

def load_model(model_path, config, device):
    # 初始化GP层
    gp_conf = config['model']['gp_layer']
    gp_layer = VanillaRFFLayer(
        in_features=config['model']['hid_dim'],
        RFFs=gp_conf['rffs'],
        out_targets=gp_conf['out_targets'],
        gp_cov_momentum=gp_conf['gp_cov_momentum'],
        gp_ridge_penalty=gp_conf['gp_ridge_penalty'],
        likelihood=gp_conf['likelihood_function'],
        random_seed=config['other']['random_seed']
    ).to(device)

    # 初始化主模型
    model = ProteinInteractionNet(
        hid_dim=config['model']['hid_dim'],
        dropout=config['model']['dropout'],
        gp_layer=gp_layer,
        device=device
    ).to(device)

    # 加载模型权重
    model.load_state_dict(torch.load(model_path))
    model.eval()
    return model

def evaluate(model, data_loader, device):
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for heavy, light, antigen, labels in data_loader:  # 直接解包数据
            heavy, light, antigen, labels = (
                heavy.to(device),
                light.to(device),
                antigen.to(device),
                labels.to(device))
            
            # 修改调用方式，直接传递三个输入张量
            result = model(heavy, light, antigen, last_epoch=True, train=False)
            
            # 根据模型返回结果处理
            if isinstance(result, tuple):
                logit, var = result
                probs = torch.sigmoid(logit.squeeze()).cpu().numpy()
            else:
                probs = torch.sigmoid(result.squeeze()).cpu().numpy()
            
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs)
    
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    all_preds = (all_probs >= 0.5).astype(int)
    
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    return metrics, all_labels, all_preds, all_probs

def main():
    # 配置参数（必须与训练时一致）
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
        'other': {
            'random_seed': 42
        }
    }
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载最佳模型
    model_path = "TUNA_best_fold1.pt"  # 修改为你实际保存的最佳模型路径
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    model = load_model(model_path, config, device)
    print(f"✅ Successfully loaded model from {model_path}")
    
    # 加载新数据集
    data_path = "/tmp/AbAg/data/skempi.pt"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    test_data = torch.load(data_path)
    print(f"✅ Successfully loaded test data from {data_path}")
    print(f"Test data size: {test_data['label'].shape[0]}")
    
    # 创建数据加载器（确保数据顺序正确）
    test_dataset = torch.utils.data.TensorDataset(
        test_data['heavy'],
        test_data['light'], 
        test_data['antigen'],
        test_data['label']
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False
    )
    
    # 进行评估
    metrics, labels, preds, probs = evaluate(model, test_loader, device)
    
    # 打印评估结果
    print("\n📊 Evaluation Results:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    
    # 保存预测结果
    results = {
        'labels': labels,
        'predictions': preds,
        'probabilities': probs,
        'metrics': metrics
    }
    torch.save(results, "inference_results.pt")
    print("\n💾 Saved inference results to inference_results.pt")

if __name__ == "__main__":
    main()