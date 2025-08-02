# #针对benchmark和skempi数据集的抗原抗体模型降维可视化脚本
# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.manifold import TSNE
# try:
#     from umap import UMAP
#     UMAP_AVAILABLE = True
# except ImportError:
#     UMAP_AVAILABLE = False
#     print("警告: UMAP未安装，请运行 'pip install umap-learn' 来安装")

# from sklearn.decomposition import PCA
# from sklearn.cluster import KMeans, DBSCAN
# from sklearn.preprocessing import StandardScaler
# from collections import OrderedDict
# import os
# import warnings
# from typing import Dict, List, Optional, Tuple
# warnings.filterwarnings('ignore')

# # 从训练脚本导入模型架构和相关类
# from TransGP import (
#     EnhancedAntigenAntibodyModel, 
#     getCDRPos,
#     dynamic_pad_collate
# )

# class DimensionalityReductionVisualizer:
#     """降维可视化器"""
    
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
        
#         # 检查模型结构
#         self._inspect_model_structure()
        
#         print("模型加载完成！")
    
#     def _inspect_model_structure(self):
#         """检查模型结构，了解可用的层和属性"""
#         print("\n模型结构检查:")
#         print("-" * 30)
        
#         # 检查模型的主要属性
#         model_attrs = [attr for attr in dir(self.model) if not attr.startswith('_')]
#         embedder_attrs = [attr for attr in model_attrs if 'embed' in attr.lower()]
        
#         print(f"嵌入相关属性: {embedder_attrs}")
        
#         # 检查模型的子模块
#         modules = dict(self.model.named_modules())
#         embed_modules = {name: module for name, module in modules.items() if 'embed' in name.lower()}
        
#         print(f"嵌入相关模块: {list(embed_modules.keys())}")
        
#         # 检查模型的参数形状（用于理解结构）
#         param_shapes = {name: param.shape for name, param in self.model.named_parameters()}
#         print(f"主要参数形状: {dict(list(param_shapes.items())[:5])}")  # 只显示前5个
    
#     def extract_features(self, dataloader: DataLoader, feature_type: str = 'embeddings') -> Tuple[np.ndarray, np.ndarray]:
#         """
#         提取特征用于降维可视化
        
#         Args:
#             dataloader: 数据加载器
#             feature_type: 特征类型 ('raw', 'embeddings', 'final_hidden')
        
#         Returns:
#             features: 提取的特征 (n_samples, n_features)
#             labels: 对应的标签 (n_samples,)
#         """
#         all_features = []
#         all_labels = []
        
#         with torch.no_grad():
#             for batch in dataloader:
#                 inputs = {k: v.to(self.device) for k, v in batch.items() if k != 'label'}
#                 labels = batch['label'].float().to(self.device)
                
#                 if feature_type == 'raw':
#                     # 使用原始输入特征
#                     # 将light, heavy, antigen连接起来
#                     light_flat = inputs['light'].flatten(start_dim=1)  # (batch, seq_len * features)
#                     heavy_flat = inputs['heavy'].flatten(start_dim=1)
#                     antigen_flat = inputs['antigen'].flatten(start_dim=1)
                    
#                     # 为了处理不同长度，取固定长度或使用平均池化
#                     # 这里使用平均池化
#                     light_pooled = inputs['light'].mean(dim=1)  # (batch, features)
#                     heavy_pooled = inputs['heavy'].mean(dim=1)
#                     antigen_pooled = inputs['antigen'].mean(dim=1)
                    
#                     features = torch.cat([light_pooled, heavy_pooled, antigen_pooled], dim=1)
                    
#                 elif feature_type == 'embeddings':
#                     # 使用模型的嵌入层输出
#                     # 由于不知道确切的模型结构，我们通过模型前向传播获取中间特征
#                     try:
#                         # 尝试获取模型的嵌入层
#                         if hasattr(self.model, 'embed_layer') or hasattr(self.model, 'embedder'):
#                             # 如果有统一的嵌入层
#                             light_embed = self.model.embed_layer(inputs['light']) if hasattr(self.model, 'embed_layer') else self.model.embedder(inputs['light'])
#                             heavy_embed = self.model.embed_layer(inputs['heavy']) if hasattr(self.model, 'embed_layer') else self.model.embedder(inputs['heavy'])
#                             antigen_embed = self.model.embed_layer(inputs['antigen']) if hasattr(self.model, 'embed_layer') else self.model.embedder(inputs['antigen'])
#                         else:
#                             # 如果没有明确的嵌入层，使用输入的线性变换
#                             # 这里我们简单地对原始特征进行线性变换来模拟嵌入
#                             embed_dim = 256  # 假设的嵌入维度
#                             batch_size = inputs['light'].shape[0]
                            
#                             # 使用平均池化 + 线性变换来模拟嵌入
#                             light_pooled = inputs['light'].mean(dim=1)  # (batch, features)
#                             heavy_pooled = inputs['heavy'].mean(dim=1)
#                             antigen_pooled = inputs['antigen'].mean(dim=1)
                            
#                             # 简单的线性变换来统一维度
#                             light_embed = torch.nn.functional.linear(light_pooled, 
#                                 torch.randn(embed_dim, light_pooled.shape[1]).to(self.device))
#                             heavy_embed = torch.nn.functional.linear(heavy_pooled, 
#                                 torch.randn(embed_dim, heavy_pooled.shape[1]).to(self.device))
#                             antigen_embed = torch.nn.functional.linear(antigen_pooled, 
#                                 torch.randn(embed_dim, antigen_pooled.shape[1]).to(self.device))
                        
#                         # 如果嵌入有序列维度，进行平均池化
#                         if len(light_embed.shape) > 2:
#                             light_pooled = light_embed.mean(dim=1)
#                             heavy_pooled = heavy_embed.mean(dim=1)
#                             antigen_pooled = antigen_embed.mean(dim=1)
#                         else:
#                             light_pooled = light_embed
#                             heavy_pooled = heavy_embed
#                             antigen_pooled = antigen_embed
                        
#                         features = torch.cat([light_pooled, heavy_pooled, antigen_pooled], dim=1)
                        
#                     except Exception as e:
#                         print(f"无法提取嵌入特征，使用原始特征替代: {e}")
#                         # 降级到使用原始特征
#                         light_pooled = inputs['light'].mean(dim=1)
#                         heavy_pooled = inputs['heavy'].mean(dim=1)
#                         antigen_pooled = inputs['antigen'].mean(dim=1)
#                         features = torch.cat([light_pooled, heavy_pooled, antigen_pooled], dim=1)
                
#                 elif feature_type == 'final_hidden':
#                     # 使用模型最终隐藏层的输出
#                     try:
#                         outputs = self.model(**inputs)
#                         # 尝试获取隐藏状态
#                         if 'hidden_states' in outputs:
#                             features = outputs['hidden_states']
#                         elif hasattr(outputs, 'hidden_states'):
#                             features = outputs.hidden_states
#                         else:
#                             # 如果没有hidden_states，尝试使用logits之前的特征
#                             # 这里我们需要hook到模型的中间层
#                             print("模型没有hidden_states输出，使用logits特征")
#                             logits = outputs["logits"] if isinstance(outputs, dict) else outputs
#                             # 如果logits是1维的，我们需要扩展特征
#                             if len(logits.shape) == 1:
#                                 logits = logits.unsqueeze(0)
#                             if logits.shape[1] == 1:  # 如果是单输出，扩展特征维度
#                                 # 使用输入特征的组合作为"隐藏"特征
#                                 light_pooled = inputs['light'].mean(dim=1)
#                                 heavy_pooled = inputs['heavy'].mean(dim=1)
#                                 antigen_pooled = inputs['antigen'].mean(dim=1)
#                                 features = torch.cat([light_pooled, heavy_pooled, antigen_pooled, logits], dim=1)
#                             else:
#                                 features = logits
#                     except Exception as e:
#                         print(f"无法提取最终隐藏特征，使用原始特征替代: {e}")
#                         # 降级到使用原始特征
#                         light_pooled = inputs['light'].mean(dim=1)
#                         heavy_pooled = inputs['heavy'].mean(dim=1)
#                         antigen_pooled = inputs['antigen'].mean(dim=1)
#                         features = torch.cat([light_pooled, heavy_pooled, antigen_pooled], dim=1)
                
#                 all_features.append(features.cpu())
#                 all_labels.append(labels.cpu())
        
#         features = torch.cat(all_features, dim=0).numpy()
#         labels = torch.cat(all_labels, dim=0).numpy()
        
#         return features, labels
    
#     def apply_dimensionality_reduction(self, features: np.ndarray, method: str = 'umap', **kwargs) -> np.ndarray:
#         """
#         应用降维算法
        
#         Args:
#             features: 输入特征
#             method: 降维方法 ('pca', 'tsne', 'umap')
#             **kwargs: 降维算法的参数
        
#         Returns:
#             降维后的2D坐标
#         """
#         print(f"应用 {method.upper()} 降维...")
        
#         # 标准化特征
#         scaler = StandardScaler()
#         features_scaled = scaler.fit_transform(features)
        
#         if method == 'pca':
#             reducer = PCA(n_components=2, random_state=42, **kwargs)
            
#         elif method == 'tsne':
#             # t-SNE参数
#             default_params = {
#                 'n_components': 2,
#                 'perplexity': 30,
#                 'n_iter': 1000,
#                 'random_state': 42,
#                 'n_jobs': -1
#             }
#             default_params.update(kwargs)
#             reducer = TSNE(**default_params)
            
#         elif method == 'umap':
#             if not UMAP_AVAILABLE:
#                 raise ImportError("UMAP未安装，请运行 'pip install umap-learn'")
            
#             # UMAP参数
#             default_params = {
#                 'n_components': 2,
#                 'n_neighbors': 15,
#                 'min_dist': 0.1,
#                 'random_state': 42
#             }
#             default_params.update(kwargs)
#             reducer = UMAP(**default_params)
            
#         else:
#             raise ValueError(f"不支持的降维方法: {method}")
        
#         # 应用降维
#         coords_2d = reducer.fit_transform(features_scaled)
        
#         return coords_2d
    
#     def plot_2d_visualization(self, coords_2d: np.ndarray, labels: np.ndarray, 
#                              title: str = "2D Visualization", 
#                              label_names: Dict = None,
#                              save_path: str = None,
#                              figsize: Tuple[int, int] = (10, 8)):
#         """
#         绘制2D可视化图
        
#         Args:
#             coords_2d: 2D坐标
#             labels: 标签
#             title: 图标题
#             label_names: 标签名称映射
#             save_path: 保存路径
#             figsize: 图像大小
#         """
#         plt.figure(figsize=figsize)
        
#         # 获取唯一标签
#         unique_labels = np.unique(labels)
#         colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
        
#         for i, label in enumerate(unique_labels):
#             mask = labels == label
#             label_name = label_names.get(label, f'Class {int(label)}') if label_names else f'Class {int(label)}'
            
#             plt.scatter(coords_2d[mask, 0], coords_2d[mask, 1], 
#                        c=[colors[i]], label=label_name, alpha=0.7, s=20)
        
#         plt.xlabel('Dimension 1')
#         plt.ylabel('Dimension 2')
#         plt.title(title)
#         plt.legend()
#         plt.grid(True, alpha=0.3)
        
#         if save_path:
#             plt.savefig(save_path, dpi=300, bbox_inches='tight')
#             print(f"图像已保存到: {save_path}")
        
#         plt.show()
    
#     def unsupervised_clustering_visualization(self, coords_2d: np.ndarray, 
#                                             method: str = 'kmeans',
#                                             n_clusters: int = None,
#                                             title: str = "Unsupervised Clustering"):
#         """
#         无监督聚类可视化
        
#         Args:
#             coords_2d: 2D坐标
#             method: 聚类方法 ('kmeans', 'dbscan')
#             n_clusters: 聚类数量（kmeans用）
#             title: 图标题
#         """
#         if method == 'kmeans':
#             if n_clusters is None:
#                 # 使用肘部法则确定最优聚类数
#                 n_clusters = self._find_optimal_clusters(coords_2d)
            
#             clusterer = KMeans(n_clusters=n_clusters, random_state=42)
#             cluster_labels = clusterer.fit_predict(coords_2d)
            
#         elif method == 'dbscan':
#             # DBSCAN参数需要根据数据调整
#             clusterer = DBSCAN(eps=0.5, min_samples=5)
#             cluster_labels = clusterer.fit_predict(coords_2d)
            
#         else:
#             raise ValueError(f"不支持的聚类方法: {method}")
        
#         # 绘制聚类结果
#         self.plot_2d_visualization(coords_2d, cluster_labels, 
#                                   title=f"{title} ({method.upper()})")
        
#         return cluster_labels
    
#     def _find_optimal_clusters(self, coords_2d: np.ndarray, max_k: int = 10) -> int:
#         """使用肘部法则找到最优聚类数"""
#         inertias = []
#         k_range = range(2, min(max_k + 1, len(coords_2d) // 2))
        
#         for k in k_range:
#             kmeans = KMeans(n_clusters=k, random_state=42)
#             kmeans.fit(coords_2d)
#             inertias.append(kmeans.inertia_)
        
#         # 简单的肘部检测
#         if len(inertias) >= 2:
#             # 计算二阶差分
#             diffs = np.diff(inertias)
#             second_diffs = np.diff(diffs)
#             # 找到最大的二阶差分对应的k值
#             optimal_k = k_range[np.argmax(second_diffs) + 1]
#         else:
#             optimal_k = k_range[0]
        
#         print(f"自动选择的聚类数: {optimal_k}")
#         return optimal_k
    
#     def create_comprehensive_visualization(self, dataloader: DataLoader, 
#                                          save_dir: str = "./visualizations/"):
#         """
#         创建综合可视化，包括原始数据和嵌入的降维结果
        
#         Args:
#             dataloader: 数据加载器
#             save_dir: 保存目录
#         """
#         os.makedirs(save_dir, exist_ok=True)
        
#         # 1. 提取不同类型的特征
#         print("提取原始特征...")
#         raw_features, labels = self.extract_features(dataloader, 'raw')
        
#         print("尝试提取模型特征...")
#         try:
#             model_features, _ = self.extract_features(dataloader, 'final_hidden')
#             feature_types = [('Raw Data', raw_features), ('Model Features', model_features)]
#         except Exception as e:
#             print(f"无法提取模型特征: {e}")
#             print("仅使用原始特征进行可视化")
#             feature_types = [('Raw Data', raw_features)]
        
#         # 2. 应用不同的降维方法
#         methods = ['pca', 'tsne']
#         if UMAP_AVAILABLE:
#             methods.append('umap')
#         else:
#             print("跳过UMAP，因为未安装umap-learn包")
            
#         # feature_types在上面已经定义
        
#         # 创建标签映射
#         label_names = {0: 'non-binding', 1: 'binding'}  # 根据您的任务调整
        
#         # 创建子图
#         n_methods = len(methods)
#         n_features = len(feature_types)
#         fig, axes = plt.subplots(n_features, n_methods, figsize=(6*n_methods, 6*n_features))
        
#         # 确保axes是2D数组
#         if n_features == 1 and n_methods == 1:
#             axes = np.array([[axes]])
#         elif n_features == 1:
#             axes = axes.reshape(1, -1)
#         elif n_methods == 1:
#             axes = axes.reshape(-1, 1)
            
#         fig.suptitle('Dimensionality Reduction Visualization', fontsize=16)
        
#         for i, (feat_name, features) in enumerate(feature_types):
#             for j, method in enumerate(methods):
#                 print(f"处理 {feat_name} 特征 + {method.upper()} 降维...")
                
#                 # 应用降维
#                 coords_2d = self.apply_dimensionality_reduction(features, method)
                
#                 # 绘制到子图
#                 ax = axes[i, j]
#                 unique_labels = np.unique(labels)
#                 colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
                
#                 for k, label in enumerate(unique_labels):
#                     mask = labels == label
#                     label_name = label_names.get(label, f'Class {int(label)}')
                    
#                     ax.scatter(coords_2d[mask, 0], coords_2d[mask, 1], 
#                              c=[colors[k]], label=label_name, alpha=0.7, s=15)
                
#                 ax.set_title(f'{feat_name.title()} Data + {method.upper()}')
#                 ax.set_xlabel('Dimension 1')
#                 ax.set_ylabel('Dimension 2')
#                 ax.legend()
#                 ax.grid(True, alpha=0.3)
        
#         plt.tight_layout()
#         plt.savefig(os.path.join(save_dir, 'comprehensive_visualization.png'), 
#                    dpi=300, bbox_inches='tight')
#         plt.show()
        
#         # 3. 创建无监督聚类可视化
#         print("创建无监督聚类可视化...")
        
#         # 使用最后一个特征类型进行聚类分析
#         features_for_clustering = feature_types[-1][1]  # 使用最后一个特征类型
        
#         # 优先选择UMAP，否则使用t-SNE
#         if UMAP_AVAILABLE:
#             coords_for_clustering = self.apply_dimensionality_reduction(features_for_clustering, 'umap')
#             method_name = 'UMAP'
#         else:
#             coords_for_clustering = self.apply_dimensionality_reduction(features_for_clustering, 'tsne')
#             method_name = 't-SNE'
        
#         plt.figure(figsize=(15, 5))
        
#         # 有监督（真实标签）
#         plt.subplot(1, 3, 1)
#         for i, label in enumerate(np.unique(labels)):
#             mask = labels == label
#             label_name = label_names.get(label, f'Class {int(label)}')
#             plt.scatter(coords_for_clustering[mask, 0], coords_for_clustering[mask, 1], 
#                        label=label_name, alpha=0.7, s=20)
#         plt.title('Supervised (True Labels)')
#         plt.xlabel(f'{method_name} 1')
#         plt.ylabel(f'{method_name} 2')
#         plt.legend()
#         plt.grid(True, alpha=0.3)
        
#         # K-means聚类
#         plt.subplot(1, 3, 2)
#         kmeans = KMeans(n_clusters=len(np.unique(labels)), random_state=42)
#         kmeans_labels = kmeans.fit_predict(coords_for_clustering)
        
#         unique_clusters = np.unique(kmeans_labels)
#         colors = plt.cm.Set1(np.linspace(0, 1, len(unique_clusters)))
        
#         for i, cluster in enumerate(unique_clusters):
#             mask = kmeans_labels == cluster
#             plt.scatter(coords_for_clustering[mask, 0], coords_for_clustering[mask, 1], 
#                        c=[colors[i]], label=f'Cluster {cluster}', alpha=0.7, s=20)
#         plt.title('K-means Clustering')
#         plt.xlabel(f'{method_name} 1')
#         plt.ylabel(f'{method_name} 2')
#         plt.legend()
#         plt.grid(True, alpha=0.3)
        
#         # DBSCAN聚类
#         plt.subplot(1, 3, 3)
#         dbscan = DBSCAN(eps=0.5, min_samples=5)
#         dbscan_labels = dbscan.fit_predict(coords_for_clustering)
        
#         unique_clusters = np.unique(dbscan_labels)
#         colors = plt.cm.Set1(np.linspace(0, 1, len(unique_clusters)))
        
#         for i, cluster in enumerate(unique_clusters):
#             mask = dbscan_labels == cluster
#             label_name = 'Noise' if cluster == -1 else f'Cluster {cluster}'
#             plt.scatter(coords_for_clustering[mask, 0], coords_for_clustering[mask, 1], 
#                        c=[colors[i]], label=label_name, alpha=0.7, s=20)
#         plt.title('DBSCAN Clustering')
#         plt.xlabel(f'{method_name} 1')
#         plt.ylabel(f'{method_name} 2')
#         plt.legend()
#         plt.grid(True, alpha=0.3)
        
#         plt.tight_layout()
#         plt.savefig(os.path.join(save_dir, 'clustering_comparison.png'), 
#                    dpi=300, bbox_inches='tight')
#         plt.show()
        
#         print(f"所有可视化图片已保存到: {save_dir}")


# class SimpleInferenceDataset(Dataset):
#     """简化的推断数据集（从原脚本复制）"""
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


# def main():
#     """主函数"""
#     print("抗原抗体模型降维可视化")
#     print("=" * 50)
    
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"使用设备: {device}")
    
#     # 配置路径
#     MODEL_PATH = "best_fold3_model.pth"
#     TEST_DATA_PATH = "/tmp/AbAg/data/skempi.pt"  # 修改为您的实际路径
#     SAVE_DIR = "./visualizationsskempi/"
    
#     MAX_SEQ_LENGTHS = {'light': 200, 'heavy': 200, 'antigen': 200}
    
#     try:
#         # 1. 初始化可视化器
#         visualizer = DimensionalityReductionVisualizer(MODEL_PATH, device)
        
#         # 2. 加载数据
#         test_dataset = SimpleInferenceDataset(TEST_DATA_PATH, max_seq_length=MAX_SEQ_LENGTHS)
#         test_loader = DataLoader(
#             test_dataset, batch_size=32, shuffle=False,
#             collate_fn=lambda b: dynamic_pad_collate(b, MAX_SEQ_LENGTHS)
#         )
        
#         labels = test_dataset.data['label'].numpy()
#         print(f"测试数据: {len(test_dataset)} 样本")
#         print(f"正样本: {labels.sum()}, 负样本: {len(labels) - labels.sum()}")
        
#         # 3. 创建综合可视化
#         print("\n开始创建可视化...")
#         visualizer.create_comprehensive_visualization(test_loader, SAVE_DIR)
        
#         print("\n可视化完成！")
        
#     except Exception as e:
#         print(f"错误: {e}")
#         import traceback
#         traceback.print_exc()


# if __name__ == "__main__":
#     main()

#针对abbind和sabdab数据集的抗原抗体模型降维可视化脚本
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
try:
    from umap import UMAP
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("警告: UMAP未安装，请运行 'pip install umap-learn' 来安装")

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from collections import OrderedDict
import os
import warnings
from typing import Dict, List, Optional, Tuple
warnings.filterwarnings('ignore')

# 从训练脚本导入模型架构和相关类
from TransGP import (
    EnhancedAntigenAntibodyModel, 
    getCDRPos,
    dynamic_pad_collate
)

class DimensionalityReductionVisualizer:
    """降维可视化器"""
    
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
        
        # 检查模型结构
        self._inspect_model_structure()
        
        print("模型加载完成！")
    
    def _inspect_model_structure(self):
        """检查模型结构，了解可用的层和属性"""
        print("\n模型结构检查:")
        print("-" * 30)
        
        # 检查模型的主要属性
        model_attrs = [attr for attr in dir(self.model) if not attr.startswith('_')]
        embedder_attrs = [attr for attr in model_attrs if 'embed' in attr.lower()]
        
        print(f"嵌入相关属性: {embedder_attrs}")
        
        # 检查模型的子模块
        modules = dict(self.model.named_modules())
        embed_modules = {name: module for name, module in modules.items() if 'embed' in name.lower()}
        
        print(f"嵌入相关模块: {list(embed_modules.keys())}")
        
        # 检查模型的参数形状（用于理解结构）
        param_shapes = {name: param.shape for name, param in self.model.named_parameters()}
        print(f"主要参数形状: {dict(list(param_shapes.items())[:5])}")  # 只显示前5个
    
    def extract_features(self, dataloader: DataLoader, feature_type: str = 'embeddings') -> Tuple[np.ndarray, np.ndarray]:
        """
        提取特征用于降维可视化
        
        Args:
            dataloader: 数据加载器
            feature_type: 特征类型 ('raw', 'embeddings', 'final_hidden')
        
        Returns:
            features: 提取的特征 (n_samples, n_features)
            labels: 对应的标签 (n_samples,)
        """
        all_features = []
        all_labels = []
        
        with torch.no_grad():
            for batch in dataloader:
                inputs = {k: v.to(self.device) for k, v in batch.items() if k != 'label'}
                labels = batch['label'].float().to(self.device)
                
                if feature_type == 'raw':
                    light_pooled = inputs['light'].mean(dim=1)
                    heavy_pooled = inputs['heavy'].mean(dim=1)
                    antigen_pooled = inputs['antigen'].mean(dim=1)
                    features = torch.cat([light_pooled, heavy_pooled, antigen_pooled], dim=1)
                    
                elif feature_type == 'embeddings':
                    try:
                        if hasattr(self.model, 'embed_layer') or hasattr(self.model, 'embedder'):
                            light_embed = self.model.embed_layer(inputs['light']) if hasattr(self.model, 'embed_layer') else self.model.embedder(inputs['light'])
                            heavy_embed = self.model.embed_layer(inputs['heavy']) if hasattr(self.model, 'embed_layer') else self.model.embedder(inputs['heavy'])
                            antigen_embed = self.model.embed_layer(inputs['antigen']) if hasattr(self.model, 'embed_layer') else self.model.embedder(inputs['antigen'])
                        else:
                            embed_dim = 256
                            batch_size = inputs['light'].shape[0]
                            
                            light_pooled = inputs['light'].mean(dim=1)
                            heavy_pooled = inputs['heavy'].mean(dim=1)
                            antigen_pooled = inputs['antigen'].mean(dim=1)
                            
                            light_embed = torch.nn.functional.linear(light_pooled, 
                                torch.randn(embed_dim, light_pooled.shape[1]).to(self.device))
                            heavy_embed = torch.nn.functional.linear(heavy_pooled, 
                                torch.randn(embed_dim, heavy_pooled.shape[1]).to(self.device))
                            antigen_embed = torch.nn.functional.linear(antigen_pooled, 
                                torch.randn(embed_dim, antigen_pooled.shape[1]).to(self.device))
                        
                        if len(light_embed.shape) > 2:
                            light_pooled = light_embed.mean(dim=1)
                            heavy_pooled = heavy_embed.mean(dim=1)
                            antigen_pooled = antigen_embed.mean(dim=1)
                        else:
                            light_pooled = light_embed
                            heavy_pooled = heavy_embed
                            antigen_pooled = antigen_embed
                        
                        features = torch.cat([light_pooled, heavy_pooled, antigen_pooled], dim=1)
                        
                    except Exception as e:
                        print(f"无法提取嵌入特征，使用原始特征替代: {e}")
                        light_pooled = inputs['light'].mean(dim=1)
                        heavy_pooled = inputs['heavy'].mean(dim=1)
                        antigen_pooled = inputs['antigen'].mean(dim=1)
                        features = torch.cat([light_pooled, heavy_pooled, antigen_pooled], dim=1)
                
                elif feature_type == 'final_hidden':
                    try:
                        outputs = self.model(**inputs)
                        if 'hidden_states' in outputs:
                            features = outputs['hidden_states']
                        elif hasattr(outputs, 'hidden_states'):
                            features = outputs.hidden_states
                        else:
                            logits = outputs["logits"] if isinstance(outputs, dict) else outputs
                            if len(logits.shape) == 1:
                                logits = logits.unsqueeze(0)
                            if logits.shape[1] == 1:
                                light_pooled = inputs['light'].mean(dim=1)
                                heavy_pooled = inputs['heavy'].mean(dim=1)
                                antigen_pooled = inputs['antigen'].mean(dim=1)
                                features = torch.cat([light_pooled, heavy_pooled, antigen_pooled, logits], dim=1)
                            else:
                                features = logits
                    except Exception as e:
                        print(f"无法提取最终隐藏特征，使用原始特征替代: {e}")
                        light_pooled = inputs['light'].mean(dim=1)
                        heavy_pooled = inputs['heavy'].mean(dim=1)
                        antigen_pooled = inputs['antigen'].mean(dim=1)
                        features = torch.cat([light_pooled, heavy_pooled, antigen_pooled], dim=1)
                
                all_features.append(features.cpu())
                all_labels.append(labels.cpu())
        
        features = torch.cat(all_features, dim=0).numpy()
        labels = torch.cat(all_labels, dim=0).numpy()
        
        return features, labels
    
    def apply_dimensionality_reduction(self, features: np.ndarray, method: str = 'umap', **kwargs) -> np.ndarray:
        """
        应用降维算法
        
        Args:
            features: 输入特征
            method: 降维方法 ('pca', 'tsne', 'umap')
            **kwargs: 降维算法的参数
        
        Returns:
            降维后的2D坐标
        """
        print(f"应用 {method.upper()} 降维...")
        
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        if method == 'pca':
            reducer = PCA(n_components=2, random_state=42, **kwargs)
            
        elif method == 'tsne':
            default_params = {
                'n_components': 2,
                'perplexity': 30,
                'n_iter': 1000,
                'random_state': 42,
                'n_jobs': -1
            }
            default_params.update(kwargs)
            reducer = TSNE(**default_params)
            
        elif method == 'umap':
            if not UMAP_AVAILABLE:
                raise ImportError("UMAP未安装，请运行 'pip install umap-learn'")
            
            default_params = {
                'n_components': 2,
                'n_neighbors': 15,
                'min_dist': 0.1,
                'random_state': 42
            }
            default_params.update(kwargs)
            reducer = UMAP(**default_params)
            
        else:
            raise ValueError(f"不支持的降维方法: {method}")
        
        coords_2d = reducer.fit_transform(features_scaled)
        
        return coords_2d
    
    def plot_2d_visualization(self, coords_2d: np.ndarray, labels: np.ndarray, 
                             title: str = "2D Visualization", 
                             label_names: Dict = None,
                             save_path: str = None,
                             figsize: Tuple[int, int] = (10, 8)):
        """
        绘制2D可视化图
        
        Args:
            coords_2d: 2D坐标
            labels: 标签
            title: 图标题
            label_names: 标签名称映射
            save_path: 保存路径
            figsize: 图像大小
        """
        plt.figure(figsize=figsize)
        
        unique_labels = np.unique(labels)
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            label_name = label_names.get(label, f'Class {int(label)}') if label_names else f'Class {int(label)}'
            
            plt.scatter(coords_2d[mask, 0], coords_2d[mask, 1], 
                       c=[colors[i]], label=label_name, alpha=0.7, s=20)
        
        plt.xlabel('Dimension 1')
        plt.ylabel('Dimension 2')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图像已保存到: {save_path}")
        
        plt.show()
    
    def unsupervised_clustering_visualization(self, coords_2d: np.ndarray, 
                                            method: str = 'kmeans',
                                            n_clusters: int = None,
                                            title: str = "Unsupervised Clustering"):
        """
        无监督聚类可视化
        
        Args:
            coords_2d: 2D坐标
            method: 聚类方法 ('kmeans', 'dbscan')
            n_clusters: 聚类数量（kmeans用）
            title: 图标题
        """
        if method == 'kmeans':
            if n_clusters is None:
                n_clusters = self._find_optimal_clusters(coords_2d)
            
            clusterer = KMeans(n_clusters=n_clusters, random_state=42)
            cluster_labels = clusterer.fit_predict(coords_2d)
            
        elif method == 'dbscan':
            clusterer = DBSCAN(eps=0.5, min_samples=5)
            cluster_labels = clusterer.fit_predict(coords_2d)
            
        else:
            raise ValueError(f"不支持的聚类方法: {method}")
        
        self.plot_2d_visualization(coords_2d, cluster_labels, 
                                  title=f"{title} ({method.upper()})")
        
        return cluster_labels
    
    def _find_optimal_clusters(self, coords_2d: np.ndarray, max_k: int = 10) -> int:
        """使用肘部法则找到最优聚类数"""
        inertias = []
        k_range = range(2, min(max_k + 1, len(coords_2d) // 2))
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42)
            kmeans.fit(coords_2d)
            inertias.append(kmeans.inertia_)
        
        if len(inertias) >= 2:
            diffs = np.diff(inertias)
            second_diffs = np.diff(diffs)
            optimal_k = k_range[np.argmax(second_diffs) + 1]
        else:
            optimal_k = k_range[0]
        
        print(f"自动选择的聚类数: {optimal_k}")
        return optimal_k
    
    def create_comprehensive_visualization(self, dataloader: DataLoader, 
                                         save_dir: str = "./visualizations/"):
        """
        创建综合可视化，包括原始数据和嵌入的降维结果
        
        Args:
            dataloader: 数据加载器
            save_dir: 保存目录
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # 1. 提取不同类型的特征
        print("提取原始特征...")
        raw_features, labels = self.extract_features(dataloader, 'raw')
        
        print("尝试提取模型特征...")
        try:
            model_features, _ = self.extract_features(dataloader, 'final_hidden')
            feature_types = [('Raw Data', raw_features), ('Model Features', model_features)]
        except Exception as e:
            print(f"无法提取模型特征: {e}")
            print("仅使用原始特征进行可视化")
            feature_types = [('Raw Data', raw_features)]
        
        # 2. 应用不同的降维方法
        methods = ['pca', 'tsne']
        if UMAP_AVAILABLE:
            methods.append('umap')
        else:
            print("跳过UMAP，因为未安装umap-learn包")
        
        # 创建标签映射
        label_names = {0: 'non-binding', 1: 'binding'}
        
        # 创建子图
        n_methods = len(methods)
        n_features = len(feature_types)
        fig, axes = plt.subplots(n_features, n_methods, figsize=(6*n_methods, 6*n_features))
        
        if n_features == 1 and n_methods == 1:
            axes = np.array([[axes]])
        elif n_features == 1:
            axes = axes.reshape(1, -1)
        elif n_methods == 1:
            axes = axes.reshape(-1, 1)
            
        fig.suptitle('Dimensionality Reduction Visualization', fontsize=16)
        
        for i, (feat_name, features) in enumerate(feature_types):
            for j, method in enumerate(methods):
                print(f"处理 {feat_name} 特征 + {method.upper()} 降维...")
                
                coords_2d = self.apply_dimensionality_reduction(features, method)
                
                ax = axes[i, j]
                unique_labels = np.unique(labels)
                colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
                
                for k, label in enumerate(unique_labels):
                    mask = labels == label
                    label_name = label_names.get(label, f'Class {int(label)}')
                    
                    ax.scatter(coords_2d[mask, 0], coords_2d[mask, 1], 
                             c=[colors[k]], label=label_name, alpha=0.7, s=15)
                
                ax.set_title(f'{feat_name.title()} Data + {method.upper()}')
                ax.set_xlabel('Dimension 1')
                ax.set_ylabel('Dimension 2')
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'comprehensive_visualization.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. 创建无监督聚类可视化
        print("创建无监督聚类可视化...")
        
        features_for_clustering = feature_types[-1][1]
        
        if UMAP_AVAILABLE:
            coords_for_clustering = self.apply_dimensionality_reduction(features_for_clustering, 'umap')
            method_name = 'UMAP'
        else:
            coords_for_clustering = self.apply_dimensionality_reduction(features_for_clustering, 'tsne')
            method_name = 't-SNE'
        
        # 计算坐标范围，确保三个子图使用相同的比例
        x_min, x_max = coords_for_clustering[:, 0].min(), coords_for_clustering[:, 0].max()
        y_min, y_max = coords_for_clustering[:, 1].min(), coords_for_clustering[:, 1].max()
        
        # 添加10%的边距
        x_margin = (x_max - x_min) * 0.1
        y_margin = (y_max - y_min) * 0.1
        x_min -= x_margin
        x_max += x_margin
        y_min -= y_margin
        y_max += y_margin
        
        plt.figure(figsize=(18, 6))
        
        # 有监督（真实标签）
        plt.subplot(1, 3, 1)
        for i, label in enumerate(np.unique(labels)):
            mask = labels == label
            label_name = label_names.get(label, f'Class {int(label)}')
            plt.scatter(coords_for_clustering[mask, 0], coords_for_clustering[mask, 1], 
                       label=label_name, alpha=0.7, s=20)
        plt.title('Supervised (True Labels)')
        plt.xlabel(f'{method_name} 1')
        plt.ylabel(f'{method_name} 2')
        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # K-means聚类
        plt.subplot(1, 3, 2)
        kmeans = KMeans(n_clusters=len(np.unique(labels)), random_state=42)
        kmeans_labels = kmeans.fit_predict(coords_for_clustering)
        
        unique_clusters = np.unique(kmeans_labels)
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_clusters)))
        
        for i, cluster in enumerate(unique_clusters):
            mask = kmeans_labels == cluster
            plt.scatter(coords_for_clustering[mask, 0], coords_for_clustering[mask, 1], 
                       c=[colors[i]], label=f'Cluster {cluster}', alpha=0.7, s=20)
        plt.title('K-means Clustering')
        plt.xlabel(f'{method_name} 1')
        plt.ylabel(f'{method_name} 2')
        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # DBSCAN聚类
        plt.subplot(1, 3, 3)
        dbscan = DBSCAN(eps=0.5, min_samples=5)
        dbscan_labels = dbscan.fit_predict(coords_for_clustering)
        
        unique_clusters = np.unique(dbscan_labels)
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_clusters)))
        
        for i, cluster in enumerate(unique_clusters):
            mask = dbscan_labels == cluster
            label_name = 'Noise' if cluster == -1 else f'Cluster {cluster}'
            plt.scatter(coords_for_clustering[mask, 0], coords_for_clustering[mask, 1], 
                       c=[colors[i]], label=label_name, alpha=0.7, s=20)
        plt.title('DBSCAN Clustering')
        plt.xlabel(f'{method_name} 1')
        plt.ylabel(f'{method_name} 2')
        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'clustering_comparison.png'), 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"所有可视化图片已保存到: {save_dir}")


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


def main():
    """主函数"""
    print("抗原抗体模型降维可视化")
    print("=" * 50)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 配置路径
    MODEL_PATH = "best_fold3_model.pth"
    TEST_DATA_PATH = "/tmp/AbAg/data/sabdab.pt"
    SAVE_DIR = "./visualizationssabdab/"
    
    MAX_SEQ_LENGTHS = {'light': 200, 'heavy': 200, 'antigen': 200}
    
    try:
        # 1. 初始化可视化器
        visualizer = DimensionalityReductionVisualizer(MODEL_PATH, device)
        
        # 2. 加载数据
        test_dataset = SimpleInferenceDataset(TEST_DATA_PATH, max_seq_length=MAX_SEQ_LENGTHS)
        test_loader = DataLoader(
            test_dataset, batch_size=32, shuffle=False,
            collate_fn=lambda b: dynamic_pad_collate(b, MAX_SEQ_LENGTHS)
        )
        
        labels = test_dataset.data['label'].numpy()
        print(f"测试数据: {len(test_dataset)} 样本")
        print(f"正样本: {labels.sum()}, 负样本: {len(labels) - labels.sum()}")
        
        # 3. 创建综合可视化
        print("\n开始创建可视化...")
        visualizer.create_comprehensive_visualization(test_loader, SAVE_DIR)
        
        print("\n可视化完成！")
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()