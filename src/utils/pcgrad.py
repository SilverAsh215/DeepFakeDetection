"""
PCGrad & GradNorm: Multi-Task Gradient Optimization
====================================================

本模块实现了两种多任务学习梯度优化方法：

1. **PCGrad** (Gradient Surgery): 解决梯度方向冲突
   - 论文：Yu et al., "Gradient Surgery for Multi-Task Learning", NeurIPS 2020
   - 原理：将冲突的梯度投影到另一个梯度的法平面

2. **GradNorm** (Gradient Normalization): 平衡梯度量级
   - 论文：Chen et al., "GradNorm: Gradient Normalization for Adaptive Loss Balancing", ICML 2018
   - 原理：动态调整各任务的梯度范数，使各任务以相似速率学习

使用示例：
-----------
```python
from src.utils.pcgrad import PCGradOptimizer, GradNorm

# 初始化
optimizer = PCGradOptimizer(base_optimizer)
gradnorm = GradNorm(alpha=1.5)

# 训练循环
loss_main.backward(retain_graph=True)
optimizer.save_gradients('main')

loss_contrastive.backward()
optimizer.save_gradients('contrastive')

# GradNorm 平衡梯度量级
gradnorm.normalize_gradients(optimizer, (loss_main, loss_contrastive))

# PCGrad 投影冲突梯度
optimizer.step_with_pcgrad(['main', 'contrastive'])
```
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict


def pcgrad_project(grad1: torch.Tensor, grad2: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    r"""
    Project conflicting gradient onto the orthogonal plane of another gradient.
    
    算法：
    -----
    1. 计算点积：dot = grad1 · grad2
    2. 若 dot < 0（梯度冲突）：grad2 = grad2 - (dot / ||grad1||²) * grad1
    3. 返回：grad1 + grad2
    
    Args:
        grad1: 第一个梯度
        grad2: 第二个梯度
        eps: 数值稳定性参数
    
    Returns:
        投影后的合并梯度
    
    Note:
        该函数会修改 grad2（就地操作）
    """
    dot_product = torch.sum(grad1 * grad2)
    
    if dot_product >= 0:
        return grad1 + grad2
    
    grad1_norm_sq = torch.sum(grad1 * grad1) + eps
    grad2_projected = grad2 - (dot_product / grad1_norm_sq) * grad1
    
    return grad1 + grad2_projected


def pcgrad_project_multi(gradients: List[torch.Tensor], eps: float = 1e-8) -> torch.Tensor:
    """
    Project multiple gradients sequentially using PCGrad.
    
    Args:
        gradients: 梯度列表
        eps: 数值稳定性参数
    
    Returns:
        投影后的合并梯度
    """
    if len(gradients) == 0:
        raise ValueError("gradients list cannot be empty")
    
    if len(gradients) == 1:
        return gradients[0]
    
    merged_grad = gradients[-1].clone()
    for i in range(len(gradients) - 2, -1, -1):
        merged_grad = pcgrad_project(gradients[i], merged_grad, eps)
    
    return merged_grad


class PCGradOptimizer:
    """
    Optimizer wrapper supporting PCGrad for multi-task learning.
    
    用法：
    -----
    ```python
    optimizer = PCGradOptimizer(torch.optim.AdamW(model.parameters(), lr=1e-4))
    
    loss_main.backward(retain_graph=True)
    optimizer.save_gradients('main')
    
    loss_contrastive.backward()
    optimizer.save_gradients('contrastive')
    
    optimizer.step_with_pcgrad(['main', 'contrastive'])
    ```
    
    Attributes:
        optimizer: 基础优化器
        grad_buffers: 各任务的梯度缓冲区 {task_name: {param_id: grad}}
    """
    
    def __init__(self, base_optimizer: torch.optim.Optimizer):
        """
        Initialize PCGradOptimizer.
        
        Args:
            base_optimizer: 基础优化器（如 AdamW, SGD）
        """
        self.optimizer = base_optimizer
        self.grad_buffers: Dict[str, Dict[int, torch.Tensor]] = defaultdict(dict)
        self.param_groups = base_optimizer.param_groups
        
    def save_gradients(self, task_name: str):
        """
        Save current gradients to buffer for a specific task.
        
        Args:
            task_name: 任务名称（如 'main', 'contrastive'）
        """
        for group in self.param_groups:
            for param in group['params']:
                if param.grad is not None:
                    param_id = id(param)
                    self.grad_buffers[task_name][param_id] = param.grad.clone()
    
    def clear_gradients(self):
        """Clear all gradient buffers."""
        self.grad_buffers.clear()
    
    def step_with_pcgrad(self, task_names: Optional[List[str]] = None):
        """
        Apply PCGrad projection and update parameters.
        
        Args:
            task_names: 任务名称列表，如 ['main', 'contrastive']
        """
        if task_names is None:
            task_names = list(self.grad_buffers.keys())
        
        if len(task_names) < 2:
            self.optimizer.step()
            self.clear_gradients()
            return
        
        for group in self.param_groups:
            for param in group['params']:
                param_id = id(param)
                
                grads = []
                for task_name in task_names:
                    if param_id in self.grad_buffers[task_name]:
                        grads.append(self.grad_buffers[task_name][param_id])
                
                if len(grads) == 0:
                    continue
                elif len(grads) == 1:
                    param.grad = grads[0]
                else:
                    merged_grad = grads[0]
                    for i in range(1, len(grads)):
                        merged_grad = pcgrad_project(merged_grad, grads[i])
                    param.grad = merged_grad
        
        self.optimizer.step()
        self.clear_gradients()
    
    def zero_grad(self):
        """Clear optimizer gradients."""
        self.optimizer.zero_grad()
    
    def state_dict(self) -> Dict:
        """Get optimizer state dict."""
        return self.optimizer.state_dict()
    
    def load_state_dict(self, state_dict: Dict):
        """Load optimizer state dict."""
        self.optimizer.load_state_dict(state_dict)


class GradNorm:
    """
    Gradient Normalization for adaptive loss balancing in multi-task learning.
    
    论文：Chen et al., "GradNorm: Gradient Normalization for Adaptive Loss Balancing", ICML 2018
    
    原理：
    -----
    1. 计算各任务的相对训练速率：r_i = L_i(t) / L_i(0)
    2. 计算目标梯度范数：G_i^* = G_avg * (r_i / r_avg)^(-α)
    3. 缩放梯度：grad_i = grad_i * (G_i^* / G_i)
    
    优势：
    -----
    - 自动平衡不同量级的损失
    - 防止某个任务主导训练
    - 与 PCGrad 互补（GradNorm 平衡量级，PCGrad 解决方向冲突）
    
    用法：
    -----
    ```python
    gradnorm = GradNorm(alpha=1.5)
    
    loss_main.backward()
    optimizer.save_gradients('main')
    
    loss_contrastive.backward()
    optimizer.save_gradients('contrastive')
    
    gradnorm.normalize_gradients(optimizer, (loss_main, loss_contrastive))
    optimizer.step_with_pcgrad(['main', 'contrastive'])
    ```
    
    Attributes:
        alpha: 平衡参数（推荐 1.5）
        initial_losses: 初始损失值 {task_name: loss}
    """
    
    def __init__(self, alpha: float = 1.5):
        """
        Initialize GradNorm.
        
        Args:
            alpha: 平衡参数，控制任务间学习速率的平衡程度（推荐 1.5，范围 0.5-3.0）
        """
        self.alpha = alpha
        self.initial_losses: Dict[str, float] = {}
        
    def initialize_losses(self, loss_main: torch.Tensor, loss_contrastive: torch.Tensor):
        """
        Initialize loss baselines (call on first iteration).
        
        Args:
            loss_main: 主任务损失
            loss_contrastive: 对比学习损失
        """
        if len(self.initial_losses) == 0:
            self.initial_losses['main'] = loss_main.detach().item()
            self.initial_losses['contrastive'] = loss_contrastive.detach().item()
    
    def compute_training_rates(self, current_losses: Tuple[torch.Tensor, torch.Tensor]) -> Dict[str, float]:
        """
        Compute relative training rates for each task.
        
        Args:
            current_losses: (loss_main, loss_contrastive)
        
        Returns:
            训练速率字典 {task_name: rate}
            rate > 1: 损失增加（学习困难）
            rate < 1: 损失减少（学习顺利）
        """
        loss_main, loss_contrastive = current_losses
        rates = {}
        
        for task_name, current_loss in [('main', loss_main), ('contrastive', loss_contrastive)]:
            initial_loss = self.initial_losses.get(task_name, current_loss.detach().item())
            current_loss_val = current_loss.detach().item()
            
            if initial_loss > 1e-8:
                rates[task_name] = current_loss_val / initial_loss
            else:
                rates[task_name] = 1.0
        
        return rates
    
    def normalize_gradients(
        self,
        optimizer: PCGradOptimizer,
        current_losses: Tuple[torch.Tensor, torch.Tensor],
        task_names: Optional[List[str]] = None,
        eps: float = 1e-8
    ):
        """
        Normalize gradients to balance gradient norms across tasks.
        
        Args:
            optimizer: PCGradOptimizer（包含各任务的梯度）
            current_losses: (loss_main, loss_contrastive)
            task_names: 任务名称列表
            eps: 数值稳定性参数
        """
        if task_names is None:
            task_names = ['main', 'contrastive']
        
        rates = self.compute_training_rates(current_losses)
        all_params = list(optimizer.optimizer.param_groups[0]['params'])
        
        task_grad_norms = {}
        for task_name in task_names:
            task_norm = 0.0
            for param in all_params:
                param_id = id(param)
                if param_id in optimizer.grad_buffers.get(task_name, {}):
                    grad = optimizer.grad_buffers[task_name][param_id]
                    task_norm += grad.norm().item() ** 2
            task_grad_norms[task_name] = task_norm ** 0.5
        
        avg_norm = sum(task_grad_norms.values()) / len(task_names)
        
        if avg_norm < eps:
            return
        
        avg_rate = sum(rates.values()) / len(rates)
        target_norms = {}
        for task_name in task_names:
            rate_ratio = rates[task_name] / avg_rate
            target_norms[task_name] = avg_norm * (rate_ratio ** (-self.alpha))
        
        scale_factors = {}
        for task_name in task_names:
            if task_grad_norms[task_name] > eps:
                scale_factors[task_name] = target_norms[task_name] / task_grad_norms[task_name]
                scale_factors[task_name] = max(0.1, min(10.0, scale_factors[task_name]))
            else:
                scale_factors[task_name] = 1.0
        
        for task_name in task_names:
            scale = scale_factors[task_name]
            for param in all_params:
                param_id = id(param)
                if param_id in optimizer.grad_buffers.get(task_name, {}):
                    # 🔧 跳过 contrastive_log_weight 参数（避免 GradNorm 干扰可学习权重更新）
                    # 可学习权重有自己的学习率和更新逻辑，不应被 GradNorm 缩放
                    param_name = None
                    for group in optimizer.optimizer.param_groups:
                        if param in group['params']:
                            param_name = group.get('name', None)
                            break
                    
                    if param_name == 'contrastive_log_weight':
                        continue  # 跳过此参数，不进行 GradNorm 缩放
                    
                    optimizer.grad_buffers[task_name][param_id] = (
                        optimizer.grad_buffers[task_name][param_id] * scale
                    )
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get GradNorm statistics.
        
        Returns:
            统计字典
        """
        if len(self.initial_losses) == 0:
            return {}
        
        return {
            'initial_losses': self.initial_losses,
            'alpha': self.alpha,
        }


class GradientStatistics:
    """
    Utility for monitoring gradient conflicts in multi-task learning.
    
    用法：
    -----
    ```python
    grad_stats = GradientStatistics()
    
    loss_main.backward()
    grad_stats.collect_gradients(model, 'main')
    
    loss_contrastive.backward()
    grad_stats.collect_gradients(model, 'contrastive')
    
    conflict_ratio, cosine_sim = grad_stats.compute_conflict_ratio()
    ```
    """
    
    def __init__(self):
        """Initialize gradient statistics collector."""
        self.grad_buffers: Dict[str, Dict[int, torch.Tensor]] = defaultdict(dict)
        self.conflict_history: List[float] = []
        self.cosine_sim_history: List[float] = []
    
    def collect_gradients(self, model: nn.Module, task_name: str):
        """
        Collect current gradients from model.
        
        Args:
            model: 模型
            task_name: 任务名称
        """
        for param in model.parameters():
            if param.grad is not None:
                param_id = id(param)
                self.grad_buffers[task_name][param_id] = param.grad.clone()
    
    def compute_conflict_ratio(
        self, 
        task1: str = 'main', 
        task2: str = 'contrastive'
    ) -> Tuple[float, float]:
        """
        Compute gradient conflict ratio and average cosine similarity.
        
        Args:
            task1: 第一个任务名称
            task2: 第二个任务名称
        
        Returns:
            conflict_ratio: 冲突梯度比例（0-1）
            avg_cosine_sim: 平均余弦相似度（-1 到 1）
        """
        grad1_dict = self.grad_buffers[task1]
        grad2_dict = self.grad_buffers[task2]
        
        if len(grad1_dict) == 0 or len(grad2_dict) == 0:
            return 0.0, 1.0
        
        conflict_count = 0
        total_count = 0
        cosine_sims = []
        
        common_param_ids = set(grad1_dict.keys()) & set(grad2_dict.keys())
        
        for param_id in common_param_ids:
            grad1 = grad1_dict[param_id]
            grad2 = grad2_dict[param_id]
            
            dot_product = torch.sum(grad1 * grad2)
            norm1 = torch.norm(grad1)
            norm2 = torch.norm(grad2)
            
            if norm1 > 1e-8 and norm2 > 1e-8:
                cosine_sim = dot_product / (norm1 * norm2)
                cosine_sims.append(cosine_sim.item())
                
                if dot_product < 0:
                    conflict_count += 1
            
            total_count += 1
        
        conflict_ratio = conflict_count / max(total_count, 1)
        avg_cosine_sim = sum(cosine_sims) / max(len(cosine_sims), 1)
        
        self.conflict_history.append(conflict_ratio)
        self.cosine_sim_history.append(avg_cosine_sim)
        
        return conflict_ratio, avg_cosine_sim
    
    def get_statistics_summary(self) -> Dict[str, float]:
        """
        Get summary of gradient statistics.
        
        Returns:
            统计摘要字典
        """
        if len(self.conflict_history) == 0:
            return {
                'avg_conflict_ratio': 0.0,
                'avg_cosine_similarity': 1.0,
                'max_conflict_ratio': 0.0,
                'min_cosine_similarity': 1.0
            }
        
        return {
            'avg_conflict_ratio': sum(self.conflict_history) / len(self.conflict_history),
            'avg_cosine_similarity': sum(self.cosine_sim_history) / len(self.cosine_sim_history),
            'max_conflict_ratio': max(self.conflict_history),
            'min_cosine_similarity': min(self.cosine_sim_history)
        }
    
    def clear(self):
        """Clear all buffers."""
        self.grad_buffers.clear()
        self.conflict_history.clear()
        self.cosine_sim_history.clear()


def compute_gradient_cosine_similarity(grad1: torch.Tensor, grad2: torch.Tensor) -> float:
    """
    Compute cosine similarity between two gradients.
    
    Args:
        grad1: 第一个梯度
        grad2: 第二个梯度
    
    Returns:
        余弦相似度（-1 到 1）
        - 1: 完全同向
        - 0: 正交
        - -1: 完全反向（冲突）
    """
    dot_product = torch.sum(grad1 * grad2)
    norm1 = torch.norm(grad1)
    norm2 = torch.norm(grad2)
    
    if norm1 < 1e-8 or norm2 < 1e-8:
        return 1.0
    
    return (dot_product / (norm1 * norm2)).item()
