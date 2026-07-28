"""
Sequence Attention Loss - 序列注意力损失函数（增强版）

为 SequenceAttentionFusionModel 设计的专用损失函数，包括：
1. 主分类损失（CrossEntropy / Focal Loss）
2. 特征正则化损失（特征多样性正则化）
3. 注意力稀疏性损失（使用熵衡量）
4. 对比损失（使用 pytorch_metric_learning 的 NTXentLoss）

改进点（v3）：
- 使用 pytorch_metric_learning 的 NTXentLoss 替换自实现 InfoNCE
- 更稳定、更标准的对比学习实现
- 移除 fallback 机制，直接使用官方实现

改进点（v2）：
1. InfoNCE 对比损失：符合标准公式，使用 log-sum-exp 技巧提高数值稳定性
2. Focal Loss：简化为标准实现，直接使用 p_t 计算交叉熵
3. 注意力稀疏性：明确为序列级稀疏性，改进文档说明
4. Batch size 检查：对比损失和特征正则化都添加了 batch size=1 检查
5. 类型注解：完善返回类型为 Tuple[torch.Tensor, Dict[str, torch.Tensor]]
6. 文档改进：所有方法添加详细的 Args、Returns、Note 说明

改进点（v1）：
1. 注意力稀疏性：使用特征熵而非简单 L1 范数（更准确的稀疏性度量）
2. 对比损失：添加数值稳定性检查（防止 log(0) 和除零错误）
3. Label Smoothing: Focal Loss 中不使用（避免冲突）
4. 损失记录：使用 deque 限制长度（maxlen=1000，防止内存溢出）
5. 特征正则化：使用多样性正则化而非 L2（鼓励特征维度独立性）
6. Focal Loss：修复逐样本计算（之前错误地将向量与标量相乘）
7. 输入验证：添加完整的输入格式和维度检查
8. 可维护性：添加 clear_history() 和 set_lambda() 方法
9. 数值稳定性：使用类常量 EPSILON 替代魔法数字
10. 警告系统：batch size 过小时发出警告
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from collections import deque  # 用于限制记录长度


# 导入 pytorch_metric_learning（必需依赖）
from pytorch_metric_learning.losses import NTXentLoss


class SequenceAttentionLoss(nn.Module):
    """
    序列注意力损失函数（改进版）
    
    损失组成：
    1. classification_loss: 主分类损失（CrossEntropy 或 Focal Loss）
    2. feature_reg_loss: 特征多样性正则化（鼓励特征维度独立性）
    3. attention_sparsity_loss: 注意力稀疏性（使用熵衡量，鼓励聚焦）
    4. contrastive_loss: 对比损失（InfoNCE，增强类间差异）
    
    总损失 = classification_loss + 
            lambda_feature * feature_reg_loss +
            lambda_attention * attention_sparsity_loss +
            lambda_contrastive * contrastive_loss
    
    改进点：
    - 使用 deque 限制 loss_history 长度（防止内存溢出）
    - Focal Loss 不使用 label smoothing（避免冲突）
    - 对比损失添加数值稳定性检查（防止 log(0)）
    - 特征正则化使用多样性而非 L2（更有效的正则化）
    """
    
    # 类常量
    EPSILON = 1e-8
    MAX_HISTORY_LENGTH = 1000
    MIN_BATCH_SIZE_FOR_COV = 8  # 协方差矩阵估计的最小 batch size
    
    def __init__(
        self,
        loss_type: str = 'focal',
        class_weights: Optional[Tuple[float, float]] = None,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.1,
        lambda_feature: float = 0.001,
        lambda_attention: float = 0.01,
        lambda_contrastive: float = 0.1,
        temperature: float = 0.07,
        use_attention_loss: bool = True,
        use_contrastive_loss: bool = True
    ):
        """
        初始化损失函数
        
        Args:
            loss_type: 损失类型 ('crossentropy' 或 'focal')
            class_weights: 类别权重 (nature_weight, ai_weight)
            focal_gamma: Focal Loss 的 gamma 参数
            label_smoothing: Label Smoothing 比率
            lambda_feature: 特征正则化权重
            lambda_attention: 注意力稀疏性权重
            lambda_contrastive: 对比损失权重
            temperature: 对比损失的温度参数
            use_attention_loss: 是否使用注意力损失
            use_contrastive_loss: 是否使用对比损失
        """
        super().__init__()
        
        self.loss_type = loss_type
        self.class_weights = class_weights
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing
        self.lambda_feature = lambda_feature
        self.lambda_attention = lambda_attention
        self.lambda_contrastive = lambda_contrastive
        self.temperature = temperature
        self.use_attention_loss = use_attention_loss
        self.use_contrastive_loss = use_contrastive_loss
        
        # 类别权重
        if class_weights is not None:
            self.register_buffer('weights', torch.tensor(class_weights))
        else:
            self.weights = None
        
        # 记录损失（使用 deque 限制长度，防止内存溢出）
        self.loss_history = {
            'total_loss': deque(maxlen=self.MAX_HISTORY_LENGTH),
            'classification_loss': deque(maxlen=self.MAX_HISTORY_LENGTH),
            'feature_reg_loss': deque(maxlen=self.MAX_HISTORY_LENGTH),
            'attention_sparsity_loss': deque(maxlen=self.MAX_HISTORY_LENGTH),
            'contrastive_loss': deque(maxlen=self.MAX_HISTORY_LENGTH)
        }
    
    def forward(
        self,
        model_output: Dict,
        labels: torch.Tensor,
        features: Optional[torch.Tensor] = None,
        attention_weights: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算损失
        
        Args:
            model_output: 模型输出字典（包含 logits, final_feature, encoded_sequence 等）
            labels: 真实标签 [B]
            features: 特征（用于对比损失）
            attention_weights: 注意力权重（用于稀疏性损失）
        
        Returns:
            tuple: (total_loss, loss_dict) 其中 loss_dict 包含各部分损失的字典
        
        Raises:
            ValueError: 当输入格式不正确时
        """
        # 输入验证
        if not isinstance(model_output, dict):
            raise TypeError(f"model_output must be a dict, got {type(model_output)}")
        
        if 'logits' not in model_output:
            raise ValueError("model_output must contain 'logits' key")
        
        logits = model_output['logits']
        
        # 验证 batch size 匹配
        if logits.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Batch size mismatch: logits has {logits.shape[0]} samples, "
                f"but labels has {labels.shape[0]} samples"
            )
        
        # 验证 labels 维度
        if labels.dim() != 1:
            raise ValueError(f"labels must be 1D tensor [B], got shape {labels.shape}")
        
        final_feature = model_output.get('final_feature', None)
        encoded_sequence = model_output.get('encoded_sequence', None)
        
        loss_dict = {}
        # 使用张量而不是 Python 浮点数，确保类型一致
        total_loss = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
        
        # 1. 主分类损失
        if self.loss_type == 'focal':
            classification_loss = self.focal_loss(logits, labels)
        else:
            classification_loss = self.cross_entropy_loss(logits, labels)
        
        loss_dict['classification_loss'] = classification_loss
        total_loss = total_loss + classification_loss
        
        # 2. 特征正则化损失
        if self.lambda_feature > 0 and final_feature is not None:
            feature_reg_loss = self.feature_regularization(final_feature)
            loss_dict['feature_reg_loss'] = feature_reg_loss
            total_loss = total_loss + self.lambda_feature * feature_reg_loss
        
        # 3. 注意力稀疏性损失
        if self.use_attention_loss and self.lambda_attention > 0:
            if encoded_sequence is not None:
                attention_sparsity_loss = self.attention_sparsity_loss(encoded_sequence)
                loss_dict['attention_sparsity_loss'] = attention_sparsity_loss
                total_loss = total_loss + self.lambda_attention * attention_sparsity_loss
        
        # 4. 对比损失
        if self.use_contrastive_loss and self.lambda_contrastive > 0:
            if final_feature is not None:
                contrastive_loss = self.contrastive_loss(final_feature, labels)
                loss_dict['contrastive_loss'] = contrastive_loss
                total_loss = total_loss + self.lambda_contrastive * contrastive_loss
        
        loss_dict['total_loss'] = total_loss
        
        # 记录历史（只记录标量值）
        for key, value in loss_dict.items():
            if isinstance(value, torch.Tensor):
                # 如果是多元素张量，先取均值再记录
                if value.numel() > 1:
                    self.loss_history[key].append(value.mean().item())
                else:
                    self.loss_history[key].append(value.item())
        
        # 返回元组格式以匹配训练代码的期望
        return total_loss, loss_dict
    
    def focal_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Focal Loss（标准实现）
        
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
        
        Args:
            logits: 模型输出 [B, num_classes]
            labels: 真实标签 [B]
        
        Returns:
            loss: Focal Loss
        """
        # 计算 softmax 概率
        probs = F.softmax(logits, dim=1)  # [B, num_classes]
        
        # 获取目标类别的概率
        labels_one_hot = F.one_hot(labels, logits.shape[1]).float()  # [B, num_classes]
        p_t = (probs * labels_one_hot).sum(dim=1)  # [B]
        
        # 计算 focal factor: (1 - p_t)^gamma
        focal_factor = (1 - p_t) ** self.focal_gamma  # [B]
        
        # 计算交叉熵：-log(p_t)
        ce_loss = -torch.log(p_t + self.EPSILON)  # [B]
        
        # 应用类别权重
        if self.weights is not None:
            class_weights = self.weights[labels]  # [B]
            ce_loss = ce_loss * class_weights
        
        # Focal Loss: alpha * (1 - p_t)^gamma * CE
        loss = (focal_factor * ce_loss).mean()
        
        return loss
    
    def cross_entropy_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        交叉熵损失（支持 Label Smoothing）
        
        Args:
            logits: 模型输出 [B, num_classes]
            labels: 真实标签 [B]
        
        Returns:
            loss: Cross Entropy Loss
        """
        loss = F.cross_entropy(
            logits,
            labels,
            weight=self.weights if hasattr(self, 'weights') else None,
            label_smoothing=self.label_smoothing
        )
        
        return loss
    
    def feature_regularization(
        self,
        features: torch.Tensor
    ) -> torch.Tensor:
        """
        特征正则化（改进版）
        
        使用特征多样性正则化，鼓励特征维度之间的独立性
        而非简单的 L2 范数正则化
        
        原理：计算特征协方差矩阵的非对角线元素
        非对角线元素越小，表示特征维度之间越独立
        
        Args:
            features: 特征 [B, dim]
        
        Returns:
            loss: 特征多样性正则化损失
        
        Note:
            当 batch size 较小时，协方差矩阵估计可能不稳定
        """
        B, D = features.shape
        
        # Batch size 为 1 时无法计算协方差
        if B < 2:
            return torch.tensor(0.0, device=features.device, dtype=features.dtype)
        
        # Batch size 检查（只在训练模式下警告）
        if self.training and B < self.MIN_BATCH_SIZE_FOR_COV:
            import warnings
            warnings.warn(
                f"Batch size ({B}) is smaller than recommended minimum "
                f"({self.MIN_BATCH_SIZE_FOR_COV}). Covariance matrix estimation "
                f"may be unstable.",
                UserWarning,
                stacklevel=2
            )
        
        # 1. 中心化特征（减去均值）
        features_mean = features.mean(dim=0, keepdim=True)  # [1, D]
        features_centered = features - features_mean  # [B, D]
        
        # 2. 标准化特征（均值为 0，方差为 1）
        features_std = features_centered.std(dim=0, keepdim=True) + self.EPSILON
        features_normalized = features_centered / features_std  # [B, D]
        
        # 3. 计算相关系数矩阵：corr = (1/(B-1)) * F^T * F
        # 按特征维度归一化，衡量特征之间的相关性
        corr_matrix = (features_normalized.T @ features_normalized) / (B - 1)  # [D, D]
        
        # 4. 提取非对角线元素（特征维度之间的相关性）
        # 目标：最小化非对角线元素，鼓励特征独立性
        identity = torch.eye(D, device=features.device)
        off_diag = corr_matrix - identity * corr_matrix.diag().unsqueeze(-1)
        
        # 5. 归一化损失（除以特征维度数）
        diversity_loss = off_diag.pow(2).sum() / (D * (D - 1))
        
        return diversity_loss
    
    def attention_sparsity_loss(
        self,
        encoded_sequence: torch.Tensor
    ) -> torch.Tensor:
        """
        注意力稀疏性损失（序列级）
        
        鼓励注意力权重在序列维度上稀疏，聚焦于关键 token
        
        使用熵来衡量稀疏性：
        - 熵越小，表示注意力越集中（越稀疏）
        - 熵越大，表示注意力越分散（越均匀）
        
        计算方式：
        1. 沿序列维度计算 softmax，得到每个特征的注意力分布
        2. 计算熵：entropy = -sum(p * log(p))
        3. 对所有特征和 batch 取平均
        
        Args:
            encoded_sequence: 编码后的序列 [B, seq_len, dim]
        
        Returns:
            loss: 稀疏性损失（标量）
        
        Note:
            这是序列级稀疏性，鼓励模型在每个特征维度上
            只关注少数关键 token，而非均匀关注所有 token
        """
        B, seq_len, dim = encoded_sequence.shape
        
        # 沿序列维度计算 softmax，得到每个特征的注意力分布
        # probs shape: [B, seq_len, dim]
        # 对于每个样本和每个特征维度，得到一个沿序列长度的概率分布
        probs = F.softmax(encoded_sequence, dim=1)
        
        # 计算熵：entropy = -sum(p * log(p))
        # 沿序列维度求和，得到每个样本每个特征的熵
        entropy = -(probs * torch.log(probs + self.EPSILON)).sum(dim=1)  # [B, dim]
        
        # 对所有样本和特征维度取平均
        sparsity_loss = entropy.mean()
        
        return sparsity_loss
    
    def contrastive_loss(
        self,
        features: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        对比损失（使用 pytorch_metric_learning 的 NTXentLoss）
        
        拉近同类样本，推远异类样本
        
        NTXentLoss (Normalized Temperature-scaled Cross Entropy Loss) 是
        InfoNCE 的改进版本，具有更好的数值稳定性
        
        公式：
        L = -log(exp(sim(f_i, f_i^+) / τ) / Σ_j exp(sim(f_i, f_j) / τ))
        
        Args:
            features: 特征 [B, dim]
            labels: 标签 [B]
        
        Returns:
            loss: 对比损失
        """
        B = features.shape[0]
        
        # Batch size 为 1 时无法计算对比损失
        if B < 2:
            return torch.tensor(0.0, device=features.device, dtype=features.dtype)
        
        # Batch size 检查（只在训练模式下警告）
        if self.training and B < self.MIN_BATCH_SIZE_FOR_COV:
            import warnings
            warnings.warn(
                f"Batch size ({B}) is smaller than recommended minimum "
                f"({self.MIN_BATCH_SIZE_FOR_COV}). Contrastive loss may be unstable.",
                UserWarning,
                stacklevel=2
            )
        
        # 直接使用 pytorch_metric_learning 的 NTXentLoss
        loss_fn = NTXentLoss(temperature=self.temperature)
        return loss_fn(features, labels)
    
    def get_loss_statistics(self) -> Dict[str, float]:
        """获取损失统计信息"""
        stats = {}
        for key, history in self.loss_history.items():
            if len(history) > 0:
                stats[f'{key}_avg'] = sum(history[-100:]) / min(len(history), 100)
                stats[f'{key}_current'] = history[-1] if history else 0
        return stats
    
    def clear_history(self):
        """清空损失历史记录（用于多轮训练）"""
        for key in self.loss_history.keys():
            self.loss_history[key].clear()
    
    def set_lambda(self, lambda_type: str, value: float):
        """
        动态调整损失权重
        
        Args:
            lambda_type: 损失类型 ('feature', 'attention', 'contrastive', 'moe')
            value: 新的权重值
        
        Raises:
            ValueError: 当 lambda_type 不合法时
        """
        if lambda_type == 'feature':
            self.lambda_feature = value
        elif lambda_type == 'attention':
            self.lambda_attention = value
        elif lambda_type == 'contrastive':
            self.lambda_contrastive = value
        else:
            raise ValueError(
                f"Unknown lambda_type: {lambda_type}. "
                f"Must be one of: 'feature', 'attention', 'contrastive'"
            )


class SequenceAttentionLossForMultiLabel(nn.Module):
    """
    多标签版本的序列注意力损失
    
    适用于多分类任务（如检测多种 AI 生成模型）
    """
    
    # 共享常量
    MAX_HISTORY_LENGTH = 1000
    
    def __init__(
        self,
        num_classes: int,
        class_weights: Optional[torch.Tensor] = None,
        pos_weight: Optional[torch.Tensor] = None,
        lambda_feature: float = 0.001,
        lambda_attention: float = 0.01,
        use_attention_loss: bool = True
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.class_weights = class_weights
        self.pos_weight = pos_weight
        self.lambda_feature = lambda_feature
        self.lambda_attention = lambda_attention
        self.use_attention_loss = use_attention_loss
        
        # 记录损失（使用 deque 限制长度，防止内存溢出）
        self.loss_history = {
            'total_loss': deque(maxlen=self.MAX_HISTORY_LENGTH),
            'bce_loss': deque(maxlen=self.MAX_HISTORY_LENGTH),
            'feature_reg_loss': deque(maxlen=self.MAX_HISTORY_LENGTH),
            'attention_sparsity_loss': deque(maxlen=self.MAX_HISTORY_LENGTH),
        }
    
    def forward(
        self,
        model_output: Dict,
        labels: torch.Tensor,
        features: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        计算多标签损失
        
        Args:
            model_output: 模型输出（包含 logits）
            labels: 多标签 [B, num_classes]
            features: 特征
        
        Returns:
            loss_dict: 损失字典
        
        Raises:
            ValueError: 当输入格式不正确时
        """
        # 输入验证
        if not isinstance(model_output, dict):
            raise TypeError(f"model_output must be a dict, got {type(model_output)}")
        
        if 'logits' not in model_output:
            raise ValueError("model_output must contain 'logits' key")
        
        logits = model_output['logits']
        
        # 验证 batch size 匹配
        if logits.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Batch size mismatch: logits has {logits.shape[0]} samples, "
                f"but labels has {labels.shape[0]} samples"
            )
        
        loss_dict = {}
        # 使用张量而不是 Python 浮点数，确保类型一致
        total_loss = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
        
        # 1. BCE Loss
        bce_loss = F.binary_cross_entropy_with_logits(
            logits,
            labels.float(),
            weight=self.class_weights,
            pos_weight=self.pos_weight
        )
        
        loss_dict['bce_loss'] = bce_loss
        total_loss = total_loss + bce_loss
        
        # 2. 特征正则化
        if self.lambda_feature > 0 and features is not None:
            feature_reg_loss = features.norm(p=2, dim=1).mean()
            loss_dict['feature_reg_loss'] = feature_reg_loss
            total_loss = total_loss + self.lambda_feature * feature_reg_loss
        
        loss_dict['total_loss'] = total_loss
        
        # 返回元组格式以匹配训练代码的期望
        return total_loss, loss_dict
    
    def clear_history(self):
        """清空损失历史记录（用于多轮训练）"""
        for key in self.loss_history.keys():
            self.loss_history[key].clear()


def build_sequence_attention_loss(
    loss_type: str = 'hybrid_attention',
    class_weights: Tuple[float, float] = (5.0, 1.0),
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.1,
    lambda_feature: float = 0.001,
    lambda_attention: float = 0.01,
    lambda_contrastive: float = 0.1,
    use_attention_loss: bool = True,
    use_contrastive_loss: bool = True,
    temperature: float = 0.07,
    moe_lambda: float = 1.0
):
    """
    构建序列注意力损失函数
    
    Args:
        loss_type: 损失类型
        class_weights: 类别权重
        focal_gamma: Focal Loss gamma
        label_smoothing: Label Smoothing
        lambda_feature: 特征正则化权重
        lambda_attention: 注意力稀疏性权重
        lambda_contrastive: 对比损失权重
        use_attention_loss: 是否使用注意力损失
        use_contrastive_loss: 是否使用对比损失
        temperature: 对比损失的温度参数
    
    Returns:
        loss_fn: 损失函数
    """
    
    if loss_type == 'hybrid_attention':
        loss_fn = SequenceAttentionLoss(
            loss_type='focal',
            class_weights=class_weights,
            focal_gamma=focal_gamma,
            label_smoothing=label_smoothing,
            lambda_feature=lambda_feature,
            lambda_attention=lambda_attention,
            lambda_contrastive=lambda_contrastive,
            use_attention_loss=use_attention_loss,
            use_contrastive_loss=use_contrastive_loss,
            temperature=temperature
        )
    
    elif loss_type == 'simple':
        loss_fn = SequenceAttentionLoss(
            loss_type='crossentropy',
            class_weights=class_weights,
            label_smoothing=label_smoothing,
            lambda_feature=lambda_feature,
            lambda_attention=lambda_attention,
            lambda_contrastive=0.0,
            use_attention_loss=False,
            use_contrastive_loss=False,
            temperature=temperature
        )
    
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
    
    return loss_fn
