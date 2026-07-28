"""
GeM (Generalized Mean) Pooling

广义平均池化模块，通过可学习参数 p 控制池化强度。

公式：f_GeM(X) = (1/|X| * Σ(|x|^p))^(1/p)

特性：
    - p = 1: 等价于全局平均池化 (GAP)
    - p → ∞: 等价于全局最大池化 (GMP)
    - p > 1: 保留更多显著性特征（推荐）

优势：
    - 可学习池化强度：自适应调整特征聚合策略
    - 保留显著性特征：相比 GAP 能更好地捕捉局部伪造痕迹
    - 计算高效：仅增加少量可学习参数
    - 已在 Swin、DinoV3 等 SOTA 模型中验证

示例：
    >>> # 创建 GeM 池化层
    >>> gem = GeMPooling(dim=384, p_init=3.0)
    
    >>> # ViT 格式输入 [B, N, C]
    >>> x_vit = torch.randn(4, 197, 384)
    >>> out_vit = gem(x_vit)  # [4, 384]
    
    >>> # CNN 格式输入 [B, C, H, W]
    >>> x_cnn = torch.randn(4, 384, 14, 14)
    >>> out_cnn = gem(x_cnn)  # [4, 384]

作者：DeepFakeDetection Team
"""

import torch
import torch.nn as nn
from torch import Tensor


class GeMPooling(nn.Module):
    """GeM (Generalized Mean) Pooling
    
    广义平均池化，通过可学习参数 p 控制池化强度。
    
    Args:
        dim: 特征维度
        p_init: p 的初始值（默认 3.0，>1 保留显著性特征）
        p_min: p 的最小值（默认 1.0，确保数值稳定性）
        eps: 数值稳定性参数（默认 1e-6）
    
    Example:
        >>> # 创建 GeM 池化层
        >>> gem = GeMPooling(dim=384, p_init=3.0, p_min=1.0)
        
        >>> # ViT 格式输入 [B, N, C]
        >>> x = torch.randn(4, 197, 384)
        >>> out = gem(x)  # [4, 384]
    """
    
    def __init__(
        self,
        dim: int,
        p_init: float = 3.0,
        p_min: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.p_init = p_init
        self.p_min = p_min
        self.eps = eps
        
        # 可学习的 p 参数（每个特征维度独立学习）
        self.p = nn.Parameter(torch.ones(dim) * p_init)
    
    def forward(self, x: Tensor) -> Tensor:
        """GeM Pooling 前向传播
        
        Args:
            x: 输入特征
                - ViT 格式：[B, N, C] (batch, sequence, channels)
                - CNN 格式：[B, C, H, W] (batch, channels, height, width)
        
        Returns:
            池化后的特征 [B, C]
        
        Raises:
            ValueError: 如果输入维度不支持
        """
        # 确保 p >= p_min 以保证数值稳定性
        p_clamped = self.p.clamp(min=self.p_min)
        
        if x.dim() == 3:
            # ViT 格式：[B, N, C]
            # GeM 池化：(1/N * Σ(|x|^p))^(1/p)
            x_abs = x.abs()
            x_powered = x_abs.pow(p_clamped.view(1, 1, -1))
            x_mean = x_powered.mean(dim=1, keepdim=True)
            x_gem = (x_mean + self.eps).pow(1.0 / p_clamped.view(1, 1, -1))
            return x_gem.squeeze(1)
        
        elif x.dim() == 4:
            # CNN 格式：[B, C, H, W]
            # GeM 池化：(1/(H*W) * Σ(|x|^p))^(1/p)
            x_abs = x.abs()
            x_powered = x_abs.pow(p_clamped.view(1, -1, 1, 1))
            x_mean = x_powered.mean(dim=[2, 3], keepdim=True)
            x_gem = (x_mean + self.eps).pow(1.0 / p_clamped.view(1, -1, 1, 1))
            return x_gem.squeeze(-1).squeeze(-1)
        
        else:
            raise ValueError(
                f"Unsupported input dimension: {x.dim()}. "
                f"Expected 3D [B, N, C] or 4D [B, C, H, W]"
            )
    
    def extra_repr(self) -> str:
        """返回模块的额外表示信息"""
        return (
            f'dim={self.dim}, '
            f'p_init={self.p_init}, '
            f'p_min={self.p_min}, '
            f'eps={self.eps}'
        )
