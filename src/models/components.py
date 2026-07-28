"""
Shared Model Components for Dino + Swin Feature Fusion

This module contains reusable neural network components shared across
teacher and student models in the EKD knowledge distillation framework.

Components:
-----------
- GatedAttention: Cross-attention with gating for CLS → Patch token fusion
- GateMLP: Feature-level gating MLP with Tanh activation
"""

import torch
import torch.nn as nn
from torch import Tensor

# Gate constants (consistent across teacher and student)
GATE_SCALE = 0.3   # Maps gate_raw from [-1, 1] to [0.2, 0.8]
GATE_BIAS = 0.5


class GatedAttention(nn.Module):
    """Gated cross-attention aggregation module.

    Performs learnable cross-attention where a query token (e.g., CLS)
    attends to patch tokens with multi-head attention and output projection.

    Args:
        embed_dim: Feature dimension
        num_heads: Number of attention heads (default 8)
        dropout: Attention dropout rate (default 0.0)
    """

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(dropout)

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, query: Tensor, key: Tensor, value: Tensor,
                need_weights: bool = False, average_attn_weights: bool = True):
        """
        Args:
            query: [B, 1, C] - query token (e.g., CLS)
            key:   [B, N, C] - patch tokens
            value: [B, N, C] - patch tokens

        Returns:
            out: [B, 1, C] - aggregated feature
            attn_weights: [B, num_heads, 1, N] or None
        """
        B, N, C = key.shape

        # Pre-norm
        query = self.norm(query)
        key = self.norm(key)
        value = self.norm(value)

        # QKV projection
        qkv = self.qkv(query).reshape(B, 1, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, self.head_dim)
        q = qkv[0]  # [B, num_heads, 1, head_dim]
        k = self.qkv(key).reshape(B, N, 1, self.num_heads, self.head_dim).permute(2, 0, 3, 1, self.head_dim)[0]
        v = self.qkv(value).reshape(B, N, 1, self.num_heads, self.head_dim).permute(2, 0, 3, 1, self.head_dim)[0]

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, num_heads, 1, N]
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # Weighted aggregation + projection
        x = (attn @ v).transpose(1, 2).reshape(B, 1, C)  # [B, 1, C]
        x = self.proj(x)
        x = self.proj_drop(x)

        if need_weights:
            return x, attn
        return x, None


class GateMLP(nn.Module):
    """Feature-level gating MLP with Tanh activation.

    Learns a scalar gate value per feature vector, used to modulate
    the contribution of fused features in residual connections.

    Args:
        embed_dim: Input feature dimension
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, 1)
        )
        self.input_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Compute gate values.

        Args:
            x: [B, N, C] or [B, C] - input features

        Returns:
            gate values in [-1, 1] after Tanh
        """
        x_norm = self.input_norm(x)
        gate_raw = self.mlp(x_norm)
        return gate_raw.tanh()
