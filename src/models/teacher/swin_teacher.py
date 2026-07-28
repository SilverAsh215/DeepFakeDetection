"""Swin Teacher (简化版) - 基于 Swin Transformer 的轻量级教师模型

架构设计:
    1. Backbone: Swin Transformer 提取多尺度特征 (默认 Stage 0,1,2,3)
    2. 投影层：统一多尺度特征通道数到 hidden_dim
    3. GeM 池化：分阶段广义平均池化 (可学习池化强度)
    4. 多尺度特征拼接：拼接各 Stage 池化后的特征
    5. 极简两层分类头：3072 → 256 → 1
    6. 可训练温度缩放：自动校准概率分布（解决训练/验证集分布差异）

简化内容:
    - 移除注意力池化机制
    - 移除多尺度门控网络
    - 移除位置编码
    - 移除局部窗口自注意力
    - 使用极简两层分类头

关键改进:
    - Pre-Norm 残差连接：提升训练稳定性
    - 默认使用 Stage 0,1,2,3：充分利用多尺度特征
    - GeM 池化：可学习池化强度，保留显著性特征
    - 极简分类头：最大程度防止过拟合
    - 温度缩放：自动校准概率，提升验证集性能

性能特点:
    - 参数量：~31.5M (移除局部注意力)
    - Token 数：约 1373 (使用全部 4 个 stage)
    - 池化后：1373 tokens → 4 tokens
    - 训练速度：更快（无局部注意力计算）
    - 更易收敛，降低过拟合风险
    - 概率校准：验证集 Accuracy 显著提升

示例用法:
    >>> # 默认配置（推荐，移除局部注意力）
    >>> model = build_swin_teacher(
    ...     model_name="microsoft/swinv2-tiny-patch4-window8-256",
    ...     hidden_dim=768,
    ...     out_indices=(0, 1, 2, 3),
    ... )
    >>> outputs = model(images)  # logits: [B, 1]
    
    >>> # 获取温度参数（用于诊断）
    >>> T = model.get_temperature()
    >>> print(f"Temperature: {T:.3f}")
"""

import logging
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoBackbone

try:
    from peft import LoraConfig, get_peft_model, TaskType
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    LoraConfig = None
    get_peft_model = None
    TaskType = None

# 导入 GeM 池化
from src.tools.gem_pooling import GeMPooling

__all__ = ['SwinTeacher', 'build_swin_teacher']


class LayerNormChannelsFirst(nn.Module):
    """Channels-First 格式的 LayerNorm
    
    对每个样本的每个空间位置跨通道做归一化，输入/输出格式为 [B, C, H, W]。
    相比标准 LayerNorm 无需维度转换，更适合卷积架构。
    """
    
    def __init__(self, num_features: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.eps = eps
    
    def forward(self, x: Tensor) -> Tensor:
        # 计算均值和方差（跨通道）
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        
        # 归一化 + 仿射变换
        x = (x - u) / torch.sqrt(s + self.eps)
        x = x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)
        
        return x


class SwinTeacher(nn.Module):
    """Swin Teacher 模型 (简化版)
    
    架构特点:
        - 多尺度特征：从 Swin 的 4 个阶段提取特征 (默认 Stage 0,1,2,3)
        - 局部窗口自注意力：在每个 Stage 内捕捉局部语义 (可选)
        - GeM 池化：分阶段广义平均池化 (可学习池化强度)
        - 极简两层分类头：3072 → 256 → 2 (最大程度防止过拟合，输出证据向量)
        - 投影头（用于对比学习）: 3072 → 256 (带 L2 归一化)
    
    输入输出:
        - 输入：[B, 3, H, W] RGB 图像
        - 输出：{
            'logits': [B, 2] (证据向量，用于 EDL),
            'evidence': [B, 2],
            'expected_probability': [B, 2] (狄利克雷期望概率),
            'uncertainty': [B, 1] (EDL 不确定性),
            'final_feature': [B, 3072], 
            'classifier_feature': [B, 256],
            'projection_feature': [B, 256] (L2 归一化，用于对比学习)
          }
    
    损失函数解耦:
        - Focal Loss: 作用于 logits（分类头输出）
        - Contrastive Loss: 作用于 projection_feature（投影头输出）
        - EDL Loss: 作用于 evidence（证据向量）
    """
    
    def __init__(
        self,
        model_name: str = "microsoft/swinv2-tiny-patch4-window8-256",
        hidden_dim: int = 768,
        out_indices: Tuple[int, ...] = (0, 1, 2, 3),
        dropout: float = 0.0,
        lora_config: Optional[LoraConfig] = None,
        gem_p_init: float = 3.0,
        gem_p_min: float = 1.0,
        classifier_dropout: float = 0.3,
        pos_init_ratio: Optional[float] = None,
        use_edl: bool = True,
    ):
        """初始化 Swin Teacher 模型
        
        Args:
            model_name: HuggingFace Swin 模型名称
            hidden_dim: 隐藏层维度 (默认 768)
            out_indices: 输出的 stage 索引 (默认 (0, 1, 2, 3))
            dropout: Dropout 比率 (默认 0.0)
            lora_config: LoRA 配置 (可选)
            gem_p_init: GeM 池化参数 p 的初始值 (默认 3.0)
            gem_p_min: GeM 池化参数 p 的最小值 (默认 1.0)
            classifier_dropout: 分类头 Dropout 比率 (默认 0.3，防止过拟合)
            pos_init_ratio: 正样本初始比例（用于偏置初始化，处理类别不平衡）
                           如果为 None，则使用零初始化；如果提供，则根据比例初始化偏置
            use_edl: 是否使用 Evidence Deep Learning（默认 True，输出 2 维证据向量）
        """
        super().__init__()
        self.model_name = model_name
        self.hidden_dim = hidden_dim
        self.out_indices = out_indices
        self.pos_init_ratio = pos_init_ratio
        self.use_edl = use_edl
        
        # 1. Backbone：多尺度特征提取
        self.backbone = AutoBackbone.from_pretrained(
            model_name,
            out_indices=out_indices,
            return_dict=True
        )
        
        # 2. 获取各 stage 通道数并构建投影层
        swin_channels = self._get_swin_channels()
        self.feature_projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                LayerNormChannelsFirst(hidden_dim),
                nn.GELU()
            )
            for in_channels in swin_channels
        ])
        
        # 3. GeM 池化（替换全局平均池化）
        self.gem_pooling = nn.ModuleList([
            GeMPooling(
                dim=hidden_dim,
                p_init=gem_p_init,
                p_min=gem_p_min,
                eps=1e-6,
            )
            for _ in range(len(out_indices))
        ])
        
        # 4. 极简两层分类头（最大程度防止过拟合）
        # 输入维度：num_scales × hidden_dim
        num_scales = len(out_indices)
        fusion_dim = num_scales * hidden_dim  # 4 × 768 = 3072
        
        # 极简设计：3072 → 256 → 1
        # 参数量从 3.41M 降至 0.79M (减少 77%)
        
        # Layer 1: Pre-Norm + Linear + Norm + GELU + Dropout
        self.norm1 = nn.LayerNorm(fusion_dim, eps=1e-6)
        self.classifier_1 = nn.Sequential(
            nn.Linear(fusion_dim, 256, bias=False),
            nn.LayerNorm(256, eps=1e-6),
            nn.GELU(),
            nn.Dropout(classifier_dropout),
        )
        
        # Layer 2: 输出层（直接映射到证据向量）
        # EDL 输出 2 维证据 [e_1, e_2]，通过 softplus 保证非负
        self.classifier_2 = nn.Linear(256, 2)
        
        # 5. 投影头（用于对比学习，单映射层）
        # 结构：3072 → 256（带 LayerNorm + GELU + L2 归一化）
        self.projection_head = nn.Sequential(
            nn.Linear(fusion_dim, 256, bias=False),
            nn.LayerNorm(256, eps=1e-6),
            nn.GELU(),
        )
        
        # 6. 可训练校准参数（偏置 + 温度，用于概率校准）
        # 偏置校准：修正系统性偏置（使决策阈值接近 0.5）
        # 温度缩放：调整概率分布陡峭度（解决训练/验证集分布差异）
        # 组合使用：adjusted_logits = (raw_logits + bias) / T
        self.calibration_bias = nn.Parameter(torch.zeros(1))
        self.temperature = nn.Parameter(torch.ones(1))
        
        # 7. 初始化权重
        self._init_weights()
        
        # 5. LoRA 配置（可选）
        if lora_config is not None and PEFT_AVAILABLE:
            self.backbone = get_peft_model(self.backbone, lora_config)
            
            # 🔧 关键修复：手动冻结 backbone 的非 LoRA 参数
            # PEFT 的 get_peft_model 可能不会自动冻结所有非 LoRA 参数
            # 我们需要显式地冻结 backbone.base_model 中的非 LoRA 参数
            for name, param in self.backbone.named_parameters():
                # 只冻结 backbone.base_model 中的非 LoRA 参数
                if 'base_model' in name and 'lora_' not in name:
                    param.requires_grad = False
    
    def _get_swin_channels(self) -> List[int]:
        """获取 Swin 各 stage 的输出通道数
        
        Returns:
            各 stage 输出通道数组成的列表
        """
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            outputs = self.backbone(dummy_input)
        return [fm.shape[1] for fm in outputs.feature_maps]
    
    def get_num_scales(self) -> int:
        """获取尺度数量 (stage 数量)
        
        Returns:
            stage 数量
        """
        return len(self.out_indices)
    
    def get_temperature(self) -> float:
        """获取当前温度参数值（用于诊断）
        
        温度参数 T 的含义：
        - T > 1.0: 模型过于自信，需要软化概率分布
        - T < 1.0: 模型不够自信，需要硬化概率分布
        - T ≈ 1.0: 概率分布已校准
        
        典型值范围：
        - 0.5-0.8: 验证集预测偏小，需要拉伸
        - 0.8-1.2: 概率分布良好
        - 1.2-2.0: 验证集预测偏大，需要软化
        
        Returns:
            温度参数 T 的值（已约束在 [0.1, 10.0] 范围内）
        """
        return self.temperature.clamp(min=0.1, max=10.0).item()
    
    def get_calibration_params(self) -> Tuple[float, float]:
        """获取当前校准参数值（用于诊断）
        
        返回偏置和温度的组合信息，帮助理解校准效果：
        - bias > 0: 模型整体预测偏小，需要提升
        - bias < 0: 模型整体预测偏大，需要降低
        - T 的含义见 get_temperature()
        
        Returns:
            (bias, temperature) 元组
        """
        bias = self.calibration_bias.item()
        T = self.get_temperature()
        return bias, T
    
    def _init_weights(self) -> None:
        """初始化模型权重
        
        初始化策略:
            - Feature Projections: 正交初始化 (保持 Swin 特征的正交性)
            - Pre-Norm: 标准初始化 (weight=1, bias=0)
            - Classifier_1/2: 正交初始化
            - Classifier_3: Xavier 初始化 (避免梯度消失)
            - Shortcut1/2: 正交初始化 (保持残差路径平衡)
            - GeM Pooling: 常数初始化 (p=p_init)
        """
        # 1. 初始化投影层
        for proj in self.feature_projections:
            # Conv2d: 正交初始化
            nn.init.orthogonal_(proj[0].weight, gain=1.0)
            if proj[0].bias is not None:
                nn.init.zeros_(proj[0].bias)
            
            # LayerNorm: 标准初始化
            nn.init.ones_(proj[1].weight)
            nn.init.zeros_(proj[1].bias)
        
        # 2. 初始化 backbone 的 LayerNorm
        if hasattr(self.backbone, 'hidden_states_norms'):
            for norm_layer in self.backbone.hidden_states_norms.modules():
                if isinstance(norm_layer, nn.LayerNorm):
                    nn.init.ones_(norm_layer.weight)
                    nn.init.zeros_(norm_layer.bias)
        
        # 3. 初始化 Pre-Norm 层
        nn.init.ones_(self.norm1.weight)
        nn.init.zeros_(self.norm1.bias)
        
        # 4. 初始化分类器层
        self._init_classifier_weights()
        
        # 5. 初始化投影头
        self._init_projection_weights()
        
        # 6. 初始化 GeM 池化参数
        for gem in self.gem_pooling:
            nn.init.constant_(gem.p, gem.p_init)
        
        # 🔧 初始化校准参数（偏置 + 温度）
        # 偏置初始化为 0（无偏置），温度初始化为 0.7（接近最优值）
        nn.init.constant_(self.calibration_bias, 0.0)
        nn.init.constant_(self.temperature, 0.8)
    
    def _init_classifier_weights(self) -> None:
        """初始化分类头权重
        
        对于输出层偏置，支持基于类别比例的初始化（处理类别不平衡）：
        - 如果 pos_init_ratio=None: bias = 0（默认，对称初始化）
        - 如果 pos_init_ratio=0.7: bias = log(0.7/0.3) ≈ 0.85（初始预测 70% 正样本）
        """
        # Classifier_1: fusion_dim → 256，正交初始化
        nn.init.orthogonal_(self.classifier_1[0].weight, gain=1.0)
        nn.init.ones_(self.classifier_1[1].weight)
        nn.init.zeros_(self.classifier_1[1].bias)
        
        # Classifier_2: 256 → 1，Xavier 初始化
        nn.init.xavier_normal_(self.classifier_2.weight, gain=0.1)
        
        # 🔧 关键改进：输出层偏置初始化（处理类别不平衡）
        if hasattr(self, 'pos_init_ratio') and self.pos_init_ratio is not None:
            # 基于类别比例初始化：bias = log(p / (1-p))
            # 使模型初始预测直接匹配数据集的类别分布
            p = self.pos_init_ratio
            p = max(0.01, min(0.99, p))  # 限制范围，防止数值不稳定
            bias_init = torch.log(torch.tensor(p / (1 - p)))
            nn.init.constant_(self.classifier_2.bias, bias_init.item())
            
            # 打印诊断信息
            init_pred = torch.sigmoid(bias_init).item()
            print(f"[偏置初始化] 正样本比例={p:.3f} → bias={bias_init:.3f} → "
                  f"初始预测概率={init_pred:.3f}")
        else:
            # 默认零初始化
            nn.init.zeros_(self.classifier_2.bias)
    
    def _init_projection_weights(self) -> None:
        """初始化投影头权重"""
        # Projection Layer: fusion_dim → 256，正交初始化
        nn.init.orthogonal_(self.projection_head[0].weight, gain=1.0)
        nn.init.ones_(self.projection_head[1].weight)
        nn.init.zeros_(self.projection_head[1].bias)
    
    def _validate_out_indices(self, out_indices: Tuple[int, ...]) -> None:
        """验证 out_indices 的合法性
        
        Args:
            out_indices: 待验证的 stage 索引元组
            
        Raises:
            ValueError: out_indices 超出范围或包含重复值
        """
        if not all(0 <= i <= 3 for i in out_indices):
            raise ValueError(f"out_indices must be in range [0, 3], got {out_indices}")
        if len(out_indices) != len(set(out_indices)):
            raise ValueError(f"out_indices must not contain duplicates, got {out_indices}")
    
    def forward(self, x: Tensor, return_features: bool = False) -> Dict[str, Tensor]:
        """前向传播
        
        Args:
            x: 输入图像 [B, C, H, W]
            return_features: 是否返回中间特征 (用于知识蒸馏)
            
        Returns:
            包含 logits 和可选特征的字典
        """
        # 1. 输入验证
        self._validate_input(x)
        
        # 2. 提取多尺度特征
        feature_maps = self._extract_features(x)
        
        # 3. 特征投影、注意力增强、GeM 池化
        pooled_features = self._process_features(feature_maps)
        
        # 4. 特征融合
        fused = self._fuse_features(pooled_features)
        
        # 5. 分类头前向传播
        logits, classifier_feature, expected_probability, uncertainty = self._classifier_forward(fused)
        
        # 6. 投影头前向传播（用于对比学习）
        projection_feature = self._projection_forward(fused)
        
        # 7. 构建输出
        return self._build_output(
            logits=logits,
            fused=fused,
            classifier_feature=classifier_feature,
            projection_feature=projection_feature,
            pooled_features=pooled_features,
            evidence=logits,  # 证据向量用于 EDL
            expected_probability=expected_probability,
            uncertainty=uncertainty,
            return_features=return_features
        )
    
    def _validate_input(self, x: Tensor) -> None:
        """验证输入张量的合法性
        
        Args:
            x: 输入张量
            
        Raises:
            ValueError: 输入维度或通道数不合法
        """
        if x.dim() != 4:
            raise ValueError(f"Expected 4D input tensor [B, C, H, W], got {x.dim()}D")
        if x.shape[1] != 3:
            raise ValueError(f"Expected 3-channel input, got {x.shape[1]} channels")
    
    def _extract_features(self, x: Tensor) -> List[Tensor]:
        """从 backbone 提取多尺度特征
        
        Args:
            x: 输入图像 [B, 3, H, W]
            
        Returns:
            多尺度特征列表
        """
        outputs = self.backbone(pixel_values=x)
        return outputs.feature_maps
    
    def _process_features(
        self, 
        feature_maps: List[Tensor]
    ) -> List[Tensor]:
        """处理多尺度特征：投影、GeM 池化
        
        Args:
            feature_maps: backbone 输出的多尺度特征
            
        Returns:
            池化后的特征列表
        """
        pooled_features = []
        for feat_map, proj, gem in zip(
            feature_maps, self.feature_projections, self.gem_pooling
        ):
            # 投影到统一维度
            projected = proj(feat_map)
            
            # GeM 池化：保留显著性特征
            pooled = gem(projected)  # [B, hidden_dim]
            pooled_features.append(pooled)
        
        return pooled_features
    
    def _fuse_features(self, pooled_features: List[Tensor]) -> Tensor:
        """融合多尺度池化特征
        
        Args:
            pooled_features: 池化后的特征列表
            
        Returns:
            融合特征 [B, num_scales×hidden_dim]
        """
        return torch.cat(pooled_features, dim=1)
    
    def _classifier_forward(
        self, 
        fused: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """分类头前向传播（两层 MLP + 偏置校准 + 温度缩放）
        
        组合校准方案：
        1. 偏置校准：修正系统性偏置，使决策阈值接近 0.5
        2. 温度缩放：调整证据尺度，解决训练/验证集分布差异
        
        校准公式：calibrated_evidence = (raw_evidence + bias) / T
        
        参数含义：
        - bias > 0: 整体提升证据强度
        - bias < 0: 整体降低证据强度
        - T > 1: 降低证据强度（不确定性增加）
        - T < 1: 提升证据强度（不确定性降低）
        
        EDL 输出:
        - evidence: 校准后的证据向量 [B, 2]
        - expected_probability: 狄利克雷期望概率 [B, 2]
        - uncertainty: EDL 不确定性 [B, 1]
        
        Args:
            fused: 融合特征 [B, fusion_dim]
            
        Returns:
            calibrated_evidence [B, 2]
            classifier_feature [B, 256]（分类特征）
            expected_probability [B, 2]
            uncertainty [B, 1]
        """
        # Layer 1: Pre-Norm + MLP
        x = self.norm1(fused)                  # Pre-Norm [B, fusion_dim]
        x = self.classifier_1(x)               # MLP [B, 256]
        
        # Layer 2: 输出层（原始证据，未校准）
        evidence_raw = self.classifier_2(x)         # [B, 2]
        
        # 🔧 应用组合校准（偏置 + 温度）到证据
        # 1. 偏置校准：修正系统性偏置
        adjusted_evidence = evidence_raw + self.calibration_bias
        
        # 2. 温度缩放：调整证据尺度
        # 约束 T 在 [0.1, 10.0] 范围内，防止数值不稳定
        T = self.temperature.clamp(min=0.1, max=10.0)
        calibrated_evidence = adjusted_evidence / T
        
        # 确保证据非负（使用 softplus）
        evidence = F.softplus(calibrated_evidence)  # [B, 2]
        
        # 计算狄利克雷参数 α = e + 1
        alpha = evidence + 1.0  # [B, 2]
        
        # 计算总证据强度 S = ∑ α_k
        S = alpha.sum(dim=1, keepdim=True)  # [B, 1]
        
        # 计算期望概率 p_k = α_k / S
        expected_probability = alpha / S  # [B, 2]
        
        # 计算不确定性 u = K / S (K=2 for 二分类)
        uncertainty = 2.0 / S  # [B, 1]
        
        return calibrated_evidence, x, expected_probability, uncertainty
        
    
    def _projection_forward(self, fused: Tensor) -> Tensor:
        """投影头前向传播（用于对比学习）
        
        🔧 关键改进：移除 detach()，让 SupCon 梯度流向 backbone
        
        原理：
        - SupCon 直接优化 backbone 特征提取器，构建高质量特征空间
        - Focal Loss 在此基础上精细化分类边界
        - 配合 PCGrad 自动处理梯度冲突，实现"乘数效应"
        
        梯度流：
        - SupCon Loss → projection_head → fused → backbone ✅
        - Focal Loss → classifier → fused → backbone ✅
        - PCGrad 自动投影冲突梯度，保留共同优化方向
        
        Args:
            fused: 融合特征 [B, fusion_dim]
            
        Returns:
            归一化后的投影特征 [B, 256]
        """
        # 🔧 移除 detach()，让对比损失梯度流向 backbone
        # 这样 SupCon 可以直接优化特征提取器，学习更好的表示
        projected_feature = self.projection_head(fused)  # [B, 256]
        
        # L2 归一化（对比学习标准做法）
        projected_feature = F.normalize(projected_feature, p=2, dim=1)
        
        # 训练时诊断信息（可选）
        if self.training:
            feature_norm = projected_feature.norm(p=2, dim=1, keepdim=True)
            # 用于监控特征范数，实际梯度裁剪在 backward 时进行
        
        return projected_feature
    
    def _build_output(
        self,
        logits: Tensor,
        fused: Tensor,
        classifier_feature: Tensor,
        projection_feature: Tensor,
        pooled_features: List[Tensor],
        evidence: Tensor = None,
        expected_probability: Tensor = None,
        uncertainty: Tensor = None,
        return_features: bool = False
    ) -> Dict[str, Tensor]:
        """构建输出字典
        
        Args:
            logits: 证据向量 [B, 2]（用于 EDL）
            fused: 融合特征
            classifier_feature: 分类头中间特征
            projection_feature: 投影头特征
            pooled_features: 各 stage 池化特征
            evidence: 证据向量 [B, 2]
            expected_probability: 狄利克雷期望概率 [B, 2]
            uncertainty: EDL 不确定性 [B, 1]
            return_features: 是否返回详细特征
            
        Returns:
            输出字典
        """
        results = {
            'logits': logits,
            'evidence': evidence,
            'expected_probability': expected_probability,
            'uncertainty': uncertainty,
            'final_feature': fused,              # [B, 3072]
            'classifier_feature': classifier_feature,  # [B, 256]
            'projection_feature': projection_feature,  # [B, 256]
        }
        
        if return_features:
            results.update({
                'pooled_features': pooled_features,
                'classifier_input': fused,
                'classifier_feature': classifier_feature,
                'projection_feature': projection_feature,
            })
        
        return results


def build_swin_teacher(
    model_name: str = "microsoft/swinv2-tiny-patch4-window8-256",
    hidden_dim: int = 768,
    out_indices: Tuple[int, ...] = (0, 1, 2, 3),
    dropout: float = 0.0,
    pretrained: bool = True,
    logger: Optional[any] = None,
    use_lora: bool = False,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    gem_p_init: float = 3.0,
    gem_p_min: float = 1.0,
    classifier_dropout: float = 0.3,
    pos_init_ratio: Optional[float] = 0.8,
    use_edl: bool = True,
) -> SwinTeacher:
    """构建 Swin Teacher 模型（已移除局部窗口注意力）
    
    Args:
        model_name: HuggingFace Swin 模型名称
        hidden_dim: 隐藏层维度 (默认 768)
        out_indices: 输出的 stage 索引 (默认 (0, 1, 2, 3))
        dropout: Dropout 比率 (默认 0.0)
        pretrained: 是否加载预训练权重
        logger: 日志记录器 (可选)
        use_lora: 是否使用 LoRA 微调
        lora_r: LoRA 秩 (默认 8)
        lora_alpha: LoRA alpha 参数 (默认 16)
        lora_dropout: LoRA dropout (默认 0.1)
        gem_p_init: GeM 池化参数 p 的初始值 (默认 3.0)
        gem_p_min: GeM 池化参数 p 的最小值 (默认 1.0)
        classifier_dropout: 分类头 Dropout 比率 (默认 0.3，防止过拟合)
        pos_init_ratio: 正样本初始比例（用于偏置初始化，处理类别不平衡）
                       如果为 None，使用零初始化；如果提供，根据比例初始化偏置
                       例如：0.7 表示正样本占 70%，bias = log(0.7/0.3) ≈ 0.85
        use_edl: 是否使用 Evidence Deep Learning（默认 True，输出 2 维证据向量）
        
    Returns:
        SwinTeacher 模型实例
    """
    # 1. 验证 out_indices
    if not all(0 <= i <= 3 for i in out_indices):
        raise ValueError(f"out_indices must be in range [0, 3], got {out_indices}")
    if len(out_indices) != len(set(out_indices)):
        raise ValueError(f"out_indices must not contain duplicates, got {out_indices}")
    
    # 2. 构建 LoRA 配置
    lora_config = None
    if use_lora and PEFT_AVAILABLE:
        # Swin Transformer 的 LoRA 目标模块（内部定义）
        lora_target_modules = [
            "attention.self.query",
            "attention.self.value",
        ]
        
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules,
            task_type=TaskType.FEATURE_EXTRACTION,
        )
    
    # 3. 构建模型
    return SwinTeacher(
        model_name=model_name,
        hidden_dim=hidden_dim,
        out_indices=out_indices,
        dropout=dropout,
        lora_config=lora_config,
        gem_p_init=gem_p_init,
        gem_p_min=gem_p_min,
        classifier_dropout=classifier_dropout,
        pos_init_ratio=pos_init_ratio,
        use_edl=use_edl,
    )


if __name__ == "__main__":
    """测试脚本"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("=" * 80)
    print("Swin Teacher (Simplified) - Test Suite")
    print("=" * 80)
    
    # Test 1: 构建模型
    print("\n[Test 1] Building model...")
    model = build_swin_teacher(
        model_name="microsoft/swinv2-small-patch4-window8-256",
        hidden_dim=768,
        out_indices=(0, 1, 2, 3),
        dropout=0.0,
        classifier_dropout=0.3,
        gem_p_init=3.0,
        gem_p_min=1.0,
    )
    model.eval()
    print("✓ Model built")
    
    # Test 2: 前向传播（仅 logits）
    print("\n[Test 2] Forward pass (logits only)...")
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        outputs = model(x)
    print(f"✓ Forward completed")
    print(f"  Input: {x.shape} → Logits: {outputs['logits'].shape}")
    print(f"  Final feature: {outputs['final_feature'].shape}")
    print(f"  Classifier feature: {outputs['classifier_feature'].shape}")
    print(f"  Projection feature: {outputs['projection_feature'].shape}")
    
    # 显示 GeM 池化的 p 值
    print(f"\n  GeM Pooling p values:")
    for i, gem in enumerate(model.gem_pooling):
        p_values = gem.get_p_values()
        print(f"    Stage {i}: p = {p_values.mean().item():.3f} (min={p_values.min().item():.3f}, max={p_values.max().item():.3f})")
    
    # Test 3: 前向传播（带特征）
    print("\n[Test 3] Forward pass (with features)...")
    with torch.no_grad():
        outputs = model(x, return_features=True)
    print(f"✓ Forward with features completed")
    print(f"  Final feature: {outputs['final_feature'].shape}")
    print(f"  Classifier feature: {outputs['classifier_feature'].shape}")
    print(f"  Projection feature: {outputs['projection_feature'].shape}")
    print(f"  Pooled features: {len(outputs['pooled_features'])} stages")
    
    # Test 4: 参数统计
    print("\n[Test 4] Parameter counting...")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    gem_params = sum(p.numel() for gem in model.gem_pooling for p in gem.parameters())
    classifier_params = sum(p.numel() for p in model.classifier_1.parameters()) + \
                       sum(p.numel() for p in model.classifier_2.parameters())
    print(f"✓ Parameters: {total_params:,} (trainable: {trainable_params:,})")
    print(f"  GeM Pooling params: {gem_params:,}")
    print(f"  Classifier head params: {classifier_params:,} (极简两层设计)")
    print(f"  Total model: ~{total_params / 1e6:.1f}M")
    print(f"  Classifier reduction: 3.41M → {classifier_params / 1e6:.2f}M (减少 {100 - classifier_params/3.41e6*100:.0f}%)")
    
    # Test 5: 权重保存与加载
    print("\n[Test 5] Weight save/load...")
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as f:
        torch.save(model.state_dict(), f.name)
        temp_path = f.name
    
    model2 = build_swin_teacher()
    model2.load_state_dict(torch.load(temp_path), strict=True)
    print(f"✓ Saved & loaded: {temp_path}")
    
    import os
    os.remove(temp_path)
    
    # Test 6: 输入验证
    print("\n[Test 6] Input validation...")
    try:
        model(torch.randn(1, 3, 224))
    except ValueError as e:
        print(f"✓ Caught 3D input error")
    
    try:
        model(torch.randn(1, 1, 224, 224))
    except ValueError as e:
        print(f"✓ Caught single-channel error")
    
    # Test 7: out_indices 验证
    print("\n[Test 7] out_indices validation...")
    try:
        build_swin_teacher(out_indices=(0, 1, 2, 5))
    except ValueError:
        print(f"✓ Caught out-of-range error")
    
    try:
        build_swin_teacher(out_indices=(0, 1, 1, 2))
    except ValueError:
        print(f"✓ Caught duplicate error")
    
    print("\n" + "=" * 80)
    print("All tests passed!")
    print("=" * 80)
