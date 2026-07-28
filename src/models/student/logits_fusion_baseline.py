"""
Logits-Based Lightweight Fusion Baseline - 基于 Logits 的轻量融合基线模型

设计目标：
1. 作为蒸馏的基线模型，用于对比
2. 简单高效的 Logits 融合策略
3. 轻量级设计，参数量少
4. 专注于 Dino Teacher + Swin Teacher 双教师融合

融合策略：
1. 从 2 位教师（Dino + Swin）提取 Logits
2. 使用可学习权重进行加权平均
3. 简单的特征融合 + 分类头

与 SequenceAttention 的区别：
- 不使用复杂的 Transformer 注意力
- 仅使用 Logits 层面的融合
- 参数量更少，推理更快

教师模型：
- Dino Teacher: 基于 DinoV3 的全局语义特征
- Swin Teacher: 基于 SwinV2 的多尺度局部特征
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import List, Dict, Optional, Tuple
from Dinov3.model_loader import load_dinov3
from transformers import AutoBackbone

from ..components import GatedAttention, GateMLP, GATE_SCALE, GATE_BIAS
from src.tools.gem_pooling import GeMPooling


# ========== 特征投影模块（与 Swin Teacher 一致） ==========
class FeatureProjection(nn.Module):
    """特征投影 + 归一化（与 Swin Teacher 一致）"""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
    
    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.norm(self.conv(x)))


class LogitsFusionBaseline(nn.Module):
    """
    基于 Logits 的轻量融合基线模型
    
    架构设计：
    1. 4 个教师特征提取器（与教师模型相同）
    2. 简单的特征投影层
    3. Logits 加权融合
    4. 轻量级分类头
    
    核心思想：
    - 使用简单的加权平均融合 4 位教师的 Logits
    - 学习每个教师的重要性权重
    - 作为蒸馏模型的基线对比
    """
    
    def __init__(
        self,
        use_srm: bool = False,  # ❌ 不使用 SRM（专注于 Dino + Swin）
        use_frequency: bool = False,  # ❌ 不使用频域（专注于 Dino + Swin）
        use_swin: bool = True,  # ✅ 使用 Swin
        hidden_dim: int = 768,  # ✅ 增大维度，匹配 Swin Teacher
        dropout: float = 0.2,  # ✅ 降低 dropout，保留更多信息
        fusion_type: str = 'learned'  # ✅ 学习级融合
    ):
        """
        Args:
            use_srm: 是否使用 SRM（默认 False，专注于 Dino + Swin）
            use_frequency: 是否使用频域（默认 False，专注于 Dino + Swin）
            use_swin: 是否使用 Swin（默认 True）
            hidden_dim: 隐藏维度（默认 768，匹配 Swin Teacher）
            dropout: Dropout 比率（默认 0.2）
            fusion_type: 融合类型 ('weighted_avg' 或 'learned')
        """
        super().__init__()
        
        self.use_srm = use_srm
        self.use_frequency = use_frequency
        self.use_swin = use_swin
        self.hidden_dim = hidden_dim
        self.fusion_type = fusion_type
        
        # ========== 1. DinoV3 特征提取器（与 Dino Teacher 一致的特征处理） ==========
        self.dino_encoder = load_dinov3(
            'dinov3_vits16',
            "./pre-trained/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
        )
        
        # Dino 特征后处理（与 Dino Teacher 一致）
        # 1. 门控注意力聚合（CLS + Patch tokens）
        self.dino_global_query = nn.Parameter(torch.zeros(1, 1, 384))
        nn.init.normal_(self.dino_global_query, std=0.02)
        self.dino_gated_attention = GatedAttention(embed_dim=384, num_heads=6, dropout=0.0)
        self.dino_attention_norm = nn.LayerNorm(384)
        
        # 2. 特征级门控融合
        self.dino_gate_mlp = GateMLP(embed_dim=384)
        
        # 3. MLP 分类头
        self.dino_classifier_1 = nn.Sequential(
            nn.Linear(384, 384),
            nn.GELU()
        )
        self.dino_classifier_2 = nn.Linear(384, 2)  # 2 维证据向量
        
        # 4. 残差连接
        self.dino_residual_norm = nn.LayerNorm(384)
        self.dino_residual_proj = nn.Linear(384, 2)
        
        # 5. 温度校准
        self.dino_log_temperature = nn.Parameter(torch.tensor(0.0))
        
        # 6. 投影到隐藏维度
        self.dino_proj = nn.Linear(2, hidden_dim)
        
        # ========== 2. SwinV2 Transformer 特征提取器（与 Swin Teacher 一致的特征处理） ==========
        if self.use_swin:
            self.swin_encoder = AutoBackbone.from_pretrained(
                "microsoft/swinv2-tiny-patch4-window8-256",  # SwinV2 Tiny（与 Swin Teacher 一致）
                out_indices=(0, 1, 2, 3)
            )
            
            # Swin 特征后处理（与 Swin Teacher 一致）
            # 1. 多尺度特征投影 + GeM 池化
            swin_hidden_dim = 768  # SwinV2 Tiny 的隐藏维度
            self.swin_feature_projections = nn.ModuleList([
                FeatureProjection(ch, swin_hidden_dim)
                for ch in [192, 384, 768, 768]  # SwinV2 Tiny 各 stage 输出通道
            ])
            self.swin_gem_pooling = nn.ModuleList([
                GeMPooling(dim=swin_hidden_dim, p_init=3.0)
                for _ in range(4)
            ])
            
            # 2. 特征融合
            self.swin_fusion = nn.Sequential(
                nn.Linear(swin_hidden_dim * 4, swin_hidden_dim),
                nn.LayerNorm(swin_hidden_dim),
                nn.GELU()
            )
            
            # 3. 分类头
            self.swin_classifier = nn.Linear(swin_hidden_dim, 2)
            
            # 4. 投影到隐藏维度
            self.swin_proj = nn.Linear(2, hidden_dim)
            
            self._swin_initialized = False
        else:
            self.swin_encoder = None
            self.swin_proj = None
        
        # ❌ 移除 SRM 和 Frequency 模块（专注于 Dino + Swin 双教师）
        self.srm_encoder = None
        self.freq_module = None
        
        # ========== 3. 教师权重学习（用于 Logits 融合） ==========
        num_teachers = 2  # Dino + Swin（固定 2 位教师）
        if self.use_swin:
            num_teachers = 2
        else:
            num_teachers = 1  # 只有 Dino
        
        # 可学习的教师权重
        if fusion_type == 'learned':
            self.teacher_weights = nn.Parameter(torch.ones(num_teachers))
        else:
            # 固定权重（平均）
            self.register_buffer('teacher_weights', torch.ones(num_teachers) / num_teachers)
        
        # 6. 特征融合层
        self.feature_fusion = nn.Sequential(
            nn.Linear(hidden_dim * num_teachers, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # 7. 分类头
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2)
        )
        
        # 8. 为每位教师创建 Logits 投影层（用于蒸馏）
        # 只保留 Dino 和 Swin 的投影层
        self.logits_projections = nn.ModuleDict()
        if self.use_swin:
            self.logits_projections['swin'] = nn.Linear(2, hidden_dim)
        self.logits_projections['dino'] = nn.Linear(2, hidden_dim)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def extract_dino_features(self, x):
        """
        提取 DinoV3 特征（与 Dino Teacher 一致的处理流程）
        
        处理流程：
        1. 提取 CLS token + Patch tokens
        2. 门控注意力聚合（Global Query + Patch tokens）
        3. 特征级门控融合（CLS + Attended Patch）
        4. MLP 分类头 + 残差连接
        5. 温度校准
        6. 投影到隐藏维度
        """
        B = x.shape[0]
        
        # 1. 提取 DinoV3 特征
        dino_dict = self.dino_encoder.forward_features(x)
        cls_token = dino_dict["x_norm_clstoken"]  # [B, 384]
        patch_tokens = dino_dict["x_norm_patchtokens"]  # [B, N, 384]
        
        # 2. 门控注意力聚合
        global_query = self.dino_global_query.expand(B, -1, -1)  # [B, 1, 384]
        attended_patch, _ = self.dino_gated_attention(
            query=global_query,
            key=patch_tokens,
            value=patch_tokens,
            need_weights=False
        )
        attended_patch = attended_patch.squeeze(1)  # [B, 384]
        attended_patch = self.dino_attention_norm(attended_patch)
        
        # 3. 特征级门控融合
        cls_token_norm = cls_token  # 已经归一化
        feature_diff = torch.abs(cls_token_norm - attended_patch)
        gate_raw = self.dino_gate_mlp(feature_diff)  # [B, 1]
        gate = GATE_BIAS + GATE_SCALE * gate_raw  # 映射到 [0.2, 0.8]
        fused_features = (1 - gate) * cls_token_norm + gate * attended_patch  # [B, 384]
        
        # 4. MLP 分类头 + 残差连接
        x = self.dino_classifier_1(fused_features)  # [B, 384]
        evidence_raw = self.dino_classifier_2(x)  # [B, 2]
        
        # 残差连接
        residual = self.dino_residual_proj(self.dino_residual_norm(fused_features))
        evidence_raw = evidence_raw + residual  # [B, 2]
        
        # 5. 温度校准
        T = torch.exp(self.dino_log_temperature).clamp(min=0.1, max=20.0)
        calibrated_evidence = evidence_raw / T  # [B, 2]
        
        # 6. 投影到隐藏维度
        dino_feat = self.dino_proj(calibrated_evidence)  # [B, hidden_dim]
        
        return dino_feat
    
    def extract_swin_features(self, x):
        """
        提取 SwinV2 特征（与 Swin Teacher 一致的处理流程）
        
        处理流程：
        1. 提取多尺度特征（4 个 stage）
        2. 特征投影 + GeM 池化
        3. 多尺度特征融合
        4. 分类头
        5. 投影到隐藏维度
        """
        if not self.use_swin or self.swin_encoder is None:
            return None
        
        # 1. 提取多尺度特征
        outputs = self.swin_encoder(x)
        feature_maps = outputs.feature_maps  # List[Tensor], 每个 [B, C, H, W]
        
        # 2. 特征投影 + GeM 池化（与 Swin Teacher 一致）
        pooled_features = []
        for feat_map, proj, gem in zip(
            feature_maps, 
            self.swin_feature_projections, 
            self.swin_gem_pooling
        ):
            # 投影到统一维度
            projected = proj(feat_map)  # [B, 768, H, W]
            # GeM 池化
            pooled = gem(projected)  # [B, 768]
            pooled_features.append(pooled)
        
        # 3. 多尺度特征融合
        concatenated = torch.cat(pooled_features, dim=1)  # [B, 768*4]
        fused = self.swin_fusion(concatenated)  # [B, 768]
        
        # 4. 分类头
        evidence_raw = self.swin_classifier(fused)  # [B, 2]
        
        # 5. 投影到隐藏维度
        swin_feat = self.swin_proj(evidence_raw)  # [B, hidden_dim]
        
        return swin_feat
    
    def extract_srm_features(self, x):
        """提取 SRM 特征"""
        if not self.use_srm or self.srm_encoder is None:
            return None
        
        srm_noise = self.srm_conv(x)
        srm_feat = self.srm_encoder(srm_noise)  # [B, 256]
        srm_feat = self.srm_proj(srm_feat)  # [B, hidden_dim]
        return srm_feat
    
    def extract_frequency_features(self, x):
        """提取频域特征"""
        if not self.use_frequency or self.freq_module is None:
            return None
        
        freq_feat, stats_feat = self.freq_module(x)
        # freq_feat: [B, 256]
        freq_feat = self.freq_proj(freq_feat)  # [B, hidden_dim]
        return freq_feat
    
    def forward(self, x, return_features=False, return_logits_dict=False):
        """
        前向传播
        
        Args:
            x: 输入图像 [B, 3, H, W]
            return_features: 是否返回特征
            return_logits_dict: 是否返回每位教师的 logits
        
        Returns:
            results: 包含预测和可选特征的字典
        """
        B = x.shape[0]
        
        # 提取所有特征
        features = []
        logits_list = []
        
        # 1. Dino 特征和 Logits
        dino_feat = self.extract_dino_features(x)
        features.append(dino_feat)
        dino_logits = self.classifier(dino_feat)
        logits_list.append(dino_logits)
        
        # 2. Swin 特征和 Logits
        if self.use_swin:
            swin_feat = self.extract_swin_features(x)
            if swin_feat is not None:
                features.append(swin_feat)
                swin_logits = self.classifier(swin_feat)
                logits_list.append(swin_logits)
        
        # ❌ 移除 SRM 和 Frequency 分支（专注于 Dino + Swin 双教师）
        
        # 特征融合
        if len(features) > 1:
            concatenated_features = torch.cat(features, dim=1)  # [B, hidden_dim * num_teachers]
            fused_features = self.feature_fusion(concatenated_features)  # [B, hidden_dim]
        else:
            fused_features = features[0]
        
        # 最终分类
        final_logits = self.classifier(fused_features)
        
        # Logits 融合（加权平均）
        if self.fusion_type == 'learned':
            # 归一化权重
            normalized_weights = F.softmax(self.teacher_weights, dim=0)
        else:
            normalized_weights = self.teacher_weights
        
        # 加权平均 Logits
        weighted_logits = torch.zeros_like(final_logits)
        for i, logits in enumerate(logits_list):
            weighted_logits += normalized_weights[i] * logits
        
        results = {
            'logits': final_logits,  # 使用特征融合后的 logits
            'fused_logits': weighted_logits,  # Logits 加权融合结果
            'final_feature': fused_features
        }
        
        if return_features:
            results['individual_features'] = features
            results['concatenated_features'] = concatenated_features if len(features) > 1 else features[0]
        
        if return_logits_dict:
            results['logits_dict'] = {
                'dino': logits_list[0],
                **{f'teacher_{i+1}': logits for i, logits in enumerate(logits_list[1:])}
            }
        
        return results
    
    def compute_distill_loss(self, student_logits, teacher_logits_dict, loss_type='mse'):
        """
        计算蒸馏损失（Logits 层面）
        
        Args:
            student_logits: 学生 logits [B, 2]
            teacher_logits_dict: 教师 logits 字典
            loss_type: 损失类型
        
        Returns:
            distill_loss: 蒸馏损失
        """
        loss = 0
        num_teachers = 0
        
        for teacher_name, teacher_logits in teacher_logits_dict.items():
            if loss_type == 'mse':
                teacher_loss = F.mse_loss(student_logits, teacher_logits)
            elif loss_type == 'kl':
                teacher_loss = F.kl_div(
                    F.log_softmax(student_logits, dim=1),
                    F.softmax(teacher_logits, dim=1),
                    reduction='batchmean'
                )
            else:
                raise ValueError(f"Unknown loss type: {loss_type}")
            
            loss += teacher_loss
            num_teachers += 1
        
        if num_teachers > 0:
            return loss / num_teachers
        else:
            return torch.tensor(0.0, device=student_logits.device)
    
    def get_feature_dim(self):
        """返回特征维度"""
        return self.hidden_dim


def build_logits_fusion_baseline(
    pretrained=None,
    freeze_encoder=False,
    use_srm=False,  # ❌ 不使用 SRM
    use_frequency=False,  # ❌ 不使用频域
    use_swin=True,  # ✅ 使用 Swin
    hidden_dim=768,  # ✅ 匹配 Swin Teacher
    dropout=0.2,  # ✅ 降低 dropout
    fusion_type='learned'  # ✅ 学习级融合
):
    """
    构建基于 Logits 的轻量融合基线模型（专注于 Dino + Swin 双教师）
    
    Args:
        pretrained: 预训练权重路径
        freeze_encoder: 是否冻结编码器
        use_srm: 是否使用 SRM（默认 False）
        use_frequency: 是否使用频域（默认 False）
        use_swin: 是否使用 Swin（默认 True）
        hidden_dim: 隐藏维度（默认 768）
        dropout: Dropout 比率（默认 0.2）
        fusion_type: 融合类型（默认 'learned'）
    
    Returns:
        model: Logits 融合基线模型（Dino + Swin）
    """
    model = LogitsFusionBaseline(
        use_srm=use_srm,
        use_frequency=use_frequency,
        use_swin=use_swin,
        hidden_dim=hidden_dim,
        dropout=dropout,
        fusion_type=fusion_type
    )
    
    # 加载预训练权重
    if pretrained is not None:
        state_dict = torch.load(pretrained, map_location='cpu', weights_only=True)
        
        if "model" in state_dict:
            state_dict = state_dict["model"]
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        
        if missing:
            print(f"Logits Fusion Baseline - Missing keys ({len(missing)}): {missing[:5]}...")
        if unexpected:
            print(f"Logits Fusion Baseline - Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")
    
    # 冻结编码器
    if freeze_encoder:
        for param in model.dino_encoder.parameters():
            param.requires_grad = False
        
        if model.swin_encoder is not None:
            for param in model.swin_encoder.parameters():
                param.requires_grad = False
    
    return model


if __name__ == "__main__":
    # 测试代码（专注于 Dino + Swin 双教师）
    batch_size = 4
    x = torch.randn(batch_size, 3, 224, 224)
    
    model = build_logits_fusion_baseline(
        use_srm=False,  # ❌ 不使用 SRM
        use_frequency=False,  # ❌ 不使用频域
        use_swin=True,  # ✅ 使用 Swin
        hidden_dim=768,  # ✅ 匹配 Swin Teacher
        dropout=0.2,  # ✅ 降低 dropout
        fusion_type='learned'  # ✅ 学习级融合
    )
    
    outputs = model(x, return_features=True, return_logits_dict=True)
    
    print(f"\n✅ Dino + Swin Dual-Teacher Fusion Baseline")
    print(f"Logits shape: {outputs['logits'].shape}")
    print(f"Fused logits shape: {outputs['fused_logits'].shape}")
    print(f"Final feature shape: {outputs['final_feature'].shape}")
    
    if 'individual_features' in outputs:
        print(f"Number of individual features: {len(outputs['individual_features'])} (Dino + Swin)")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n📊 Parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    
    # 对比全参数微调
    print(f"\n💡 Comparison:")
    print(f"  Logits Fusion Baseline (Dino + Swin): {total_params:,}")
    print(f"  With LoRA r=8: ~7,400,000 (87% reduction)")
