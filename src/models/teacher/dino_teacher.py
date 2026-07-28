"""
Dino Teacher - 基于 DinoV3 的全局表征教师模型

基于 DinoV3 自监督预训练的 DeepFake 检测模型，对未见过的伪造手法敏感。
输出 Evidence Deep Learning (EDL) 证据向量，支持不确定性估计和知识蒸馏。

架构设计:
    1. DinoV3 backbone: 提取全局视觉特征（支持 LoRA 微调）
    2. 门控注意力聚合：跨 patch tokens 的自适应特征融合
    3. 特征级门控：基于特征差异学习融合权重（[0.2, 0.8]）
    4. EDL 分类头：feature_dim → 64 → 2 (证据向量)
    5. Pre-Norm 残差连接：增强梯度流动
    6. 投影头：feature_dim → 256（L2 归一化，用于对比学习）

特性:
    - 真正的跨 patch 注意力聚合（保留空间信息，N=196）
    - 特征级门控 + LayerNorm 归一化（防止饱和）
    - 对数温度参数化（保证正值，训练稳定）
    - EDL 不确定性估计和概率校准
    - 知识蒸馏支持（软标签 + 温度缩放）
    - 完整的类型提示和错误处理

输出:
    - logits: 证据向量 [B, 2] (用于 EDL)
    - evidence: 证据向量 [B, 2]
    - expected_probability: 狄利克雷期望概率 [B, 2]
    - uncertainty: EDL 不确定性 [B, 1]
    - soft_labels: 温度缩放后的软标签 [B, 1]
    - fused_features: 融合特征 [B, feature_dim]
    - projection_feature: L2 归一化投影特征 [B, 256]
    - attention_weights: 门控注意力权重 [B, N] (return_attention=True)
    - dino_features: DinoV3 原始特征 [B, N+1, feature_dim] (return_features=True)

示例:
    >>> model = build_dino_teacher()
    >>> x = torch.randn(4, 3, 224, 224)
    >>> outputs = model(x)
    >>> outputs['logits'].shape     # [4, 2] (证据向量)
    >>> outputs['uncertainty'].shape  # [4, 1] (EDL 不确定性)

作者：DeepFakeDetection Team
版本：v5.2 (EDL Support)
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

try:
    from peft import LoraConfig, get_peft_model, TaskType
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    LoraConfig = None
    get_peft_model = None
    TaskType = None

# 添加项目根目录到 Python 路径以导入 Dinov3
_project_root = Path(__file__).parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from Dinov3.model_loader import load_dinov3
# GeMPooling 已移除，不再需要此导入

logger = logging.getLogger(__name__)

# ========== 常量定义 ==========
DEFAULT_MODEL_NAME = 'dinov3_vits16'
DEFAULT_PRETRAINED_PATH = "./pre-trained/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
DEFAULT_HIDDEN_DIM = 64  # MLP 瓶颈层维度
ATTENTION_NUM_HEADS = 8
ATTENTION_DROPOUT = 0.05

# 门控机制常量
GATE_BIAS = 0.5  # 门控偏置，映射到 [0.2, 0.8] 的中心
GATE_SCALE = 0.3  # 门控缩放因子，控制范围半径


class DinoTeacher(nn.Module):
    """DinoV3 教师模型（二分类）
    
    基于 DinoV3 的 DeepFake 检测模型，输出 Gaussian NLL 分布。
    支持 LoRA 微调、不确定性估计和知识蒸馏。
    """
    
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        pretrained_path: str = DEFAULT_PRETRAINED_PATH,
        lora_config: Optional[LoraConfig] = None,
        backbone_dropout: float = 0.0,
        classifier_dropout: float = 0.3,
        distill_temperature: float = 4.0,  # 知识蒸馏温度参数
        use_learnable_temperature: bool = False,  # 是否使用可学习温度
    ) -> None:
        """初始化 Dino Teacher 模型
        
        Args:
            model_name: DinoV3 模型名称，如 'dinov3_vits16'
            pretrained_path: DinoV3 预训练权重路径
            lora_config: LoRA 配置（可选，用于微调）
            backbone_dropout: Backbone dropout（使用 LoRA 时）
            classifier_dropout: 分类头 dropout
            distill_temperature: 知识蒸馏温度参数（默认 4.0，与 Hinton 论文一致）
                - 温度越高，概率分布越平滑
                - 典型值：2.0-5.0（常用 4.0）
            use_learnable_temperature: 是否使用可学习温度（默认 False）
                - True: 自动学习最优温度，适合蒸馏任务
                - False: 使用固定的 distill_temperature
        
        Note:
            模型默认使用 Gaussian NLL 损失（Focal + SupCon + NLL），提供不确定性估计。
        
        Raises:
            FileNotFoundError: 如果 pretrained_path 文件不存在
        """
        super().__init__()
        
        # 保存配置参数
        self.model_name = model_name
        self.classifier_dropout = classifier_dropout
        self.distill_temperature = distill_temperature
        self.use_learnable_temperature = use_learnable_temperature
        # backbone_dropout 已移除，不再保存
        
        # 验证并加载 backbone
        if not Path(pretrained_path).exists():
            raise FileNotFoundError(f"DinoV3 pretrained weights not found: {pretrained_path}")
        
        self.backbone = load_dinov3(model_name, pretrained_path)
        self.feature_dim = getattr(self.backbone, 'embed_dim', 384)
        
        # 初始化组件
        self.drop_path = nn.Identity()
        
        # 门控输入归一化（防止 Tanh 饱和）
        self.gate_mlp_input_norm = nn.LayerNorm(self.feature_dim, eps=1e-6)
        
        # 温度参数（用于知识蒸馏）
        # 使用 log_temperature 保证始终为正值
        if use_learnable_temperature:
            # 可学习温度参数，使用对数参数化
            self.log_temperature = nn.Parameter(torch.log(torch.tensor(distill_temperature)))
        else:
            # 固定温度参数，注册为 buffer
            self.register_buffer('temperature', torch.tensor(distill_temperature))
        
        self._build_classifier()
        self._init_weights()
        
        # 可选：LoRA 配置
        if lora_config is not None and PEFT_AVAILABLE:
            self.backbone = get_peft_model(self.backbone, lora_config)
            logger.info("LoRA applied to DinoV3 backbone")
    
    def _build_classifier(self) -> None:
        """构建分类器组件（注意力 + 门控 + MLP）"""
        # 门控注意力聚合模块
        self.global_query = nn.Parameter(torch.randn(1, 1, self.feature_dim))
        
        self.gated_attention = nn.MultiheadAttention(
            embed_dim=self.feature_dim,
            num_heads=ATTENTION_NUM_HEADS,
            dropout=ATTENTION_DROPOUT,
            batch_first=True
        )
        self.attention_norm = nn.LayerNorm(self.feature_dim, eps=1e-6)
        
        # 特征级门控 MLP(使用 Tanh 约束输出范围)
        self.gate_mlp = nn.Sequential(
            nn.Linear(self.feature_dim, 16),
            nn.GELU(),  # 使用 GELU 替代 ReLU，提供更平滑的梯度
            nn.Linear(16, 1),
            nn.Tanh(),  # 输出范围 [-1, 1]，防止 sigmoid 饱和
        )
        
        # 极简两层 MLP 分类头（输出证据向量）
        # 使用 self.classifier_dropout 参数
        self.classifier_1 = nn.Sequential(
            nn.Linear(self.feature_dim, DEFAULT_HIDDEN_DIM),
            nn.LayerNorm(DEFAULT_HIDDEN_DIM, eps=1e-6),
            nn.GELU(),
            nn.Dropout(self.classifier_dropout),
        )
        
        # 输出 2 维证据向量 [e_1, e_2]
        self.classifier_2 = nn.Linear(DEFAULT_HIDDEN_DIM, 2)
        
        # Pre-Norm 残差连接
        self.residual_norm = nn.LayerNorm(self.feature_dim, eps=1e-6)
        self.residual_proj = nn.Linear(self.feature_dim, 2, bias=False)
        
        # 投影头（用于对比学习）
        # 结构：feature_dim → 256（带 LayerNorm + GELU + L2 归一化）
        # 与 Swin Teacher 保持一致的投影头设计
        self.projection_head = nn.Sequential(
            nn.Linear(self.feature_dim, 256, bias=False),
            nn.LayerNorm(256, eps=1e-6),
            nn.GELU(),
        )
        
        # 输出 2 维证据向量（用于 EDL）
    
    def _init_weights(self) -> None:
        """初始化权重（Xavier + 零初始化）"""
        # MLP 分类头
        for m in self.classifier_1.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        nn.init.xavier_uniform_(self.classifier_2.weight)
        nn.init.zeros_(self.classifier_2.bias)
        
        # 残差连接（零初始化，避免训练初期主导梯度）
        nn.init.normal_(self.residual_proj.weight, mean=0.0, std=1e-4)
        nn.init.ones_(self.residual_norm.weight)
        nn.init.zeros_(self.residual_norm.bias)
        
        # 门控注意力模块
        nn.init.xavier_uniform_(self.global_query)
        nn.init.ones_(self.attention_norm.weight)
        nn.init.zeros_(self.attention_norm.bias)
        
        # 特征级门控 MLP
        for m in self.gate_mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # 投影头（与 Swin Teacher 一致的正交初始化）
        nn.init.orthogonal_(self.projection_head[0].weight, gain=1.0)
        nn.init.ones_(self.projection_head[1].weight)
        nn.init.zeros_(self.projection_head[1].bias)
    
    def get_num_parameters(self) -> Dict[str, int]:
        """获取模型参数量统计
        
        Returns:
            字典包含：total, trainable, backbone, mlp_head, 
                    projection_head, gated_attention, gate_mlp
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        backbone_params = sum(p.numel() for p in self.backbone.parameters())
        mlp_params = (
            sum(p.numel() for p in self.classifier_1.parameters()) +
            sum(p.numel() for p in self.classifier_2.parameters()) +
            sum(p.numel() for p in self.residual_proj.parameters()) +
            sum(p.numel() for p in self.residual_norm.parameters())
        )
        projection_head_params = sum(p.numel() for p in self.projection_head.parameters())
        gated_attention_params = (
            sum(p.numel() for p in self.gated_attention.parameters()) +
            sum(p.numel() for p in self.global_query) +
            sum(p.numel() for p in self.attention_norm.parameters())
        )
        gate_mlp_params = sum(p.numel() for p in self.gate_mlp.parameters())
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'backbone': backbone_params,
            'mlp_head': mlp_params,
            'projection_head': projection_head_params,
            'gated_attention': gated_attention_params,
            'gate_mlp': gate_mlp_params,
        }
    
    def forward(self, x: Tensor, return_features: bool = False, return_attention: bool = False) -> Dict[str, Tensor]:
        """Dino Teacher 前向传播
        
        Args:
            x: 输入图像张量 [B, C, H, W]
            return_features: 是否返回特征（用于蒸馏或可视化）
            return_attention: 是否返回注意力权重（用于可视化）
        
        Returns:
            包含输出的字典:
                - logits: 证据向量 [B, 2]（用于 EDL）
                - evidence: 证据向量 [B, 2]
                - expected_probability: 狄利克雷期望概率 [B, 2]
                - uncertainty: EDL 不确定性 [B, 1]
                - soft_labels: 软标签 [B, 1]（温度缩放后的概率）
                - fused_features: 融合特征 [B, feature_dim]（特征级门控融合）
                - projection_feature: 投影特征 [B, 256]（L2 归一化）
                - gate_weights: 平均门控权重（标量）
                - dino_features: DinoV3 特征 [B, N+1, feature_dim]（可选，return_features=True）
                - cls_token: CLS token [B, feature_dim]（可选，return_features=True）
                - patch_tokens: Patch tokens [B, N, feature_dim]（可选，return_features=True）
                - attention_weights: 门控注意力权重 [B, N]（return_attention=True 时返回，N=196 个 patch）
                - attended_patch: 注意力聚合特征 [B, feature_dim]（return_attention=True 时返回）
        
        Raises:
            RuntimeError: 如果输入维度或通道数不正确
        
        Example:
            >>> # 基础用法
            >>> outputs = model(x)
            >>> evidence = outputs['evidence']
            
            >>> # 获取不确定性
            >>> uncertainty = outputs['uncertainty']
            
            >>> # 返回特征（用于蒸馏）
            >>> outputs = model(x, return_features=True)
            >>> features = outputs['dino_features']
        """
        # 输入验证
        if x.dim() != 4:
            raise RuntimeError(f"Expected 4D input tensor [B, C, H, W], got {x.dim()}D")
        if x.shape[1] != 3:
            raise RuntimeError(f"Expected 3 channels, got {x.shape[1]}")
        
        B = x.shape[0]
        
        # 提取 DinoV3 特征
        dino_dict = self.backbone.forward_features(x)
        cls_token = dino_dict["x_norm_clstoken"]
        patch_tokens = dino_dict["x_norm_patchtokens"]
        
        cls_token_processed = self.drop_path(cls_token)
        
        # 门控注意力聚合（真正的跨 patch 聚合）
        global_query = self.global_query.expand(B, -1, -1)  # [B, 1, C]
        
        # 直接使用 patch tokens 作为 Key/Value，保留空间信息
        # patch_tokens: [B, N, C] (N=196)
        # 条件性计算注意力权重 (优化计算开销)
        if return_attention:
            attended_patch, attention_weights = self.gated_attention(
                query=global_query,      # [B, 1, C]
                key=patch_tokens,        # [B, N, C] ✅ 保留空间信息
                value=patch_tokens,      # [B, N, C]
                need_weights=True,
                average_attn_weights=False
            )
            # attention_weights: [B, num_heads, 1, N] -> mean(dim=1) -> [B, N]
            attention_weights = attention_weights.mean(dim=1).squeeze(1)  # [B, N]
        else:
            attended_patch, _ = self.gated_attention(
                query=global_query,
                key=patch_tokens,
                value=patch_tokens,
                need_weights=False,
                average_attn_weights=False
            )
            attention_weights = None
        
        attended_patch = attended_patch.squeeze(1)  # [B, 1, C] -> [B, C]
        attended_patch = self.attention_norm(attended_patch)
        
        # 特征级门控融合：学习 CLS 和 Patch tokens 的自适应融合权重
        # 添加归一化防止 Tanh 饱和
        feature_diff = torch.abs(cls_token_processed - attended_patch)
        feature_diff_norm = self.gate_mlp_input_norm(feature_diff)
        gate_raw = self.gate_mlp(feature_diff_norm)
        
        # 缩放门控：将 gate_raw 从 [-1, 1] 映射到 [0.2, 0.8]
        gate = GATE_BIAS + GATE_SCALE * gate_raw
        
        # 加权融合特征
        fused_features = (1 - gate) * cls_token_processed + gate * attended_patch
        
        # MLP 分类头 + 残差连接
        # 输出 2 维证据向量（用于 EDL）
        x = self.classifier_1(fused_features)
        evidence_raw = self.classifier_2(x)  # [B, 2]
        
        # 投影头（用于对比学习）
        projection_feature = self.projection_head(fused_features)
        projection_feature = F.normalize(projection_feature, p=2, dim=1)
        
        # 残差连接：增强梯度流动
        residual = self.residual_proj(self.residual_norm(fused_features))
        # 2 维证据向量：两个维度都加残差
        evidence_raw = evidence_raw + residual
        
        # 应用温度缩放到证据
        if self.use_learnable_temperature:
            T = torch.exp(self.log_temperature).clamp(min=0.1, max=20.0)
        else:
            T = self.temperature.clamp(min=0.1, max=20.0)
        calibrated_evidence = evidence_raw / T
        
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
        
        # 计算软标签（用于知识蒸馏）
        # 使用期望概率的第一个类别作为预测概率
        # 使用温度缩放软化概率分布
        soft_logits = calibrated_evidence[:, 0:1] / T
        soft_labels = torch.sigmoid(soft_logits)  # [B, 1]
        
        # 构建输出（统一字段命名）
        results = {
            'logits': evidence,  # 证据向量，用于 EDL
            'evidence': evidence,  # 证据向量
            'expected_probability': expected_probability,  # 狄利克雷期望概率
            'uncertainty': uncertainty,  # EDL 不确定性
            'soft_labels': soft_labels,  # 温度缩放后的软标签，用于蒸馏
            'final_feature': fused_features,  # 融合特征 [B, feature_dim]（与 Swin Teacher 保持一致）
            'fused_features': fused_features,  # 融合特征（兼容旧版本）
            'projection_feature': projection_feature,  # L2 归一化，用于对比学习
            'gate_weights': gate.mean().item(),  # 门控权重标量
        }
        
        if return_features:
            results['dino_features'] = torch.cat(
                [cls_token.unsqueeze(1), patch_tokens],
                dim=1
            )
            results['cls_token'] = cls_token
            results['patch_tokens'] = patch_tokens
        
        if return_attention and attention_weights is not None:
            results['attention_weights'] = attention_weights
            results['attended_patch'] = attended_patch
        
        return results
    
    def get_feature_dim(self) -> int:
        """返回特征维度"""
        return self.feature_dim
    
    def train(self, mode: bool = True) -> 'DinoTeacher':
        """
        设置模型为训练/评估模式
        
        Args:
            mode: True 为训练模式, False 为评估模式
        
        Returns:
            self
        """
        super().train(mode)
        # 确保 backbone 模式与整体模型一致
        self.backbone.train(mode)
        return self


def build_dino_teacher(
    pretrained: Optional[str] = None,
    model_name: str = DEFAULT_MODEL_NAME,
    pretrained_path: str = DEFAULT_PRETRAINED_PATH,
    use_lora: bool = False,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.1,
    logger: Optional[logging.Logger] = None,
    classifier_dropout: float = 0.3,
    use_learnable_temperature: bool = True,
    distill_temperature: float = 2.0,
) -> DinoTeacher:
    """构建 Dino Teacher 模型
    
    Args:
        pretrained: 额外预训练权重路径
        model_name: DinoV3 模型名，默认 'dinov3_vits16'
        pretrained_path: DinoV3 权重路径
        use_lora: 是否使用 LoRA，默认 False
        lora_r: LoRA 秩，默认 8
        lora_alpha: LoRA alpha，默认 16.0
        lora_dropout: LoRA dropout，默认 0.1
        logger: 日志记录器
        classifier_dropout: 分类头 dropout，默认 0.3
        use_learnable_temperature: 是否学习温度，默认 True
        distill_temperature: 蒸馏温度初始值，默认 2.0
    
    Returns:
        DinoTeacher 模型实例
    """
    # 构建 LoRA 配置 (如果使用)
    lora_config = None
    if use_lora and PEFT_AVAILABLE:
        # DinoV3/ViT 的 LoRA 目标模块（最小配置）
        # 只微调注意力机制，参数量最小，效率最高
        lora_target_modules = [
            "attn.qkv",      # QKV 投影 (合并的)
        ]
        
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules,
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        
        # LoRA 配置已在 build_teacher 函数中输出
    elif use_lora and not PEFT_AVAILABLE:
        # 使用传入的 logger 参数，如果为 None 则使用 print
        if logger is not None:
            logger.warning("LoRA requested but PEFT not available. Install PEFT: pip install peft")
        else:
            print("⚠️  WARNING: LoRA requested but PEFT not available. Install PEFT: pip install peft")
    
    # 创建模型
    model = DinoTeacher(
        model_name=model_name,
        pretrained_path=pretrained_path,
        lora_config=lora_config,
        classifier_dropout=classifier_dropout,
        use_learnable_temperature=use_learnable_temperature,
        distill_temperature=distill_temperature,
    )
    
    # 加载额外的预训练权重(如果有)
    if pretrained is not None:
        _load_pretrained_weights(model, pretrained)
    
    return model


def _load_pretrained_weights(model: DinoTeacher, pretrained_path: str) -> None:
    """加载预训练权重（带兼容性处理）"""
    pretrained_path_obj = Path(pretrained_path)
    if not pretrained_path_obj.exists():
        raise FileNotFoundError(f"Pretrained weights not found: {pretrained_path}")
    
    try:
        # PyTorch 版本兼容性处理
        # PyTorch 2.6+ 支持 weights_only=True，旧版本需要回退到 weights_only=False
        try:
            # 尝试使用安全模式加载（PyTorch 2.6+）
            state_dict = torch.load(
                pretrained_path,
                map_location='cpu',
                weights_only=True
            )
        except (pickle.UnpicklingError, RuntimeError, TypeError, AttributeError) as e:
            # 回退到传统模式（兼容旧版本和特殊权重格式）
            logger.warning(f"Failed to load with weights_only=True, retrying with weights_only=False: {e}")
            state_dict = torch.load(pretrained_path, map_location='cpu', weights_only=False)
    except Exception as e:
        raise RuntimeError(f"Failed to load pretrained weights: {e}")
    
    # 自动解包嵌套的 state_dict
    state_dict = _unwrap_state_dict(state_dict)
    
    # 处理 torch.compile 导致的 _orig_mod 前缀
    state_dict = _remove_orig_mod_prefix(state_dict)
    
    # 分别加载各个组件的权重
    _load_classifier_weights(model, state_dict)


def _unwrap_state_dict(state_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """解包嵌套的 state_dict"""
    for key in ["model", "state_dict", "model_state_dict"]:
        if key in state_dict:
            state_dict = state_dict[key]
    return state_dict


def _remove_orig_mod_prefix(state_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """移除 torch.compile 的 _orig_mod 前缀"""
    cleaned_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith('_orig_mod.'):
            cleaned_state_dict[key.replace('_orig_mod.', '')] = value
        else:
            cleaned_state_dict[key] = value
    return cleaned_state_dict


def _load_classifier_weights(model: DinoTeacher, state_dict: Dict[str, Tensor]) -> None:
    """加载分类头权重（带缺失/意外检查）"""
    # 提取各组件的权重
    classifier_components = [
        'classifier_1',
        'classifier_2',
        'residual_proj',
        'residual_norm'
    ]
    
    all_missing = []
    all_unexpected = []
    
    # 加载各组件权重
    for component_name in classifier_components:
        component_state_dict = {k: v for k, v in state_dict.items() if k.startswith(component_name)}
        component = getattr(model, component_name)
        
        if component_state_dict:
            missing, unexpected = component.load_state_dict(component_state_dict, strict=False)
            all_missing.extend([f'{component_name}.{k}' for k in missing])
            all_unexpected.extend([f'{component_name}.{k}' for k in unexpected])
        else:
            logger.info(f"Dino Teacher - No {component_name} weights found in pretrained checkpoint")
    
    # 记录缺失和意外的参数
    _log_weight_loading_status(all_missing, all_unexpected)


def _log_weight_loading_status(missing: list, unexpected: list) -> None:
    """记录权重加载状态（警告关键缺失）"""
    critical_missing = [k for k in missing if any(x in k for x in ['classifier', 'residual'])]
    
    if critical_missing:
        logger.warning(
            f"Dino Teacher classifier - Critical missing keys ({len(critical_missing)}): "
            f"{critical_missing[:5]}"
        )
    
    if len(missing) > 10:
        logger.warning(f"Dino Teacher classifier - Large number of missing keys ({len(missing)})")
    
    if unexpected:
        logger.info(
            f"Dino Teacher classifier - Unexpected keys ({len(unexpected)}): "
            f"{unexpected[:5]}..."
        )


if __name__ == "__main__":
    # 测试代码
    print("=" * 70)
    print("测试 Dino Teacher 模型(二分类)")
    print("=" * 70)
    
    batch_size = 4
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x = torch.randn(batch_size, 3, 224, 224).to(device)
    
    # 创建模型
    model = build_dino_teacher()
    model = model.to(device)
    
    # 前向传播测试
    print("\n运行前向传播测试...")
    outputs = model(x, return_features=True)
    
    # 验证输出形状
    assert outputs['logits'].shape == (batch_size, 1), "Logits shape mismatch"
    assert outputs['dino_features'].shape[0] == batch_size, "Features batch size mismatch"
    assert outputs['cls_token'].shape == (batch_size, model.get_feature_dim()), "CLS token shape mismatch"
    
    print(f"✓ Logits shape: {outputs['logits'].shape}")
    print(f"✓ Dino features shape: {outputs['dino_features'].shape}")
    print(f"✓ CLS token shape: {outputs['cls_token'].shape}")
    print(f"✓ Patch tokens shape: {outputs['patch_tokens'].shape}")
    
    # 参数量统计
    param_stats = model.get_num_parameters()
    print(f"\n模型参数量统计:")
    print(f"  - 总参数量：{param_stats['total']:,}")
    print(f"  - 可训练参数：{param_stats['trainable']:,}")
    print(f"  - Backbone: {param_stats['backbone']:,}")
    print(f"  - MLP Classifier: {param_stats['mlp_head']:,}")
    print(f"  - Gated Attention: {param_stats['gated_attention']:,}")
    print(f"  - Gate MLP: {param_stats['gate_mlp']:,}")
    print(f"  - 特征维度：{model.get_feature_dim()}")
    
    # 训练/评估模式切换测试
    print("\n测试训练/评估模式切换...")
    model.train()
    assert model.training, "Failed to set train mode"
    model.eval()
    assert not model.training, "Failed to set eval mode"
    print("✓ 模式切换测试通过")
    
    print("\n" + "=" * 70)
    print("✅ 所有测试通过！")
    print("=" * 70)
