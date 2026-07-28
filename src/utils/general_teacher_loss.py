"""
教师模型损失函数（2 分类）- 支持 Focal Loss + SupCon + EDL

适用于 Dino + Swin 教师模型

功能:
    1. 主任务：2 分类 (Nature vs AI) - BCE/Focal Loss
    2. 对比损失：Supervised Contrastive Loss (SupConLoss)
    3. 不确定性建模：Evidence Deep Learning (EDL) KL 正则化

依赖:
    - torch (必需)
    - torchvision (必需，Focal Loss)
    - pytorch-metric-learning (必需，对比损失)

示例:
    >>> # 配置 1: Focal Loss + EDL + SupCon（推荐）
    >>> criterion = GeneralTeacherLoss(
    ...     loss_type='focal',
    ...     focal_alpha=0.75,
    ...     lambda_edl=0.01,
    ...     lambda_contrastive=0.5
    ... )
    >>> loss, loss_dict = criterion(model_output, labels)
    
    >>> # 配置 2: BCE + EDL + SupCon
    >>> criterion = GeneralTeacherLoss(
    ...     loss_type='bce',
    ...     lambda_edl=0.01,
    ...     lambda_contrastive=0.5
    ... )
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple

from pytorch_metric_learning.losses import SupConLoss
from torchvision.ops import sigmoid_focal_loss

__all__ = ['GeneralTeacherLoss']


class GeneralTeacherLoss(nn.Module):
    """教师模型损失函数（2 分类）
    
    实现 Focal Loss + SupCon + EDL 的完整组合：
    - 主任务：Focal Loss 或 BCE（基于 EDL 期望概率）
    - 对比损失：SupCon Loss
    - EDL 正则化：KL 散度
    
    适用模型：Dino / Swin Teacher
    """
    
    EPSILON = 1e-7
    
    def __init__(
        self,
        loss_type: str = 'bce',
        focal_alpha: float = 0.65,
        focal_gamma: float = 2.0,
        class_weights: Optional[Tuple[float, float]] = None,
        lambda_contrastive: float = 0.5,
        learnable_contrastive_weight: bool = False,
        label_smoothing: float = 0.0,
        pos_margin: float = 0.0,
        neg_margin: float = 1.0,
        temperature: float = 0.05,
        use_dda_mixup: bool = False,
        lambda_edl: float = 0.0,
        learnable_edl_weight: bool = False,
        edl_reduction: str = 'mean'
    ):
        """初始化损失函数
        
        Args:
            loss_type: 损失类型 ('bce', 'focal')
            focal_alpha: Focal Loss alpha (AI 类别权重，推荐 0.65-0.85)
            focal_gamma: Focal Loss gamma (推荐 2.0)
            class_weights: 类别权重 (weight_nature, weight_ai)，仅用于 BCE Loss
            lambda_contrastive: 对比损失权重 (推荐 0.5)
            learnable_contrastive_weight: 可学习对比损失权重
            label_smoothing: Label smoothing (推荐 0.0)
            pos_margin: 对比损失正样本边界 (推荐 0.0)
            neg_margin: 对比损失负样本边界 (推荐 1.0)
            temperature: SupConLoss 温度参数
            use_dda_mixup: DDA Mixup
            lambda_edl: EDL KL 正则化权重 (推荐 0.01-0.1)
            learnable_edl_weight: 可学习 EDL 权重
            edl_reduction: EDL reduction ('mean', 'sum', 'none')
        
        注意:
            - Focal Loss 是 NLL 的推广形式，当 gamma=0 时退化为加权 NLL
            - EDL 通过证据向量建模狄利克雷分布，量化分类不确定性
            - 建议使用可学习权重自动平衡多任务损失
        """
        super().__init__()
        
        self.loss_type = loss_type
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.class_weights = class_weights
        self.lambda_contrastive = lambda_contrastive
        self.lambda_edl = lambda_edl
        self.learnable_contrastive_weight = learnable_contrastive_weight
        self.learnable_edl_weight = learnable_edl_weight
        self.label_smoothing = label_smoothing
        self.pos_margin = pos_margin
        self.neg_margin = neg_margin
        self.temperature = temperature
        self.use_dda_mixup = use_dda_mixup
        self.edl_reduction = edl_reduction
        
        # 注册类别权重
        if class_weights is not None:
            self.register_buffer('class_weights_tensor', torch.tensor(class_weights))
        else:
            self.class_weights_tensor = None
        
        # ========== 初始化可学习权重 ==========
        self._init_learnable_weights(
            learnable_contrastive_weight=learnable_contrastive_weight,
            lambda_contrastive=lambda_contrastive,
            learnable_edl_weight=learnable_edl_weight,
            lambda_edl=lambda_edl
        )
        
        # ========== 初始化损失函数 ==========
        if loss_type == 'bce':
            self.bce_loss_fn = self._init_bce_loss(class_weights)
        
        self.contrastive_loss_fn = SupConLoss(temperature=temperature)
    
    def _init_learnable_weights(
        self,
        learnable_contrastive_weight: bool,
        lambda_contrastive: float,
        learnable_edl_weight: bool,
        lambda_edl: float
    ) -> None:
        """初始化可学习权重 (Uncertainty Weighting)
        
        公式：weight = exp(-log_weight) / 2.0
        
        Args:
            learnable_contrastive_weight: 可学习对比损失权重
            lambda_contrastive: 对比损失初始权重
            learnable_edl_weight: 可学习 EDL 权重
            lambda_edl: EDL 初始权重
        """
        self._init_single_learnable_weight(
            'contrastive_log_weight', learnable_contrastive_weight,
            lambda_contrastive,
            lambda w: f"lambda_contrastive={w} too small, using 0.01"
        )
        self._init_single_learnable_weight(
            'edl_log_weight', learnable_edl_weight,
            lambda_edl,
            lambda w: f"lambda_edl={w} too small, using 0.01"
        )
    
    def _init_single_learnable_weight(
        self,
        param_name: str,
        learnable: bool,
        initial_weight: float,
        warning_msg: callable
    ) -> None:
        """初始化单个可学习权重
        
        Args:
            param_name: 参数名
            learnable: 是否可学习
            initial_weight: 初始权重
            warning_msg: 警告消息
        """
        if learnable:
            if initial_weight <= 0:
                import warnings
                warnings.warn(warning_msg(initial_weight), UserWarning, stacklevel=2)
                initial_weight = 0.01
            initial_s = -torch.log(torch.tensor(2.0 * initial_weight))
            self.register_parameter(param_name, nn.Parameter(initial_s))
        else:
            self.register_buffer(param_name, torch.tensor(0.0))
    
    def _apply_learnable_weight(
        self,
        loss: torch.Tensor,
        learnable: bool,
        log_weight_param: nn.Parameter,
        fixed_weight: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """应用可学习权重 (Uncertainty Weighting)
        
        公式：weight = exp(-log_weight) / 2.0
        
        Args:
            loss: 原始损失
            learnable: 是否可学习
            log_weight_param: 对数权重参数
            fixed_weight: 固定权重
        
        Returns:
            weight: 实际权重
            weighted_loss: 加权损失
        """
        weight = torch.exp(-log_weight_param) / 2.0 if learnable else fixed_weight
        return weight, weight * loss
    
    def _init_bce_loss(
        self,
        class_weights: Optional[Tuple[float, float]]
    ) -> nn.BCEWithLogitsLoss:
        """初始化 BCE 损失
        
        Args:
            class_weights: 类别权重 (weight_nature, weight_ai)
        
        Returns:
            BCEWithLogitsLoss
        """
        if class_weights is not None:
            pos_weight = torch.tensor([class_weights[1] / class_weights[0]])
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        return nn.BCEWithLogitsLoss()
    
    def evidence_deep_learning_loss(
        self,
        evidence: torch.Tensor,
        labels: torch.Tensor,
        lambda_kl: float = 0.01
    ) -> torch.Tensor:
        """Evidence Deep Learning (EDL) Loss for 分类任务
        
        EDL 通过建模狄利克雷分布来量化分类不确定性。
        
        数学原理:
            1. 证据 (evidence): e = [e_1, e_2, ..., e_K], e_k >= 0
            2. 狄利克雷参数：α_k = e_k + 1
            3. 狄利克雷分布：Dir(p|α) = 1/B(α) ∏ p_k^(α_k - 1)
            4. 期望概率：p_k = α_k / S, 其中 S = ∑ α_k
            5. 不确定性：u = K / S
            6. 信念质量：b_k = e_k / S
        
        损失函数:
            - NLL Loss: -log(α_y / S)
            - KL Regularization: KL(Dir(p|α̃) || Dir(p|1))
              其中 α̃ = α + (1 - y)(α - e) 是"反向证据"
        
        Args:
            evidence: 证据向量 [B, K] (K=2 for 二分类), 应该 >= 0
            labels: 分类标签 [B] 或 [B, 1], 值为 0 或 1
            lambda_kl: KL 散度正则化权重 (默认 0.01)
        
        Returns:
            loss_edl: EDL 损失
        
        Example:
            >>> evidence = model(image)['evidence']  # [B, 2]
            >>> labels = torch.tensor([0, 1, 0, 1])  # [B]
            >>> loss_edl = criterion.evidence_deep_learning_loss(evidence, labels)
        """
        # 确保 labels 形状正确
        if labels.dim() == 2 and labels.shape[1] == 1:
            labels = labels.squeeze(1)
        
        B, K = evidence.shape
        
        # 确保证据非负 (使用 softplus 已经由模型保证，这里作为安全检查)
        evidence = torch.clamp(evidence, min=0.0)
        
        # 狄利克雷参数 α = e + 1
        alpha = evidence + 1.0
        
        # 总证据强度 S = ∑ α_k
        S = alpha.sum(dim=1, keepdim=True)  # [B, 1]
        
        # ========== NLL Loss ==========
        # 收集真实类别的 α 值
        labels_long = labels.long()
        alpha_y = alpha.gather(1, labels_long.unsqueeze(1))  # [B, 1]
        
        # NLL = -log(α_y / S) = -log(α_y) + log(S)
        nll = -torch.log(alpha_y + self.EPSILON) + torch.log(S + self.EPSILON)
        
        # ========== KL Divergence Regularization ==========
        # 反向证据：α̃ = α + (1 - y)(α - e)
        # 对于二分类，y 是 one-hot 编码
        one_hot_labels = F.one_hot(labels_long, num_classes=K).float()  # [B, K]
        
        # α̃ = α + (1 - one_hot) * (α - e) = α + (1 - one_hot) * 1 = α + 1 - one_hot
        alpha_tilde = alpha + (1.0 - one_hot_labels)
        
        # KL 散度计算 (简化版)
        # KL = log(Γ(∑α̃_k) / Γ(K)∏Γ(α̃_k)) + ∑(α̃_k - 1) * [ψ(α̃_k) - ψ(∑α̃_j)]
        # 使用近似：KL ≈ ∑(α̃_k - 1) / α̃_k (更稳定)
        kl_div = ((alpha_tilde - 1.0) / (alpha_tilde + self.EPSILON)).sum(dim=1, keepdim=True)
        
        # 或者使用更简单的 KL 近似（推荐）
        # KL = sum((alpha_tilde - 1) * log(alpha_tilde / alpha))
        kl_div_simple = ((alpha_tilde - 1.0) * torch.log((alpha_tilde + self.EPSILON) / (alpha + self.EPSILON))).sum(dim=1, keepdim=True)
        
        # 总 EDL 损失
        loss_edl = nll + lambda_kl * kl_div_simple
        
        # 应用 reduction
        if self.edl_reduction == 'mean':
            loss_edl = loss_edl.mean()
        elif self.edl_reduction == 'sum':
            loss_edl = loss_edl.sum()
        
        return loss_edl.squeeze()
    
    def forward(
        self,
        model_output: Optional[Dict] = None,
        labels: Optional[torch.Tensor] = None,
        features: Optional[torch.Tensor] = None,
        logits: Optional[torch.Tensor] = None,
        evidence: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """计算总损失
        
        Args:
            model_output: 模型输出，包含 logits, features, evidence
            labels: 分类标签 [batch_size] (0=Nature, 1=AI)
            features: 模型特征 (用于对比损失)
            logits: 直接传入的 logits (可选)
            evidence: 证据向量 (可选，用于 EDL)
            **kwargs: 其他参数 (忽略)
        
        Returns:
            total_loss: 总损失
            loss_dict: 损失字典 {loss_main, loss_edl, loss_contrastive, total_loss}
        """
        logits, features = self._parse_inputs(model_output, logits, features)
        
        # 从 model_output 中提取 evidence
        evidence = None
        if model_output is not None:
            evidence = model_output.get('evidence', None)
        
        # 统一处理 labels 形状：1D 用于对比损失，2D 用于主任务
        labels_1d = labels.view(-1) if labels.dim() > 1 else labels
        labels_2d = labels_1d.unsqueeze(1)
        
        is_binary_output = (logits.shape[1] == 1) if logits.dim() == 2 else True
        
        # 计算各项损失
        loss_main = self._compute_main_loss(logits, labels_2d)
        loss_contrastive = self._compute_contrastive_loss(features, labels_1d, logits)
        
        # 初始化损失字典
        loss_dict = {}
        
        # Evidence Deep Learning（改进版：使用精确 KL 散度）
        # 主任务损失已经包含基于期望概率的 NLL
        # EDL 只添加 KL 散度正则化，避免过拟合
        loss_kl = torch.tensor(0.0, device=logits.device)
        if self.lambda_edl > 0 or self.learnable_edl_weight:
            if evidence is not None:
                # 使用精确的 KL 散度公式（需要标签）
                loss_kl = self.edl_kl_regularization(evidence, labels_1d)
                
                # 添加 EDL 统计指标（用于监控）
                with torch.no_grad():
                    alpha = evidence + 1.0
                    S = alpha.sum(dim=1)  # 总证据强度 [B]
                    u = 2.0 / S           # 不确定性 [B]
                    
                    loss_dict['evidence_mean'] = evidence.mean().item()
                    loss_dict['S_mean'] = S.mean().item()
                    loss_dict['u_mean'] = u.mean().item()
                    
                    # 新增：证据方差和不确定性分布
                    loss_dict['evidence_std'] = evidence.std().item()
                    loss_dict['S_std'] = S.std().item()
                    loss_dict['u_std'] = u.std().item()
                    
                    # 新增：最大/最小不确定性
                    loss_dict['u_max'] = u.max().item()
                    loss_dict['u_min'] = u.min().item()
                    
                    # 新增：高不确定性样本比例（u > 0.5）
                    high_uncertainty_ratio = (u > 0.5).float().mean().item()
                    loss_dict['high_uncertainty_ratio'] = high_uncertainty_ratio
                    
            elif self.lambda_edl > 0:
                import warnings
                warnings.warn(
                    "lambda_edl > 0 but evidence not provided. "
                    "Model should output 'evidence' for EDL loss.",
                    UserWarning,
                    stacklevel=2
                )
        
        # 应用可学习权重
        # 注意：保留之前添加的 EDL 统计指标
        loss_dict.update({'loss_main': loss_main, 'loss_kl': loss_kl, 'loss_contrastive': loss_contrastive})
        
        _, loss_contrastive_weighted = self._apply_learnable_weight(
            loss_contrastive, self.learnable_contrastive_weight,
            self.contrastive_log_weight, self.lambda_contrastive
        )
        _, loss_kl_weighted = self._apply_learnable_weight(
            loss_kl, self.learnable_edl_weight,
            self.edl_log_weight, self.lambda_edl
        )
        
        total_loss = loss_main + loss_kl_weighted + loss_contrastive_weighted
        total_loss = torch.clamp(total_loss, min=0.0)
        loss_dict['total_loss'] = total_loss
        
        # 记录可学习权重（记录实际权重值，而非对数权重）
        if self.learnable_contrastive_weight:
            contrastive_weight = torch.exp(-self.contrastive_log_weight) / 2.0
            loss_dict['lambda_contrastive'] = contrastive_weight.item()
        if self.learnable_edl_weight:
            kl_weight = torch.exp(-self.edl_log_weight) / 2.0
            loss_dict['lambda_kl'] = kl_weight.item()
        
        return total_loss, loss_dict
    
    def compute_separate_losses(
        self,
        model_output: Optional[Dict] = None,
        labels: Optional[torch.Tensor] = None,
        features: Optional[torch.Tensor] = None,
        logits: Optional[torch.Tensor] = None,
        return_features: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """分别计算主任务损失和对比损失 (用于 PCGrad)
        
        主任务损失 = 基于期望概率的 NLL（EDL）
        对比损失 = SupCon Loss
        KL 正则化 = EDL 的 KL 散度（单独添加）
        
        Args:
            model_output: 模型输出
            labels: 分类标签
            features: 模型特征
            logits: 直接传入的 logits
            return_features: 是否返回特征
        
        Returns:
            loss_main: 主任务损失（NLL + KL）
            loss_contrastive: 对比损失
            loss_dict: 额外信息
        """
        logits, features = self._parse_inputs(model_output, logits, features)
        
        # 统一处理 labels 形状
        labels_1d = labels.view(-1) if labels.dim() > 1 else labels
        labels_2d = labels_1d.unsqueeze(1)
        
        # 主任务损失 = 基于期望概率的 NLL
        loss_main = self._compute_main_loss(logits, labels_2d)
        
        # 添加 KL 正则化（使用精确公式）
        evidence = None
        if model_output is not None:
            evidence = model_output.get('evidence', None)
        
        loss_kl = torch.tensor(0.0, device=logits.device)
        if (self.lambda_edl > 0 or self.learnable_edl_weight) and evidence is not None:
            # 使用精确的 KL 散度公式（需要标签）
            loss_kl = self.edl_kl_regularization(evidence, labels_1d)
            # 应用可学习权重
            _, loss_kl_weighted = self._apply_learnable_weight(
                loss_kl, self.learnable_edl_weight,
                self.edl_log_weight, self.lambda_edl
            )
            loss_main = loss_main + loss_kl_weighted
        
        # 对比损失 = SupCon Loss
        loss_contrastive = self._compute_contrastive_loss(features, labels_1d, logits)
        
        loss_dict = {
            'loss_main': loss_main.detach(),
            'loss_kl': loss_kl.detach(),
            'loss_contrastive': loss_contrastive.detach()
        }
        if return_features and features is not None:
            loss_dict['features'] = features
        
        return loss_main, loss_contrastive, loss_dict
    
    def _parse_inputs(
        self,
        model_output: Optional[Dict],
        logits: Optional[torch.Tensor],
        features: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """解析输入参数
        
        logits 优先级：直接传入 > model_output['logits']
        features 优先级：projection_feature > fused_features > final_feature > compressed_feature
        
        Args:
            model_output: 模型输出字典
            logits: 直接传入的 logits
            features: 特征
        
        Returns:
            logits: 解析后的 logits
            features: 解析后的特征
        """
        if model_output is not None and isinstance(model_output, dict):
            if logits is None:
                logits = model_output['logits']
            if features is None:
                features = model_output.get('projection_feature', 
                                          model_output.get('fused_features',
                                          model_output.get('final_feature', 
                                          model_output.get('compressed_feature',
                                          model_output.get('classifier_feature', None)))))
        
        if logits is None:
            raise ValueError("必须提供 logits")
        
        return logits, features
    
    def _compute_main_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """计算主任务损失（EDL 最佳实践）
        
        对于 EDL 模式（2 维证据向量）：
        - 基于期望概率计算损失
        - 支持 Focal Loss 或 NLL（通过 loss_type 控制）
        
        注意：Focal Loss 本质上是加权的 NLL，两者不冲突。
        当 gamma=0 时，Focal Loss 退化为加权 NLL。
        
        Args:
            logits: 分类 logits（对于 EDL 是证据向量 [B, 2]）
            labels: 分类标签 [B] 或 [B, 1]
        
        Returns:
            loss_main: 主任务损失
        """
        # 对于 EDL 模式（2 维证据向量输出）
        if logits.dim() == 2 and logits.shape[1] == 2:
            # 将证据转换为期望概率
            evidence = logits  # 已经是 softplus 后的证据
            alpha = evidence + 1.0
            S = alpha.sum(dim=1, keepdim=True)
            expected_prob = alpha / S  # [B, 2]
            
            if self.loss_type == 'focal':
                # EDL + Focal Loss
                # 使用类别 1（AI 类）的概率进行二分类 Focal Loss
                # 需要将概率转换回 logits 空间：logit = log(p / (1-p))
                prob_class1 = expected_prob[:, 1:2].clamp(self.EPSILON, 1.0 - self.EPSILON)
                logits_for_focal = torch.log(prob_class1 / (1.0 - prob_class1))  # [B, 1]
                
                return self.focal_loss(logits_for_focal, labels)
            else:
                # EDL + NLL（等价于 gamma=0 的 Focal Loss，即标准交叉熵）
                # 期望概率的对数：log(p_k) = log(α_k) - log(S)
                log_probs = torch.log(alpha + self.EPSILON) - torch.log(S + self.EPSILON)
                
                # 处理标签
                if labels.dim() == 2 and labels.shape[1] == 1:
                    labels_for_loss = labels.squeeze(1)
                else:
                    labels_for_loss = labels
                
                # NLL Loss = -log(p_y)
                return F.nll_loss(log_probs, labels_for_loss, reduction='mean')
        
        # 对于传统模式（1 维输出），使用 Focal Loss 或 BCE
        if self.loss_type == 'focal':
            return self.focal_loss(logits, labels)
        else:
            return self._bce_loss(logits, labels)
    
    def _bce_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """计算 BCE 损失
        
        支持两种模式：
            - 单输出 (logits: [B, 1]): 直接使用
            - 双输出 (logits: [B, 2]): 转换为 logits[:, 1] - logits[:, 0]
        
        Args:
            logits: 分类 logits
            labels: 分类标签
        
        Returns:
            loss: BCE 损失
        """
        if logits.dim() == 2 and logits.shape[1] == 2:
            bce_logits = (logits[:, 1] - logits[:, 0]).unsqueeze(1)
        else:
            bce_logits = logits
        
        labels_float = labels.float()
        if bce_logits.dim() == 2 and bce_logits.shape[1] == 1 and labels_float.dim() == 1:
            labels_float = labels_float.unsqueeze(1)
        
        return self.bce_loss_fn(bce_logits, labels_float)
    
    def _compute_contrastive_loss(
        self,
        features: Optional[torch.Tensor],
        labels: torch.Tensor,
        logits: torch.Tensor
    ) -> torch.Tensor:
        """计算对比损失（使用 SupConLoss）
        
        SupConLoss (Supervised Contrastive Loss) 优势：
            1. 专门为有标签数据设计，支持二分类任务
            2. 自动处理 batch 内多个正样本的情况
            3. 比 NTXentLoss 更稳定，不易坍塌
            4. 在二分类任务上表现更好
        
        安全检查：
            - features 为 None 时返回 0
            - 检测 NaN/Inf 并返回 0
            - 检测特征维度，非 2D 返回 0
            - batch_size < 8 时返回 0（避免训练不稳定）
        
        Args:
            features: 特征张量 [batch_size, feature_dim]
            labels: 标签 [batch_size]
            logits: logits (用于获取 device)
        
        Returns:
            loss_contrastive: 对比损失
        """
        if features is None:
            return torch.tensor(0.0, device=logits.device)
        
        if torch.isnan(features).any() or torch.isinf(features).any():
            print(f"[WARNING] Contrastive features contain NaN/Inf!")
            return torch.tensor(0.0, device=logits.device)
        
        if features.dim() != 2:
            print(f"[WARNING] Contrastive features shape: {features.shape}, expected 2D")
            return torch.tensor(0.0, device=logits.device)
        
        batch_size = features.shape[0]
        if batch_size < 8:
            return torch.tensor(0.0, device=logits.device)
        
        return self.contrastive_loss_fn(features, labels)
    
    def focal_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """Focal Loss
        
        使用 Torchvision 官方 sigmoid_focal_loss 实现。
        仅支持二分类任务（单输出 sigmoid 模式）。
        
        Args:
            logits: 分类 logits [B, 1]
            labels: 分类标签 [B] 或 [B, 1]
        
        Returns:
            loss: 标量损失值
        """
        logits = logits.float()
        
        # 确保 labels 形状和类型与 logits 一致
        if labels.dim() == 1:
            labels_sigmoid = labels.unsqueeze(1)
        else:
            labels_sigmoid = labels
        
        # 确保 dtype 一致（支持 float16/float32）
        labels_sigmoid = labels_sigmoid.to(logits.dtype)
        
        # Torchvision 官方实现
        return sigmoid_focal_loss(
            inputs=logits,
            targets=labels_sigmoid,
            alpha=self.focal_alpha,
            gamma=self.focal_gamma,
            reduction='mean'
        )
    
    def edl_kl_regularization(
        self,
        evidence: torch.Tensor,
        labels: torch.Tensor,
        lambda_kl: float = 0.01
    ) -> torch.Tensor:
        """EDL 的 KL 散度正则化（精确数学公式）
        
        EDL 最佳实践：
        1. 主任务损失使用基于期望概率的 NLL（在 _compute_main_loss 中）
        2. 添加 KL 散度正则化，避免对错误类别积累证据（过拟合）
        
        KL 散度衡量当前狄利克雷分布与均匀分布 Dir(1,1) 的差异：
        - 鼓励模型对错误类别保持低证据（高不确定性）
        - 防止模型过度自信
        
        数学原理（精确实现）:
            KL(Dir(p|α̃) || Dir(p|1)) = log(Γ(∑α̃_k) / Γ(K)) - ∑log(Γ(α̃_k))
                                      + ∑(α̃_k - 1) * [ψ(α̃_k) - ψ(∑α̃_j)]
            
            其中：
            - Γ 是 Gamma 函数
            - ψ 是 Digamma 函数
            - α̃ = α + (1 - y) 是"反向证据"
        
        其中 α̃ = α + (1 - y) 是"反向证据"：
            - 对于真实类别：α̃_k = α_k
            - 对于错误类别：α̃_k = α_k + 1（额外加 1，鼓励低证据）
        
        Args:
            evidence: 证据向量 [B, K]（已经是 softplus 后的值）
            labels: 分类标签 [B] 或 [B, 1]（必需）
            lambda_kl: KL 散度权重（默认 0.01）
        
        Returns:
            loss_kl: KL 散度正则化损失
            
        Example:
            >>> loss_kl = criterion.edl_kl_regularization(evidence, labels)
        """
        B, K = evidence.shape
        
        # 狄利克雷参数 α = e + 1
        alpha = evidence + 1.0  # [B, K]
        
        # 处理标签形状
        if labels.dim() == 2 and labels.shape[1] == 1:
            labels = labels.squeeze(1)
        
        # One-hot 编码
        one_hot_labels = F.one_hot(labels.long(), num_classes=K).float()  # [B, K]
        
        # 反向证据：α̃ = α + (1 - one_hot)
        # 对于真实类别：α̃_k = α_k
        # 对于错误类别：α̃_k = α_k + 1
        alpha_tilde = alpha + (1.0 - one_hot_labels)
        
        # 精确 KL 散度计算（使用 lgamma 和 digamma）
        # 参考：edl_pytorch 库的实现
        sum_alpha_tilde = alpha_tilde.sum(dim=-1)  # [B]
        sum_uniform = torch.tensor(K, device=evidence.device, dtype=evidence.dtype)
        
        # 第一项：log(Γ(∑α̃_k)) - log(Γ(K))
        term1 = torch.lgamma(sum_alpha_tilde) - torch.lgamma(sum_uniform)
        
        # 第二项：-∑log(Γ(α̃_k))
        term2 = -(torch.lgamma(alpha_tilde) - torch.lgamma(torch.ones_like(alpha_tilde))).sum(dim=-1)
        
        # 第三项：∑(α̃_k - 1) * [ψ(α̃_k) - ψ(∑α̃_j)]
        term3 = ((alpha_tilde - 1.0) * 
                 (torch.digamma(alpha_tilde) - torch.digamma(sum_alpha_tilde).unsqueeze(-1))).sum(dim=-1)
        
        # 总 KL 散度
        kl_div = term1 + term2 + term3  # [B]
        
        # 数值稳定性检查
        kl_div = torch.clamp(kl_div, min=0.0, max=1e6)
        
        return lambda_kl * kl_div.mean()
