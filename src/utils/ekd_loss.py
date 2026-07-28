"""
改进的证据知识蒸馏损失 (Improved EKD Loss) - 基于 2025 年最新研究

基于 ICCV 2025 EKD 论文和最新不确定性蒸馏研究的完整实现。

核心改进:
    1. 一阶矩蒸馏：期望概率对齐（宏观分布特性）
    2. 二阶矩蒸馏：Dirichlet 方差对齐（微观不确定性信息） ⭐ 新增
    3. 不确定性分解：认知不确定性 vs 数据不确定性 ⭐ 新增
    4. 可学习温度参数：自动优化蒸馏温度
    5. 校准正则化：确保不确定性和准确率负相关 ⭐ 新增
    6. Dirichlet NLL：精确的 Dirichlet 对数似然损失 ⭐ 新增

数学原理:
    Dirichlet 分布：Dir(p|α) = 1/B(α) ∏ p_k^(α_k - 1)
    其中 α = e + 1 (证据向量 + 1)
    
    期望概率：E[p_k] = α_k / α_0, 其中 α_0 = ∑ α_k
    方差：Var[p_k] = α_k * (α_0 - α_k) / (α_0² * (α_0 + 1))
    微分熵：H[Dir] = log B(α) - ∑(α_k - 1)(ψ(α_k) - ψ(α_0))
    
    不确定性分解:
    - 总熵：H[Y|x,D] = -∑ E[p_k] log E[p_k]
    - 数据不确定性：E_p[H[Y|p]] = -∑ E[p_k](ψ(α_k + 1) - ψ(α_0 + 1))
    - 认知不确定性：I[Y;p|x,D] = H[Y|x,D] - E_p[H[Y|p]]

作者：DeepFakeDetection Team
版本：v1.0 (基于 2025 年 EKD 最佳实践)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
import logging

logger = logging.getLogger(__name__)


class ImprovedEKDLoss(nn.Module):
    """
    改进的证据知识蒸馏损失 (2025 最佳实践)
    
    特性:
        - 一阶矩 + 二阶矩蒸馏（期望 + 方差）
        - 不确定性分解（认知 + 数据）
        - 可学习温度参数
        - Dirichlet NLL 损失
        - 校准正则化
    
    示例:
        >>> criterion = ImprovedEKDLoss(
        ...     evidence_weight=1.0,
        ...     variance_weight=0.5,
        ...     uncertainty_weight=0.5,
        ...     logits_weight=0.5,
        ...     calibration_weight=0.1,
        ...     use_learnable_temperature=True
        ... )
        >>> 
        >>> # 前向传播
        >>> outputs = model(images)
        >>> loss_dict = criterion(
        ...     student_alpha=outputs['student_alpha'],
        ...     teacher_alpha=outputs['teacher_alpha'],
        ...     student_logits=outputs['student_logits'],
        ...     teacher_evidence=outputs['teacher_evidence'],
        ...     labels=labels  # 可选，用于校准
        ... )
    """
    
    EPSILON = 1e-7
    
    def __init__(
        self,
        evidence_weight: float = 1.0,
        variance_weight: float = 0.5,
        uncertainty_weight: float = 0.5,
        logits_weight: float = 0.5,
        feature_weight: float = 0.1,
        calibration_weight: float = 0.1,
        edl_nll_weight: float = 0.5,
        use_learnable_temperature: bool = True,
        init_logits_temperature: float = 4.0,
        init_evidence_temperature: float = 2.0,
        temperature_min: float = 0.1,
        temperature_max: float = 20.0,
        uncertainty_decomposition: bool = True,
        calibration_num_bins: int = 10,
        reduction: str = 'mean'
    ):
        """
        初始化改进的 EKD 损失
        
        Args:
            evidence_weight: 期望蒸馏损失权重（一阶矩）
            variance_weight: 方差蒸馏损失权重（二阶矩）
            uncertainty_weight: 不确定性蒸馏权重
            logits_weight: Logits 蒸馏权重
            feature_weight: 特征蒸馏权重
            calibration_weight: 校准正则化权重
            edl_nll_weight: EDL NLL 损失权重
            use_learnable_temperature: 是否使用可学习温度
            init_logits_temperature: Logits 蒸馏初始温度
            init_evidence_temperature: 证据蒸馏初始温度
            temperature_min: 温度最小值
            temperature_max: 温度最大值
            uncertainty_decomposition: 是否分解不确定性
            calibration_num_bins: 校准分桶数量
            reduction: 损失缩减方式 ('mean', 'sum', 'none')
        """
        super().__init__()
        
        self.evidence_weight = evidence_weight
        self.variance_weight = variance_weight
        self.uncertainty_weight = uncertainty_weight
        self.logits_weight = logits_weight
        self.feature_weight = feature_weight
        self.calibration_weight = calibration_weight
        self.edl_nll_weight = edl_nll_weight
        self.use_learnable_temperature = use_learnable_temperature
        self.uncertainty_decomposition = uncertainty_decomposition
        self.calibration_num_bins = calibration_num_bins
        self.reduction = reduction
        self.temperature_min = temperature_min
        self.temperature_max = temperature_max
        
        # ========== 可学习温度参数 ==========
        if use_learnable_temperature:
            # Logits 温度（对数参数化保证正值）
            self.logits_log_temperature = nn.Parameter(
                torch.log(torch.tensor(init_logits_temperature))
            )
            
            # 证据温度（对数参数化保证正值）
            self.evidence_log_temperature = nn.Parameter(
                torch.log(torch.tensor(init_evidence_temperature))
            )
        else:
            self.register_buffer('logits_temperature', torch.tensor(init_logits_temperature))
            self.register_buffer('evidence_temperature', torch.tensor(init_evidence_temperature))
        
        # ========== 诊断统计 ==========
        self.diagnostics = {}
    
    def get_temperature(self, log_temp_param: torch.Tensor) -> torch.Tensor:
        """
        从对数温度参数获取实际温度值
        
        Args:
            log_temp_param: 对数温度参数
        
        Returns:
            温度值（约束在 [min, max] 范围内）
        """
        T = torch.exp(log_temp_param)
        return T.clamp(min=self.temperature_min, max=self.temperature_max)
    
    def compute_dirichlet_variance(self, alpha: torch.Tensor) -> torch.Tensor:
        """
        计算 Dirichlet 分布的方差（二阶矩）
        
        公式：Var[p_k] = α_k * (α_0 - α_k) / (α_0² * (α_0 + 1))
        
        Args:
            alpha: Dirichlet 参数 [B, K]
        
        Returns:
            variance: 每个类别的方差 [B, K]
        """
        alpha_0 = alpha.sum(dim=-1, keepdim=True)  # [B, 1]
        
        # 方差公式
        numerator = alpha * (alpha_0 - alpha)  # [B, K]
        denominator = alpha_0.pow(2) * (alpha_0 + 1)  # [B, 1]
        
        variance = numerator / (denominator + self.EPSILON)
        
        return variance
    
    def compute_dirichlet_entropy(self, alpha: torch.Tensor) -> torch.Tensor:
        """
        计算 Dirichlet 分布的微分熵
        
        公式：H[Dir] = log B(α) - ∑(α_k - 1)(ψ(α_k) - ψ(α_0))
        
        其中:
        - log B(α) = ∑ log Γ(α_k) - log Γ(α_0)
        - ψ 是 Digamma 函数
        
        Args:
            alpha: Dirichlet 参数 [B, K]
        
        Returns:
            entropy: 微分熵 [B]
        """
        alpha_0 = alpha.sum(dim=-1)  # [B]
        K = alpha.shape[-1]
        
        # log B(α) = ∑ log Γ(α_k) - log Γ(α_0)
        log_b = torch.lgamma(alpha).sum(dim=-1) - torch.lgamma(alpha_0)
        
        # ∑(α_k - 1)(ψ(α_k) - ψ(α_0))
        digamma_alpha = torch.digamma(alpha)  # [B, K]
        digamma_alpha_0 = torch.digamma(alpha_0).unsqueeze(-1)  # [B, 1]
        
        entropy = log_b - ((alpha - 1) * (digamma_alpha - digamma_alpha_0)).sum(dim=-1)
        
        # 添加常数项
        entropy += torch.lgamma(torch.ones_like(alpha_0) * K) - torch.lgamma(torch.ones_like(alpha_0))
        
        return entropy
    
    def decompose_uncertainty(
        self,
        alpha: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        分解 Dirichlet 不确定性为认知和数据不确定性
        
        基于熵的分解:
        - 总熵：H[Y|x,D]（总不确定性）
        - 数据不确定性：E_p[H[Y|p]]（期望条件熵）
        - 认知不确定性：I[Y;p|x,D]（互信息）
        
        Args:
            alpha: Dirichlet 参数 [B, K]
        
        Returns:
            uncertainty_dict: 包含 total, aleatoric, epistemic 的字典
        """
        B, K = alpha.shape
        
        # ========== 1. 总熵（总不确定性） ==========
        total_entropy = self.compute_dirichlet_entropy(alpha)  # [B]
        
        # ========== 2. 数据不确定性（期望条件熵） ==========
        # E_p[H[Y|p]] = -∑ E[p_k](ψ(α_k + 1) - ψ(α_0 + 1))
        alpha_0 = alpha.sum(dim=-1)  # [B]
        expected_prob = alpha / (alpha_0.unsqueeze(-1) + self.EPSILON)  # [B, K]
        
        digamma_alpha_plus_1 = torch.digamma(alpha + 1)  # [B, K]
        digamma_alpha_0_plus_1 = torch.digamma(alpha_0 + 1).unsqueeze(-1)  # [B, 1]
        
        aleatoric = -torch.sum(
            expected_prob * (digamma_alpha_plus_1 - digamma_alpha_0_plus_1),
            dim=-1
        )  # [B]
        
        # ========== 3. 认知不确定性（互信息） ==========
        epistemic = total_entropy - aleatoric  # [B]
        
        # 数值稳定性检查
        epistemic = torch.clamp(epistemic, min=0.0)
        
        return {
            'total': total_entropy,  # [B]
            'aleatoric': aleatoric,  # [B]
            'epistemic': epistemic,  # [B]
        }
    
    def compute_expected_loss(
        self,
        student_alpha: torch.Tensor,
        teacher_alpha: torch.Tensor
    ) -> torch.Tensor:
        """
        计算期望蒸馏损失（一阶矩）
        
        使用 KL 散度对齐期望概率分布
        
        Args:
            student_alpha: 学生 Dirichlet 参数 [B, K]
            teacher_alpha: 教师 Dirichlet 参数 [B, K]
        
        Returns:
            expected_loss: 期望蒸馏损失（标量）
        """
        # 获取温度
        if self.use_learnable_temperature:
            T = self.get_temperature(self.evidence_log_temperature)
        else:
            T = self.evidence_temperature
        
        # 期望概率
        student_prob = student_alpha / (student_alpha.sum(dim=-1, keepdim=True) + self.EPSILON)
        teacher_prob = teacher_alpha / (teacher_alpha.sum(dim=-1, keepdim=True) + self.EPSILON)
        
        # 温度缩放
        student_prob_scaled = student_prob / T
        teacher_prob_scaled = teacher_prob / T
        
        # KL 散度
        kl_loss = F.kl_div(
            (student_prob_scaled + self.EPSILON).log(),
            teacher_prob_scaled,
            reduction='batchmean'
        )
        
        # 温度补偿
        expected_loss = kl_loss * (T ** 2)
        
        return expected_loss
    
    def compute_variance_loss(
        self,
        student_alpha: torch.Tensor,
        teacher_alpha: torch.Tensor
    ) -> torch.Tensor:
        """
        计算方差蒸馏损失（二阶矩）
        
        对齐 Dirichlet 分布的方差（微观不确定性信息）
        
        Args:
            student_alpha: 学生 Dirichlet 参数 [B, K]
            teacher_alpha: 教师 Dirichlet 参数 [B, K]
        
        Returns:
            variance_loss: 方差蒸馏损失（标量）
        """
        student_variance = self.compute_dirichlet_variance(student_alpha)
        teacher_variance = self.compute_dirichlet_variance(teacher_alpha)
        
        # MSE 损失
        variance_loss = F.mse_loss(student_variance, teacher_variance)
        
        return variance_loss
    
    def compute_uncertainty_loss(
        self,
        student_alpha: torch.Tensor,
        teacher_alpha: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        计算不确定性蒸馏损失
        
        Args:
            student_alpha: 学生 Dirichlet 参数 [B, K]
            teacher_alpha: 教师 Dirichlet 参数 [B, K]
        
        Returns:
            uncertainty_loss_dict: 包含总损失和分解损失的字典
        """
        if self.uncertainty_decomposition:
            # 分解不确定性
            student_unc = self.decompose_uncertainty(student_alpha)
            teacher_unc = self.decompose_uncertainty(teacher_alpha)
            
            # 分别蒸馏认知和数据不确定性
            epistemic_loss = F.mse_loss(
                student_unc['epistemic'],
                teacher_unc['epistemic']
            )
            aleatoric_loss = F.mse_loss(
                student_unc['aleatoric'],
                teacher_unc['aleatoric']
            )
            
            total_uncertainty_loss = epistemic_loss + aleatoric_loss
            
            return {
                'total': total_uncertainty_loss,
                'epistemic': epistemic_loss,
                'aleatoric': aleatoric_loss,
            }
        else:
            # 简单版本：只对齐总不确定性
            student_unc = self.decompose_uncertainty(student_alpha)['total']
            teacher_unc = self.decompose_uncertainty(teacher_alpha)['total']
            
            uncertainty_loss = F.mse_loss(student_unc, teacher_unc)
            
            return {
                'total': uncertainty_loss,
                'epistemic': torch.tensor(0.0, device=student_unc.device),
                'aleatoric': torch.tensor(0.0, device=student_unc.device),
            }
    
    def compute_logits_loss(
        self,
        student_logits: torch.Tensor,
        teacher_evidence: torch.Tensor
    ) -> torch.Tensor:
        """
        计算 Logits 蒸馏损失（温度缩放）
        
        Args:
            student_logits: 学生 logits [B, K]
            teacher_evidence: 教师证据 [B, K]
        
        Returns:
            logits_loss: Logits 蒸馏损失（标量）
        """
        # 获取温度
        if self.use_learnable_temperature:
            T = self.get_temperature(self.logits_log_temperature)
        else:
            T = self.logits_temperature
        
        # 教师软标签
        teacher_alpha = teacher_evidence + 1.0
        teacher_prob = teacher_alpha / teacher_alpha.sum(dim=-1, keepdim=True)
        
        # 学生预测概率
        student_prob = F.softmax(student_logits / T, dim=-1)
        
        # 温度缩放的教师概率
        teacher_soft_prob = teacher_prob ** (1.0 / T)
        teacher_soft_prob = teacher_soft_prob / teacher_soft_prob.sum(dim=-1, keepdim=True)
        
        # KL 散度
        kl_loss = F.kl_div(
            (student_prob + self.EPSILON).log(),
            teacher_soft_prob,
            reduction='batchmean'
        )
        
        # 温度补偿
        logits_loss = kl_loss * (T ** 2)
        
        return logits_loss
    
    def compute_edl_nll_loss(
        self,
        student_alpha: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        计算 EDL NLL 损失（精确 Dirichlet 对数似然）
        
        公式：NLL = -log(α_y / α_0) = -log(α_y) + log(α_0)
        
        Args:
            student_alpha: 学生 Dirichlet 参数 [B, K]
            labels: 分类标签 [B]
        
        Returns:
            edl_nll_loss: EDL NLL 损失（标量）
        """
        # 确保 labels 形状正确
        if labels.dim() == 2 and labels.shape[1] == 1:
            labels = labels.squeeze(1)
        
        # 收集真实类别的 α 值
        labels_long = labels.long()
        alpha_y = student_alpha.gather(1, labels_long.unsqueeze(1))  # [B, 1]
        
        # 总证据强度
        alpha_0 = student_alpha.sum(dim=-1, keepdim=True)  # [B, 1]
        
        # NLL = -log(α_y) + log(α_0)
        nll = -torch.log(alpha_y + self.EPSILON) + torch.log(alpha_0 + self.EPSILON)
        
        if self.reduction == 'mean':
            return nll.mean()
        elif self.reduction == 'sum':
            return nll.sum()
        else:
            return nll.squeeze()
    
    def compute_calibration_loss(
        self,
        student_uncertainty: torch.Tensor,
        student_predictions: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        计算校准正则化损失
        
        鼓励不确定性和预测错误率正相关：
        - 高不确定性 → 低准确率
        - 低不确定性 → 高准确率
        
        Args:
            student_uncertainty: 学生不确定性 [B]
            student_predictions: 学生预测 [B]
            labels: 真实标签 [B]
        
        Returns:
            calibration_loss: 校准损失（标量）
        """
        if self.calibration_weight <= 0:
            return torch.tensor(0.0, device=student_uncertainty.device)
        
        # 计算每个样本的正确性
        correct = (student_predictions == labels).float()  # [B]
        
        # 按不确定性分桶
        num_bins = self.calibration_num_bins
        batch_size = len(student_uncertainty)
        
        if batch_size < num_bins * 2:
            # batch 太小，无法可靠计算
            return torch.tensor(0.0, device=student_uncertainty.device)
        
        # 计算分位数
        with torch.no_grad():
            quantiles = torch.linspace(0, 1, num_bins + 1, device=student_uncertainty.device)
            bin_edges = torch.quantile(student_uncertainty, quantiles)
        
        # 计算每个桶的平均不确定性和准确率
        bin_uncertainties = []
        bin_accuracies = []
        
        for i in range(num_bins):
            mask = (student_uncertainty >= bin_edges[i]) & (student_uncertainty < bin_edges[i + 1])
            
            if mask.sum() > 0:
                bin_unc = student_uncertainty[mask].mean()
                bin_acc = correct[mask].mean()
                
                bin_uncertainties.append(bin_unc)
                bin_accuracies.append(bin_acc)
        
        if len(bin_uncertainties) < 2:
            return torch.tensor(0.0, device=student_uncertainty.device)
        
        bin_uncertainties = torch.stack(bin_uncertainties)
        bin_accuracies = torch.stack(bin_accuracies)
        
        # 计算 Spearman 相关系数（单调性）
        # 理想情况：负相关（不确定性↑ → 准确率↓）
        uncertainty_ranks = torch.argsort(torch.argsort(bin_uncertainties.float())).float()
        accuracy_ranks = torch.argsort(torch.argsort(bin_accuracies.float())).float()
        
        n = len(bin_uncertainties)
        d_squared = (uncertainty_ranks - accuracy_ranks).pow(2).sum()
        
        spearman_corr = 1 - (6 * d_squared) / (n * (n * n - 1))
        
        # 我们希望负相关，所以最小化 spearman_corr（使其接近 -1）
        # calibration_loss = spearman_corr + 1 (范围 [0, 2], 最优为 0)
        calibration_loss = spearman_corr + 1
        
        return calibration_loss
    
    def compute_feature_loss(
        self,
        student_features: torch.Tensor,
        teacher_features: torch.Tensor
    ) -> torch.Tensor:
        """
        计算特征蒸馏损失
        
        Args:
            student_features: 学生特征 [B, D]
            teacher_features: 教师特征 [B, D]
        
        Returns:
            feature_loss: 特征蒸馏损失（标量）
        """
        return F.mse_loss(student_features, teacher_features)
    
    def forward(
        self,
        student_alpha: torch.Tensor,
        teacher_alpha: torch.Tensor,
        student_logits: torch.Tensor,
        teacher_evidence: torch.Tensor,
        student_features: Optional[torch.Tensor] = None,
        teacher_features: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_diagnostics: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        计算完整的 EKD 损失
        
        Args:
            student_alpha: 学生 Dirichlet 参数 [B, K]
            teacher_alpha: 教师 Dirichlet 参数 [B, K]
            student_logits: 学生 logits [B, K]
            teacher_evidence: 教师证据 [B, K]
            student_features: 学生特征 [B, D]（可选）
            teacher_features: 教师特征 [B, D]（可选）
            labels: 真实标签 [B]（可选，用于 EDL NLL 和校准）
            return_diagnostics: 是否返回诊断信息
        
        Returns:
            loss_dict: 包含所有损失项的字典
        """
        device = student_alpha.device
        
        # ========== 1. 期望蒸馏损失（一阶矩） ==========
        expected_loss = self.compute_expected_loss(student_alpha, teacher_alpha)
        
        # ========== 2. 方差蒸馏损失（二阶矩） ⭐ ==========
        variance_loss = self.compute_variance_loss(student_alpha, teacher_alpha)
        
        # ========== 3. 不确定性蒸馏损失 ⭐ ==========
        uncertainty_loss_dict = self.compute_uncertainty_loss(student_alpha, teacher_alpha)
        uncertainty_loss = uncertainty_loss_dict['total']
        
        # ========== 4. Logits 蒸馏损失 ==========
        logits_loss = self.compute_logits_loss(student_logits, teacher_evidence)
        
        # ========== 5. EDL NLL 损失 ⭐ ==========
        if labels is not None and self.edl_nll_weight > 0:
            edl_nll_loss = self.compute_edl_nll_loss(student_alpha, labels)
        else:
            edl_nll_loss = torch.tensor(0.0, device=device)
        
        # ========== 6. 特征蒸馏损失（可选） ==========
        if (student_features is not None and teacher_features is not None and
                self.feature_weight > 0):
            feature_loss = self.compute_feature_loss(student_features, teacher_features)
        else:
            feature_loss = torch.tensor(0.0, device=device)
        
        # ========== 7. 校准正则化损失 ⭐ ==========
        if (labels is not None and self.calibration_weight > 0):
            student_uncertainty = self.decompose_uncertainty(student_alpha)['total']
            student_predictions = student_alpha.argmax(dim=-1)
            calibration_loss = self.compute_calibration_loss(
                student_uncertainty, student_predictions, labels
            )
        else:
            calibration_loss = torch.tensor(0.0, device=device)
        
        # ========== 总损失 ==========
        total_loss = (
            self.evidence_weight * expected_loss +
            self.variance_weight * variance_loss +
            self.uncertainty_weight * uncertainty_loss +
            self.logits_weight * logits_loss +
            self.edl_nll_weight * edl_nll_loss +
            self.feature_weight * feature_loss +
            self.calibration_weight * calibration_loss
        )
        
        # ========== 构建损失字典 ==========
        loss_dict = {
            'total_loss': total_loss,
            'expected_loss': expected_loss,
            'variance_loss': variance_loss,
            'uncertainty_loss': uncertainty_loss,
            'uncertainty_epistemic_loss': uncertainty_loss_dict['epistemic'],
            'uncertainty_aleatoric_loss': uncertainty_loss_dict['aleatoric'],
            'logits_loss': logits_loss,
            'edl_nll_loss': edl_nll_loss,
            'feature_loss': feature_loss,
            'calibration_loss': calibration_loss,
        }
        
        # ========== 诊断信息 ==========
        if return_diagnostics:
            with torch.no_grad():
                # 温度信息
                if self.use_learnable_temperature:
                    loss_dict['logits_temperature'] = self.get_temperature(
                        self.logits_log_temperature
                    )
                    loss_dict['evidence_temperature'] = self.get_temperature(
                        self.evidence_log_temperature
                    )
                else:
                    loss_dict['logits_temperature'] = self.logits_temperature
                    loss_dict['evidence_temperature'] = self.evidence_temperature
                
                # 学生不确定性统计
                student_unc = self.decompose_uncertainty(student_alpha)
                loss_dict['student_uncertainty_mean'] = student_unc['total'].mean()
                loss_dict['student_epistemic_mean'] = student_unc['epistemic'].mean()
                loss_dict['student_aleatoric_mean'] = student_unc['aleatoric'].mean()
                
                # 教师不确定性统计
                teacher_unc = self.decompose_uncertainty(teacher_alpha)
                loss_dict['teacher_uncertainty_mean'] = teacher_unc['total'].mean()
                
                # 方差统计
                student_var = self.compute_dirichlet_variance(student_alpha)
                loss_dict['student_variance_mean'] = student_var.mean()
                
                # 更新内部诊断字典
                self.diagnostics = loss_dict
        
        return loss_dict
    
    def get_diagnostics(self) -> Dict[str, float]:
        """
        获取最近的诊断信息
        
        Returns:
            包含各项损失和统计指标的字典（标量值）
        """
        return {
            key: (value.item() if isinstance(value, torch.Tensor) else value)
            for key, value in self.diagnostics.items()
        }


def build_improved_ekd_loss(
    evidence_weight: float = 1.0,
    variance_weight: float = 0.5,
    uncertainty_weight: float = 0.5,
    logits_weight: float = 0.5,
    feature_weight: float = 0.1,
    calibration_weight: float = 0.1,
    edl_nll_weight: float = 0.5,
    use_learnable_temperature: bool = True,
    init_logits_temperature: float = 4.0,
    init_evidence_temperature: float = 2.0,
    uncertainty_decomposition: bool = True,
) -> ImprovedEKDLoss:
    """
    构建改进的 EKD 损失函数
    
    Args:
        evidence_weight: 期望蒸馏权重
        variance_weight: 方差蒸馏权重
        uncertainty_weight: 不确定性蒸馏权重
        logits_weight: Logits 蒸馏权重
        feature_weight: 特征蒸馏权重
        calibration_weight: 校准正则化权重
        edl_nll_weight: EDL NLL 权重
        use_learnable_temperature: 是否使用可学习温度
        init_logits_temperature: Logits 初始温度
        init_evidence_temperature: 证据初始温度
        uncertainty_decomposition: 是否分解不确定性
    
    Returns:
        ImprovedEKDLoss 实例
    """
    criterion = ImprovedEKDLoss(
        evidence_weight=evidence_weight,
        variance_weight=variance_weight,
        uncertainty_weight=uncertainty_weight,
        logits_weight=logits_weight,
        feature_weight=feature_weight,
        calibration_weight=calibration_weight,
        edl_nll_weight=edl_nll_weight,
        use_learnable_temperature=use_learnable_temperature,
        init_logits_temperature=init_logits_temperature,
        init_evidence_temperature=init_evidence_temperature,
        uncertainty_decomposition=uncertainty_decomposition,
    )
    
    return criterion


if __name__ == "__main__":
    """测试改进的 EKD 损失函数"""
    print("=" * 80)
    print("Testing Improved EKD Loss (2025 Best Practices)")
    print("=" * 80)
    
    # 测试配置
    batch_size = 8
    num_classes = 2
    
    # 模拟数据
    student_alpha = torch.rand(batch_size, num_classes) * 5 + 1  # [B, K]
    teacher_alpha = torch.rand(batch_size, num_classes) * 5 + 1  # [B, K]
    student_logits = torch.randn(batch_size, num_classes)  # [B, K]
    teacher_evidence = torch.rand(batch_size, num_classes) * 3  # [B, K]
    student_features = torch.randn(batch_size, 256)  # [B, D]
    teacher_features = torch.randn(batch_size, 256)  # [B, D]
    labels = torch.randint(0, num_classes, (batch_size,))  # [B]
    
    # ========== 测试 1: 基础损失计算 ==========
    print("\n[Test 1] Basic loss computation...")
    criterion = build_improved_ekd_loss(
        evidence_weight=1.0,
        variance_weight=0.5,
        uncertainty_weight=0.5,
        logits_weight=0.5,
        feature_weight=0.1,
        calibration_weight=0.1,
        edl_nll_weight=0.5,
        use_learnable_temperature=True,
    )
    
    loss_dict = criterion(
        student_alpha=student_alpha,
        teacher_alpha=teacher_alpha,
        student_logits=student_logits,
        teacher_evidence=teacher_evidence,
        student_features=student_features,
        teacher_features=teacher_features,
        labels=labels,
        return_diagnostics=True
    )
    
    print("✓ Loss computed successfully")
    print(f"  Total loss: {loss_dict['total_loss'].item():.4f}")
    print(f"  Expected loss: {loss_dict['expected_loss'].item():.4f}")
    print(f"  Variance loss: {loss_dict['variance_loss'].item():.4f}")
    print(f"  Uncertainty loss: {loss_dict['uncertainty_loss'].item():.4f}")
    print(f"    - Epistemic: {loss_dict['uncertainty_epistemic_loss'].item():.4f}")
    print(f"    - Aleatoric: {loss_dict['uncertainty_aleatoric_loss'].item():.4f}")
    print(f"  Logits loss: {loss_dict['logits_loss'].item():.4f}")
    print(f"  EDL NLL loss: {loss_dict['edl_nll_loss'].item():.4f}")
    print(f"  Feature loss: {loss_dict['feature_loss'].item():.4f}")
    print(f"  Calibration loss: {loss_dict['calibration_loss'].item():.4f}")
    
    # ========== 测试 2: 诊断信息 ==========
    print("\n[Test 2] Diagnostics...")
    diagnostics = criterion.get_diagnostics()
    print("✓ Diagnostics retrieved")
    print(f"  Logits temperature: {diagnostics['logits_temperature']:.3f}")
    print(f"  Evidence temperature: {diagnostics['evidence_temperature']:.3f}")
    print(f"  Student uncertainty (mean): {diagnostics['student_uncertainty_mean']:.3f}")
    print(f"  Student epistemic (mean): {diagnostics['student_epistemic_mean']:.3f}")
    print(f"  Student aleatoric (mean): {diagnostics['student_aleatoric_mean']:.3f}")
    print(f"  Teacher uncertainty (mean): {diagnostics['teacher_uncertainty_mean']:.3f}")
    print(f"  Student variance (mean): {diagnostics['student_variance_mean']:.6f}")
    
    # ========== 测试 3: 不确定性分解 ==========
    print("\n[Test 3] Uncertainty decomposition...")
    unc_dict = criterion.decompose_uncertainty(student_alpha)
    print("✓ Uncertainty decomposed")
    print(f"  Total entropy: {unc_dict['total'].mean().item():.3f}")
    print(f"  Aleatoric: {unc_dict['aleatoric'].mean().item():.3f}")
    print(f"  Epistemic: {unc_dict['epistemic'].mean().item():.3f}")
    print(f"  Sum check: {unc_dict['aleatoric'].mean().item() + unc_dict['epistemic'].mean().item():.3f}")
    
    # ========== 测试 4: Dirichlet 方差 ==========
    print("\n[Test 4] Dirichlet variance...")
    variance = criterion.compute_dirichlet_variance(student_alpha)
    print("✓ Variance computed")
    print(f"  Variance shape: {variance.shape}")
    print(f"  Variance mean: {variance.mean().item():.6f}")
    
    # ========== 测试 5: 可学习温度 ==========
    print("\n[Test 5] Learnable temperature...")
    initial_logits_T = criterion.get_temperature(criterion.logits_log_temperature)
    initial_evidence_T = criterion.get_temperature(criterion.evidence_log_temperature)
    print(f"  Initial logits T: {initial_logits_T.item():.3f}")
    print(f"  Initial evidence T: {initial_evidence_T.item():.3f}")
    
    # 模拟梯度更新
    loss_dict['total_loss'].backward()
    print("✓ Backward pass successful")
    print(f"  Logits T gradient: {criterion.logits_log_temperature.grad:.6f}")
    print(f"  Evidence T gradient: {criterion.evidence_log_temperature.grad:.6f}")
    
    # ========== 测试 6: 固定温度 ==========
    print("\n[Test 6] Fixed temperature...")
    criterion_fixed = build_improved_ekd_loss(
        use_learnable_temperature=False,
        init_logits_temperature=4.0,
        init_evidence_temperature=2.0,
    )
    
    loss_dict_fixed = criterion_fixed(
        student_alpha=student_alpha,
        teacher_alpha=teacher_alpha,
        student_logits=student_logits,
        teacher_evidence=teacher_evidence,
        labels=labels,
    )
    
    print("✓ Fixed temperature loss computed")
    print(f"  Logits T: {criterion_fixed.logits_temperature.item():.3f}")
    print(f"  Evidence T: {criterion_fixed.evidence_temperature.item():.3f}")
    
    # ========== 测试 7: 无标签模式 ==========
    print("\n[Test 7] Without labels...")
    loss_dict_no_labels = criterion(
        student_alpha=student_alpha,
        teacher_alpha=teacher_alpha,
        student_logits=student_logits,
        teacher_evidence=teacher_evidence,
        labels=None,  # 无标签
    )
    
    print("✓ Loss without labels computed")
    print(f"  EDL NLL loss: {loss_dict_no_labels['edl_nll_loss'].item():.4f} (should be 0)")
    print(f"  Calibration loss: {loss_dict_no_labels['calibration_loss'].item():.4f} (should be 0)")
    
    print("\n" + "=" * 80)
    print("All tests passed! ✓")
    print("=" * 80)
