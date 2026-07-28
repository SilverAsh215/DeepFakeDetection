"""
EKD 证据知识蒸馏训练器
======================

继承自 Trainer，添加 EKD 蒸馏特定功能：
1. 加载和冻结双教师模型（Dino + Swin）
2. 使用 ImprovedEKDLoss 进行证据蒸馏
3. 复用 Trainer 的 AMP、梯度累积、Early Stopping 等功能

使用示例：
    ```python
    trainer = EKDDistillationTrainer(
        config=config,
        student_model=student,
        teacher_dino=teacher_dino,
        teacher_swin=teacher_swin,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
    )
    trainer.train()
    ```

作者：DeepFakeDetection Team
版本：v1.0 (EKD Distillation)
"""

import torch
import torch.nn as nn
try:
    from torch.amp import autocast
except ImportError:
    from torch.cuda.amp import autocast
from typing import Dict, Any, Optional, Tuple, List
import logging
from contextlib import nullcontext

from .trainer import Trainer
from .ekd_config import EKDDistillationConfig
from ..models.teacher.dino_teacher import DinoTeacher
from ..models.teacher.swin_teacher import SwinTeacher
from ..utils.ekd_loss import build_improved_ekd_loss
from ..utils.data_utils import IS_TORCH_2_PLUS, parse_batch_data
from ..utils.logger import LogStyles
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, roc_auc_score, average_precision_score
import numpy as np


class EKDDistillationTrainer(Trainer):
    """
    EKD 证据知识蒸馏训练器（继承自 Trainer）
    
    核心功能：
    1. 复用 Trainer 的所有功能（AMP、梯度累积、Early Stopping、PCGrad 等）
    2. 添加教师模型加载和冻结
    3. 使用 ImprovedEKDLoss 进行证据蒸馏
    4. 支持双教师证据融合
    
    架构设计：
        教师 1: DinoTeacher (冻结) → 全局语义专家
        教师 2: SwinTeacher (冻结) → 局部细节专家
        学生：EKDDistillModel (可训练) → 学习双教师证据分布
    
    损失函数：
        total_loss = λ₁×NLL + λ₂×Logits_KD + λ₃×Feature_KD + 
                     λ₄×Evidence_Distill + λ₅×Variance + λ₆×Uncertainty + λ₇×KL
    """
    
    def __init__(
        self,
        config: EKDDistillationConfig,
        student_model: nn.Module,
        teacher_dino: DinoTeacher,
        teacher_swin: SwinTeacher,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        logger: Optional[Any] = None,
        use_amp: bool = True,
        gradient_accumulation_steps: int = 1,
        save_dir: Optional[str] = None,
        **kwargs
    ):
        """
        初始化 EKD 蒸馏训练器
        
        Args:
            config: EKD 配置
            student_model: 学生模型（可训练）
            teacher_dino: Dino 教师模型（冻结）
            teacher_swin: Swin 教师模型（冻结）
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            optimizer: 优化器
            scheduler: 学习率调度器
            logger: 日志器
            use_amp: 是否使用混合精度训练
            gradient_accumulation_steps: 梯度累积步数
            save_dir: 保存目录
        """
        # 调用父类初始化
        super().__init__(
            config=config,
            model=student_model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=None,  # EKD 不使用传统的 criterion
            optimizer=optimizer,
            scheduler=scheduler,
            logger=logger,
            use_amp=use_amp,
            gradient_accumulation_steps=gradient_accumulation_steps,
            save_dir=save_dir,
            teacher_type='student',  # 使用 'student'，保存时会生成 student_*.pth
            **kwargs
        )
        
        # 教师模型（冻结）
        self.teacher_dino = teacher_dino
        self.teacher_swin = teacher_swin
        self._freeze_teachers()
        
        # EKD 损失函数
        # 注意：build_improved_ekd_loss 使用 *_weight 参数名，需要映射 config 的 lambda_* 参数
        self.ekd_loss_fn = build_improved_ekd_loss(
            edl_nll_weight=config.lambda_nll,
            logits_weight=config.lambda_logits,
            feature_weight=config.lambda_feature,
            evidence_weight=config.lambda_evidence,
            variance_weight=config.lambda_variance,
            uncertainty_weight=config.lambda_uncertainty,
            calibration_weight=config.lambda_calibration,
            use_learnable_temperature=True,
            init_logits_temperature=config.temperature,
            init_evidence_temperature=config.evidence_temperature,
            uncertainty_decomposition=True,
        )
    
    # 使用父类的 save_checkpoint 方法，无需重写
    
    # 使用父类的 _save_multiple_best_checkpoints 方法，无需重写
    
    def train(self):
        """运行完整的 EKD 训练流程（重写父类方法，添加多指标 checkpoint 保存）"""
        from ..utils.logger import LogStyles
        
        # ========== 训练开始日志（与 trainer.py 保持一致的格式） ==========
        width = LogStyles.HEADER_WIDTH
        
        self.logger.info("")
        self.logger.info(f"╔{'═' * (width - 2)}╗")
        self.logger.info(f"║  [bold {LogStyles.COLORS['primary']}]{LogStyles.ICONS['training']} EKD Training Started[/bold {LogStyles.COLORS['primary']}]" .center(width - 2) + "  ║")
        self.logger.info(f"╠{'═' * (width - 2)}╣")
        self.logger.info(f"║  [Model] ekd_distillation{'':16s} │  [Batch] {self.config.batch_size:3d} │  [Epochs] {self.config.num_epochs:3d} │  [Device] {self.config.device:6s}")
        self.logger.info(f"╚{'═' * (width - 2)}╝")
        self.logger.info("")
        
        # ========== 调用父类 train() 方法 ==========
        # 注意：父类的 train() 方法会调用 self.save_checkpoint()
        # 我们需要在 save_multiple_best=True 时调用 _save_multiple_best_checkpoints
        super().train()
    
    @torch.no_grad()
    def validate(self, epoch: int) -> Tuple[float, Dict[str, Any], Dict[str, float]]:
        """
        EKD 验证循环（学生模型验证，不需要教师模型）
        
        Args:
            epoch: 当前 epoch
        
        Returns:
            val_loss: 平均验证损失
            val_metrics: 验证指标
            val_loss_dict: 验证损失字典
        """
        self.model.eval()
        
        total_loss = 0.0
        total_loss_dict: Dict[str, float] = {}
        all_preds: List[torch.Tensor] = []
        all_labels: List[torch.Tensor] = []
        all_probs: List[torch.Tensor] = []
        
        # 验证进度条
        pbar = tqdm(
            enumerate(self.val_loader),
            total=len(self.val_loader),
            desc=f'{LogStyles.ICONS["validation"]} Validation' if hasattr(LogStyles, 'ICONS') else '✓ Validation',
            leave=False,
            bar_format='{desc}: {percentage:3.0f}%|{bar} {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}',
            ncols=120,
            colour='cyan'
        )
        
        # AMP 上下文（PyTorch 2.0+）
        if self.use_amp:
            amp_context = lambda: autocast(device_type='cuda')
        else:
            amp_context = nullcontext
        
        for batch_idx, batch_data in pbar:
            images, labels = parse_batch_data(batch_data, is_training=False, logger=self.logger)
            if images is None or labels is None:
                continue
            
            images = images.to(self.device, non_blocking=self.is_cuda)
            labels = labels.to(self.device, non_blocking=self.is_cuda)
            
            # 学生模型前向（验证模式）
            with amp_context():
                outputs = self.model(images)
            
            # 计算 NLL 损失
            student_alpha = outputs['evidence'] + 1.0
            nll_loss = self.ekd_loss_fn.compute_edl_nll_loss(student_alpha, labels)
            
            total_loss += nll_loss.item()
            total_loss_dict['nll_loss'] = total_loss_dict.get('nll_loss', 0.0) + nll_loss.item()
            
            # 获取预测和概率
            probs = outputs.get('probability', torch.softmax(outputs['logits'], dim=-1))
            preds = probs.argmax(dim=-1)
            
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_probs.append(probs[:, 1].cpu())
            
            # 更新进度条
            pbar.set_postfix({'loss': f'{total_loss / (batch_idx + 1):.4f}'}, refresh=True)
        
        # 合并所有批次结果
        all_preds = torch.cat(all_preds, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        all_probs = torch.cat(all_probs, dim=0)
        
        # 使用 metrics.py 中的 compute_metrics 计算完整指标
        from ..utils.metrics import compute_metrics
        
        metrics_result = compute_metrics(
            all_preds=all_preds.numpy(),
            all_labels=all_labels.numpy(),
            all_probs=all_probs.numpy(),  # 提供概率以计算更准确的 AUC 和 AP
        )
        
        # 计算平均损失
        num_batches = max(len(self.val_loader), 1)
        avg_loss = total_loss / num_batches
        avg_loss_dict = {k: v / num_batches for k, v in total_loss_dict.items()}
        
        # 构建验证指标字典（使用 compute_metrics 的结果，添加 loss）
        val_metrics = {
            'loss': avg_loss,
            **metrics_result  # 包含 accuracy, precision, recall, f1, auc, ap, ai_recall, 
                             # nature_recall, specificity, fpr, balanced_accuracy, mcc, kappa, tp, tn, fp, fn
        }
        
        return avg_loss, val_metrics, avg_loss_dict
    def _freeze_teachers(self):
        """冻结教师模型参数"""
        for param in self.teacher_dino.parameters():
            param.requires_grad = False
        for param in self.teacher_swin.parameters():
            param.requires_grad = False
        
        self.teacher_dino.eval()
        self.teacher_swin.eval()
        
        self.logger.info("[EKD] Teachers frozen (Dino + Swin)")
    
    def train_epoch(self, epoch: int, num_epochs: int) -> Tuple[float, Dict[str, float], Dict[str, float]]:
        """
        EKD 训练循环
        
        Args:
            epoch: 当前 epoch
            num_epochs: 总 epoch 数
        
        Returns:
            avg_loss: 平均损失
            metrics: 训练指标
            loss_dict: 损失字典
        """
        self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        
        # 收集训练指标（用于计算 accuracy, AUC, AP 等）
        all_preds: List[torch.Tensor] = []
        all_labels: List[torch.Tensor] = []
        all_probs: List[torch.Tensor] = []
        
        # 重置 PCGrad 缓冲区（如果启用）
        if hasattr(self, '_pcgrad_buffers'):
            self._pcgrad_buffers.clear()
        
        # 进度条
        pbar = tqdm(
            enumerate(self.train_loader),
            total=len(self.train_loader),
            desc=f'{LogStyles.ICONS["training"]} Epoch {epoch}/{num_epochs}' if hasattr(LogStyles, 'ICONS') else '🔥 EKD Epoch {epoch}/{num_epochs}',
            leave=False,
            bar_format='{desc}: {percentage:3.0f}%|{bar} {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}',
            ncols=120,
            colour='green'
        )
        
        for batch_idx, batch_data in pbar:
            images, labels = parse_batch_data(batch_data, is_training=True, logger=self.logger)
            if images is None or labels is None:
                continue
            
            images = images.to(self.device, non_blocking=self.is_cuda)
            labels = labels.to(self.device, non_blocking=self.is_cuda)
            
            # 1. 教师前向（冻结，不计算梯度）
            with torch.no_grad():
                teacher_outputs_dino = self.teacher_dino(images, return_features=True)
                teacher_outputs_swin = self.teacher_swin(images, return_features=True)
            
            # 2. 学生前向
            student_outputs = self.model(
                images,
                teacher_evidence_dino=teacher_outputs_dino.get('evidence'),
                teacher_evidence_swin=teacher_outputs_swin.get('evidence'),
            )
            
            # 3. 准备 EKD 损失输入
            student_evidence = student_outputs.get('evidence')
            teacher_evidence_dino = teacher_outputs_dino.get('evidence')
            teacher_evidence_swin = teacher_outputs_swin.get('evidence')
            
            # Evidence → Alpha 转换
            student_alpha = student_evidence + 1.0
            teacher_alpha_dino = teacher_evidence_dino + 1.0
            teacher_alpha_swin = teacher_evidence_swin + 1.0
            
            # 融合双教师 alpha
            teacher_alpha = (teacher_alpha_dino + teacher_alpha_swin) / 2.0
            
            # 融合双教师 logits 和 features
            teacher_logits_dino = teacher_outputs_dino.get('logits')
            teacher_logits_swin = teacher_outputs_swin.get('logits')
            teacher_logits = (teacher_logits_dino + teacher_logits_swin) / 2.0
            
            teacher_features_dino = teacher_outputs_dino.get('final_feature')
            teacher_features_swin = teacher_outputs_swin.get('final_feature')
            
            # 特征融合（维度相同时平均）
            if teacher_features_dino is not None and teacher_features_swin is not None:
                teacher_features = (teacher_features_dino + teacher_features_swin) / 2.0 if teacher_features_dino.shape == teacher_features_swin.shape else None
            else:
                teacher_features = None
            
            # 4. 计算 EKD 损失
            loss_dict = self.ekd_loss_fn(
                student_alpha=student_alpha,
                teacher_alpha=teacher_alpha,
                student_logits=student_outputs.get('logits'),
                teacher_evidence=teacher_logits,
                student_features=student_outputs.get('distill_features'),
                teacher_features=teacher_features,
                labels=labels,
            )
            
            # 5. 反向传播
            total_loss_batch = loss_dict['total_loss']
            
            if self.use_amp:
                # AMP 模式
                scaled_loss = self.scaler.scale(total_loss_batch / self.gradient_accumulation_steps)
                scaled_loss.backward()
                
                # 梯度累积步骤结束时更新参数
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config.max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    if self.scheduler is not None:
                        self.scheduler.step()
            else:
                # 普通模式
                normalized_loss = total_loss_batch / self.gradient_accumulation_steps
                normalized_loss.backward()
                
                # 梯度累积步骤结束时更新参数
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config.max_grad_norm)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    if self.scheduler is not None:
                        self.scheduler.step()
            
            # 6. 统计
            total_loss += total_loss_batch.item()
            num_batches += 1
            
            # 7. 收集预测结果（用于计算训练指标）
            with torch.no_grad():
                # 获取概率和预测
                probs = student_outputs.get('probability', torch.softmax(student_outputs['logits'], dim=-1))
                preds = probs.argmax(dim=-1)
                
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())
                all_probs.append(probs[:, 1].cpu())
            
            # 更新进度条（显示 total, var, nll）
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                current_avg_loss = total_loss / num_batches
                pbar.set_postfix({
                    'total': f'{current_avg_loss:.4f}',
                    'var': f'{loss_dict.get("variance_loss", 0.0):.3f}',
                    'nll': f'{loss_dict.get("edl_nll_loss", 0.0):.3f}',
                }, refresh=True)
        
        # 计算平均损失
        avg_loss = total_loss / max(num_batches, 1)
        
        # 计算训练集分类指标
        if len(all_preds) > 0:
            all_preds = torch.cat(all_preds, dim=0)
            all_labels = torch.cat(all_labels, dim=0)
            all_probs = torch.cat(all_probs, dim=0)
            
            # 使用 metrics.py 中的 compute_metrics 计算完整指标
            from ..utils.metrics import compute_metrics
            
            train_metrics_result = compute_metrics(
                all_preds=all_preds.numpy(),
                all_labels=all_labels.numpy(),
                all_probs=all_probs.numpy(),
            )
        else:
            train_metrics_result = {
                'accuracy': 0.0,
                'auc': 0.0,
                'ap': 0.0,
                'ai_recall': 0.0,
            }
        
        # 训练指标（包含 EKD 7 个损失分量 + 分类指标）
        metrics = {
            'loss': avg_loss,
            'nll_loss': loss_dict.get('edl_nll_loss', 0.0),  # EDL NLL 损失
            'evidence_loss': loss_dict.get('expected_loss', 0.0),  # 证据蒸馏（一阶矩）
            'variance_loss': loss_dict.get('variance_loss', 0.0),  # 方差蒸馏（二阶矩）
            'uncertainty_loss': loss_dict.get('uncertainty_loss', 0.0),  # 不确定性蒸馏
            'logits_loss': loss_dict.get('logits_loss', 0.0),  # Logits 蒸馏
            'feature_loss': loss_dict.get('feature_loss', 0.0),  # 特征蒸馏
            'calibration_loss': loss_dict.get('calibration_loss', 0.0),  # 校准正则化
            # 分类指标（从计算结果中获取）
            'accuracy': train_metrics_result.get('accuracy', 0.0),
            'auc': train_metrics_result.get('auc', 0.0),
            'ap': train_metrics_result.get('ap', 0.0),
            'ai_recall': train_metrics_result.get('ai_recall', 0.0),
        }
        
        # 返回所有损失分量，这样 epoch 总结时会显示所有分量
        loss_dict_return = {
            'total_loss': avg_loss,
            'nll_loss': loss_dict.get('edl_nll_loss', 0.0),
            'evidence_loss': loss_dict.get('expected_loss', 0.0),
            'variance_loss': loss_dict.get('variance_loss', 0.0),
            'uncertainty_loss': loss_dict.get('uncertainty_loss', 0.0),
            'logits_loss': loss_dict.get('logits_loss', 0.0),
            'feature_loss': loss_dict.get('feature_loss', 0.0),
            'calibration_loss': loss_dict.get('calibration_loss', 0.0),
        }
        
        return avg_loss, metrics, loss_dict_return


def build_ekd_trainer(
    config: EKDDistillationConfig,
    student_model: nn.Module,
    teacher_dino: DinoTeacher,
    teacher_swin: SwinTeacher,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    logger: Optional[logging.Logger] = None,
    use_amp: bool = True,
    save_dir: Optional[str] = None,
) -> EKDDistillationTrainer:
    """
    构建 EKD 蒸馏训练器
    
    Args:
        config: EKD 配置
        student_model: 学生模型
        teacher_dino: Dino 教师
        teacher_swin: Swin 教师
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        optimizer: 优化器
        scheduler: 学习率调度器
        logger: 日志器
        use_amp: 是否使用混合精度
        save_dir: 保存目录
    
    Returns:
        EKDDistillationTrainer
    """
    trainer = EKDDistillationTrainer(
        config=config,
        student_model=student_model,
        teacher_dino=teacher_dino,
        teacher_swin=teacher_swin,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        logger=logger,
        use_amp=use_amp,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        save_dir=save_dir,
    )
    
    return trainer
