"""
Trainer class for DeepFake Detection Teacher Models

支持 Dino + Swin 双教师模型训练
支持的功能：域适应，AMP, 梯度累积，早停，PCGrad 梯度投影
"""
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Optional, Dict, Any, Tuple
import time
import csv

# PyTorch 版本检测
IS_TORCH_2_PLUS = torch.__version__ >= '2.0.0'

# 根据版本导入正确的 autocast 和 GradScaler
try:
    if IS_TORCH_2_PLUS:
        from torch.amp import autocast, GradScaler  # PyTorch 2.x
    else:
        from torch.cuda.amp import autocast, GradScaler  # PyTorch 1.x
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False

from .config import TrainingConfig
from ..utils.metrics import compute_metrics
from ..utils.logger import LoggerMixin, LogFormatter, format_epoch_summary, LogStyles
from ..utils.patience import EarlyStopping
from ..utils.data_utils import (
    parse_batch_data,
    compute_batch_metrics,
    autocast_context
)
from ..utils.training_utils import get_gpu_memory_usage

# 向后兼容的常量定义
RICH_AVAILABLE = True  # 现在使用 logger.py 的 RichHandler
ICONS = LogStyles.ICONS  # 使用统一的图标系统


def compute_loss_and_dict(
    criterion: nn.Module,
    outputs: Any,
    labels: torch.Tensor,
    config: TrainingConfig
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    计算损失和损失字典
    
    Args:
        criterion: 损失函数
        outputs: 模型输出（可以是 tensor、tuple 或字典）
        labels: 标签
        config: 配置
        
    Returns:
        loss, loss_dict: 总损失和损失字典
    """
    # 统一转换为字典格式
    if isinstance(outputs, (tuple, list)):
        outputs = {'logits': outputs[0]}
        if len(outputs) >= 2:
            outputs['final_feature'] = outputs[1]
    elif not isinstance(outputs, dict):
        outputs = {'logits': outputs}
    
    # 从模型输出中提取 logits 和特征
    logits = outputs.get('logits', None)
    # 🔧 关键修复：优先使用 projection_feature（已 L2 归一化，专门用于对比学习）
    # 投影头特征经过专门设计：3072 → 256 + L2 归一化 + 梯度解耦
    # 兼容多种特征键名：projection_feature > fused_features > final_feature > classifier_feature
    features = outputs.get('projection_feature', 
                          outputs.get('fused_features',
                          outputs.get('final_feature', 
                          outputs.get('classifier_feature', None))))
    
    # 检查是否有 logits
    if logits is None:
        raise RuntimeError("损失计算失败：必须提供 logits (通过 model_output 或直接传递)")
    
    # 确保 labels 是 2 维的 [B, 1]
    if labels.dim() == 1:
        labels = labels.unsqueeze(1)
    
    # 首先尝试标准调用方式（适用于 GeneralTeacherLoss 等自定义损失函数）
    try:
        result = criterion(model_output=outputs, labels=labels, features=features)
        if isinstance(result, (tuple, list)) and len(result) == 2:
            return result[0], result[1]
        else:
            return result, {}
    except TypeError:
        # 如果失败，尝试使用 logits 调用（适用于标准损失函数如 CrossEntropyLoss）
        try:
            result = criterion(logits, labels)
            if isinstance(result, (tuple, list)) and len(result) == 2:
                return result[0], result[1]
            else:
                return result, {}
        except Exception as e:
            raise RuntimeError(f"损失计算失败：{e}")


class Trainer(LoggerMixin):
    """
    Trainer class for training DeepFake detection teacher models.
    
    支持的功能：
    - 教师模型：Dino + Swin
    - AMP（自动混合精度）
    - 梯度累积
    - 早停
    - 美化的日志输出
    """
    
    def __init__(
        self,
        config: TrainingConfig,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        logger: Optional[Any] = None,
        use_amp: bool = True,
        gradient_accumulation_steps: int = 1,
        early_stopping_config: Optional[Dict] = None,
        save_dir: Optional[str] = None,
        teacher_type: str = 'dino',
        use_pcgrad: bool = True,
        pcgrad_eps: float = 1e-8,
    ):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.teacher_type = teacher_type
        
        if logger:
            self.logger = logger
        else:
            self.setup_logger('Trainer', log_file=None)
        
        self.device = torch.device(config.device if config.device else 'cuda' if torch.cuda.is_available() else 'cpu')
        self.is_cuda = 'cuda' in str(self.device)
        
        self.use_amp = use_amp and self.is_cuda
        if self.use_amp:
            self.scaler = GradScaler()
            self.logger.info("[AMP] Enabled")
        else:
            self.scaler = None
        
        self.gradient_accumulation_steps = gradient_accumulation_steps
        if self.gradient_accumulation_steps > 1:
            self.logger.info(f"[GradAccum] Steps={self.gradient_accumulation_steps}, EffBatch={config.batch_size * self.gradient_accumulation_steps}")
        
        # PCGrad 配置
        self.use_pcgrad = use_pcgrad
        self.pcgrad_eps = pcgrad_eps
        # 初始化 PCGrad 缓冲区
        self._pcgrad_buffers = {}
        if self.use_pcgrad:
            self.logger.info(f"[PCGrad] Enabled (eps={self.pcgrad_eps})")
            self.logger.info(f"[PCGrad] Compatible with gradient accumulation (accum_steps={self.gradient_accumulation_steps})")
        else:
            self.logger.info("[PCGrad] Disabled")
        
        self.save_dir = save_dir if save_dir else (config.get_save_dir() if hasattr(config, 'get_save_dir') else 'checkpoints')
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 自动从 config 读取早停配置
        if early_stopping_config is None and hasattr(config, 'use_early_stopping') and config.use_early_stopping:
            early_stopping_config = {
                'patience': getattr(config, 'early_stopping_patience', 5),
                'min_delta': getattr(config, 'early_stopping_min_delta', 0.001),
                'min_epochs': getattr(config, 'early_stopping_min_epochs', 5),
            }
        
        self.best_val_acc = 0.0
        self.best_val_auc = 0.0
        self.best_val_f1 = 0.0
        self.best_val_specificity = 0.0
        self.best_val_balanced_acc = 0.0
        # 🔧 修复：直接访问配置属性，如果不存在则默认为 False
        self.save_multiple_best = getattr(self.config, 'save_multiple_best', False) if hasattr(self.config, '__dict__') else False
        
        # 🔍 调试：打印配置信息
        self.logger.info(f"[SaveMultipleBest] Config type: {type(self.config).__name__}")
        self.logger.info(f"[SaveMultipleBest] save_multiple_best = {self.save_multiple_best}")
        if self.save_multiple_best:
            self.logger.info(f"[SaveMultipleBest] ✅ Enabled - Will save multiple best models (Balanced Acc, AUC, F1, Specificity)")
        else:
            self.logger.info(f"[SaveMultipleBest] ❌ Disabled - Will only save best_balanced_acc.pth")
        self.train_history = []
        
        if early_stopping_config:
            self.early_stopping = EarlyStopping(
                patience=early_stopping_config.get('patience', 5),
                min_delta=early_stopping_config.get('min_delta', 0.001),
                verbose=False,
                min_epochs=early_stopping_config.get('min_epochs', 5),
                # Pareto 前沿配置
                monitor_metrics=['auc', 'f1', 'balanced_acc', 'val_loss'],
                use_pareto_frontier=True,
                # 综合评分配置
                use_composite_score=True,
                metric_weights={
                    'auc': 0.35,
                    'f1': 0.30,
                    'balanced_acc': 0.25,
                    'val_loss': 0.10,
                },
                # 趋势预测配置
                use_trend_prediction=True,
                trend_window=3,
                # 自适应阈值配置
                use_adaptive_threshold=True,
                threshold_decay=0.98,
            )
        else:
            self.early_stopping = None
        
        # 数据集混合配置（用于缓解类别不平衡）
        self.use_coco_domain_adaptation = getattr(config, 'use_coco_domain_adaptation', False)
        if self.use_coco_domain_adaptation:
            self.logger.info(f"[Dataset Mix] Enabled: Mixing COCO2017 + MS COCOAI for class balance")
    
    def train_epoch(self, epoch: int, num_epochs: int) -> Tuple[float, Dict[str, float], Dict[str, float]]:
        """
        训练一个 epoch（使用通用工具函数）
        
        Args:
            epoch: 当前 epoch
            num_epochs: 总 epoch 数
            
        Returns:
            avg_loss, train_metrics, avg_loss_dict
        """
        self.model.train()
        
        total_loss = 0
        total_loss_dict = {}
        all_preds = []
        all_labels = []
        all_probs = []  # 🔧 添加：用于计算 AUC
        
        # 优化 tqdm 进度条显示（包含 loss 信息）
        pbar = tqdm(enumerate(self.train_loader), total=len(self.train_loader),
                    desc=f'{ICONS["training"]} Epoch {epoch}/{num_epochs}' if RICH_AVAILABLE else f'Epoch {epoch}/{num_epochs}',
                    leave=False,
                    bar_format='{desc}: {percentage:3.0f}%|{bar} {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}',
                    ncols=120,
                    colour='green')
        
        # 每个 epoch 开始时清零梯度
        self.optimizer.zero_grad()
        
        # 🔧 GPU 显存监控：记录训练过程中的峰值显存
        max_gpu_memory = 0
        gpu_monitoring_interval = getattr(self.config, 'gpu_monitoring_interval', 50)  # 每 N 个 batch 检测一次
        
        for batch_idx, batch_data in pbar:
            images, labels = parse_batch_data(batch_data, is_training=True)
            if images is None or labels is None:
                continue
            
            images = images.to(self.device, non_blocking=self.is_cuda)
            labels = labels.to(self.device, non_blocking=self.is_cuda)
            
            # 🔧 方案 1：实现真正的 PCGrad 梯度投影（支持梯度累积）
            # 检查是否启用 PCGrad
            use_pcgrad = getattr(self.config, 'use_pcgrad', False)
            
            if use_pcgrad and hasattr(self.criterion, 'compute_separate_losses'):
                # PCGrad 模式：分别计算两个损失的梯度，然后投影（支持梯度累积）
                if self.use_amp:
                    with autocast_context(device_type='cuda' if IS_TORCH_2_PLUS else None):
                        outputs = self.model(images, return_features=False)
                        loss_main, loss_contrastive, loss_dict = self.criterion.compute_separate_losses(
                            model_output=outputs, labels=labels, features=outputs.get('final_feature')
                        )
                else:
                    outputs = self.model(images, return_features=False)
                    loss_main, loss_contrastive, loss_dict = self.criterion.compute_separate_losses(
                        model_output=outputs, labels=labels, features=outputs.get('final_feature')
                    )
                
                # 共享的 PCGrad 步骤（AMP/非AMP 统一路径）
                self._pcgrad_step(loss_main, loss_contrastive, loss_dict, batch_idx)
                loss = loss_main + loss_contrastive
                loss_dict['total_loss'] = loss.detach()
            else:
                # 标准模式：直接相加 backward（原有逻辑）
                if self.use_amp:
                    with autocast_context(device_type='cuda' if IS_TORCH_2_PLUS else None):
                        outputs = self.model(images, return_features=False)
                        loss, loss_dict = compute_loss_and_dict(self.criterion, outputs, labels, self.config)
                        # 损失除以梯度累积步数，确保梯度缩放正确
                        scaled_loss = loss / self.gradient_accumulation_steps
                    self.scaler.scale(scaled_loss).backward()
                else:
                    outputs = self.model(images, return_features=False)
                    loss, loss_dict = compute_loss_and_dict(self.criterion, outputs, labels, self.config)
                    # 损失除以梯度累积步数，确保梯度缩放正确
                    scaled_loss = loss / self.gradient_accumulation_steps
                    scaled_loss.backward()
                
                # 梯度累积和更新
                if (batch_idx + 1) % self.gradient_accumulation_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                    # 🔧 关键修复：添加梯度裁剪，防止梯度爆炸
                    # 同时裁剪 model 和 criterion 的梯度（当 criterion 有可学习参数时）
                    if self.use_amp:
                        self.scaler.unscale_(self.optimizer)
                        # 裁剪 model 的梯度
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config.max_grad_norm)
                        # 裁剪 criterion 的梯度（如果有可学习参数）
                        if self.criterion is not None and len(list(self.criterion.parameters())) > 0:
                            torch.nn.utils.clip_grad_norm_(self.criterion.parameters(), max_norm=self.config.max_grad_norm)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        # 裁剪 model 的梯度
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config.max_grad_norm)
                        # 裁剪 criterion 的梯度（如果有可学习参数）
                        if self.criterion is not None and len(list(self.criterion.parameters())) > 0:
                            torch.nn.utils.clip_grad_norm_(self.criterion.parameters(), max_norm=self.config.max_grad_norm)
                        self.optimizer.step()
                    
                    # 🔧 修复：在每个梯度更新后调用 scheduler.step()（按 step 退火）
                    if self.scheduler:
                        self.scheduler.step()
                    
                    self.optimizer.zero_grad()
            
            # 记录损失（记录原始 loss，不是缩放后的）
            total_loss += loss.item()
            for key, value in loss_dict.items():
                if key not in total_loss_dict:
                    total_loss_dict[key] = 0
                total_loss_dict[key] += value
            
            # 获取预测结果（优化：累积在 GPU 上，最后统一转 CPU）
            _, probs_ai, preds = compute_batch_metrics(outputs, labels)
            all_preds.append(preds.cpu())  # 转移到 CPU
            all_labels.append(labels.cpu())  # 转移到 CPU
            all_probs.append(probs_ai.cpu())  # 转移到 CPU
            
            # 🔧 GPU 显存监控：定期检测并记录峰值
            if torch.cuda.is_available() and (batch_idx + 1) % gpu_monitoring_interval == 0:
                gpu_mem = get_gpu_memory_usage()
                max_gpu_memory = max(max_gpu_memory, gpu_mem['used'])
                # 可选：在 batch 级别记录显存（调试用）
                # logger.info(f"[GPU Memory] Batch {batch_idx+1}: {gpu_mem['used']:.0f}MB (max: {max_gpu_memory:.0f}MB)")
            
            # 更新进度条（显示当前 loss 和平均 loss）
            avg_loss_so_far = total_loss / (batch_idx + 1)
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg': f'{avg_loss_so_far:.4f}'
            }, refresh=True)
            
        
        # 统一转换到 CPU（优化：减少 GPU-CPU 同步）
        all_preds_cpu = torch.cat(all_preds).cpu().numpy()
        all_labels_cpu = torch.cat(all_labels).cpu().numpy()
        all_probs_cpu = torch.cat(all_probs).cpu().numpy()
        
        train_metrics = compute_metrics(all_preds_cpu, all_labels_cpu, all_probs=all_probs_cpu)
        avg_loss = total_loss / len(self.train_loader)
        
        # 将 loss 添加到 metrics 字典中
        train_metrics['loss'] = avg_loss
        
        avg_loss_dict = {}
        for key, value in total_loss_dict.items():
            avg_loss_dict[key] = value / len(self.train_loader)
        
        # 🔧 返回训练过程中的峰值 GPU 显存
        if torch.cuda.is_available() and max_gpu_memory > 0:
            # 确保最后一次检测
            final_gpu_mem = get_gpu_memory_usage()
            max_gpu_memory = max(max_gpu_memory, final_gpu_mem['used'])
            train_metrics['peak_gpu_memory'] = max_gpu_memory
        
        return avg_loss, train_metrics, avg_loss_dict
    
    def validate(self, epoch: int) -> Tuple[float, Dict[str, Any], Dict[str, float]]:
        """
        验证（使用通用工具函数 + 自动阈值搜索）
        
        Args:
            epoch: 当前 epoch
            
        Returns:
            val_loss, val_metrics, val_loss_dict
        """
        from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
        import numpy as np
        
        self.model.eval()
        
        total_loss = 0
        total_loss_dict = {}
        all_preds = []
        all_labels = []
        all_probs = []  # 🔧 添加：用于计算 AUC 和阈值搜索
        
        # 美化的验证进度条（包含 loss 信息）
        pbar = tqdm(enumerate(self.val_loader), total=len(self.val_loader),
                    desc=f'{ICONS["validation"]} Validation' if RICH_AVAILABLE else 'Validation',
                    leave=False,
                    bar_format='{desc}: {percentage:3.0f}%|{bar} {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}',
                    ncols=120,
                    colour='cyan')
        
        with torch.no_grad():
            for batch_idx, batch_data in pbar:
                images, labels = parse_batch_data(batch_data, is_training=False)
                if images is None or labels is None:
                    continue
                
                images = images.to(self.device, non_blocking=self.is_cuda)
                labels = labels.to(self.device, non_blocking=self.is_cuda)
                
                if self.use_amp:
                    with autocast_context(device_type='cuda' if IS_TORCH_2_PLUS else None):
                        # 🔧 验证集也需要提取特征以计算对比损失
                        outputs = self.model(images, return_features=True)
                        loss, loss_dict = compute_loss_and_dict(self.criterion, outputs, labels, self.config)
                else:
                    # 🔧 验证集也需要提取特征以计算对比损失
                    outputs = self.model(images, return_features=True)
                    loss, loss_dict = compute_loss_and_dict(self.criterion, outputs, labels, self.config)
                
                total_loss += loss.item()
                
                for key, value in loss_dict.items():
                    if key not in total_loss_dict:
                        total_loss_dict[key] = 0
                    total_loss_dict[key] += value
                
                _, probs_ai, preds = compute_batch_metrics(outputs, labels)
                all_preds.append(preds.cpu())  # 转移到 CPU
                all_labels.append(labels.cpu())  # 转移到 CPU
                all_probs.append(probs_ai.cpu())  # 转移到 CPU
                
                # 美化的进度条 postfix 显示
                avg_val_loss_so_far = total_loss / (batch_idx + 1)
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'avg': f'{avg_val_loss_so_far:.4f}'
                }, refresh=True)
                
        
        # ========== 自动阈值搜索 ==========
        # 使用 torch.cat 合并所有 batch 的张量，然后转换为 numpy
        all_preds = torch.cat(all_preds, dim=0).numpy()
        all_labels = torch.cat(all_labels, dim=0).numpy()
        all_probs = torch.cat(all_probs, dim=0).numpy()
        
        # 确保都是 1 维的（sklearn metrics 要求）
        if all_labels.ndim > 1:
            all_labels = all_labels.squeeze()
        if all_probs.ndim > 1:
            all_probs = all_probs.squeeze()
        
        # 检查是否启用阈值搜索
        use_threshold_search = getattr(self.config, 'use_threshold_search', True)
        
        if use_threshold_search:
            # 从工具模块导入阈值搜索函数
            from src.tools.threshold_search import search_optimal_threshold, log_threshold_search
            
            # 获取搜索范围（支持配置）
            search_range = getattr(self.config, 'threshold_search_range', (0.2, 0.8))
            search_step = getattr(self.config, 'threshold_search_step', 0.05)
            
            # 执行阈值搜索
            best_threshold, search_results = search_optimal_threshold(
                all_probs=all_probs,
                all_labels=all_labels,
                search_range=search_range,
                search_step=search_step,
                optimize_metric='f1'  # 使用 F1 Score 作为优化目标
            )
            
            # 记录阈值搜索结果
            log_threshold_search(self.logger, search_results, epoch=epoch)
            
            # 提取最佳阈值信息
            best_f1 = search_results['best_f1']
            best_acc = search_results['best_acc']
        else:
            # 不执行阈值搜索，使用默认阈值
            best_threshold = 0.5
            best_f1 = f1_score(all_labels, (all_probs >= 0.5).astype(int))
            best_acc = accuracy_score(all_labels, (all_probs >= 0.5).astype(int))
            self.logger.info(f"⏭️  Threshold search disabled (using default threshold 0.5)")
        
        # 使用 compute_metrics 计算完整指标（all_preds, all_labels, all_probs 已经在上面转换为 numpy）
        val_metrics = compute_metrics(all_preds, all_labels, all_probs=all_probs)
        avg_loss = total_loss / len(self.val_loader)
        
        # 将 loss 添加到 metrics 字典中
        val_metrics['loss'] = avg_loss
        
        # 添加最佳阈值信息到 val_metrics
        val_metrics['best_threshold'] = best_threshold
        val_metrics['best_threshold_f1'] = best_f1
        val_metrics['best_threshold_acc'] = best_acc
        
        avg_loss_dict = {}
        for key, value in total_loss_dict.items():
            avg_loss_dict[key] = value / len(self.val_loader)
        
        return avg_loss, val_metrics, avg_loss_dict

    
    def save_checkpoint(self, epoch: int, val_metrics: Dict[str, float], is_best: bool = False, is_final: bool = False):
        """Save model checkpoint
        
        Args:
            epoch: 当前 epoch
            val_metrics: 验证指标
            is_best: 是否是最优模型（Balanced Accuracy）
            is_final: 是否是最终模型
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'val_metrics': val_metrics,
            'config': self.config,
            'train_history': self.train_history,
        }
        
        # 确定模型类型前缀（student 或 teacher）
        model_prefix = f'{self.teacher_type}_teacher' if 'teacher' in self.teacher_type.lower() else self.teacher_type
        
        # 🔧 添加：保存 latest.pth（每个 epoch 都更新）
        latest_path = os.path.join(self.save_dir, f'{model_prefix}_latest.pth')
        torch.save(checkpoint, latest_path)
        
        if is_best:
            best_path = os.path.join(self.save_dir, f'{model_prefix}_best_balanced_acc.pth')
            torch.save(checkpoint, best_path)
            self.logger.info(f"★ Best Balanced Acc model saved (Balanced Acc={val_metrics.get('balanced_accuracy', 0):.4f})")
        
        if is_final:
            final_path = os.path.join(self.save_dir, f'{model_prefix}_final.pth')
            torch.save(checkpoint, final_path)
            self.logger.info(f"Final model saved at epoch {epoch}")
        
        if epoch % getattr(self.config, 'save_freq', 5) == 0:
            checkpoint_path = os.path.join(self.save_dir, f'{model_prefix}_epoch_{epoch}.pth')
            torch.save(checkpoint, checkpoint_path)
    
    def print_epoch_summary(self, epoch, total_epochs, train_metrics, train_loss_dict, val_metrics, val_loss_dict, elapsed_time, lrs):
        """
        打印 epoch 总结（增强版 - 使用统一的日志格式化工具）
        
        Args:
            epoch: 当前 epoch
            total_epochs: 总 epoch 数
            train_metrics: 训练指标
            train_loss_dict: 训练损失分解字典
            val_metrics: 验证指标
            val_loss_dict: 验证损失分解字典
            elapsed_time: 耗时（秒）
            lrs: 学习率列表（支持分层学习率）
        """
        # 使用统一的日志格式化函数
        formatted_summary = format_epoch_summary(
            epoch=epoch,
            total_epochs=total_epochs,
            elapsed_time=elapsed_time,
            lrs=lrs,  # 传递所有学习率
            train_loss=train_metrics.get('loss', 0),
            train_loss_dict=train_loss_dict,
            train_metrics=train_metrics,
            val_loss=val_metrics.get('loss', 0),
            val_loss_dict=val_loss_dict,
            val_metrics=val_metrics,
            config=self.config,
            model=self.model  # 🔧 传递模型对象（用于获取温度参数）
        )
        
        # 输出格式化后的日志
        for line in formatted_summary.split('\n'):
            self.logger.info(line)
    
    def _save_best_checkpoint(self, epoch, val_metrics, metric_key, display_name):
        """保存单个指标的最优 checkpoint。
        
        Args:
            epoch: 当前 epoch
            val_metrics: 验证指标字典
            metric_key: val_metrics 中的键 (如 'balanced_accuracy', 'auc', 'f1', 'specificity')
            display_name: 日志中显示的名称
        """
        value = val_metrics.get(metric_key, 0)
        # balanced_accuracy 在属性名中缩写为 balanced_acc
        attr_key = metric_key.replace('balanced_accuracy', 'balanced_acc')
        best_attr = f'best_val_{attr_key}'
        
        if value > getattr(self, best_attr):
            setattr(self, best_attr, value)
            path = os.path.join(
                self.save_dir,
                f'{self.teacher_type}_teacher_best_{attr_key}.pth'
            )
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                'val_metrics': val_metrics,
                'config': self.config,
                'train_history': self.train_history,
            }
            torch.save(checkpoint, path)
            self.logger.info(f"★ Best {display_name} model saved ({display_name}={value:.4f})")

    def _pcgrad_step(self, loss_main, loss_contrastive, loss_dict, batch_idx):
        """PCGrad multi-task gradient projection step with accumulation.

        Saves gradients from main and contrastive losses separately,
        accumulates them across gradient accumulation steps, then applies
        PCGrad projection to resolve gradient conflicts before stepping.

        This is shared between AMP and non-AMP code paths to eliminate
        ~60 lines of duplicated code.

        Args:
            loss_main: Scalar main task loss (before accumulation scaling)
            loss_contrastive: Scalar contrastive loss
            loss_dict: Mutable dict updated with separated loss values
            batch_idx: Current batch index (for accumulation boundary check)
        """
        # Scale losses for gradient accumulation
        loss_main_scaled = loss_main / self.gradient_accumulation_steps
        loss_contrastive_scaled = loss_contrastive / self.gradient_accumulation_steps

        # --- Step 1: Backward main loss, save gradients ---
        loss_main_scaled.backward(retain_graph=True)

        grad_main = {}
        for param in self.model.parameters():
            if param.grad is not None:
                param_id = id(param)
                if param_id not in self._pcgrad_buffers.get('main', {}):
                    self._pcgrad_buffers.setdefault('main', {})[param_id] = (
                        torch.zeros_like(param.grad))
                self._pcgrad_buffers['main'][param_id] += param.grad.clone()
                grad_main[param_id] = self._pcgrad_buffers['main'][param_id]

        # --- Step 2: Zero grad, backward contrastive loss, save gradients ---
        self.optimizer.zero_grad()

        loss_contrastive_scaled.backward()

        grad_contrastive = {}
        for param in self.model.parameters():
            if param.grad is not None:
                param_id = id(param)
                if param_id not in self._pcgrad_buffers.get('contrastive', {}):
                    self._pcgrad_buffers.setdefault('contrastive', {})[param_id] = (
                        torch.zeros_like(param.grad))
                self._pcgrad_buffers['contrastive'][param_id] += param.grad.clone()
                grad_contrastive[param_id] = self._pcgrad_buffers['contrastive'][param_id]

        # --- Step 3: Zero grad, apply PCGrad on accumulation boundary ---
        self.optimizer.zero_grad()

        if (batch_idx + 1) % self.gradient_accumulation_steps == 0 or \
           (batch_idx + 1) == len(self.train_loader):
            from src.utils.pcgrad import pcgrad_project

            for param in self.model.parameters():
                param_id = id(param)
                if param_id in grad_main and param_id in grad_contrastive:
                    merged_grad = pcgrad_project(
                        grad_main[param_id],
                        grad_contrastive[param_id],
                        eps=getattr(self.config, 'pcgrad_eps', 1e-8))
                    param.grad = merged_grad
                elif param_id in grad_main:
                    param.grad = grad_main[param_id]
                elif param_id in grad_contrastive:
                    param.grad = grad_contrastive[param_id]

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=self.config.max_grad_norm)
            self.optimizer.step()
            self._pcgrad_buffers.clear()

    def train(self):
        """Run the complete training loop"""
        from ..utils.logger import LogStyles
        
        # ========== 训练开始日志（增强版） ==========
        width = LogStyles.HEADER_WIDTH
        
        self.logger.info("")
        self.logger.info(f"╔{'═' * (width - 2)}╗")
        self.logger.info(f"║  [bold {LogStyles.COLORS['primary']}]{LogStyles.ICONS['training']} Training Started[/bold {LogStyles.COLORS['primary']}]" .center(width - 2) + "  ║")
        self.logger.info(f"╠{'═' * (width - 2)}╣")
        self.logger.info(f"║  [Model] {self.teacher_type:20s} │  [Batch] {self.config.batch_size:3d} │  [Epochs] {self.config.num_epochs:3d} │  [Device] {self.config.device:6s}")
        self.logger.info(f"╚{'═' * (width - 2)}╝")
        self.logger.info("")
        
        start_time = time.time()
        
        try:
            for epoch in range(1, self.config.num_epochs + 1):
                epoch_start_time = time.time()
                
                # 更新混合数据集的 epoch 索引（用于重新采样 COCO2017）
                if self.use_coco_domain_adaptation and hasattr(self.train_loader.dataset, 'update_epoch'):
                    self.train_loader.dataset.update_epoch(epoch)
                    self.logger.info(f"[Epoch {epoch}] Dataset updated: {len(self.train_loader.dataset):,} samples")
                
                # 修复：正确解包 train_epoch 的 3 个返回值
                _, train_metrics, train_loss_dict = self.train_epoch(epoch, self.config.num_epochs)
                
                # 修复：正确解包 validate 的 3 个返回值
                _, val_metrics, val_loss_dict = self.validate(epoch)
                
                epoch_elapsed = time.time() - epoch_start_time
                
                # 🔧 修复：scheduler.step() 已经在每个 batch 后调用，这里只获取学习率用于日志
                # 获取所有参数组的学习率（当前 step 的值）
                lrs = self.scheduler.get_last_lr() if self.scheduler else [self.config.learning_rate]
                
                self.print_epoch_summary(
                    epoch=epoch,
                    total_epochs=self.config.num_epochs,
                    train_metrics=train_metrics,
                    train_loss_dict=train_loss_dict,
                    val_metrics=val_metrics,
                    val_loss_dict=val_loss_dict,
                    elapsed_time=epoch_elapsed,
                    lrs=lrs  # 传递所有学习率
                )
                
                self.train_history.append({
                    'epoch': epoch,
                    'train_loss': train_metrics.get('loss', 0),
                    'train_acc': train_metrics.get('accuracy', 0),
                    'train_auc': train_metrics.get('auc', 0),
                    'val_loss': val_metrics.get('loss', 0),
                    'val_acc': val_metrics.get('accuracy', 0),
                    'val_auc': val_metrics.get('auc', 0),
                    'val_f1': val_metrics.get('f1', 0),
                    'val_f1_macro': val_metrics.get('f1_macro', 0),
                    'val_balanced_acc': val_metrics.get('balanced_accuracy', 0),
                })
                
                # 每个 epoch 都保存 latest checkpoint
                self.save_checkpoint(epoch, val_metrics, is_best=False, is_final=False)
                
                # 保存多个最优模型
                if self.save_multiple_best:
                    self._save_best_checkpoint(epoch, val_metrics, 'balanced_accuracy', 'Balanced Acc')
                    self._save_best_checkpoint(epoch, val_metrics, 'auc', 'AUC')
                    self._save_best_checkpoint(epoch, val_metrics, 'f1', 'F1')
                    self._save_best_checkpoint(epoch, val_metrics, 'specificity', 'Specificity')
                else:
                    # 保存 Balanced Accuracy 最优
                    is_best = val_metrics.get('balanced_accuracy', 0) > self.best_val_balanced_acc
                    if is_best:
                        self.best_val_balanced_acc = val_metrics['balanced_accuracy']
                        self.save_checkpoint(epoch, val_metrics, is_best=True)
                    
                    # 单独保存 AUC 最优（始终保留）
                    self._save_best_checkpoint(epoch, val_metrics, 'auc', 'AUC')
                
                if self.early_stopping:
                    # 🔧 使用 Pareto 多目标早停
                    # 构建指标字典
                    early_stop_metrics = {
                        'auc': val_metrics.get('auc', 0.0),
                        'f1': val_metrics.get('f1', 0.0),
                        'balanced_acc': val_metrics.get('balanced_accuracy', 0.0),
                        'val_loss': val_metrics.get('loss', 1.0),
                    }
                    
                    should_stop, should_save = self.early_stopping(
                        metrics=early_stop_metrics,
                        epoch=epoch,
                        check_only=False
                    )
                    
                    if should_save:
                        self.logger.info(f"[EarlyStop] ✅ Pareto optimal model saved (Epoch {epoch})")
                    
                    if should_stop:
                        self.logger.info(f"[EarlyStop] 🔴 Early stopping triggered at epoch {epoch}")
                        self.logger.info(f"  Best epoch: {self.early_stopping.get_best_epoch()}")
                        self.logger.info(f"  Best score: {self.early_stopping.get_best_score():.6f}")
                        self.logger.info(f"  Pareto frontier size: {self.early_stopping.get_pareto_frontier_size()}")
                        self.save_checkpoint(epoch, val_metrics, is_final=True)
                        break
                
                if self.config.device == 'cuda':
                    torch.cuda.empty_cache()
        
        except KeyboardInterrupt:
            self.logger.info("╔" + "═" * 78 + "╗")
            self.logger.info("║" + "[Training Interrupted] Ctrl+C".center(78) + "║")
            self.logger.info("╚" + "═" * 78 + "╝")
            self.save_checkpoint(epoch if 'epoch' in locals() else 0, val_metrics if 'val_metrics' in locals() else {}, is_final=True)
        
        total_time = time.time() - start_time
        hours, remainder = divmod(int(total_time), 3600)
        minutes, seconds = divmod(remainder, 60)
        
        self.logger.info("╔" + "═" * 78 + "╗")
        self.logger.info("║" + "[Training Completed!]".center(78) + "║")
        self.logger.info("╠" + "═" * 78 + "╣")
        if self.save_multiple_best:
            self.logger.info(f"║  Best Balanced Acc: {self.best_val_balanced_acc:.4f} | Best AUC: {self.best_val_auc:.4f}  ║")
            self.logger.info(f"║  Best F1: {self.best_val_f1:.4f} | Best Spec: {self.best_val_specificity:.4f}  ║")
        else:
            self.logger.info(f"║  Best Balanced Acc: {self.best_val_balanced_acc:.4f} | Best AUC: {self.best_val_auc:.4f}  ║")
        self.logger.info(f"║  Total Time: {hours}h {minutes}m {seconds}s  ║")
        self.logger.info("╚" + "═" * 78 + "╝")
        
        history_file = os.path.join(self.save_dir, 'training_history.csv')
        if self.train_history:
            with open(history_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(self.train_history[0].keys()))
                writer.writeheader()
                writer.writerows(self.train_history)
            self.logger.info(f"[History] Saved to: {history_file}")
