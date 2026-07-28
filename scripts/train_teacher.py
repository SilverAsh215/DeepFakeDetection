"""
Teacher Model Training Script for EKD Knowledge Distillation
============================================================

用于 EKD（证据知识蒸馏）框架的教师模型训练脚本。
支持双教师模型和多种数据集格式。

支持的教师模型：
--------------
1. Swin Teacher (局部结构特征)
   - 基于 Swin Transformer V2
   - 提取局部和全局结构特征
   - 使用窗口注意力机制

2. Dino Teacher (全局表征特征)
   - 基于 DinoV3 预训练模型
   - 强大的全局特征提取能力
   - 支持 LoRA 参数高效微调

支持的数据集：
-------------
1. mscocoai: MS COCOAI 数据集
   - MS COCO + COCOAI 的组合数据集
   - 包含真实和 AI 生成图像
   - 支持官方 train/val 划分

2. folder: 自定义文件夹数据集
   - 支持 GenImage 格式
   - 按文件夹组织的图像
   - 自动识别 train/val 划分

3. dda: DDA-Training-Set
   - 专为 DDA 训练设计的数据集
   - 包含配对的真假图像
   - 支持特殊的数据增强

4. cnndetection_streaming: CNN Detection 流式数据集
   - 大规模流式数据集
   - 支持在线采样
   - 适用于大规模训练

主要特性：
---------
- AMP (Automatic Mixed Precision): 加速训练，减少显存占用
- Gradient Accumulation: 支持大 batch 训练
- Early Stopping: 自动停止训练，防止过拟合
- Learning Rate Warmup: 稳定的训练启动
- Differentiated Learning Rate: 为不同组件设置不同学习率
- Differentiated Weight Decay: 为不同组件设置不同 weight decay
- Differentiated Dropout: 为不同组件设置不同 dropout
- LoRA (Low-Rank Adaptation): 参数高效微调
- DDA Mixup: 双数据对齐混合增强
- Beautiful Logging: 卡片式日志输出（使用 Rich 库）
- Checkpoint Saving: 自动保存最佳和最新模型
- Training History: CSV 格式的训练历史记录
- Training Report: Markdown 格式的训练报告

作者：DeepFake Detection Team
版本：2.2
最后更新：2026
"""

import sys
import os
import argparse
import logging
import csv
import traceback
import platform
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

# ========== 导入 Rich 库用于漂亮的日志输出 ==========
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.columns import Columns
    from rich import box
    from rich.text import Text
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    Console = None
    Table = None
    Panel = None
    Columns = None
    box = None
    Text = None

# 创建 Rich 控制台实例
if RICH_AVAILABLE:
    console = Console()


# ============================================================================
# 日志系统配置
# ============================================================================

# ========== 美学配色系统 ==========
# 定义一套语义化的配色方案，确保视觉语言统一
COLORS = {
    "primary": "bright_cyan",      # 主色调：标题、关键数字
    "success": "bright_green",     # 正面指标：准确率上升、损失下降
    "warning": "bright_yellow",    # 警告：过拟合、学习率变化
    "danger": "bright_red",        # 危险：NaN、梯度爆炸
    "info": "bright_blue",         # 中性信息：时间、批次
    "muted": "dim",                # 次要文本：文件路径、参数详情
    "accent": "magenta",           # 强调：最佳指标、特殊事件
}

# Emoji 图标系统（克制使用，一个模块一个主图标）
ICONS = {
    "system": "🖥️",      # 系统信息
    "config": "⚙️",      # 配置概览
    "data": "📦",        # 数据加载
    "train": "🚀",       # 训练进度
    "epoch": "📊",       # Epoch 总结
    "loss": "📉",        # 损失函数
    "acc": "🎯",         # 准确率
    "cm": "🔀",          # 混淆矩阵
    "done": "🎉",        # 完成
    "success": "✅",     # 成功
}

# 工具函数已从以下模块导入：
# - src.utils.visualization (TensorBoardVisualizer)
# - src.utils.diagnostics (梯度/权重统计，训练快照)
# - src.utils.data_utils (数据解析，指标计算)
# - src.utils.training_utils (时间，内存，LR 等工具)


# ========== 导入配置管理和 Trainer ==========
from src.training.config import TrainingConfig
from src.training.trainer import Trainer

# ========== 导入模型和工具 ==========
from src.models.teacher import (
    build_swin_teacher,
    build_dino_teacher
)
from src.tools.report_generator import generate_training_report

# Shared utilities (used by both teacher and distillation scripts)
from src.utils.config_utils import merge_args_to_config
from src.utils.dataloader_utils import parse_input_size, build_dataloaders
from src.utils.logger import setup_logger
from src.utils.visualization import TensorBoardVisualizer, TENSORBOARD_AVAILABLE
from src.utils.training_utils import format_time, save_training_config


# ========== 模型默认配置 ==========
# 这些配置为各个教师模型提供默认参数
# 可以通过配置文件或命令行参数覆盖
MODEL_DEFAULTS = {
    # DinoV3 教师模型配置
    'dino': {
        'model_name': 'dinov3_vits16',  # DinoV3 ViT-Small/16
        'pretrained_path': './pre-trained/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
        'lambda_contrastive': 0.5,  # 对比损失权重
        'supcon_temperature': 0.07,  # SupCon 损失温度参数
    },
    # Swin Transformer 教师模型配置
    'swin': {
        'model_name': 'microsoft/swinv2-tiny-patch4-window8-256',  # SwinV2-Tiny
        'lambda_contrastive': 0.5,
        'supcon_temperature': 0.05,
    },
}

# 使用 PyTorch 原生 CosineAnnealingWarmRestarts
# 提供：更好的数值稳定性、缓存机制和生态系统集成
# 注意：当前版本未使用此导入，保留以备将来扩展
# from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts


# ========== 配置加载和合并 ==========
def load_config_from_file(config_path: str) -> TrainingConfig:
    """
    从 Python 文件加载配置
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        TrainingConfig: 配置对象
    """
    import importlib.util
    
    # 加载配置模块
    spec = importlib.util.spec_from_file_location("config_module", config_path)
    config_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config_module)
    
    # 获取 TRAIN_CONFIG
    if hasattr(config_module, 'TRAIN_CONFIG'):
        return config_module.TRAIN_CONFIG
    else:
        raise ValueError(f"配置文件 {config_path} 中未找到 TRAIN_CONFIG")


# ========== 参数解析 ==========
def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Train Teacher Models for Knowledge Distillation')
    
    # 配置文件
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    
    # 核心参数
    parser.add_argument('--teacher_type', type=str, default=None,
                       choices=['swin', 'dino'])
    parser.add_argument('--dataset_root', type=str, default=None)
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--num_epochs', type=int, default=None)
    parser.add_argument('--learning_rate', type=float, default=None)
    
    # DDA Mixup 参数
    parser.add_argument('--dda_r_pixelmix', type=float, default=None)
    parser.add_argument('--dda_r_pixelmix_min', type=float, default=None)
    parser.add_argument('--dda_r_freqmix', type=float, default=None)
    parser.add_argument('--dda_r_freqmix_min', type=float, default=None)
    
    # 其他参数
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--save_dir', type=str, default=None)
    parser.add_argument('--resample_per_epoch', action='store_true', default=False)
    
    # 仅命令行参数
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--pretrained', type=str, default=None)
    
    args = parser.parse_args()
    
    # 加载配置
    if args.config:
        config = load_config_from_file(args.config)
    else:
        config = TrainingConfig()
    
    # 合并参数
    config = merge_args_to_config(config, args)
    
    return config, args


# ========== 模型构建函数 ==========
def build_teacher(teacher_type: str, config: TrainingConfig, logger: Optional[logging.Logger] = None) -> nn.Module:
    """构建教师模型"""
    # 解析 input_size
    if isinstance(config.input_size, tuple):
        input_size_int = config.input_size[0]
    elif isinstance(config.input_size, str) and ',' in config.input_size:
        input_size_int = int(config.input_size.split(',')[0])
    else:
        input_size_int = int(config.input_size)
    
    if teacher_type == 'swin':
        model = build_swin_teacher(
            pretrained=config.pretrained,
            model_name=MODEL_DEFAULTS['swin']['model_name'],
            hidden_dim=768,
            dropout=config.backbone_dropout,
            logger=logger,
            use_lora=config.use_lora,
            lora_r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
        )
    elif teacher_type == 'dino':
        model = build_dino_teacher(
            pretrained=config.pretrained,
            model_name=MODEL_DEFAULTS['dino']['model_name'],
            pretrained_path=MODEL_DEFAULTS['dino']['pretrained_path'],
            use_lora=config.use_lora,
            lora_r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            logger=logger,
            classifier_dropout=config.classifier_dropout,
            use_learnable_temperature=True,
            distill_temperature=2.0,
        )
    else:
        raise ValueError(f"Unknown teacher type: {teacher_type}")
    
    return model


# ========== 优化器构建 ==========
def build_optimizer(model: nn.Module, config: TrainingConfig, criterion: Optional[nn.Module] = None, 
                    logger: Optional[logging.Logger] = None) -> torch.optim.Optimizer:
    """
    构建优化器（支持 criterion 参数）
    
    Args:
        model: 模型
        config: 配置
        criterion: 损失函数（可选）
        logger: 日志器
        
    Returns:
        optimizer: 优化器
    """
    # 检查是否是 PEFT 模型
    is_peft_model = check_peft_model_status(model, logger)
    
    # 参数分组
    lora_params = []
    classifier_params = []
    backbone_params = []
    
    # 分离参数
    for name, param in model.named_parameters():
        category = categorize_parameter(name, param, is_peft_model, logger)
        
        if category == 'lora':
            lora_params.append(param)
        elif category == 'classifier':
            classifier_params.append(param)
        elif category == 'backbone':
            backbone_params.append(param)
    
    # 构建参数组
    param_groups = []
    
    if lora_params:
        param_groups.append({
            'params': lora_params, 
            'lr': config.lora_learning_rate, 
            'weight_decay': config.lora_weight_decay
        })
    
    if classifier_params:
        param_groups.append({
            'params': classifier_params, 
            'lr': config.classifier_learning_rate, 
            'weight_decay': config.classifier_weight_decay
        })
    
    if backbone_params and not is_peft_model:
        param_groups.append({
            'params': backbone_params, 
            'lr': config.backbone_learning_rate, 
            'weight_decay': config.backbone_weight_decay
        })
    
    # 添加 criterion 的可学习参数
    if criterion is not None:
        for name, param in criterion.named_parameters():
            if param.requires_grad:
                if classifier_params:
                    classifier_params.append(param)
                else:
                    param_groups.append({
                        'params': [param],
                        'lr': config.classifier_learning_rate,
                        'weight_decay': config.classifier_weight_decay,
                        'name': f'criterion_{name}'
                    })
                if logger:
                    logger.info(f"[Optimizer] Adding learnable parameter from criterion: {name}")
    
    # 添加模型内部的可学习校准参数
    _add_calibrating_parameters(model, config, classifier_params, param_groups, logger)
    
    # 创建优化器
    if config.optimizer.lower() == 'adamw':
        optimizer = AdamW(param_groups)
    elif config.optimizer.lower() == 'sgd':
        optimizer = SGD(param_groups, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}")
    
    return optimizer


def _add_calibrating_parameters(
    model: nn.Module,
    config: TrainingConfig,
    classifier_params: List[torch.nn.Parameter],
    param_groups: List[Dict[str, Any]],
    logger: Optional[logging.Logger] = None
):
    """
    添加模型内部的可学习校准参数到优化器
    
    Args:
        model: 模型
        config: 配置
        classifier_params: 分类器参数列表
        param_groups: 参数组列表
        logger: 日志器
    """
    # 添加偏置参数
    if hasattr(model, 'calibration_bias') and model.calibration_bias is not None:
        if model.calibration_bias.requires_grad:
            if classifier_params:
                classifier_params.append(model.calibration_bias)
            else:
                param_groups.append({
                    'params': [model.calibration_bias],
                    'lr': config.contrastive_weight_learning_rate,
                    'weight_decay': 0.0,
                    'name': 'calibration_bias'
                })
            if logger:
                logger.info(
                    f"[Optimizer] Adding learnable parameter from model: calibration_bias "
                    f"(shape={model.calibration_bias.shape}, lr={config.contrastive_weight_learning_rate:.0e}, wd=0.0)"
                )
    
    # 添加温度参数
    if hasattr(model, 'temperature') and model.temperature is not None:
        if model.temperature.requires_grad:
            if classifier_params:
                classifier_params.append(model.temperature)
            else:
                param_groups.append({
                    'params': [model.temperature],
                    'lr': config.contrastive_weight_learning_rate,
                    'weight_decay': 0.0,
                    'name': 'temperature'
                })
            if logger:
                logger.info(
                    f"[Optimizer] Adding learnable parameter from model: temperature "
                    f"(shape={model.temperature.shape}, lr={config.contrastive_weight_learning_rate:.0e}, wd=0.0)"
                )


# ========== 学习率调度器构建 ==========
def build_scheduler(optimizer: torch.optim.Optimizer, config: TrainingConfig, 
                    train_loader: Optional[DataLoader] = None
                    ) -> Any:
    """
    构建学习率调度器
    
    Args:
        optimizer: 优化器
        config: 配置
        train_loader: 训练数据加载器
        
    Returns:
        scheduler: 学习率调度器
    """
    # 计算基础学习率（使用分层学习率的最大值）
    base_lr = max(
        config.lora_learning_rate, 
        config.classifier_learning_rate, 
        config.backbone_learning_rate
    )
    
    # 防御性检查：确保 gradient_accumulation_steps 不为 0
    gradient_accumulation_steps = max(1, config.gradient_accumulation_steps)
    
    # 计算总步数（考虑梯度累积）
    if train_loader is not None and len(train_loader) > 0:
        total_steps = (len(train_loader) * config.num_epochs) // gradient_accumulation_steps
        warmup_steps = (len(train_loader) * config.warmup_epochs) // gradient_accumulation_steps
    else:
        total_steps = config.num_epochs
        warmup_steps = config.warmup_epochs
    
    # 创建调度器
    if warmup_steps > 0:
        # 创建 warmup scheduler
        warmup_scheduler = LinearLR(
            optimizer, 
            start_factor=0.1, 
            end_factor=1.0, 
            total_iters=warmup_steps
        )
        
        # 创建主 scheduler
        if config.use_cosine_annealing:
            # 余弦退火周期 = 总训练步数（包含 warmup），确保平滑过渡
            main_scheduler = CosineAnnealingLR(
                optimizer, 
                T_max=total_steps,
                eta_min=base_lr * config.cosine_eta_min
            )
        else:
            from torch.optim.lr_scheduler import ConstantLR
            main_scheduler = ConstantLR(
                optimizer, 
                factor=1.0, 
                total_iters=max(1, total_steps - warmup_steps)
            )
        
        # 使用 SequentialLR 组合 warmup 和 main scheduler
        scheduler = SequentialLR(
            optimizer, 
            schedulers=[warmup_scheduler, main_scheduler], 
            milestones=[warmup_steps]
        )
    else:
        if config.use_cosine_annealing:
            scheduler = CosineAnnealingLR(
                optimizer, 
                T_max=total_steps, 
                eta_min=base_lr * config.cosine_eta_min
            )
        else:
            from torch.optim.lr_scheduler import ConstantLR
            scheduler = ConstantLR(optimizer, factor=1.0, total_iters=total_steps)
    
    return scheduler


# ========== 主函数 ==========
def main():
    """
    主函数 - 完整的教师模型训练流程
    
    训练流程：
    1. 参数解析和配置加载
    2. 随机种子设置和设备配置
    3. 日志系统初始化
    4. 模型构建和权重加载
    5. 优化器、调度器、数据加载器构建
    6. 训练循环（train -> validate -> save checkpoint）
    7. Early Stopping 检查
    8. 训练完成后的最终评估和结果保存
    
    Returns:
        model: 训练好的模型
    """
    # ========== 1. 参数解析和配置加载 ==========
    config, args = parse_args()
    
    # ========== 2. 随机种子设置和设备配置 ==========
    if args.seed:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
        if args.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # ========== 3. 日志系统初始化 ==========
    logger, timestamp = initialize_logging(config)
    
    # ========== 4. 可视化器初始化 ==========
    visualizer = initialize_visualization(config, logger)
    
    # ========== 5. 打印训练配置 ==========
    print_training_configuration(config, device, timestamp, logger)
    
    # ========== 6. 保存配置 ==========
    save_training_config(config, config.save_dir, logger)
    
    # ========== 模型构建 ==========
    logger.info("[Model] Building teacher model...")
    
    model = build_teacher(config.teacher_type, config, logger)
    model = model.to(device)
    
    # 使用 torch.compile 加速
    if config.compile and hasattr(torch, 'compile'):
        # ⚠️ Swin Transformer 不支持 torch.compile，跳过编译
        if config.teacher_type == 'swin':
            logger.warning(f"  ⚠️ Swin Transformer 不支持 torch.compile，跳过编译")
        else:
            try:
                model = torch.compile(model, mode=config.compile_mode)
                logger.info(f"  ✓ Compiled with mode={config.compile_mode}")
            except Exception as e:
                logger.warning(f"  ✗ Compilation failed: {e}")
                logger.debug(f"  Stack trace:\n{traceback.format_exc()}")
    
    # 加载预训练权重
    if args.pretrained:
        logger.info(f"  Loading pretrained weights from: {os.path.basename(args.pretrained)}")
        try:
            # 验证文件是否存在
            if not os.path.exists(args.pretrained):
                raise FileNotFoundError(f"Pretrained weights file not found: {args.pretrained}")
            
            # 验证文件是否可读
            if not os.access(args.pretrained, os.R_OK):
                raise PermissionError(f"Cannot read pretrained weights file: {args.pretrained}")
            
            # 验证文件大小
            file_size = os.path.getsize(args.pretrained)
            if file_size < 1024:  # 小于 1KB 的文件可能是空的
                logger.warning(f"  ⚠️ Pretrained weights file is very small ({file_size} bytes)")
            
            checkpoint = torch.load(args.pretrained, map_location=device, weights_only=True)
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"  ✓ Successfully loaded ({file_size / 1e6:.2f} MB)")
        except FileNotFoundError as e:
            logger.error(f"  ✗ File not found: {e}")
            raise
        except PermissionError as e:
            logger.error(f"  ✗ Permission denied: {e}")
            raise
        except KeyError as e:
            logger.error(f"  ✗ Invalid checkpoint format: missing key '{e}'")
            logger.debug(f"  Available keys: {list(checkpoint.keys()) if 'checkpoint' in locals() else 'N/A'}")
            logger.debug(f"  Stack trace:\n{traceback.format_exc()}")
            raise
        except Exception as e:
            logger.error(f"  ✗ Failed to load: {e}")
            logger.debug(f"  Stack trace:\n{traceback.format_exc()}")
            raise
    
    logger.info("")
    
    # ========== 数据加载器 ==========
    logger.info("[Data] Building dataloaders...")
    train_loader, val_loader = build_dataloaders(config, device=device)
    logger.info(f"[Data] Dataset size: {len(train_loader.dataset):,} train, {len(val_loader.dataset):,} val")
    logger.info("")
    
    # ========== 损失函数 ==========
    logger.info("[Loss] Building loss function...")
    use_domain_adaptation = config.use_coco_domain_adaptation
    
    if use_domain_adaptation:
        from src.utils.general_teacher_loss import GeneralTeacherWithDomainAdaptationLoss
        criterion = GeneralTeacherWithDomainAdaptationLoss(
            loss_type=config.loss_type,
            focal_alpha=config.focal_alpha,
            focal_gamma=config.focal_gamma,
            class_weights=None,
            lambda_contrastive=config.lambda_contrastive,
            temperature=config.supcon_temperature,
            lambda_domain=config.lambda_domain
        )
        logger.info(f"[Loss] {criterion.__class__.__name__} ({config.teacher_type})")
        logger.info(f"  - Loss components:")
        logger.info(f"    * Focal Loss:")
        logger.info(f"      - alpha (AI weight): {config.focal_alpha}")
        logger.info(f"      - gamma (focusing parameter): {config.focal_gamma}")
        logger.info(f"      - label smoothing: {config.label_smoothing}")
        logger.info(f"    * Contrastive Loss:")
        logger.info(f"      - lambda: {config.lambda_contrastive}")
        logger.info(f"      - temperature: {config.supcon_temperature}")
        logger.info(f"    * Domain Adaptation Loss:")
        logger.info(f"      - lambda: {config.lambda_domain}")
        logger.info(f"      - type: cross-domain contrastive learning")
    else:
        # 统一使用 GeneralTeacherLoss（支持 Focal + NLL + SupCon）
        from src.utils.general_teacher_loss import GeneralTeacherLoss
        
        class_weights = None
        if config.use_class_weights:
            class_weights = (config.class_weight_nature, config.class_weight_ai)
            logger.info(f"  Class Weights: {class_weights}")
        
        criterion = GeneralTeacherLoss(
            loss_type=config.loss_type,
            focal_alpha=config.focal_alpha,
            focal_gamma=config.focal_gamma,
            class_weights=class_weights,
            lambda_contrastive=config.lambda_contrastive,
            learnable_contrastive_weight=config.learnable_contrastive_weight,
            lambda_edl=config.lambda_edl,
            learnable_edl_weight=config.learnable_edl_weight,
            edl_reduction=config.edl_reduction if hasattr(config, 'edl_reduction') else 'mean',
            temperature=config.supcon_temperature,
            label_smoothing=config.label_smoothing,
            use_dda_mixup=config.use_dda_mixup,
        )
        
        # 记录损失函数配置
        log_criterion_configuration(criterion, config, logger)
    
    criterion = criterion.to(device)
    logger.info("-" * 80)
    logger.info("")
    
    # ========== 优化器构建 ==========
    logger.info("[Optimizer] Building optimizer and scheduler...")
    logger.info(f"[Optimizer] {config.optimizer} [分层学习率]")
    logger.info(f"  - LoRA params: lr={config.lora_learning_rate:.0e}, wd={config.lora_weight_decay}")
    logger.info(f"  - Classifier params: lr={config.classifier_learning_rate:.0e}, wd={config.classifier_weight_decay}")
    logger.info(f"  - Backbone params: lr={config.backbone_learning_rate:.0e}, wd={config.backbone_weight_decay}")
    
    optimizer = build_optimizer(model, config, criterion=criterion, logger=logger)
    
    # 显示分层学习率信息（从优化器参数组获取）
    total_params = sum(len(group['params']) for group in optimizer.param_groups)
    trainable_params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    if total_params > 0:
        logger.info(f"[Regularization]")
        logger.info(f"  - Weight decay: [分层配置] LoRA={config.lora_weight_decay}, Classifier={config.classifier_weight_decay}, Backbone={config.backbone_weight_decay}")
        logger.info(f"  - Gradient clipping: {'Disabled' if config.max_grad_norm <= 0 else f'Enabled (max_norm={config.max_grad_norm})'}")
        if config.use_lora:
            logger.info(f"  - LoRA dropout: {config.lora_dropout}")
        
        # 🎯 关键诊断：显示每个参数组的详细信息
        logger.info(f"[Parameter Groups] Total: {total_params} groups, {trainable_params_count:,} trainable scalars")
        for i, group in enumerate(optimizer.param_groups):
            group_params = sum(p.numel() for p in group['params'])
            logger.info(f"  Group {i+1}: {len(group['params']):,} params ({group_params:,} scalars) | lr={group['lr']:.2e} | wd={group['weight_decay']:.2e}")
        
        # ⚠️ 诊断：检查是否有 backbone 参数被错误包含
        if config.use_lora:
            # 正确的 backbone 参数检查：只检查 backbone.base_model 中的参数
            backbone_param_count = sum(
                p.numel() for name, p in model.named_parameters() 
                if p.requires_grad and 'backbone' in name and 'base_model' in name and 'lora_' not in name
            )
            if backbone_param_count > 0:
                logger.warning(f"[Warning] {backbone_param_count:,} backbone parameters are NOT frozen! This may cause instability.")
            else:
                logger.info(f"[LoRA Check] ✅ Backbone is correctly frozen (no backbone params in optimizer)")
            
            # 诊断信息：显示其他可训练参数
            other_params = sum(
                p.numel() for name, p in model.named_parameters()
                if p.requires_grad and ('feature_projection' in name or 'local_attention' in name)
            )
            if other_params > 0:
                logger.info(f"[LoRA Diagnostic] feature_projections/local_attention: {other_params:,} trainable scalars (this is expected)")
    
    logger.info(f"[AMP] {'Enabled' if config.amp else 'Disabled'}")
    logger.info(f"[Gradient Accumulation] steps={config.gradient_accumulation_steps}, effective batch={config.batch_size * config.gradient_accumulation_steps}")
    if config.use_early_stopping:
        logger.info(f"[Early Stopping] Enabled (patience={config.early_stopping_patience}, min_delta={config.early_stopping_min_delta}, min_epochs={config.early_stopping_min_epochs})")
        logger.info(f"  Monitor metrics: AUC, F1, Balanced Acc, Val Loss (Pareto Frontier)")
    else:
        logger.info(f"[Early Stopping] Disabled")
    logger.info("=" * 80)
    logger.info("")
    
    # ========== 调度器构建 ==========
    logger.info("[Learning Rate Scheduler] Building scheduler...")
    scheduler = build_scheduler(optimizer, config, train_loader)
    logger.info(f"  Type: {scheduler.__class__.__name__}")
    logger.info("")
    
    # ========== 开始训练 ==========
    # 创建 Trainer 实例
    logger.info("[Training] Starting training loop...")
    logger.info("")
    gradient_accumulation_steps = config.gradient_accumulation_steps if hasattr(config, 'gradient_accumulation_steps') else 1
    
    trainer = Trainer(
        config=config,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        logger=logger,
        use_amp=config.amp,
        gradient_accumulation_steps=gradient_accumulation_steps,
        teacher_type=config.teacher_type,
        save_dir=config.save_dir,
        # PCGrad 梯度投影配置
        use_pcgrad=getattr(config, 'use_pcgrad', True),
        pcgrad_eps=getattr(config, 'pcgrad_eps', 1e-8),
    )
    
    logger.info("Training Loop:")
    logger.info("-" * 80)
    logger.info(f"  Epochs: {config.num_epochs} | Batches: {len(train_loader)} train / {len(val_loader)} val")
    logger.info(f"  Checkpoint Dir: {config.save_dir}")
    logger.info("-" * 80)
    logger.info("")
    
    # ========== 调用 trainer.train() 方法进行完整训练 ==========
    # 这个方法包含：训练循环、验证、checkpoint 保存、early stopping、日志输出
    # 所有 checkpoint 保存逻辑都在 trainer.train() 中处理
    trainer.train()
    
    # 训练完成后，从 trainer 中获取历史记录和最佳指标
    history = trainer.train_history
    best_val_acc = trainer.best_val_acc
    
    # 计算 best_val_loss 和 best_epoch
    # 注意：trainer.train() 中的 epoch 从 1 开始计数，所以不需要减 1
    if history:
        best_val_loss = min([h.get('val_loss', float('inf')) for h in history])
        best_epoch = next((h['epoch'] for h in history if h.get('val_loss', float('inf')) == best_val_loss), 1)
    else:
        best_val_loss = float('inf')
        best_epoch = 1
    
    # 注意：trainer.train() 已经保存了以下最佳模型（如果 save_multiple_best=True）：
    # - {teacher_type}_teacher_best_balanced_acc.pth (Balanced Accuracy 最优)
    # - {teacher_type}_teacher_best_auc.pth (AUC 最优)
    # - {teacher_type}_teacher_best_f1.pth (F1 最优)
    # - {teacher_type}_teacher_best_specificity.pth (Specificity 最优)
    
    # ========== 训练完成，继续后续的结果保存和报告生成 ==========
    
    # 计算总训练时间（从 history 中累加每个 epoch 的时间）
    num_epochs_completed = len(history) if history else 0
    total_time = sum([h.get('time', 0) for h in history]) if history else 0
    avg_time_per_epoch = total_time / num_epochs_completed if num_epochs_completed > 0 else 0
    
    # ========== 打印训练完成信息 ==========
    print_training_completion(
        config=config,
        history=history,
        best_val_acc=best_val_acc,
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
        total_time=total_time,
        avg_time_per_epoch=avg_time_per_epoch,
        logger=logger
    )
    
    # ========== 保存训练历史 ==========
    save_training_history(history, config.save_dir, logger)
    
    # ========== 生成训练报告 ==========
    report_path = generate_training_report(
        config=config,
        history=history,
        best_val_acc=best_val_acc,
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
        total_time=total_time,
        avg_time_per_epoch=avg_time_per_epoch,
        model=model,
        save_dir=config.save_dir,
        logger=logger
    )
    logger.info(f"Training report generated: {report_path}")
    
    # ========== 更新 TensorBoard 最佳指标 ==========
    update_tensorboard_best_metrics(visualizer, best_val_acc, best_val_loss, best_epoch)
    
    # ========== 关闭 TensorBoard ==========
    if visualizer:
        visualizer.close()
        logger.info("TensorBoard writer closed")
    
    # ========== 打印最终成功信息 ==========
    print_final_success(config, visualizer, logger)
    
    return model


# ============================================================================
# 辅助函数 - 用于拆分 main() 函数的职责
# ============================================================================

def categorize_parameter(
    name: str,
    param: torch.nn.Parameter,
    is_peft_model: bool,
    logger: Optional[logging.Logger] = None
) -> Optional[str]:
    """
    分类参数到合适的组别
    
    Args:
        name: 参数名
        param: 参数对象
        is_peft_model: 是否是 PEFT 模型
        logger: 日志器
        
    Returns:
        Optional[str]: 参数组别 ('lora', 'classifier', 'backbone') 或 None (跳过)
    """
    if not param.requires_grad:
        return None
    
    if is_peft_model:
        if 'lora_A' in name or 'lora_B' in name:
            return 'lora'
        elif any(x in name for x in ['classifier_', 'norm1', 'norm2', 'shortcut']):
            return 'classifier'
        else:
            if logger:
                logger.debug(f"[LoRA Diagnostic] Excluding backbone param (should be frozen): {name} ({param.shape})")
            return None
    else:
        if any(x in name for x in ['classifier_', 'norm1', 'norm2', 'shortcut']):
            return 'classifier'
        else:
            return 'backbone'


def check_peft_model_status(model: nn.Module, logger: Optional[logging.Logger] = None) -> bool:
    """
    检查模型是否是 PEFT 模型
    
    Args:
        model: 模型
        logger: 日志器
        
    Returns:
        bool: 是否是 PEFT 模型
    """
    is_peft_model = False
    
    if hasattr(model, 'peft_config'):
        is_peft_model = True
    elif hasattr(model, 'backbone') and hasattr(model.backbone, 'peft_config'):
        is_peft_model = True
    else:
        for module in model.named_modules():
            if hasattr(module, 'peft_config'):
                is_peft_model = True
                break
    
    if logger:
        logger.info(f"[LoRA Diagnostic] is_peft_model={is_peft_model}")
        if is_peft_model:
            logger.info(f"[LoRA Diagnostic] PEFT config found in model structure")
    
    return is_peft_model


def initialize_logging(config: TrainingConfig) -> Tuple[logging.Logger, str]:
    """
    初始化日志系统
    
    Args:
        config: 训练配置
        
    Returns:
        logger: 日志器
        timestamp: 时间戳字符串
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'{config.teacher_type}_teacher_{timestamp}.log'
    log_file_path = os.path.join(config.save_dir, log_filename)
    
    logger = setup_logger(
        name='train_teacher',
        log_file=log_file_path,
        level=logging.INFO,
        console_output=True
    )
    
    return logger, timestamp


def initialize_visualization(config: TrainingConfig, logger: logging.Logger) -> Optional[TensorBoardVisualizer]:
    """
    初始化可视化工具
    
    Args:
        config: 训练配置
        logger: 日志器
        
    Returns:
        visualizer: TensorBoard 可视化器或 None
    """
    if not TENSORBOARD_AVAILABLE or not config.use_tensorboard:
        return None
    
    tensorboard_log_dir = config.tensorboard_log_dir or os.path.join(config.save_dir, 'tensorboard')
    visualizer = TensorBoardVisualizer(tensorboard_log_dir, config)
    logger.info(f"TensorBoard logs: {tensorboard_log_dir}")
    logger.info("Run 'tensorboard --logdir {}' to view training visualization".format(config.save_dir))
    
    return visualizer


def print_training_configuration(config: TrainingConfig, device: str, timestamp: str, logger: logging.Logger):
    """
    打印训练配置信息（Rich 和普通日志）
    
    Args:
        config: 训练配置
        device: 设备字符串
        timestamp: 时间戳
        logger: 日志器
    """
    if RICH_AVAILABLE:
        # 主标题面板
        console.print()
        
        title_text = Text()
        title_text.append(f"{ICONS['train']} ", style=f"bold {COLORS['success']}")
        title_text.append("Teacher Model Training", style=f"bold {COLORS['primary']}")
        title_text.append(" Started", style="bold white")
        
        console.print(Panel(
            title_text,
            title=f"[bold {COLORS['success']}]DeepFake Detection System[/bold {COLORS['success']}]",
            subtitle=f"[{COLORS['muted']}]{timestamp}[/{COLORS['muted']}]",
            box=box.DOUBLE_EDGE,
            border_style=COLORS['primary'],
            padding=(1, 4)
        ))
        
        console.print()
        
        # 系统信息面板
        system_table = Table(
            box=box.ROUNDED,
            border_style=COLORS['info'],
            show_header=True,
            expand=True,
            title=f"[bold {COLORS['info']}]{ICONS['system']} System Information[/bold {COLORS['info']}]",
            padding=(0, 2)
        )
        system_table.add_column("Component", style=f"bold {COLORS['primary']}", width=20)
        system_table.add_column("Value", style="white", width=40, justify="right")
        
        system_table.add_row("Platform", f"[{COLORS['success']}]Linux{platform.release()}[/{COLORS['success']}]")
        system_table.add_row("Python", f"[{COLORS['warning']}]{platform.python_version()}[/{COLORS['warning']}]")
        system_table.add_row("PyTorch", f"[{COLORS['accent']}]{torch.__version__}[/{COLORS['accent']}]")
        
        if torch.cuda.is_available():
            system_table.add_row("CUDA", f"[{COLORS['success']}]{torch.version.cuda}[/{COLORS['success']}]")
            system_table.add_row("GPU", f"[{COLORS['primary']}]{torch.cuda.get_device_name(0)}[/{COLORS['primary']}]")
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            system_table.add_row("GPU Memory", f"[{COLORS['accent']}]{gpu_mem:.1f} GB[/{COLORS['accent']}]")
        else:
            system_table.add_row("CUDA", f"[{COLORS['danger']}]Not Available[/{COLORS['danger']}]")
        
        console.print(system_table)
        console.print()
        
        # 配置面板
        config_table = Table(
            box=box.ROUNDED,
            border_style=COLORS['success'],
            show_header=True,
            expand=True,
            title=f"[bold {COLORS['success']}]{ICONS['config']} Training Configuration[/bold {COLORS['success']}]",
            padding=(0, 1)
        )
        config_table.add_column("Parameter", style=f"bold {COLORS['primary']}", width=20)
        config_table.add_column("Value", style="white", width=35, justify="right")
        config_table.add_column("Parameter", style=f"bold {COLORS['primary']}", width=20)
        config_table.add_column("Value", style="white", width=35, justify="right")
        
        config_table.add_row(
            "Model", f"[{COLORS['accent']}]{config.teacher_type.upper()}[/{COLORS['accent']}]",
            "Dataset", f"[{COLORS['accent']}]{config.dataset_type}[/{COLORS['accent']}]"
        )
        config_table.add_row(
            "Epochs", f"[white]{config.num_epochs}[/white]",
            "Batch Size", f"[white]{config.batch_size}[/white]"
        )
        config_table.add_row(
            "Learning Rate", f"[white]{config.learning_rate:.2e}[/white]",
            "Input Size", f"[white]{config.input_size}[/white]"
        )
        
        # 高级特性
        features = []
        if config.use_lora:
            features.append(f"LoRA [dim](r={config.lora_r})[/dim]")
        if config.use_dda_mixup:
            features.append(f"DDA [dim](p={config.dda_pixelmix_prob:.1f})[/dim]")
        if config.amp:
            features.append("AMP")
        if config.compile:
            features.append(f"Compile")
        if config.use_multi_scale:
            features.append("Multi-Scale")
        
        if features:
            config_table.add_row(
                "Features", f"[{COLORS['success']}]{' · '.join(features)}[/{COLORS['success']}]",
                "", ""
            )
        
        console.print(config_table)
        console.print()
        
        # 数据增强面板
        if config.use_dda_mixup or config.use_multi_scale or config.use_jpeg_compression:
            aug_table = Table(
                box=box.SIMPLE_HEAD,
                border_style=COLORS['accent'],
                show_header=True,
                expand=True,
                title=f"[bold {COLORS['accent']}]{ICONS['data']} Data Augmentation[/bold {COLORS['accent']}]",
                padding=(0, 1)
            )
            aug_table.add_column("Augmentation", style=f"bold {COLORS['primary']}", width=25)
            aug_table.add_column("Status", style=COLORS['success'], width=15, justify="center")
            aug_table.add_column("Parameters", style="white", width=40)
            
            if config.use_dda_mixup:
                aug_table.add_row(
                    "DDA Mixup",
                    "✓ Enabled",
                    f"Pixel={config.dda_pixelmix_prob:.1f}, Freq={config.dda_freqmix_prob:.1f}"
                )
            if config.use_multi_scale:
                aug_table.add_row(
                    "Multi-Scale",
                    "✓ Enabled",
                    f"Down={config.multi_scale_down_range}, Up={config.multi_scale_up_range}"
                )
            if config.use_jpeg_compression:
                aug_table.add_row(
                    "JPEG Compression",
                    "✓ Enabled",
                    f"Quality={config.jpeg_quality_json.split('/')[-1]}"
                )
            
            console.print(aug_table)
            console.print()
    else:
        # 回退到普通日志
        logger.info("")
        logger.info("=" * 80)
        logger.info(f"{'🚀 Teacher Model Training Started':^80}")
        logger.info("=" * 80)
        logger.info(f"  Timestamp: {timestamp}")
        logger.info(f"  Device: {device} | PyTorch: {torch.__version__}")
        if torch.cuda.is_available():
            logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"  Model: {config.teacher_type.upper()} | Dataset: {config.dataset_type}")
        logger.info(f"  Epochs: {config.num_epochs} | Batch: {config.batch_size} | LR: {config.learning_rate:.2e}")
        logger.info("=" * 80)


def print_training_completion(
    config: TrainingConfig,
    history: List[Dict[str, Any]],
    best_val_acc: float,
    best_val_loss: float,
    best_epoch: int,
    total_time: float,
    avg_time_per_epoch: float,
    logger: logging.Logger
):
    """
    打印训练完成信息
    
    Args:
        config: 训练配置
        history: 训练历史
        best_val_acc: 最佳验证准确率
        best_val_loss: 最佳验证损失
        best_epoch: 最佳 epoch
        total_time: 总训练时间
        avg_time_per_epoch: 平均每个 epoch 时间
        logger: 日志器
    """
    num_epochs_completed = len(history) if history else 0
    
    if RICH_AVAILABLE:
        console.print()
        
        # 主标题面板
        title_text = Text()
        title_text.append(f"{ICONS['done']} ", style=f"bold {COLORS['success']}")
        title_text.append("TRAINING", style=f"bold {COLORS['primary']}")
        title_text.append(" COMPLETED", style=f"bold {COLORS['success']}")
        title_text.append("!", style=f"bold {COLORS['success']}")
        
        console.print(Panel(
            title_text,
            title=f"[bold {COLORS['success']}]DeepFake Detection System[/bold {COLORS['success']}]",
            box=box.DOUBLE_EDGE,
            border_style=COLORS['success'],
            padding=(1, 6)
        ))
        console.print()
        
        # 核心指标面板
        stats_table = Table(
            box=box.ROUNDED,
            border_style=COLORS['info'],
            show_header=True,
            expand=True,
            title=f"[bold {COLORS['info']}]{ICONS['system']} Training Statistics[/bold {COLORS['info']}]",
            padding=(0, 2),
            header_style=f"bold {COLORS['primary']}"
        )
        stats_table.add_column("Metric", style=f"bold {COLORS['primary']}", width=20)
        stats_table.add_column("Value", style="white", width=20, justify="right")
        
        stats_table.add_row("Total Time", f"[{COLORS['warning']}]{format_time(total_time)}[/{COLORS['warning']}]")
        stats_table.add_row("Avg Time/Epoch", f"[{COLORS['info']}]{format_time(avg_time_per_epoch)}[/{COLORS['info']}]")
        stats_table.add_row("Epochs", f"[white]{num_epochs_completed}[/white]")
        stats_table.add_row("Best Epoch", f"[{COLORS['accent']}]{best_epoch}[/{COLORS['accent']}]")
        
        perf_table = Table(
            box=box.ROUNDED,
            border_style=COLORS['success'],
            show_header=True,
            expand=True,
            title=f"[bold {COLORS['success']}]{ICONS['acc']} Best Performance[/bold {COLORS['success']}]",
            padding=(0, 2),
            header_style=f"bold {COLORS['primary']}"
        )
        perf_table.add_column("Metric", style=f"bold {COLORS['primary']}", width=20)
        perf_table.add_column("Value", style="white", width=20, justify="right")
        
        last_epoch_metrics = history[-1] if history else {}
        last_train_acc = last_epoch_metrics.get('train_acc', 0)
        last_train_loss = last_epoch_metrics.get('train_loss', 0)
        
        perf_table.add_row("Val Accuracy", f"[{COLORS['success']}]{best_val_acc:.4f}[/{COLORS['success']}]")
        perf_table.add_row("Val Loss", f"[{COLORS['danger']}]{best_val_loss:.4f}[/{COLORS['danger']}]")
        perf_table.add_row("Train Acc", f"[{COLORS['success']}]{last_train_acc:.4f}[/{COLORS['success']}]")
        perf_table.add_row("Train Loss", f"[{COLORS['danger']}]{last_train_loss:.4f}[/{COLORS['danger']}]")
        
        columns = Columns([stats_table, perf_table], padding=2)
        console.print(columns)
        console.print()
        
        # 训练历史可视化
        if history and len(history) > 0:
            train_acc_list = [h.get('train_acc', 0) for h in history]
            train_loss_list = [h.get('train_loss', 0) for h in history]
            
            acc_improvement = train_acc_list[-1] - train_acc_list[0]
            loss_reduction = train_loss_list[0] - train_loss_list[-1]
            
            history_text = Text()
            history_text.append("📈 Training Progress\n\n", style=f"bold {COLORS['primary']}")
            
            history_text.append("Accuracy: ", style="")
            history_text.append(f"{train_acc_list[0]:.4f} → {train_acc_list[-1]:.4f}", 
                              style=COLORS['success'])
            history_text.append(f" (▲ +{acc_improvement:.4f})\n", style=COLORS['success'])
            
            history_text.append("Loss: ", style="")
            history_text.append(f"{train_loss_list[0]:.4f} → {train_loss_list[-1]:.4f}", 
                              style=COLORS['danger'])
            history_text.append(f" (▼ -{loss_reduction:.4f})\n", style=COLORS['success'])
            
            console.print(Panel(
                history_text,
                title=f"[bold {COLORS['accent']}]{ICONS['epoch']} Training History[/bold {COLORS['accent']}]",
                border_style=COLORS['accent'],
                box=box.ROUNDED,
                padding=(1, 2)
            ))
            console.print()
        
        # 输出文件信息
        files_text = Text()
        files_text.append("💾 Output Files\n\n", style=f"bold {COLORS['primary']}")
        files_text.append(f"• Model: ", style="")
        files_text.append(f"{config.teacher_type}_teacher_best.pth\n", style=COLORS['muted'])
        files_text.append(f"• History: ", style="")
        files_text.append(f"training_history.csv\n", style=COLORS['muted'])
        files_text.append(f"• Report: ", style="")
        files_text.append(f"training_report.md\n", style=COLORS['muted'])
        files_text.append(f"• Config: ", style="")
        files_text.append(f"config.json\n", style=COLORS['muted'])
        
        console.print(Panel(
            files_text,
            title=f"[bold {COLORS['info']}]{ICONS['data']} Output Files[/bold {COLORS['info']}]",
            border_style=COLORS['info'],
            box=box.ROUNDED,
            padding=(1, 2)
        ))
        console.print()
    else:
        logger.info("")
        logger.info("=" * 80)
        logger.info(f"{'🎉 Training Completed!':^80}")
        logger.info("=" * 80)
        logger.info(f"  Total Time: {format_time(total_time)} ({total_time / 3600:.2f} hours)")
        logger.info(f"  Avg Time/Epoch: {format_time(avg_time_per_epoch)}")
        logger.info(f"  Epochs Completed: {num_epochs_completed}")
        logger.info(f"  Best Epoch: {best_epoch}")
        logger.info(f"  Best Val Accuracy: {best_val_acc:.4f}")
        logger.info(f"  Best Val Loss: {best_val_loss:.4f}")
        logger.info("=" * 80)
        logger.info("")


def print_final_success(
    config: TrainingConfig,
    visualizer: Optional[TensorBoardVisualizer],
    logger: logging.Logger
):
    """
    打印最终成功信息
    
    Args:
        config: 训练配置
        visualizer: TensorBoard 可视化器
        logger: 日志器
    """
    if RICH_AVAILABLE:
        success_text = Text()
        success_text.append(f"{ICONS['success']} ", style=f"bold {COLORS['success']}")
        success_text.append("Training Script", style=f"bold {COLORS['primary']}")
        success_text.append(" Finished", style="bold white")
        success_text.append(" Successfully", style=f"bold {COLORS['success']}")
        success_text.append("!\n\n", style=f"bold {COLORS['success']}")
        
        success_text.append("📁 Output Files:\n", style=f"bold {COLORS['info']}")
        success_text.append(f"  • {config.teacher_type}_teacher_best.pth\n", style=COLORS['muted'])
        success_text.append(f"  • training_history.csv\n", style=COLORS['muted'])
        success_text.append(f"  • training_report.md\n", style=COLORS['muted'])
        
        success_text.append("\n📊 Visualization:\n", style=f"bold {COLORS['info']}")
        if visualizer:
            success_text.append(f"  • TensorBoard: tensorboard --logdir {config.save_dir}\n", style=COLORS['warning'])
        
        success_text.append(f"\n🚀 Next Steps:\n", style=f"bold {COLORS['primary']}")
        success_text.append("  1. Evaluate on test set\n", style=COLORS['muted'])
        success_text.append("  2. Use for knowledge distillation\n", style=COLORS['muted'])
        success_text.append("  3. Deploy for inference\n", style=COLORS['muted'])
        
        console.print()
        console.print(Panel(
            success_text,
            title=f"[bold {COLORS['success']}]Success![/bold {COLORS['success']}]",
            border_style=COLORS['success'],
            box=box.DOUBLE_EDGE,
            padding=(1, 4)
        ))
        console.print()
    
    logger.info("")
    logger.info("=" * 80)
    logger.info(f"{'✅ Training Script Finished Successfully!':^80}")
    logger.info("=" * 80)
    logger.info("")


def log_criterion_configuration(
    criterion: nn.Module,
    config: TrainingConfig,
    logger: logging.Logger
):
    """
    记录损失函数配置信息
    
    Args:
        criterion: 损失函数
        config: 训练配置
        logger: 日志器
    """
    logger.info(f"[Loss] {criterion.__class__.__name__} ({config.teacher_type})")
    logger.info(f"  - Loss components:")
    logger.info(f"    * Focal Loss:")
    logger.info(f"      - alpha (AI weight): {config.focal_alpha}")
    logger.info(f"      - gamma (focusing parameter): {config.focal_gamma}")
    logger.info(f"      - label smoothing: {config.label_smoothing}")
    
    # EDL (Evidence Deep Learning) - 不确定性建模
    if hasattr(criterion, 'lambda_edl') and config.lambda_edl > 0:
        logger.info(f"    * EDL (Evidence Deep Learning):")
        logger.info(f"      - lambda: {config.lambda_edl}")
        if config.learnable_edl_weight:
            logger.info(f"      - learnable weight (Uncertainty Weighting)")
        logger.info(f"      - KL regularization (prevents overconfidence)")
    
    if hasattr(criterion, 'lambda_contrastive'):
        logger.info(f"    * SupCon Loss:")
        logger.info(f"      - lambda: {config.lambda_contrastive}")
        logger.info(f"      - temperature: {config.supcon_temperature}")
        if config.learnable_contrastive_weight:
            logger.info(f"      - learnable weight (Uncertainty Weighting)")
        elif config.lambda_contrastive > 0:
            logger.info(f"  - Contrastive learning (lambda={config.lambda_contrastive})")
    
    if hasattr(criterion, 'lambda_domain'):
        logger.info(f"    * Domain Adaptation Loss:")
        logger.info(f"      - lambda: {config.lambda_domain}")
        logger.info(f"      - type: cross-domain contrastive learning")


def save_training_history(history: List[Dict[str, Any]], save_dir: str, logger: logging.Logger) -> str:
    """
    保存训练历史到 CSV 文件
    
    Args:
        history: 训练历史
        save_dir: 保存目录
        logger: 日志器
        
    Returns:
        str: 历史文件路径
    """
    history_path = os.path.join(save_dir, 'training_history.csv')
    logger.info(f"Saving training history to {history_path}")
    
    with open(history_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'lr', 'time'])
        for h in history:
            writer.writerow([
                h.get('epoch', 0),
                h.get('train_loss', 0),
                h.get('train_acc', 0),
                h.get('val_loss', 0),
                h.get('val_acc', 0),
                h.get('lr', 0),
                h.get('time', 0)
            ])
    
    logger.info(f"Training history saved to {history_path}")
    return history_path


def update_tensorboard_best_metrics(
    visualizer: Optional[TensorBoardVisualizer],
    best_val_acc: float,
    best_val_loss: float,
    best_epoch: int
):
    """
    更新 TensorBoard 最佳指标
    
    Args:
        visualizer: TensorBoard 可视化器
        best_val_acc: 最佳验证准确率
        best_val_loss: 最佳验证损失
        best_epoch: 最佳 epoch
    """
    if visualizer and hasattr(visualizer, 'writer') and visualizer.writer is not None:
        visualizer.writer.add_hparams(
            {},
            {
                'hparam/best_val_acc': best_val_acc,
                'hparam/best_val_loss': best_val_loss,
                'hparam/best_epoch': best_epoch,
            }
        )





if __name__ == '__main__':
    main()
