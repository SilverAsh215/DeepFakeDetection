"""
EKD 证据知识蒸馏训练脚本
========================

使用 Dino + Swin 双教师模型训练 EKDDistillModel 学生模型。

核心特性：
    1. 证据知识蒸馏（EKD）：学习教师的证据分布
    2. 二阶矩蒸馏：Dirichlet 方差对齐
    3. 不确定性分解：认知 + 数据不确定性
    4. 可学习温度参数：自动优化蒸馏温度
    5. 支持 AMP、梯度累积、PCGrad 等高级功能
    6. 支持纯训练模式（不使用知识蒸馏）

使用示例：
    # 基础训练
    python scripts/train_distillation.py \
        --teacher_dino checkpoints/dino/dino_teacher_best.pth \
        --teacher_swin checkpoints/swin/swin_teacher_best.pth \
        --batch_size 16 \
        --num_epochs 30
    
    # 使用配置文件
    python scripts/train_distillation.py \
        --config configs/ekd_distillation.yaml \
        --teacher_dino checkpoints/dino/best.pth \
        --teacher_swin checkpoints/swin/best.pth
    
    # 使用 LoRA 参数高效微调
    python scripts/train_distillation.py \
        --teacher_dino checkpoints/dino/best.pth \
        --teacher_swin checkpoints/swin/best.pth \
        --use_lora \
        --lora_r 8
    
    # 纯训练模式（不使用知识蒸馏）
    python scripts/train_distillation.py \
        --no-use_knowledge_distillation \
        --batch_size 32 \
        --num_epochs 30

作者：DeepFakeDetection Team
版本：v1.0 (EKD Distillation)
"""

import os
import argparse
import logging
from datetime import datetime
from typing import Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# 项目导入
from src.training.ekd_config import EKDDistillationConfig
from src.training.ekd_trainer import build_ekd_trainer
from src.models.student.ekd_distill_model import EKDDistillModel
from src.models.teacher.dino_teacher import build_dino_teacher
from src.models.teacher.swin_teacher import build_swin_teacher
from src.utils.logger import setup_logger
from src.utils.training_utils import save_training_config
from src.utils.config_utils import merge_args_to_config
from src.utils.model_utils import load_teacher_model
from src.utils.dataloader_utils import build_dataloaders

# 纯训练模式导入
from src.training.trainer import Trainer


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='EKD Evidence Knowledge Distillation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基础训练
  python scripts/train_distillation.py \\
      --teacher_dino checkpoints/dino/best.pth \\
      --teacher_swin checkpoints/swin/best.pth \\
      --batch_size 16 \\
      --num_epochs 30

  # 使用配置文件
  python scripts/train_distillation.py \\
      --config configs/ekd_distillation.yaml \\
      --teacher_dino checkpoints/dino/best.pth \\
      --teacher_swin checkpoints/swin/best.pth
        """
    )
    
    # 配置文件
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    
    # 教师模型路径（可选，默认从 ekd_config.py 读取）
    parser.add_argument('--teacher_dino', type=str, default=None, 
                       help='Dino 教师检查点路径（默认：从 ekd_config.py 读取）')
    parser.add_argument('--teacher_swin', type=str, default=None, 
                       help='Swin 教师检查点路径（默认：从 ekd_config.py 读取）')
    
    # 学生模型配置
    parser.add_argument('--student_type', type=str, default=None,
                       choices=['ekd_distill_model', 'ekd_dual_teacher_distillation'],
                       help='学生模型类型（默认：从 ekd_config.py 读取，推荐 ekd_dual_teacher_distillation）')
    parser.add_argument('--student_pretrained', action='store_true', default=None,
                       help='是否使用预训练的学生模型')
    
    # EKD 损失权重
    parser.add_argument('--lambda_nll', type=float, default=None, help='NLL 损失权重')
    parser.add_argument('--lambda_evidence', type=float, default=None, help='证据蒸馏权重')
    parser.add_argument('--lambda_variance', type=float, default=None, help='方差蒸馏权重')
    parser.add_argument('--lambda_uncertainty', type=float, default=None, help='不确定性蒸馏权重')
    parser.add_argument('--lambda_kl', type=float, default=None, help='KL 正则化权重')
    
    # 温度参数
    parser.add_argument('--temperature', type=float, default=None, help='蒸馏温度')
    parser.add_argument('--evidence_temperature', type=float, default=None, help='证据蒸馏温度')
    
    # 数据加载
    parser.add_argument('--dataset_type', type=str, default=None, choices=['folder', 'mscocoai', 'dda'], help='数据集类型')
    parser.add_argument('--num_classes', type=int, default=2, help='类别数')
    parser.add_argument('--disable_augmentation', action='store_true', help='禁用数据增强')
    parser.add_argument('--use_dda_mixup', action='store_true', help='使用 DDA Mixup')
    parser.add_argument('--dda_gpu_accelerated', action='store_true', help='GPU 加速 DDA')
    parser.add_argument('--dda_precompute_dct', action='store_true', help='预计算 DCT')
    parser.add_argument('--dda_pixelmix_prob', type=float, default=0.5, help='Pixel Mixup 概率')
    parser.add_argument('--dda_r_pixelmix', type=float, default=0.5, help='Pixel Mixup 混合比例')
    parser.add_argument('--dda_r_pixelmix_min', type=float, default=0.0, help='Pixel Mixup 最小比例')
    parser.add_argument('--dda_freqmix_prob', type=float, default=0.5, help='Frequency Mixup 概率')
    parser.add_argument('--dda_r_freqmix', type=float, default=0.5, help='Frequency Mixup 混合比例')
    parser.add_argument('--dda_r_freqmix_min', type=float, default=0.0, help='Frequency Mixup 最小比例')
    parser.add_argument('--use_multi_scale', action='store_true', help='使用多尺度缩放')
    parser.add_argument('--multi_scale_down_range', type=float, nargs=2, default=[0.2, 1.0], help='下缩放范围')
    parser.add_argument('--multi_scale_up_range', type=float, nargs=2, default=[1.0, 3.5], help='上缩放范围')
    parser.add_argument('--use_jpeg_compression', action='store_true', help='使用 JPEG 压缩')
    parser.add_argument('--jpeg_quality_json', type=str, default=None, help='JPEG 质量 JSON 路径')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=None, help='批次大小')
    parser.add_argument('--num_epochs', type=int, default=None, help='训练 epoch 数')
    parser.add_argument('--learning_rate', type=float, default=None, help='学习率')
    parser.add_argument('--amp', type=lambda x: str(x).lower() == 'true', default=True, help='是否使用混合精度')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=None, help='梯度累积步数')
    
    # 其他
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--save_dir', type=str, default=None, help='保存目录（默认：从 EKDDistillationConfig 读取 checkpoints/student/shuffle/ex1）')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    
    return parser.parse_args()


def build_student_model(config: EKDDistillationConfig, logger: logging.Logger) -> nn.Module:
    """
    构建学生模型
    
    Args:
        config: EKD 配置
        logger: 日志器
    
    Returns:
        student_model
    """
    if not config.use_knowledge_distillation:
        # 纯训练模式：构建简单的分类模型
        logger.info(f"[Student] Building classification model (no distillation)...")
        return _build_classification_model(config, logger)
    
    # 蒸馏模式
    logger.info(f"[Student] Building {config.student_type}...")
    
    if config.student_type == 'ekd_distill_model':
        # EKDDistillModel（来自 ekd_distill_model.py）
        model = EKDDistillModel(
            student_config=None,  # 使用默认配置
            dino_teacher_path=config.teacher_dino_path,
            swin_teacher_path=config.teacher_swin_path,
            freeze_teachers=True,
        )
        logger.info(f"  ✓ Using EKDDistillModel from ekd_distill_model.py")
    
    else:
        raise ValueError(f"Unknown student type: {config.student_type}")
    
    # 参数量统计
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  - Total params: {total_params:,}")
    logger.info(f"  - Trainable params: {trainable_params:,}")
    
    return model


def _build_classification_model(config: EKDDistillationConfig, logger: logging.Logger) -> nn.Module:
    """
    构建简单的分类模型（不使用知识蒸馏）
    
    Args:
        config: EKD 配置
        logger: 日志器
    
    Returns:
        分类模型
    """
    from src.models.student.logits_fusion_baseline import build_logits_fusion_baseline
    
    model = build_logits_fusion_baseline(
        pretrained=None,
        freeze_encoder=False,
        use_srm=False,
        use_frequency=False,
        use_swin=True,
        hidden_dim=768,
        dropout=0.2,
        fusion_type='learned'
    )
    
    logger.info(f"  ✓ Using LogitsFusionBaseline (Dino + Swin, no distillation)")
    
    return model


def build_optimizer_and_scheduler(
    model: nn.Module,
    config: EKDDistillationConfig,
    logger: logging.Logger,
    num_train_batches: int,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """
    构建优化器和调度器
    
    Args:
        model: 学生模型
        config: EKD 配置
        logger: 日志器
        num_train_batches: 每个 epoch 的训练 batch 数
    
    Returns:
        optimizer, scheduler
    """
    logger.info(f"[Optimizer] Building AdamW optimizer (lr={config.learning_rate})")
    
    # 优化器 - 使用有意义的参数组名称
    # 注意：EKD 模型不使用 LoRA，所以使用统一的优化器
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.999),
    )
    
    # 为参数组设置名称（用于日志显示）
    for param_group in optimizer.param_groups:
        param_group['name'] = 'Classifier'  # EKD 模型统一使用 Classifier 名称
    
    # 调度器
    # 注意：scheduler.step() 在每个 batch 后调用，所以 T_max 应该是总 step 数
    total_steps = num_train_batches * config.num_epochs
    logger.info(f"[Scheduler] Building CosineAnnealingLR scheduler (T_max={total_steps} steps = {num_train_batches} batches/epoch × {config.num_epochs} epochs)")
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=config.cosine_eta_min,
    )
    
    return optimizer, scheduler


def main():
    """主训练流程"""
    args = parse_args()
    
    # 1. 加载配置
    if args.config:
        config = EKDDistillationConfig.from_yaml(args.config)
    else:
        config = EKDDistillationConfig()
    
    # 用命令行参数覆盖配置
    config = merge_args_to_config(config, args)
    
    # 2. 设置随机种子
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    
    # 3. 日志系统（在记录日志之前先创建 logger）
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'ekd_distillation_{timestamp}.log'
    log_file_path = os.path.join(config.save_dir, log_filename)
    logger = setup_logger(
        name='train_ekd',
        log_file=log_file_path,
        level=logging.INFO,
        console_output=True
    )
    
    # 4. 设备配置
    device = torch.device(args.device if args.device else 'cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"[Device] Using {device}")
    
    logger.info("=" * 80)
    if config.use_knowledge_distillation:
        logger.info("EKD Evidence Knowledge Distillation Training")
    else:
        logger.info("Pure Classification Training (No Knowledge Distillation)")
    logger.info("=" * 80)
    
    # 5. 保存配置
    save_training_config(config, config.save_dir, logger)
    
    # 6. 构建学生模型
    student_model = build_student_model(config, logger)
    student_model.to(device)
    
    # 7. 构建数据加载器（先于优化器和调度器，以便获取 batch 数）
    logger.info("[Data] Building dataloaders...")
    train_loader, val_loader = build_dataloaders(config, device)
    logger.info(f"✓ Train loader: {len(train_loader)} batches")
    logger.info(f"✓ Val loader: {len(val_loader)} batches")
    
    # 8. 构建优化器和调度器
    optimizer, scheduler = build_optimizer_and_scheduler(student_model, config, logger, len(train_loader))
    
    if config.use_knowledge_distillation:
        # ========== 蒸馏训练模式 ==========
        logger.info("[Mode] Knowledge Distillation")
        
        # 加载教师模型
        teacher_dino = load_teacher_model(
            checkpoint_path=config.teacher_dino_path,
            model_builder=build_dino_teacher,
            device=device,
            logger=logger,
            is_dino=True
        )
        
        teacher_swin = load_teacher_model(
            checkpoint_path=config.teacher_swin_path,
            model_builder=build_swin_teacher,
            device=device,
            logger=logger,
            is_dino=False
        )
        
        logger.info("✓ Teacher models loaded (Dino + Swin)")
        
        # 创建蒸馏训练器
        trainer = build_ekd_trainer(
            config=config,
            student_model=student_model,
            teacher_dino=teacher_dino,
            teacher_swin=teacher_swin,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            logger=logger,
            use_amp=config.amp,
            save_dir=config.save_dir,
        )
    else:
        # ========== 纯训练模式 ==========
        logger.info("[Mode] Pure Classification Training")
        
        # 创建自定义损失函数适配器（处理模型输出的字典格式）
        class ClassificationLossAdapter(nn.Module):
            """分类损失适配器：处理字典输出格式的 CrossEntropyLoss"""
            def __init__(self):
                super().__init__()
                self.criterion = nn.CrossEntropyLoss()
            
            def forward(self, model_output, labels, **kwargs):
                # 从模型输出中提取 logits
                if isinstance(model_output, dict):
                    logits = model_output.get('logits')
                    if logits is None:
                        raise RuntimeError("模型输出中缺少 'logits' 键")
                else:
                    logits = model_output
                
                # 确保 labels 是 1D 张量 [B]
                if labels.dim() == 2:
                    labels = labels.squeeze(1)
                elif labels.dim() > 2:
                    labels = labels.view(-1)
                
                return self.criterion(logits, labels)
        
        criterion = ClassificationLossAdapter()
        logger.info(f"[Loss] Using CrossEntropyLoss (with adapter)")
        
        # 创建普通训练器
        trainer = Trainer(
            config=config,
            model=student_model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            logger=logger,
            use_amp=config.amp,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            save_dir=config.save_dir,
            teacher_type='student',
            use_pcgrad=config.use_pcgrad,
            pcgrad_eps=config.pcgrad_eps,
        )
    
    logger.info("")
    logger.info("=" * 80)
    logger.info("Starting EKD Training")
    logger.info("=" * 80)
    
    # 11. 开始训练
    trainer.train()
    
    # 12. 保存最终模型
    if config.use_knowledge_distillation:
        final_checkpoint = {
            'config': config.__dict__,
            'model_state_dict': student_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'teacher_dino_path': config.teacher_dino_path,
            'teacher_swin_path': config.teacher_swin_path,
        }
    else:
        final_checkpoint = {
            'config': config.__dict__,
            'model_state_dict': student_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
        }
    
    final_path = os.path.join(config.save_dir, 'student_final.pth')
    torch.save(final_checkpoint, final_path)
    logger.info(f"  Final model saved to {final_path}")
    logger.info("=" * 80)
    logger.info("EKD Training Completed Successfully!")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
