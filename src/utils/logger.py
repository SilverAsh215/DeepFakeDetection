"""
Logging utilities for DeepFake Detection with Rich console support.

This module provides enhanced logging capabilities using the Rich library
for beautiful console output while maintaining standard file logging.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

from rich.console import Console
from rich.logging import RichHandler

__all__ = [
    'setup_logger',
    'LoggerMixin',
    'LogFormatter',
    'LogBox',
    'LogStyles',
    'format_epoch_summary',
    'format_gpu_memory_info',
    'format_performance_stats',
    'format_gradient_stats',
    'format_training_summary',
    'format_data_augmentation_info',
    'format_checkpoint_info'
]

_LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
_LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

_console = Console()


# ============================================================================
# 统一的日志样式配置
# ============================================================================

class LogStyles:
    """统一的日志样式配置"""
    
    # 边框宽度
    BOX_WIDTH = 120
    HEADER_WIDTH = 120
    SEPARATOR_WIDTH = 120
    
    # 边框样式字符
    BOX_CHARS = {
        'double': {
            'tl': '╔', 'tr': '╗', 'bl': '╚', 'br': '╝',
            'h': '═', 'v': '║', 'lt': '╠', 'rt': '╣',
            'tt': '╤', 'bb': '╧', 'cross': '╬'
        },
        'single': {
            'tl': '┌', 'tr': '┐', 'bl': '└', 'br': '┘',
            'h': '─', 'v': '│', 'lt': '├', 'rt': '┤',
            'tt': '┬', 'bb': '┴', 'cross': '┼'
        },
        'rounded': {
            'tl': '╭', 'tr': '╮', 'bl': '╰', 'br': '╯',
            'h': '─', 'v': '│', 'lt': '├', 'rt': '┤',
            'tt': '┬', 'bb': '┴', 'cross': '┼'
        }
    }
    
    # 颜色方案
    COLORS = {
        # 主要颜色
        'primary': 'cyan',
        'secondary': 'blue',
        
        # 状态颜色
        'success': 'green',
        'warning': 'yellow',
        'danger': 'red',
        'info': 'blue',
        
        # 强调颜色
        'accent': 'magenta',
        'muted': 'dim',
        
        # 训练相关
        'train': 'green',
        'val': 'yellow',
        'test': 'blue',
        
        # 指标颜色
        'loss': 'red',
        'acc': 'green',
        'auc': 'blue',
    }
    
    # 标签系统
    LABELS = {
        # 阶段标签
        'configuration': '[Configuration]',
        'model': '[Model]',
        'data': '[Data]',
        'loss': '[Loss]',
        'optimizer': '[Optimizer]',
        'training': '[Training]',
        
        # 训练阶段
        'train_losses': '[TRAIN LOSSES]',
        'train': '[TRAIN]',
        'val_losses': '[VAL LOSSES]',
        'val': '[VAL]',
        'test': '[TEST]',
        
        # 特殊标签
        'confusion_matrix': '[Confusion Matrix]',
        'gradient': '[Gradient]',
        'performance': '[Performance]',
        'checkpoint': '[Checkpoint]',
        'summary': '[Summary]',
    }
    
    # 图标系统
    ICONS = {
        # 阶段图标
        'configuration': '⚙️',
        'model': '🧠',
        'data': '📊',
        'loss': '📉',
        'optimizer': '⚡',
        'training': '🚀',
        'validation': '📈',
        'testing': '🔬',
        'checkpoint': '💾',
        'summary': '📝',
        
        # 指标图标
        'loss': '📉',
        'accuracy': '🎯',
        'auc': '📊',
        'f1': '⚖️',
        'precision': '🎖️',
        'recall': '📥',
        
        # 状态图标
        'success': '✅',
        'warning': '⚠️',
        'error': '❌',
        'info': 'ℹ️',
        'star': '✨',
        'fire': '🔥',
        'search': '🔍',  # 阈值搜索图标
    }


# ============================================================================
# 日志格式化类
# ============================================================================


class LogFormatter:
    """
    日志格式化工具类，提供统一的日志格式化功能
    
    Example:
        >>> formatter = LogFormatter()
        >>> logger.info(formatter.format_box("Title", "Content"))
    """
    
    # 边框字符（向后兼容，使用 LogStyles）
    BOX_CHARS = LogStyles.BOX_CHARS
    
    # 颜色映射（向后兼容，使用 LogStyles）
    COLOR_MAP = LogStyles.COLORS
    
    @staticmethod
    def format_time(seconds: float) -> str:
        """
        格式化时间为可读字符串
        
        Args:
            seconds: 秒数
            
        Returns:
            格式化后的时间字符串（如：1:23:45 或 23:45）
        """
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        
        if hours > 0:
            return f"{hours}:{minutes:02d}:{secs:02d}"
        else:
            return f"{minutes}:{secs:02d}"
    
    @classmethod
    def format_box(cls, title: str, content: str, width: int = 80, style: str = 'double') -> str:
        """
        格式化内容为带边框的盒子
        
        Args:
            title: 标题
            content: 内容
            width: 宽度
            style: 边框样式（single/double/thick）
            
        Returns:
            格式化后的字符串
        """
        chars = cls.BOX_CHARS.get(style, cls.BOX_CHARS['double'])
        
        lines = content.split('\n')
        max_width = max(len(line) for line in lines) if lines else 0
        box_width = max(width, max_width + 4)
        
        result = []
        result.append(f"{chars['tl']}{chars['h'] * (box_width - 2)}{chars['tr']}")
        result.append(f"{chars['v']} {title.center(box_width - 4)} {chars['v']}")
        result.append(f"{chars['lt']}{chars['h'] * (box_width - 2)}{chars['rt']}")
        
        for line in lines:
            padded = line.ljust(box_width - 4)
            result.append(f"{chars['v']} {padded} {chars['v']}")
        
        result.append(f"{chars['bl']}{chars['h'] * (box_width - 2)}{chars['br']}")
        
        return '\n'.join(result)
    
    @classmethod
    def format_separator(cls, width: int = 80, char: str = '═') -> str:
        """
        格式化分隔线
        
        Args:
            width: 宽度
            char: 字符
            
        Returns:
            分隔线字符串
        """
        return char * width
    
    @classmethod
    def colorize(cls, text: str, color: str) -> str:
        """
        为文本添加 Rich 颜色标记
        
        Args:
            text: 文本
            color: 颜色名称
            
        Returns:
            带 Rich 标记的文本
        """
        color_name = cls.COLOR_MAP.get(color, color)
        return f"[{color_name}]{text}[/{color_name}]"
    
    @classmethod
    def format_label(cls, label: str, text: str = '') -> str:
        """
        格式化标签
        
        Args:
            label: 标签（如：TRAIN, VAL）
            text: 文本内容
            
        Returns:
            格式化后的字符串
        """
        if text:
            return f"[bold]{label}[/bold] {text}"
        else:
            return f"[bold]{label}[/bold]"


class LogBox:
    """
    日志盒子绘制工具，用于绘制复杂的边框和表格
    
    Example:
        >>> box = LogBox(width=120)
        >>> box.add_header("Epoch Summary")
        >>> box.add_row("Time: 1:23:45 | LR: 5e-05")
        >>> box.render(logger)
    """
    
    def __init__(self, width: int = 120, style: str = 'double'):
        """
        初始化 LogBox
        
        Args:
            width: 盒子宽度
            style: 边框样式（single/double/thick）
        """
        self.width = width
        self.style = style
        self.chars = LogFormatter.BOX_CHARS.get(style, LogFormatter.BOX_CHARS['double'])
        self.lines = []
    
    def add_header(self, text: str):
        """添加标题行"""
        self.lines.append(f"║  {text}")
    
    def add_row(self, text: str, indent: int = 0):
        """添加内容行"""
        prefix = ' ' * indent
        self.lines.append(f"║  {prefix}{text}")
    
    def add_empty(self):
        """添加空行"""
        self.lines.append(f"║")
    
    def add_separator(self, char: str = '─'):
        """添加分隔线"""
        self.lines.append(f"╠{char * (self.width - 1)}┤")
    
    def render(self, logger) -> None:
        """
        渲染盒子到日志
        
        Args:
            logger: 日志记录器
        """
        if not self.lines:
            return
        
        # 顶部边框
        logger.info(f"╔{'═' * (self.width - 1)}╗")
        
        # 内容
        for line in self.lines:
            # 填充到固定宽度
            content = line[1:]  # 移除开头的 ║
            padded = content.ljust(self.width - 3)
            logger.info(f"║ {padded} ║")
        
        # 底部边框
        logger.info(f"╚{'═' * (self.width - 1)}╝")


def format_epoch_summary(
    epoch: int,
    total_epochs: int,
    elapsed_time: float,
    lrs: list,  # 改为接收学习率列表
    train_loss: float,
    train_loss_dict: dict,
    train_metrics: dict,
    val_loss: float,
    val_loss_dict: dict,
    val_metrics: dict,
    config=None,
    model=None  # 新增：用于获取温度参数
) -> str:
    """
    格式化 epoch 总结信息（使用统一样式）
    
    Args:
        epoch: 当前 epoch
        total_epochs: 总 epoch 数
        elapsed_time: 耗时（秒）
        lrs: 学习率列表（支持分层学习率）
        train_loss: 训练损失
        train_loss_dict: 训练损失分解
        train_metrics: 训练指标
        val_loss: 验证损失
        val_loss_dict: 验证损失分解
        val_metrics: 验证指标
        config: 配置对象（用于获取 lambda 等参数）
        model: 模型对象（用于获取温度参数等诊断信息）
        
    Returns:
        格式化后的字符串
    """
    width = LogStyles.BOX_WIDTH
    
    # 提取指标
    train_acc = train_metrics.get('accuracy', 0)
    train_auc = train_metrics.get('auc', 0)
    train_ap = train_metrics.get('ap', 0)  # Average Precision
    train_ai_recall = train_metrics.get('ai_recall', 0)
    
    val_acc = val_metrics.get('accuracy', 0)
    val_auc = val_metrics.get('auc', 0)
    val_ap = val_metrics.get('ap', 0)  # Average Precision
    val_f1 = val_metrics.get('f1', 0)
    val_f1_macro = val_metrics.get('f1_macro', 0)
    val_precision = val_metrics.get('precision', 0)
    val_ai_recall = val_metrics.get('ai_recall', 0)
    val_specificity = val_metrics.get('specificity', 0)
    val_fpr = val_metrics.get('fpr', 0)
    val_mcc = val_metrics.get('mcc', 0)
    val_balanced_acc = val_metrics.get('balanced_accuracy', 0)
    val_kappa = val_metrics.get('kappa', 0)
    
    # 混淆矩阵（compute_metrics 返回扁平的 tp, tn, fp, fn）
    tp = val_metrics.get('tp', 0)
    tn = val_metrics.get('tn', 0)
    fp = val_metrics.get('fp', 0)
    fn = val_metrics.get('fn', 0)
    total = tp + tn + fp + fn
    
    # 格式化时间
    time_str = LogFormatter.format_time(elapsed_time)
    
    # 构建输出（使用统一标签和颜色）
    lines = []
    lines.append("")
    lines.append(f"╭{'─' * width}╮")
    
    # 标题行（使用统一图标）
    # 注意：epoch 已经从 1 开始计数，不需要再加 1
    lines.append(f"║  [bold {LogStyles.COLORS['primary']}]{LogStyles.ICONS['validation']} Epoch [{epoch:3d}/{total_epochs}]  │  Time: {time_str}[/bold {LogStyles.COLORS['primary']}]")
    
    # 显示所有学习率（分层学习率）
    if len(lrs) > 0:
        lr_info = []
        # 根据学习率数量动态生成标签
        if len(lrs) == 1:
            # 单一学习率（EKD 学生模型场景）
            lr_info.append(f"LR: {lrs[0]:.2e}")
        else:
            # 分层学习率（多参数组场景）
            for i, lr_val in enumerate(lrs[:3]):  # 最多显示 3 个
                label = f'Group{i+1}'
                lr_info.append(f"{label}: {lr_val:.2e}")
        lines.append(f"║  [bold {LogStyles.COLORS['info']}]{LogStyles.ICONS['info']} Learning Rates: {'  │  '.join(lr_info)}[/bold {LogStyles.COLORS['info']}]")
    
    # 🔧 显示校准参数（偏置 + 温度，用于概率校准）
    if model is not None:
        if hasattr(model, 'get_calibration_params'):
            bias, temperature = model.get_calibration_params()
            lines.append(f"║  [bold {LogStyles.COLORS['info']}]{LogStyles.ICONS['info']} Calibration: bias={bias:+.4f}, T={temperature:.4f}[/bold {LogStyles.COLORS['info']}]")
        elif hasattr(model, 'get_temperature'):
            temperature = model.get_temperature()
            lines.append(f"║  [bold {LogStyles.COLORS['info']}]{LogStyles.ICONS['info']} Temperature: T={temperature:.4f}[/bold {LogStyles.COLORS['info']}]")
    
    lines.append(f"├{'─' * width}┤")
    
    # 训练损失（使用统一标签）
    lines.append(f"║  [bold {LogStyles.COLORS['train']}]{LogStyles.LABELS['train_losses']}[/bold {LogStyles.COLORS['train']}]")
    if train_loss_dict and len(train_loss_dict) > 0:
        loss_parts = []
        for key, value in train_loss_dict.items():
            # 跳过 total_loss，因为最后会单独显示
            if key == 'total_loss':
                continue
            
            # EKD 证据知识蒸馏损失（7 个分量）- 使用简化名称
            if key == 'nll_loss' or key == 'edl_nll_loss':
                lambda_nll = getattr(config, 'lambda_nll', 1.0) if config else 1.0
                loss_parts.append(f"NLL: {value:.4f}(×{lambda_nll:.3f})")
            elif key == 'evidence_loss' or key == 'expected_loss':
                lambda_evidence = getattr(config, 'lambda_evidence', 0.5) if config else 0.5
                loss_parts.append(f"Evd: {value:.4f}(×{lambda_evidence:.3f})")
            elif key == 'variance_loss':
                lambda_variance = getattr(config, 'lambda_variance', 0.1) if config else 0.1
                loss_parts.append(f"Var: {value:.4f}(×{lambda_variance:.3f})")
            elif key == 'uncertainty_loss':
                lambda_uncertainty = getattr(config, 'lambda_uncertainty', 0.1) if config else 0.1
                loss_parts.append(f"Unc: {value:.4f}(×{lambda_uncertainty:.3f})")
            elif key == 'logits_loss':
                lambda_logits = getattr(config, 'lambda_logits', 0.3) if config else 0.3
                loss_parts.append(f"Log: {value:.4f}(×{lambda_logits:.3f})")
            elif key == 'feature_loss':
                lambda_feature = getattr(config, 'lambda_feature', 0.2) if config else 0.2
                loss_parts.append(f"Ft: {value:.4f}(×{lambda_feature:.3f})")
            elif key == 'calibration_loss':
                lambda_calibration = getattr(config, 'lambda_calibration', 0.1) if config else 0.1
                loss_parts.append(f"Cal: {value:.4f}(×{lambda_calibration:.3f})")
            # 传统损失类型（向后兼容）
            elif 'main' in key.lower():
                loss_parts.append(f"Main: {value:.4f}")
            elif 'kl' in key.lower() and 'lambda' not in key.lower():
                # EDL KL 损失（Evidence Deep Learning）
                # 匹配：loss_kl, edl_kl, kl_loss 等
                if 'lambda_kl' in train_loss_dict:
                    # 可学习的权重
                    lambda_val = train_loss_dict['lambda_kl']
                    loss_parts.append(f"EDL-KL: {value:.4f}(×{lambda_val:.3f})")
                else:
                    # 固定权重
                    lambda_val = getattr(config, 'lambda_edl', 0.0) if config else 0.0
                    loss_parts.append(f"EDL-KL: {value:.4f}(×{lambda_val:.3f})")
            elif 'contrastive' in key.lower() and 'lambda' not in key.lower():
                # 检查是否使用了可学习的权重
                if 'lambda_contrastive' in train_loss_dict:
                    # 可学习的权重
                    lambda_val = train_loss_dict['lambda_contrastive']
                    loss_parts.append(f"Contrastive: {value:.4f}(×{lambda_val:.3f})")
                else:
                    # 固定权重
                    lambda_val = getattr(config, 'lambda_contrastive', 0.0) if config else 0.0
                    loss_parts.append(f"Contrastive: {value:.4f}(×{lambda_val:.3f})")
            elif 'domain' in key.lower():
                pass  # 域适应损失已移除
        
        loss_parts.append(f"Total: {train_loss:.4f}")
        
        # 每行最多显示 4 个损失分量
        lines.append(f"║    [bold]Loss Components:[/bold]")
        for i in range(0, len(loss_parts), 4):
            chunk = loss_parts[i:i + 4]
            lines.append(f"║      {'  │  '.join(chunk)}")
    else:
        lines.append(f"║    Total: {train_loss:.4f}")
    
    # 训练指标
    lines.append(f"║")
    lines.append(f"║  [bold {LogStyles.COLORS['train']}]{LogStyles.LABELS['train']}[/bold {LogStyles.COLORS['train']}] Loss: {train_loss:.4f}  │  Acc: {train_acc:.4f}  │  AUC: {train_auc:.4f}  │  AP: {train_ap:.4f}  │  AI Recall: {train_ai_recall:.3f}")
    
    # 验证损失（使用统一标签）
    lines.append(f"║")
    lines.append(f"║  [bold {LogStyles.COLORS['val']}]{LogStyles.LABELS['val_losses']}[/bold {LogStyles.COLORS['val']}]")
    if val_loss_dict and len(val_loss_dict) > 0:
        val_loss_parts = []
        for key, value in val_loss_dict.items():
            # 跳过 total_loss，因为最后会单独显示
            if key == 'total_loss':
                continue
            
            # EKD 证据知识蒸馏损失（7 个分量）- 使用简化名称
            if key == 'nll_loss' or key == 'edl_nll_loss':
                lambda_nll = getattr(config, 'lambda_nll', 1.0) if config else 1.0
                val_loss_parts.append(f"NLL: {value:.4f}(×{lambda_nll:.3f})")
            elif key == 'evidence_loss' or key == 'expected_loss':
                lambda_evidence = getattr(config, 'lambda_evidence', 0.5) if config else 0.5
                val_loss_parts.append(f"Evd: {value:.4f}(×{lambda_evidence:.3f})")
            elif key == 'variance_loss':
                lambda_variance = getattr(config, 'lambda_variance', 0.1) if config else 0.1
                val_loss_parts.append(f"Var: {value:.4f}(×{lambda_variance:.3f})")
            elif key == 'uncertainty_loss':
                lambda_uncertainty = getattr(config, 'lambda_uncertainty', 0.1) if config else 0.1
                val_loss_parts.append(f"Unc: {value:.4f}(×{lambda_uncertainty:.3f})")
            elif key == 'logits_loss':
                lambda_logits = getattr(config, 'lambda_logits', 0.3) if config else 0.3
                val_loss_parts.append(f"Log: {value:.4f}(×{lambda_logits:.3f})")
            elif key == 'feature_loss':
                lambda_feature = getattr(config, 'lambda_feature', 0.2) if config else 0.2
                val_loss_parts.append(f"Ft: {value:.4f}(×{lambda_feature:.3f})")
            elif key == 'calibration_loss':
                lambda_calibration = getattr(config, 'lambda_calibration', 0.1) if config else 0.1
                val_loss_parts.append(f"Cal: {value:.4f}(×{lambda_calibration:.3f})")
            # 传统损失类型（向后兼容）
            elif 'main' in key.lower():
                val_loss_parts.append(f"Main: {value:.4f}")
            elif 'kl' in key.lower() and 'lambda' not in key.lower():
                # EDL 损失（Evidence Deep Learning）
                # 匹配：loss_kl, edl_kl, kl_loss 等
                if 'lambda_kl' in val_loss_dict:
                    # 可学习的权重
                    lambda_val = val_loss_dict['lambda_kl']
                    val_loss_parts.append(f"EDL-KL: {value:.4f}(×{lambda_val:.3f})")
                else:
                    # 固定权重
                    lambda_val = getattr(config, 'lambda_edl', 0.0) if config else 0.0
                    val_loss_parts.append(f"EDL-KL: {value:.4f}(×{lambda_val:.3f})")
            elif 'contrastive' in key.lower() and 'lambda' not in key.lower():
                # 检查是否使用了可学习的权重（与训练集逻辑一致）
                if 'lambda_contrastive' in val_loss_dict:
                    # 可学习的权重
                    lambda_val = val_loss_dict['lambda_contrastive']
                    val_loss_parts.append(f"Contrastive: {value:.4f}(×{lambda_val:.3f})")
                else:
                    # 固定权重
                    lambda_val = getattr(config, 'lambda_contrastive', 0.0) if config else 0.0
                    val_loss_parts.append(f"Contrastive: {value:.4f}(×{lambda_val:.3f})")
            elif 'domain' in key.lower():
                pass  # 域适应损失已移除
        
        val_loss_parts.append(f"Total: {val_loss:.4f}")
        
        # 每行最多显示 4 个损失分量
        lines.append(f"║    [bold]Loss Components:[/bold]")
        for i in range(0, len(val_loss_parts), 4):
            chunk = val_loss_parts[i:i + 4]
            lines.append(f"║      {'  │  '.join(chunk)}")
    else:
        lines.append(f"║    Total: {val_loss:.4f}")
    
    # 验证指标（使用统一标签）
    lines.append(f"║")
    lines.append(f"║  [bold {LogStyles.COLORS['val']}]{LogStyles.LABELS['val']}[/bold {LogStyles.COLORS['val']}] Loss: {val_loss:.4f}  │  Acc: {val_acc:.4f}  │  AUC: {val_auc:.4f}  │  AP: {val_ap:.4f}")
    lines.append(f"║      F1: {val_f1:.4f}  │  F1 Macro: {val_f1_macro:.4f}  │  Precision: {val_precision:.4f}  │  Specificity: {val_specificity:.3f}  │  FPR: {val_fpr:.4f}")
    lines.append(f"║      MCC: {val_mcc:.4f}  │  Balanced Acc: {val_balanced_acc:.4f}  │  Kappa: {val_kappa:.4f}")
    
    # 🔍 最佳阈值信息（如果存在）
    if 'best_threshold' in val_metrics:
        best_thresh = val_metrics['best_threshold']
        best_f1 = val_metrics['best_threshold_f1']
        best_acc = val_metrics['best_threshold_acc']
        default_f1 = val_metrics.get('f1', 0)
        default_acc = val_metrics.get('accuracy', 0)
        
        f1_improve = best_f1 - default_f1
        acc_improve = best_acc - default_acc
        
        lines.append(f"║  [bold {LogStyles.COLORS['accent']}]{LogStyles.ICONS['search']} Optimal Threshold[/bold {LogStyles.COLORS['accent']}]")
        lines.append(f"║      Best: {best_thresh:.3f} (F1={best_f1:.4f}, Acc={best_acc:.4f})  │  Default (0.5): F1={default_f1:.4f}, Acc={default_acc:.4f}")
        lines.append(f"║      Improvement: F1 [green]+{f1_improve:.4f}[/green]  │  Acc [green]+{acc_improve:.4f}[/green]" if f1_improve > 0 else f"║      Improvement: F1 [red]{f1_improve:.4f}[/red]  │  Acc [red]{acc_improve:.4f}[/red]")
    
    # 混淆矩阵（使用统一标签）
    if total > 0:
        lines.append(f"║  [bold {LogStyles.COLORS['accent']}]{LogStyles.LABELS['confusion_matrix']}[/bold {LogStyles.COLORS['accent']}]")
        lines.append(f"║      TP: {tp:5d} (True Positive)  │  FN: {fn:5d} (False Negative)")
        lines.append(f"║      FP: {fp:5d} (False Positive) │  TN: {tn:5d} (True Negative)")
        lines.append(f"║      Total Samples: {total:,}")
    
    lines.append(f"╰{'─' * width}╯")
    lines.append("")
    
    return '\n'.join(lines)


def format_gpu_memory_info(allocated: float, reserved: float, total: float) -> str:
    """
    格式化 GPU 内存使用信息
    
    Args:
        allocated: 已分配内存（GB）
        reserved: 已预留内存（GB）
        total: 总内存（GB）
        
    Returns:
        格式化后的字符串
    """
    width = LogStyles.BOX_WIDTH
    usage_percent = (allocated / total) * 100 if total > 0 else 0
    
    lines = []
    lines.append("")
    lines.append(f"╭{'─' * width}╮")
    lines.append(f"║  [bold {LogStyles.COLORS['info']}]{LogStyles.ICONS['info']} GPU Memory Usage[/bold {LogStyles.COLORS['info']}]")
    lines.append(f"├{'─' * width}┤")
    lines.append(f"║  Allocated: {allocated:.2f} GB ({usage_percent:.1f}%)  │  Reserved: {reserved:.2f} GB  │  Total: {total:.2f} GB")
    
    # 添加使用率条形图
    bar_width = 50
    filled = int(bar_width * usage_percent / 100)
    bar = '█' * filled + '░' * (bar_width - filled)
    lines.append(f"║  [{bar}] {usage_percent:.1f}%")
    
    lines.append(f"╰{'─' * width}╯")
    lines.append("")
    
    return '\n'.join(lines)


def format_performance_stats(
    samples_per_sec: float,
    batches_per_sec: float,
    data_load_time: float,
    batch_process_time: float,
    total_time: float
) -> str:
    """
    格式化性能统计信息
    
    Args:
        samples_per_sec: 每秒处理样本数
        batches_per_sec: 每秒处理批次数量
        data_load_time: 数据加载时间（秒）
        batch_process_time: 批次处理时间（秒）
        total_time: 总时间（秒）
        
    Returns:
        格式化后的字符串
    """
    width = LogStyles.BOX_WIDTH
    
    # 计算时间占比
    data_load_percent = (data_load_time / total_time) * 100 if total_time > 0 else 0
    process_percent = (batch_process_time / total_time) * 100 if total_time > 0 else 0
    
    lines = []
    lines.append("")
    lines.append(f"╭{'─' * width}╮")
    lines.append(f"║  [bold {LogStyles.COLORS['accent']}]{LogStyles.ICONS['fire']} Performance Statistics[/bold {LogStyles.COLORS['accent']}]")
    lines.append(f"├{'─' * width}┤")
    lines.append(f"║  Throughput: {samples_per_sec:.2f} samples/sec  │  {batches_per_sec:.2f} batches/sec")
    lines.append(f"║")
    lines.append(f"║  Data Loading: {data_load_time:.2f}s ({data_load_percent:.1f}%)  │  Processing: {batch_process_time:.2f}s ({process_percent:.1f}%)")
    
    # 添加时间分布条形图
    bar_width = 40
    data_bar = int(bar_width * data_load_percent / 100)
    process_bar = int(bar_width * process_percent / 100)
    
    data_vis = '█' * data_bar + '░' * (bar_width - data_bar)
    process_vis = '█' * process_bar + '░' * (bar_width - process_bar)
    
    lines.append(f"║  Data Load:  [{data_vis}] {data_load_percent:.1f}%")
    lines.append(f"║  Processing: [{process_vis}] {process_percent:.1f}%")
    
    lines.append(f"╰{'─' * width}╯")
    lines.append("")
    
    return '\n'.join(lines)


def format_gradient_stats(
    grad_norm: float,
    max_grad: float,
    min_grad: float,
    mean_grad: float,
    std_grad: float,
    clipped: bool = False
) -> str:
    """
    格式化梯度统计信息
    
    Args:
        grad_norm: 梯度范数
        max_grad: 最大梯度值
        min_grad: 最小梯度值
        mean_grad: 平均梯度值
        std_grad: 梯度标准差
        clipped: 是否进行了梯度裁剪
        
    Returns:
        格式化后的字符串
    """
    width = LogStyles.BOX_WIDTH
    
    lines = []
    lines.append("")
    lines.append(f"╭{'─' * width}╮")
    lines.append(f"║  [bold {LogStyles.COLORS['warning']}]{LogStyles.ICONS['info']} Gradient Statistics[/bold {LogStyles.COLORS['warning']}]")
    lines.append(f"├{'─' * width}┤")
    lines.append(f"║  Norm: {grad_norm:.4f}  │  Max: {max_grad:.4f}  │  Min: {min_grad:.4f}")
    lines.append(f"║  Mean: {mean_grad:.6f}  │  Std: {std_grad:.4f}")
    
    if clipped:
        lines.append(f"║  [bold {LogStyles.COLORS['danger']}]{LogStyles.ICONS['warning']} Gradient Clipping Applied[/bold {LogStyles.COLORS['danger']}]")
    
    lines.append(f"╰{'─' * width}╯")
    lines.append("")
    
    return '\n'.join(lines)


def format_training_summary(
    config,
    model_info: dict,
    dataset_info: dict,
    hardware_info: dict
) -> str:
    """
    格式化训练前摘要信息
    
    Args:
        config: 配置对象
        model_info: 模型信息字典
        dataset_info: 数据集信息字典
        hardware_info: 硬件信息字典
        
    Returns:
        格式化后的字符串
    """
    width = LogStyles.HEADER_WIDTH
    
    lines = []
    lines.append("")
    lines.append(f"╔{'═' * (width - 2)}╗")
    lines.append(f"║  [bold {LogStyles.COLORS['primary']}]{LogStyles.ICONS['configuration']} Configuration Summary[/bold {LogStyles.COLORS['primary']}]" .center(width - 2) + "  ║")
    lines.append(f"╠{'═' * (width - 2)}╣")
    
    # 模型信息
    lines.append(f"║  [bold {LogStyles.COLORS['info']}]{LogStyles.LABELS['model']}[/bold {LogStyles.COLORS['info']}]")
    lines.append(f"║    Type: {model_info.get('type', 'N/A')}")
    lines.append(f"║    Parameters: {model_info.get('params', 'N/A'):,}")
    lines.append(f"║    Trainable: {model_info.get('trainable', 'N/A'):,}")
    if 'lora' in model_info:
        lines.append(f"║    LoRA: r={model_info['lora'].get('r', 'N/A')}, alpha={model_info['lora'].get('alpha', 'N/A')}")
    
    lines.append(f"║")
    
    # 数据集信息
    lines.append(f"║  [bold {LogStyles.COLORS['info']}]{LogStyles.LABELS['data']}[/bold {LogStyles.COLORS['info']}]")
    lines.append(f"║    Train: {dataset_info.get('train_samples', 'N/A'):,} samples")
    lines.append(f"║    Val: {dataset_info.get('val_samples', 'N/A'):,} samples")
    lines.append(f"║    Batch Size: {config.batch_size}")
    if 'class_ratio' in dataset_info:
        lines.append(f"║    Class Ratio: {dataset_info['class_ratio']}")
    
    lines.append(f"║")
    
    # 优化器信息
    lines.append(f"║  [bold {LogStyles.COLORS['info']}]{LogStyles.LABELS['optimizer']}[/bold {LogStyles.COLORS['info']}]")
    lines.append(f"║    Type: {config.optimizer_type if hasattr(config, 'optimizer_type') else 'AdamW'}")
    lines.append(f"║    Learning Rate: {config.learning_rate}")
    lines.append(f"║    Weight Decay: {config.weight_decay if hasattr(config, 'weight_decay') else 0.01}")
    
    lines.append(f"║")
    
    # 硬件信息
    lines.append(f"║  [bold {LogStyles.COLORS['info']}][Hardware][/bold {LogStyles.COLORS['info']}]")
    lines.append(f"║    Device: {hardware_info.get('device', 'N/A')}")
    if 'gpu_name' in hardware_info:
        lines.append(f"║    GPU: {hardware_info['gpu_name']}")
    lines.append(f"║    GPU Memory: {hardware_info.get('gpu_memory', 'N/A'):.2f} GB")
    lines.append(f"║    CPU Cores: {hardware_info.get('cpu_cores', 'N/A')}")
    
    lines.append(f"║")
    
    # 训练配置
    lines.append(f"║  [bold {LogStyles.COLORS['info']}][Training][/bold {LogStyles.COLORS['info']}]")
    lines.append(f"║    Epochs: {config.num_epochs}")
    lines.append(f"║    Early Stopping: {'Enabled' if hasattr(config, 'early_stopping_patience') else 'Disabled'}")
    lines.append(f"║    AMP: {'Enabled' if hasattr(config, 'use_amp') and config.use_amp else 'Disabled'}")
    lines.append(f"║    Gradient Accumulation: {config.gradient_accumulation_steps if hasattr(config, 'gradient_accumulation_steps') else 1}")
    
    lines.append(f"╚{'═' * (width - 2)}╝")
    lines.append("")
    
    return '\n'.join(lines)


def format_data_augmentation_info(
    augmentation_config: dict,
    dataset_stats: dict
) -> str:
    """
    格式化数据增强信息
    
    Args:
        augmentation_config: 数据增强配置
        dataset_stats: 数据集统计信息
        
    Returns:
        格式化后的字符串
    """
    width = LogStyles.BOX_WIDTH
    
    lines = []
    lines.append("")
    lines.append(f"╭{'─' * width}╮")
    lines.append(f"║  [bold {LogStyles.COLORS['info']}]{LogStyles.ICONS['data']} Data Augmentation[/bold {LogStyles.COLORS['info']}]")
    lines.append(f"├{'─' * width}┤")
    
    # 增强方法
    lines.append(f"║  [bold]Enabled Augmentations:[/bold]")
    for aug_name, aug_params in augmentation_config.items():
        if aug_params.get('enabled', False):
            status = '✓'
            params_str = ', '.join(f"{k}={v}" for k, v in aug_params.items() if k != 'enabled')
            lines.append(f"║    {status} {aug_name}: {params_str}")
    
    lines.append(f"║")
    
    # 数据集统计
    if 'class_distribution' in dataset_stats:
        class_dist = dataset_stats['class_distribution']
        lines.append(f"║  [bold]Class Distribution:[/bold]")
        for class_name, count in class_dist.items():
            lines.append(f"║    • {class_name}: {count:,} samples")
    
    if 'image_size_stats' in dataset_stats:
        size_stats = dataset_stats['image_size_stats']
        lines.append(f"║")
        lines.append(f"║  [bold]Image Size Stats:[/bold]")
        lines.append(f"║    Min: {size_stats.get('min', 'N/A')}  │  Max: {size_stats.get('max', 'N/A')}  │  Mean: {size_stats.get('mean', 'N/A')}")
    
    lines.append(f"╰{'─' * width}╯")
    lines.append("")
    
    return '\n'.join(lines)


def format_checkpoint_info(
    checkpoint_path: str,
    reason: str,
    metrics: dict,
    epoch: int
) -> str:
    """
    格式化 checkpoint 保存信息
    
    Args:
        checkpoint_path: 保存路径
        reason: 保存原因（best/best_auc/early_stop/regular）
        metrics: 指标字典
        epoch: 当前 epoch
        
    Returns:
        格式化后的字符串
    """
    width = LogStyles.BOX_WIDTH
    
    # 根据原因选择图标和颜色
    reason_icons = {
        'best': LogStyles.ICONS['star'],
        'best_auc': LogStyles.ICONS['star'],
        'early_stop': LogStyles.ICONS['warning'],
        'regular': LogStyles.ICONS['checkpoint'],
        'final': LogStyles.ICONS['success']
    }
    
    reason_colors = {
        'best': LogStyles.COLORS['success'],
        'best_auc': LogStyles.COLORS['success'],
        'early_stop': LogStyles.COLORS['warning'],
        'regular': LogStyles.COLORS['info'],
        'final': LogStyles.COLORS['success']
    }
    
    icon = reason_icons.get(reason, LogStyles.ICONS['checkpoint'])
    color = reason_colors.get(reason, LogStyles.COLORS['info'])
    
    lines = []
    lines.append("")
    lines.append(f"╭{'─' * width}╮")
    lines.append(f"║  [bold {color}]{icon} Checkpoint Saved[/bold {color}]")
    lines.append(f"├{'─' * width}┤")
    lines.append(f"║  Path: {checkpoint_path}")
    lines.append(f"║  Reason: {reason.replace('_', ' ').title()}")
    lines.append(f"║  Epoch: {epoch}")
    
    # 关键指标
    if 'accuracy' in metrics:
        lines.append(f"║  Accuracy: {metrics['accuracy']:.4f}")
    if 'auc' in metrics:
        lines.append(f"║  AUC: {metrics['auc']:.4f}")
    if 'loss' in metrics:
        lines.append(f"║  Loss: {metrics['loss']:.4f}")
    
    lines.append(f"╰{'─' * width}╯")
    lines.append("")
    
    return '\n'.join(lines)


def _create_file_formatter() -> logging.Formatter:
    """Create a standard formatter for file handlers."""
    return logging.Formatter(
        _LOG_FORMAT,
        datefmt=_LOG_DATE_FORMAT
    )


def setup_logger(
    name: str,
    log_file: Optional[Union[Path, str]] = None,
    level: int = logging.INFO,
    console_output: bool = True,
    rich_console: bool = True,
) -> logging.Logger:
    """
    Setup a logger with file and console handlers.
    
    Args:
        name: Logger name (typically __name__ or class name)
        log_file: Path to log file. If None, only console logging is used.
                  Supports both Path objects and strings.
        level: Logging level (default: logging.INFO)
        console_output: Whether to output to console (default: True)
        rich_console: Whether to use Rich for console output with colors
                      and enhanced formatting (default: True)
        
    Returns:
        Configured logger instance
        
    Example:
        >>> logger = setup_logger(__name__)
        >>> logger.info("Application started")
        
        >>> logger = setup_logger(__name__, log_file="app.log", rich_console=False)
        >>> logger.error("An error occurred")
    """
    logger = logging.getLogger(name)
    
    if logger.handlers:
        return logger
    
    logger.setLevel(level)
    logger.propagate = False
    
    if log_file is not None:
        _add_file_handler(logger, log_file, level)
    
    if console_output:
        _add_console_handler(logger, level, rich_console)
    
    return logger


def _add_file_handler(
    logger: logging.Logger,
    log_file: Union[Path, str],
    level: int,
) -> None:
    """
    Add a file handler to the logger.
    
    Args:
        logger: Logger instance to add handler to
        log_file: Path to log file (Path object or string)
        level: Logging level for the handler
    """
    if isinstance(log_file, str):
        log_file = Path(log_file)
    
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    file_handler = logging.FileHandler(
        log_file,
        mode='a',
        encoding='utf-8'
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(_create_file_formatter())
    logger.addHandler(file_handler)


def _add_console_handler(
    logger: logging.Logger,
    level: int,
    rich_console: bool = True,
) -> None:
    """
    Add a console handler to the logger.
    
    Args:
        logger: Logger instance to add handler to
        level: Logging level for the handler
        rich_console: Whether to use RichHandler for enhanced output
    """
    if rich_console:
        handler = RichHandler(
            console=_console,
            rich_tracebacks=True,
            tracebacks_show_locals=True,
            markup=True,
            log_time_format=_LOG_DATE_FORMAT,
            omit_repeated_times=False,
        )
    else:
        handler = logging.StreamHandler()
        handler.setFormatter(_create_file_formatter())
    
    handler.setLevel(level)
    logger.addHandler(handler)


class LoggerMixin:
    """
    Mixin class to add logging capabilities to any class.
    
    Example:
        class MyClass(LoggerMixin):
            def __init__(self):
                self.setup_logger()
                self.logger.info('Initialized')
    """
    
    logger: logging.Logger
    
    def setup_logger(
        self,
        name: Optional[str] = None,
        log_file: Optional[Union[Path, str]] = None,
        level: int = logging.INFO,
        console_output: bool = True,
        rich_console: bool = True,
    ) -> None:
        """
        Setup logger for the class.
        
        Args:
            name: Logger name. If None, uses class name
            log_file: Path to log file
            level: Logging level (default: logging.INFO)
            console_output: Whether to output to console (default: True)
            rich_console: Whether to use Rich for console output (default: True)
        """
        logger_name = name or self.__class__.__name__
        self.logger = setup_logger(
            logger_name,
            log_file,
            level,
            console_output,
            rich_console,
        )
