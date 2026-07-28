"""
通用训练工具模块

提供训练过程中的通用工具函数：
- 时间格式化
- ETA 计算
- GPU 内存监控
- 配置保存
- Checkpoint 加载
- 学习率获取
"""
import os
import torch
import torch.nn as nn
import logging
from typing import Dict, Any, Optional, List
from ..training.config import TrainingConfig


def format_time(seconds: float) -> str:
    """格式化时间为可读字符串
    
    Args:
        seconds: 秒数
        
    Returns:
        str: 格式化的时间字符串（如 "1h 23m 45s"）
    """
    if seconds < 0:
        return "N/A"
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours}h {minutes}m {secs}s" if secs > 0 else f"{hours}h {minutes}m"


def calculate_eta(elapsed_time: float, current_epoch: int, total_epochs: int) -> str:
    """计算预计剩余时间（ETA）
    
    Args:
        elapsed_time: 已经过的时间（秒）
        current_epoch: 当前 epoch（从 0 开始）
        total_epochs: 总 epoch 数
        
    Returns:
        str: 格式化的剩余时间字符串
    """
    if current_epoch < 0 or total_epochs <= 0:
        return "Unknown"
    
    epochs_completed = current_epoch + 1
    if epochs_completed <= 0:
        return "Unknown"
    
    avg_time_per_epoch = elapsed_time / epochs_completed
    remaining_epochs = total_epochs - epochs_completed
    
    if remaining_epochs <= 0:
        return "Completing..."
    
    remaining_time = avg_time_per_epoch * remaining_epochs
    return format_time(remaining_time)


def get_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    """
    获取优化器的当前学习率（单个值）
    
    Args:
        optimizer: 优化器
        
    Returns:
        float: 学习率
    """
    for param_group in optimizer.param_groups:
        return param_group['lr']
    return 0.0


def get_learning_rates(optimizer: torch.optim.Optimizer) -> List[float]:
    """
    获取优化器所有参数组的当前学习率（列表）
    
    Args:
        optimizer: 优化器
        
    Returns:
        List[float]: 学习率列表
    """
    return [group['lr'] for group in optimizer.param_groups]


def get_gpu_memory_usage() -> Dict[str, float]:
    """获取 GPU 内存使用情况"""
    if not torch.cuda.is_available():
        return {'used': 0, 'total': 0, 'free': 0}
    return {
        'used': torch.cuda.memory_allocated() / 1024**2,
        'total': torch.cuda.get_device_properties(0).total_memory / 1024**2,
        'free': (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()) / 1024**2
    }


def print_gpu_memory(logger: Optional[logging.Logger] = None) -> Optional[Dict[str, float]]:
    """打印 GPU 内存使用情况"""
    if not torch.cuda.is_available():
        return
    memory = get_gpu_memory_usage()
    if logger:
        logger.info(f"GPU Memory: {memory['used']:.1f}MB / {memory['total']:.1f}MB ({memory['used']/memory['total']*100:.1f}%)")
    return memory


def save_training_config(config: TrainingConfig, save_dir: str, 
                        logger: Optional[logging.Logger] = None) -> None:
    """保存训练配置到文件"""
    config_path = os.path.join(save_dir, 'training_config.txt')
    with open(config_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\nTraining Configuration\n" + "=" * 80 + "\n\n")
        for key, value in sorted(config.__dict__.items()):
            f.write(f"{key:30s}: {value}\n")
    if logger:
        logger.info(f"Training config saved to {config_path}")


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: str = 'cuda'
) -> Dict[str, Any]:
    """
    加载 checkpoint
    
    Args:
        checkpoint_path: checkpoint 文件路径
        model: 模型
        optimizer: 优化器（可选）
        scheduler: 学习率调度器（可选）
        device: 设备
        scheduler: 学习率调度器（可选）
        device: 设备
        
    Returns:
        dict: 包含 epoch、best_acc 等信息的字典
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return {
        'epoch': checkpoint.get('epoch', 0),
        'best_acc': checkpoint.get('best_acc', 0),
        'val_acc': checkpoint.get('val_acc', 0)
    }


def extract_logits(outputs: Any) -> torch.Tensor:
    """
    从模型输出中提取 logits
    
    Args:
        outputs: 模型输出（可以是 tensor、tuple、dict）
        
    Returns:
        torch.Tensor: logits 张量
    """
    if isinstance(outputs, torch.Tensor):
        return outputs
    elif isinstance(outputs, dict):
        return outputs.get('logits', outputs.get('output', list(outputs.values())[0]))
    elif isinstance(outputs, (tuple, list)):
        return outputs[0] if len(outputs) > 0 else outputs
    else:
        raise ValueError(f"Cannot extract logits from {type(outputs)}")
