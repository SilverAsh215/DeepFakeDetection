"""
Training Report Generator for DeepFake Detection System
========================================================

This module provides functionality to generate comprehensive training reports
in Markdown format for teacher model training.

Features:
---------
- Generate detailed training reports with statistics
- Include model architecture information
- Document training configuration and environment
- Format training metrics and curves

Author: DeepFake Detection Team
Version: 1.0
Last Updated: 2026
"""

import os
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional
import logging

import torch


def format_time(seconds: float) -> str:
    """
    Format seconds into human-readable time string
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string (e.g., "1h 23m 45s")
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def generate_training_report(
    config: Any,
    history: List[Dict[str, Any]],
    best_val_acc: float,
    best_val_loss: float,
    best_epoch: int,
    total_time: float,
    avg_time_per_epoch: float,
    model: torch.nn.Module,
    save_dir: str,
    logger: Optional[logging.Logger] = None
) -> str:
    """
    Generate a comprehensive training report in Markdown format
    
    Args:
        config: Training configuration object
        history: Training history list containing metrics per epoch
        best_val_acc: Best validation accuracy achieved
        best_val_loss: Best validation loss achieved
        best_epoch: Epoch number where best performance was achieved
        total_time: Total training time in seconds
        avg_time_per_epoch: Average time per epoch in seconds
        model: Trained PyTorch model
        save_dir: Directory to save the report
        logger: Optional logger for status messages
        
    Returns:
        str: Path to the generated report file
    """
    report_path = Path(save_dir) / 'training_report.md'
    
    env_info = _collect_environment_info()
    model_stats = _collect_model_statistics(model)
    training_stats = _compute_training_statistics(history)
    
    report_content = _generate_markdown_report(
        config=config,
        env_info=env_info,
        model_stats=model_stats,
        training_stats=training_stats,
        best_val_acc=best_val_acc,
        best_val_loss=best_val_loss,
        best_epoch=best_epoch,
        total_time=total_time,
        avg_time_per_epoch=avg_time_per_epoch
    )
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    if logger:
        logger.info(f"Training report generated: {report_path}")
    
    return str(report_path)


def _collect_environment_info() -> Dict[str, Any]:
    """
    Collect environment information for the report
    
    Returns:
        Dictionary containing environment information
    """
    return {
        'python_version': platform.python_version(),
        'torch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else 'N/A',
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A',
        'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'os': platform.system(),
        'os_version': platform.version(),
    }


def _collect_model_statistics(model: torch.nn.Module) -> Dict[str, Any]:
    """
    Collect model statistics
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary containing model statistics
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'non_trainable_params': total_params - trainable_params,
        'total_params_m': total_params / 1e6,
        'trainable_params_m': trainable_params / 1e6,
    }


def _compute_training_statistics(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute training statistics from history
    
    Args:
        history: Training history list
        
    Returns:
        Dictionary containing training statistics
    """
    epochs_completed = len(history)
    
    if epochs_completed == 0:
        return {
            'epochs_completed': 0,
            'avg_train_loss': 0,
            'avg_train_acc': 0,
            'avg_val_loss': 0,
            'avg_val_acc': 0,
            'avg_val_auc': 0,
            'avg_val_f1': 0,
            'avg_val_balanced_acc': 0,
            'final_train_loss': 0,
            'final_train_acc': 0,
            'final_val_loss': 0,
            'final_val_acc': 0,
            'final_val_auc': 0,
            'final_val_f1': 0,
            'final_val_balanced_acc': 0,
            'train_acc_improvement': 0,
        }
    
    train_loss_list = [h.get('train_loss', 0) for h in history]
    train_acc_list = [h.get('train_acc', 0) for h in history]
    val_loss_list = [h.get('val_loss', 0) for h in history]
    val_acc_list = [h.get('val_acc', 0) for h in history]
    val_auc_list = [h.get('val_auc', 0) for h in history]
    val_f1_list = [h.get('val_f1', 0) for h in history]
    val_balanced_acc_list = [h.get('val_balanced_acc', 0) for h in history]
    
    return {
        'epochs_completed': epochs_completed,
        'avg_train_loss': sum(train_loss_list) / epochs_completed,
        'avg_train_acc': sum(train_acc_list) / epochs_completed,
        'avg_val_loss': sum(val_loss_list) / epochs_completed,
        'avg_val_acc': sum(val_acc_list) / epochs_completed,
        'avg_val_auc': sum(val_auc_list) / epochs_completed,
        'avg_val_f1': sum(val_f1_list) / epochs_completed,
        'avg_val_balanced_acc': sum(val_balanced_acc_list) / epochs_completed,
        'final_train_loss': train_loss_list[-1],
        'final_train_acc': train_acc_list[-1],
        'final_val_loss': val_loss_list[-1],
        'final_val_acc': val_acc_list[-1],
        'final_val_auc': val_auc_list[-1],
        'final_val_f1': val_f1_list[-1],
        'final_val_balanced_acc': val_balanced_acc_list[-1],
        'train_acc_improvement': train_acc_list[-1] - train_acc_list[0],
    }


def _generate_markdown_report(
    config: Any,
    env_info: Dict[str, Any],
    model_stats: Dict[str, Any],
    training_stats: Dict[str, Any],
    best_val_acc: float,
    best_val_loss: float,
    best_epoch: int,
    total_time: float,
    avg_time_per_epoch: float
) -> str:
    """
    Generate Markdown report content
    
    Args:
        config: Training configuration
        env_info: Environment information
        model_stats: Model statistics
        training_stats: Training statistics
        best_val_acc: Best validation accuracy
        best_val_loss: Best validation loss
        best_epoch: Best epoch
        total_time: Total training time
        avg_time_per_epoch: Average time per epoch
        
    Returns:
        Markdown report content as string
    """
    avg_time_per_epoch_str = format_time(avg_time_per_epoch)
    total_time_str = format_time(total_time)
    
    epochs_completed = training_stats['epochs_completed']
    
    report_content = f"""# 🎓 Training Report - {config.teacher_type.upper()} Teacher Model

## 📌 Summary

| Metric | Value |
|--------|-------|
| **Best Validation Accuracy** | {best_val_acc:.4f} |
| **Best Validation Loss** | {best_val_loss:.4f} |
| **Best Epoch** | {best_epoch} |
| **Total Training Time** | {total_time_str} |
| **Average Time/Epoch** | {avg_time_per_epoch_str} |

## 📊 Training Curves

### Loss Curves

![Loss Curves](loss_curves.png)

### Accuracy Curves

![Accuracy Curves](accuracy_curves.png)

## 📈 Training Statistics

### Overall Performance

| Statistic | Value |
|-----------|-------|
| **Epochs Completed** | {epochs_completed} |
| **Total Training Time** | {total_time_str} |
| **Average Time/Epoch** | {avg_time_per_epoch_str} |

### Training Metrics

| Metric | Average | Final | Improvement |
|--------|---------|-------|-------------|
| **Train Loss** | {training_stats['avg_train_loss']:.4f} | {training_stats['final_train_loss']:.4f} | - |
| **Train Accuracy** | {training_stats['avg_train_acc']:.4f} | {training_stats['final_train_acc']:.4f} | {training_stats['train_acc_improvement']:+.4f} |

### Validation Metrics

| Metric | Average | Final | Best |
|--------|---------|-------|------|
| **Val Loss** | {training_stats['avg_val_loss']:.4f} | {training_stats['final_val_loss']:.4f} | {best_val_loss:.4f} |
| **Val Accuracy** | {training_stats['avg_val_acc']:.4f} | {training_stats['final_val_acc']:.4f} | {best_val_acc:.4f} |
| **Val AUC** | {training_stats['avg_val_auc']:.4f} | {training_stats['final_val_auc']:.4f} | - |
| **Val F1 Score** | {training_stats['avg_val_f1']:.4f} | {training_stats['final_val_f1']:.4f} | - |
| **Val Balanced Acc** | {training_stats['avg_val_balanced_acc']:.4f} | {training_stats['final_val_balanced_acc']:.4f} | - |

## 🏗️ Model Architecture

| Property | Value |
|----------|-------|
| **Model Type** | {config.teacher_type} |
| **Total Parameters** | {model_stats['total_params']:,} ({model_stats['total_params_m']:.2f}M) |
| **Trainable Parameters** | {model_stats['trainable_params']:,} ({model_stats['trainable_params_m']:.2f}M) |
| **Non-trainable Parameters** | {model_stats['non_trainable_params']:,} |

## ⚙️ Configuration

### Core Settings

| Parameter | Value |
|-----------|-------|
| **Dataset** | {config.dataset_type} |
| **Input Size** | {config.input_size} |
| **Batch Size** | {config.batch_size} |
| **Learning Rate** | [分层配置] |
| **Optimizer** | {config.optimizer} |
| **Weight Decay** | [分层配置] |

### Advanced Features

| Feature | Status |
|---------|--------|
| **AMP Mixed Precision** | {'✅' if config.amp else '❌'} |
| **Gradient Accumulation** | {'✅ ' + str(config.gradient_accumulation_steps) if config.gradient_accumulation_steps > 1 else '❌'} |
| **Early Stopping** | {'✅ Patience=' + str(config.early_stopping_patience) if config.use_early_stopping else '❌'} |
| **LoRA Fine-tuning** | {'✅ r=' + str(config.lora_r) if config.use_lora else '❌'} |
| **DDA Mixup** | {'✅' if config.use_dda_mixup else '❌'} |
| **Differentiated LR** | ✅ |

## 🖥️ Environment

| Component | Information |
|-----------|-------------|
| **OS** | {env_info['os']} {env_info['os_version']} |
| **Python Version** | {env_info['python_version']} |
| **PyTorch Version** | {env_info['torch_version']} |
| **CUDA Available** | {'✅ ' + env_info['cuda_version'] if env_info['cuda_available'] else '❌'} |
| **GPU** | {env_info['gpu_name']} |
| **GPU Count** | {env_info['gpu_count']} |

## 📝 Notes

- Report generated automatically at the end of training
- Training history saved to: `training_history.csv`
- Best model checkpoint saved to: `best_model.pth`
- Latest model checkpoint saved to: `latest_model.pth`

---

*Generated by DeepFake Detection Training System*
"""
    
    return report_content
