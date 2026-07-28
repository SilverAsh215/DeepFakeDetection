"""
统一的可视化工具模块

集成项目中所有可视化功能，包括：
- 训练曲线（损失曲线、指标曲线）
- 评估指标（混淆矩阵、ROC/PR 曲线）
- 特征可视化（t-SNE、UMAP）
- 模型对比分析
- TensorBoard 集成

Example:
    ```python
    from src.utils.visualization import plot_loss_curves, plot_confusion_matrix
    
    plot_loss_curves(train_losses, val_losses, ['Total Loss'], save_path='loss.png')
    plot_confusion_matrix(cm, ['Real', 'Fake'], save_path='cm.png')
    ```
"""
import os
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams
from typing import List, Dict, Tuple, Optional, Union, Any

from .logger import setup_logger

rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-darkgrid')


# ============================================================================
# Basic Plotting Functions  # 基础绘图函数
# ============================================================================

def plot_loss_curves(
    train_losses: List[List[float]],
    val_losses: List[List[float]],
    loss_names: List[str],
    save_path: Optional[str] = None,
    return_buffer: bool = False
) -> Optional[io.BytesIO]:
    """
    绘制损失曲线（通用版本）
    
    Args:
        train_losses: 训练损失列表，每个元素是一个损失类型的 epoch 列表
        val_losses: 验证损失列表，每个元素是一个损失类型的 epoch 列表
        loss_names: 损失名称列表
        save_path: 保存路径
        return_buffer: 是否返回图像缓冲区而非保存到文件
    
    Returns:
        如果 return_buffer=True，返回 BytesIO 对象；否则返回 None
    """
    num_losses = len(loss_names)
    epochs = range(1, len(train_losses[0]) + 1)
    
    fig, axes = plt.subplots(1, num_losses, figsize=(5 * num_losses, 4))
    if num_losses == 1:
        axes = [axes]
    
    for i, (ax, name) in enumerate(zip(axes, loss_names)):
        ax.plot(epochs, train_losses[i], 'b-', linewidth=2, label='Train')
        ax.plot(epochs, val_losses[i], 'r-', linewidth=2, label='Val')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title(f'{name.replace("_", " ").title()}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Training and Validation Loss Curves', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if return_buffer:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return buf
    else:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return None


# ============================================================================
# Advanced Analysis Visualizations  # 高级分析可视化
# ============================================================================

def plot_prediction_distribution(
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
    save_path: Optional[str] = None,
    title: str = 'Prediction Probability Distribution',
    return_buffer: bool = False
) -> Optional[io.BytesIO]:
    """
    绘制预测概率分布图
    
    Args:
        labels: 真实标签
        probs: 预测概率 [N, 2]
        threshold: 决策阈值
        save_path: 保存路径
        title: 图表标题
        return_buffer: 是否返回图像缓冲区而非保存到文件
    
    Returns:
        如果 return_buffer=True，返回 BytesIO 对象；否则返回 None
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Real 类的概率分布
    real_probs = probs[:, 1][labels == 0]
    ax.hist(real_probs, bins=50, alpha=0.7, color='#3498db', 
            label='Real (Nature)', density=True, edgecolor='black')
    
    # AI 类的概率分布
    ai_probs = probs[:, 1][labels == 1]
    ax.hist(ai_probs, bins=50, alpha=0.7, color='#e74c3c', 
            label='AI-Generated', density=True, edgecolor='black')
    
    # 决策阈值线
    ax.axvline(x=threshold, color='black', linestyle='--', linewidth=2, 
               label=f'Decision Threshold ({threshold:.3f})')
    
    # 平均值线
    ax.axvline(x=np.mean(real_probs), color='#3498db', linestyle=':', linewidth=2,
               label=f'Real Mean: {np.mean(real_probs):.3f}')
    ax.axvline(x=np.mean(ai_probs), color='#e74c3c', linestyle=':', linewidth=2,
               label=f'AI Mean: {np.mean(ai_probs):.3f}')
    
    ax.set_xlabel('Probability (AI-Generated Class)', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 标注重叠区域
    overlap_mask = (real_probs > 0.3) & (real_probs < 0.7)
    overlap_ratio = overlap_mask.sum() / len(real_probs) * 100
    ax.text(0.02, 0.98, f'Overlap Region (0.3-0.7): {overlap_ratio:.1f}% Real samples',
            transform=ax.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if return_buffer:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return buf
    else:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return None


def plot_threshold_curve(
    labels: np.ndarray,
    probs: np.ndarray,
    save_path: Optional[str] = None,
    title: str = 'Threshold Sensitivity Analysis',
    return_buffer: bool = False
) -> Optional[io.BytesIO]:
    """
    绘制阈值敏感性曲线
    
    Args:
        labels: 真实标签
        probs: 预测概率 [N, 2]
        save_path: 保存路径
        title: 图表标题
        return_buffer: 是否返回图像缓冲区而非保存到文件
    
    Returns:
        如果 return_buffer=True，返回 BytesIO 对象；否则返回 None
    """
    from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
    
    # 生成不同阈值下的指标
    thresholds = np.linspace(0.05, 0.95, 50)
    accuracies = []
    precisions = []
    recalls = []
    f1_scores = []
    
    for thresh in thresholds:
        preds = (probs[:, 1] >= thresh).astype(int)
        accuracies.append(accuracy_score(labels, preds))
        precisions.append(precision_score(labels, preds, zero_division=0))
        recalls.append(recall_score(labels, preds, zero_division=0))
        f1_scores.append(f1_score(labels, preds, zero_division=0))
    
    # 找到最优阈值
    best_f1_idx = np.argmax(f1_scores)
    best_f1_thresh = thresholds[best_f1_idx]
    best_f1 = f1_scores[best_f1_idx]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 左图：所有指标曲线
    ax1.plot(thresholds, accuracies, 'b-', linewidth=2, label='Accuracy')
    ax1.plot(thresholds, precisions, 'g-', linewidth=2, label='Precision')
    ax1.plot(thresholds, recalls, 'r-', linewidth=2, label='Recall')
    ax1.plot(thresholds, f1_scores, 'm-', linewidth=2, label='F1-Score')
    
    # 标记最优 F1 阈值
    ax1.axvline(x=best_f1_thresh, color='k', linestyle='--', linewidth=2,
                label=f'Best F1 Threshold: {best_f1_thresh:.3f} (F1={best_f1:.4f})')
    
    # 标记默认阈值 0.5
    ax1.axvline(x=0.5, color='gray', linestyle=':', linewidth=1.5, label='Default Threshold (0.5)')
    
    ax1.set_xlabel('Threshold', fontsize=12)
    ax1.set_ylabel('Score', fontsize=12)
    ax1.set_title('Metrics vs Threshold', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10, loc='best')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1.05])
    
    # 右图：F1 分数详细视图
    ax2.plot(thresholds, f1_scores, 'm-', linewidth=3, label='F1-Score')
    ax2.axvline(x=best_f1_thresh, color='k', linestyle='--', linewidth=2,
                label=f'Optimal: {best_f1_thresh:.3f}')
    ax2.axvline(x=0.5, color='gray', linestyle=':', linewidth=1.5, label='Default (0.5)')
    
    # 填充最优区域
    optimal_range_mask = (thresholds >= best_f1_thresh - 0.05) & (thresholds <= best_f1_thresh + 0.05)
    ax2.fill_between(thresholds, f1_scores, where=optimal_range_mask, 
                     alpha=0.3, color='m', label='Optimal Region')
    
    ax2.set_xlabel('Threshold', fontsize=12)
    ax2.set_ylabel('F1-Score', fontsize=12)
    ax2.set_title('F1-Score Detailed Analysis', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10, loc='best')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0.2, 0.8])  # 聚焦关键区域
    ax2.set_ylim([min(f1_scores) * 0.95, 1.0])
    
    # 添加文本框显示关键信息
    stats_text = f'Best F1: {best_f1:.4f}\nAt Threshold: {best_f1_thresh:.3f}\n'
    stats_text += f'Accuracy@Best: {accuracies[best_f1_idx]:.4f}\n'
    stats_text += f'Precision@Best: {precisions[best_f1_idx]:.4f}\n'
    stats_text += f'Recall@Best: {recalls[best_f1_idx]:.4f}'
    
    ax2.text(0.98, 0.02, stats_text, transform=ax2.transAxes, fontsize=9,
             verticalalignment='bottom', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if return_buffer:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return buf
    else:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return None


def plot_error_confidence(
    error_samples: List[Dict],
    save_path: Optional[str] = None,
    title: str = 'Error Sample Confidence Analysis',
    return_buffer: bool = False
) -> Optional[io.BytesIO]:
    """
    绘制错误样本置信度分析图
    
    Args:
        error_samples: 错误样本列表，每个包含：
            - true_label: 真实标签
            - pred_label: 预测标签
            - confidence: 置信度
            - error_type: 'FP' 或 'FN'
        save_path: 保存路径
        title: 图表标题
        return_buffer: 是否返回图像缓冲区而非保存到文件
    
    Returns:
        如果 return_buffer=True，返回 BytesIO 对象；否则返回 None
    """
    if not error_samples:
        logger = setup_logger('visualization')
        logger.warning('No error samples to plot')
        return None
    
    # 分离 FP 和 FN
    fp_errors = [e for e in error_samples if e['error_type'] == 'FP']
    fn_errors = [e for e in error_samples if e['error_type'] == 'FN']
    
    fp_confidences = [e['confidence'] for e in fp_errors]
    fn_confidences = [e['confidence'] for e in fn_errors]
    
    # 高置信度错误（> 0.8）
    high_conf_fp = sum(1 for c in fp_confidences if c > 0.8)
    high_conf_fn = sum(1 for c in fn_confidences if c > 0.8)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # 左图：置信度分布箱线图
    data_to_plot = []
    labels_plot = []
    
    if fp_errors:
        data_to_plot.append(fp_confidences)
        labels_plot.append(f'FP (n={len(fp_errors)})')
    if fn_errors:
        data_to_plot.append(fn_confidences)
        labels_plot.append(f'FN (n={len(fn_errors)})')
    
    if data_to_plot:
        bp = ax1.boxplot(data_to_plot, labels=labels_plot, patch_artist=True,
                         notch=True, showmeans=True)
        
        # 设置颜色
        colors = ['#e74c3c'] * len(data_to_plot)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax1.set_ylabel('Confidence', fontsize=12)
        ax1.set_title('Confidence Distribution by Error Type', fontsize=14, fontweight='bold')
        ax1.set_ylim([0, 1])
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 添加高置信度阈值线
        ax1.axhline(y=0.8, color='r', linestyle='--', linewidth=2, 
                    label='High Confidence (>0.8)')
        ax1.legend(fontsize=10)
    
    # 右图：置信度直方图
    if fp_errors:
        ax2.hist(fp_confidences, bins=20, alpha=0.6, color='#e74c3c',
                 label=f'FP Errors (n={len(fp_errors)})', edgecolor='black')
    if fn_errors:
        ax2.hist(fn_confidences, bins=20, alpha=0.6, color='#3498db',
                 label=f'FN Errors (n={len(fn_errors)})', edgecolor='black')
    
    # 高置信度区域标记
    ax2.axvline(x=0.8, color='r', linestyle='--', linewidth=2,
                label='High Confidence Threshold')
    ax2.axvline(x=0.5, color='gray', linestyle=':', linewidth=1.5,
                label='Random Guess')
    
    ax2.set_xlabel('Confidence', fontsize=12)
    ax2.set_ylabel('Count', fontsize=12)
    ax2.set_title('Confidence Histogram', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 添加统计信息文本框
    stats_text = f'Total Errors: {len(error_samples)}\n'
    stats_text += f'FP Errors: {len(fp_errors)}\n'
    stats_text += f'FN Errors: {len(fn_errors)}\n'
    stats_text += f'High-Conf FP: {high_conf_fp} ({high_conf_fp/len(fp_errors)*100:.1f}%)\n' if fp_errors else ''
    stats_text += f'High-Conf FN: {high_conf_fn} ({high_conf_fn/len(fn_errors)*100:.1f}%)\n' if fn_errors else ''
    
    if fp_confidences and fn_confidences:
        stats_text += f'\nFP Mean Conf: {np.mean(fp_confidences):.3f}\n'
        stats_text += f'FN Mean Conf: {np.mean(fn_confidences):.3f}'
    
    ax2.text(0.98, 0.98, stats_text, transform=ax2.transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if return_buffer:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return buf
    else:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return None


def plot_class_performance(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    save_path: Optional[str] = None,
    title: str = 'Class-wise Performance Comparison',
    return_buffer: bool = False
) -> Optional[io.BytesIO]:
    """
    绘制分性能对比图
    
    Args:
        labels: 真实标签
        preds: 预测标签
        probs: 预测概率
        save_path: 保存路径
        title: 图表标题
        return_buffer: 是否返回图像缓冲区而非保存到文件
    
    Returns:
        如果 return_buffer=True，返回 BytesIO 对象；否则返回 None
    """
    from sklearn.metrics import precision_score, recall_score, f1_score
    
    # 计算分性能
    real_precision = precision_score(labels, preds, pos_label=0, zero_division=0)
    real_recall = recall_score(labels, preds, pos_label=0, zero_division=0)
    real_f1 = f1_score(labels, preds, pos_label=0, zero_division=0)
    
    ai_precision = precision_score(labels, preds, pos_label=1, zero_division=0)
    ai_recall = recall_score(labels, preds, pos_label=1, zero_division=0)
    ai_f1 = f1_score(labels, preds, pos_label=1, zero_division=0)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # 左图：分性能柱状图
    metrics = ['Precision', 'Recall', 'F1-Score']
    real_values = [real_precision, real_recall, real_f1]
    ai_values = [ai_precision, ai_recall, ai_f1]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, real_values, width, label='Real (Nature)', 
                    color='#3498db', alpha=0.8)
    bars2 = ax1.bar(x + width/2, ai_values, width, label='AI-Generated', 
                    color='#e74c3c', alpha=0.8)
    
    ax1.set_xlabel('Metrics', fontsize=12)
    ax1.set_ylabel('Score', fontsize=12)
    ax1.set_title('Performance by Class', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.legend(fontsize=10)
    ax1.set_ylim([0, 1])
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=9)
    
    # 右图：混淆矩阵热力图
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(labels, preds)
    
    # 计算行归一化的混淆矩阵
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    im = ax2.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues)
    ax2.figure.colorbar(im, ax=ax2)
    
    classes = ['Real (Nature)', 'AI-Generated']
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(classes, fontsize=10)
    ax2.set_yticklabels(classes, fontsize=10)
    ax2.set_xlabel('Predicted Label', fontsize=12)
    ax2.set_ylabel('True Label', fontsize=12)
    ax2.set_title('Normalized Confusion Matrix', fontsize=14, fontweight='bold')
    
    # 添加数值标注
    thresh = cm_normalized.max() / 2.
    for i in range(2):
        for j in range(2):
            ax2.text(j, i, f'{cm[i, j]}\n({cm_normalized[i, j]*100:.1f}%)',
                    ha="center", va="center",
                    color="white" if cm_normalized[i, j] > thresh else "black",
                    fontsize=10)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if return_buffer:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return buf
    else:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        return None


def plot_metrics_curves(
    train_metrics: List[List[float]],
    val_metrics: List[List[float]],
    metric_names: List[str],
    save_path: str
):
    """
    绘制评估指标曲线
    
    Args:
        train_metrics: 训练指标列表
        val_metrics: 验证指标列表
        metric_names: 指标名称列表
        save_path: 保存路径
    """
    num_metrics = len(metric_names)
    epochs = range(1, len(train_metrics[0]) + 1)
    
    fig, axes = plt.subplots(1, num_metrics, figsize=(5 * num_metrics, 4))
    if num_metrics == 1:
        axes = [axes]
    
    for i, (ax, name) in enumerate(zip(axes, metric_names)):
        ax.plot(epochs, train_metrics[i], 'b-', linewidth=2, label='Train')
        ax.plot(epochs, val_metrics[i], 'r-', linewidth=2, label='Val')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(name.title())
        ax.set_title(f'{name.title()} Curve')
        ax.set_ylim([0, 1.05])
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Training and Validation Metrics', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    title: str = 'Confusion Matrix',
    normalize: bool = False,
    return_buffer: bool = False
) -> Optional[io.BytesIO]:
    """
    绘制混淆矩阵
    
    Args:
        cm: 混淆矩阵
        class_names: 类别名称列表
        save_path: 保存路径
        title: 图表标题
        normalize: 是否归一化为百分比
        return_buffer: 是否返回图像缓冲区而非保存到文件
    
    Returns:
        如果 return_buffer=True，返回 BytesIO 对象；否则返回 None
    """
    plt.figure(figsize=(8, 6))
    
    if normalize:
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
        title = f'{title} (%)'
    else:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
    
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(title)
    plt.tight_layout()
    
    if return_buffer:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return buf
    else:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return None


def plot_roc_pr_curves(
    labels: np.ndarray,
    probs: np.ndarray,
    save_path: Optional[str] = None,
    title: str = 'ROC and PR Curves',
    return_buffer: bool = False
) -> Optional[io.BytesIO]:
    """
    绘制 ROC 和 PR 曲线
    
    Args:
        labels: 真实标签
        probs: 预测概率
        save_path: 保存路径
        title: 图表标题
        return_buffer: 是否返回图像缓冲区而非保存到文件
    
    Returns:
        如果 return_buffer=True，返回 BytesIO 对象；否则返回 None
    """
    from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score
    logger = setup_logger('visualization')
    
    if len(np.unique(labels)) != 2:
        logger.warning("Skipped: not binary classification")
        return None
    
    fpr, tpr, _ = roc_curve(labels, probs[:, 1])
    auc = roc_auc_score(labels, probs[:, 1])
    
    precision, recall, _ = precision_recall_curve(labels, probs[:, 1])
    avg_precision = average_precision_score(labels, probs[:, 1])
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    ax1.plot(fpr, tpr, label=f'ROC (AUC = {auc:.4f})', linewidth=2)
    ax1.plot([0, 1], [0, 1], 'k--', linewidth=1)
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(recall, precision, label=f'PR (AP = {avg_precision:.4f})', linewidth=2)
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Curve')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if return_buffer:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return buf
    else:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return None


# ============================================================================
# Feature Visualization  # 特征可视化
# ============================================================================

def plot_tsne(
    features: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    save_path: Optional[str] = None,
    title: str = 't-SNE Visualization',
    perplexity: int = 30,
    n_iter: int = 1000,
    random_state: int = 42,
    return_buffer: bool = False
) -> Optional[io.BytesIO]:
    """
    绘制 t-SNE 特征可视化
    
    Args:
        features: 特征向量 [N, D]
        labels: 真实标签 [N]
        preds: 预测标签 [N]
        save_path: 保存路径
        title: 图表标题
        perplexity: t-SNE 困惑度（建议范围 5-50）
        n_iter: t-SNE 迭代次数
        random_state: 随机种子
        return_buffer: 是否返回图像缓冲区而非保存到文件
    
    Returns:
        如果 return_buffer=True，返回 BytesIO 对象；否则返回 None
    """
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        logger = setup_logger('visualization')
        logger.warning("scikit-learn not available. Skipping t-SNE visualization.")
        return None
    
    logger = setup_logger('visualization')
    logger.info(f'Running t-SNE with perplexity={perplexity}, n_iter={n_iter}...')
    
    tsne = TSNE(
        n_components=2,
        perplexity=min(perplexity, len(features) - 1),
        n_iter=n_iter,
        random_state=random_state,
        learning_rate='auto',
        init='pca'
    )
    
    embedding = tsne.fit_transform(features)
    
    plt.figure(figsize=(10, 8))
    
    correct_mask = (preds == labels)
    plt.scatter(
        embedding[correct_mask, 0],
        embedding[correct_mask, 1],
        c=labels[correct_mask],
        cmap='viridis',
        alpha=0.6,
        s=20,
        label='Correct'
    )
    
    wrong_mask = ~correct_mask
    if wrong_mask.sum() > 0:
        plt.scatter(
            embedding[wrong_mask, 0],
            embedding[wrong_mask, 1],
            c='red',
            marker='x',
            s=50,
            linewidths=2,
            label='Misclassified'
        )
    
    plt.colorbar(label='True Label')
    plt.title(title)
    plt.xlabel('t-SNE 1')
    plt.ylabel('t-SNE 2')
    plt.legend()
    plt.tight_layout()
    
    if return_buffer:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return buf
    else:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return None


def plot_umap(
    features: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    save_path: Optional[str] = None,
    title: str = 'UMAP Visualization',
    n_neighbors: int = 50,
    n_epochs: int = 1000,
    random_state: int = 42,
    return_buffer: bool = False
) -> Optional[io.BytesIO]:
    """
    绘制 UMAP 特征可视化
    
    Args:
        features: 特征向量
        labels: 真实标签
        preds: 预测标签
        save_path: 保存路径
        title: 图表标题
        n_neighbors: UMAP 邻居数
        n_epochs: UMAP 训练轮数
        random_state: 随机种子
        return_buffer: 是否返回图像缓冲区而非保存到文件
    
    Returns:
        如果 return_buffer=True，返回 BytesIO 对象；否则返回 None
    """
    try:
        import umap.umap_ as umap
    except ImportError:
        logger = setup_logger('visualization')
        logger.warning("UMAP not installed. Skipping UMAP visualization.")
        return None
    
    reducer = umap.UMAP(
        n_neighbors=min(n_neighbors, len(features) - 1),
        n_components=2,
        n_epochs=n_epochs,
        random_state=random_state
    )
    
    embedding = reducer.fit_transform(features)
    
    plt.figure(figsize=(10, 8))
    
    correct_mask = (preds == labels)
    plt.scatter(
        embedding[correct_mask, 0],
        embedding[correct_mask, 1],
        c=labels[correct_mask],
        cmap='viridis',
        alpha=0.6,
        s=20,
        label='Correct'
    )
    
    wrong_mask = ~correct_mask
    if wrong_mask.sum() > 0:
        plt.scatter(
            embedding[wrong_mask, 0],
            embedding[wrong_mask, 1],
            c='red',
            marker='x',
            s=50,
            linewidths=2,
            label='Misclassified'
        )
    
    plt.colorbar(label='True Label')
    plt.title(title)
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    plt.legend()
    plt.tight_layout()
    
    if return_buffer:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return buf
    else:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return None


# ============================================================================
# TensorBoard and W&B Visualizers  # TensorBoard 和 W&B 可视化器
# ============================================================================

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None


# ============================================================================
# TensorBoard Visualizer  # TensorBoard 可视化器
# ============================================================================

class TensorBoardVisualizer:
    """
    TensorBoard 可视化器（封装所有可视化功能）
    
    功能：
    - 实时指标追踪（损失、准确率、F1）
    - 超参数记录
    - 梯度/权重分布
    - 混淆矩阵
    - 学习率变化
    """
    
    def __init__(self, log_dir: str, config: Optional[Any] = None):
        """
        初始化 TensorBoard 可视化器
        
        Args:
            log_dir: 日志目录
            config: 训练配置（用于记录超参数）
        """
        if not TENSORBOARD_AVAILABLE:
            self.writer = None
            return
        
        self.writer = SummaryWriter(log_dir=log_dir)
        
        if config is not None:
            self.log_config(config)
    
    def log_config(self, config: Any):
        """记录训练配置到 HPARAMS"""
        if not TENSORBOARD_AVAILABLE or self.writer is None:
            return
        
        hparams = {
            'model_type': getattr(config, 'teacher_type', 'unknown'),
            'dataset': getattr(config, 'dataset_type', 'unknown'),
            'epochs': getattr(config, 'num_epochs', 0),
            'batch_size': getattr(config, 'batch_size', 32),
            'learning_rate': getattr(config, 'learning_rate', 1e-4),
            'weight_decay': getattr(config, 'weight_decay', 1e-4),
            'optimizer': getattr(config, 'optimizer', 'adamw'),
            'input_size': str(getattr(config, 'input_size', (224, 224))),
            'amp': getattr(config, 'amp', False),
            'gradient_accumulation': getattr(config, 'gradient_accumulation_steps', 1),
        }
        
        if getattr(config, 'use_lora', False):
            hparams.update({
                'lora_r': getattr(config, 'lora_r', 8),
                'lora_alpha': getattr(config, 'lora_alpha', 16),
                'lora_dropout': getattr(config, 'lora_dropout', 0.1),
            })
        
        if getattr(config, 'use_dda_mixup', False):
            hparams.update({
                'dda_pixelmix_prob': getattr(config, 'dda_pixelmix_prob', 0.5),
                'dda_freqmix_prob': getattr(config, 'dda_freqmix_prob', 0.5),
            })
        
        self.writer.add_hparams(
            hparams,
            {
                'hparam/best_val_acc': 0.0,
                'hparam/best_val_loss': float('inf'),
            }
        )
    
    def log_metrics(self, epoch: int, train_loss: float, val_loss: float,
                   train_acc: float, val_acc: float, lr: float,
                   train_f1: float = 0.0, val_f1: float = 0.0):
        """记录训练指标"""
        if not TENSORBOARD_AVAILABLE or self.writer is None:
            return
        
        self.writer.add_scalar('Loss/Train', train_loss, epoch)
        self.writer.add_scalar('Loss/Validation', val_loss, epoch)
        self.writer.add_scalar('Accuracy/Train', train_acc, epoch)
        self.writer.add_scalar('Accuracy/Validation', val_acc, epoch)
        self.writer.add_scalar('F1/Train', train_f1, epoch)
        self.writer.add_scalar('F1/Validation', val_f1, epoch)
        self.writer.add_scalar('Learning Rate', lr, epoch)
    
    def log_histogram(self, name: str, values: np.ndarray, epoch: int):
        """记录直方图（梯度/权重分布）"""
        if not TENSORBOARD_AVAILABLE or self.writer is None:
            return
        
        self.writer.add_histogram(name, values, epoch)
    
    def log_confusion_matrix(self, labels: List[int], predictions: List[int], epoch: int):
        """记录混淆矩阵"""
        if not TENSORBOARD_AVAILABLE or self.writer is None:
            return
        
        try:
            from sklearn.metrics import confusion_matrix
            
            cm = confusion_matrix(labels, predictions, labels=[0, 1])
            
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            ax.figure.colorbar(im, ax=ax)
            
            ax.set(xlabel='Predicted Label',
                  ylabel='True Label',
                  title=f'Confusion Matrix - Epoch {epoch+1}')
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(['Real', 'Fake'])
            ax.set_yticklabels(['Real', 'Fake'])
            
            fmt = 'd'
            thresh = cm.max() / 2.
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, format(cm[i, j], fmt),
                           ha="center", va="center",
                           color="white" if cm[i, j] > thresh else "black")
            
            plt.tight_layout()
            self.writer.add_figure('Confusion Matrix', fig, epoch)
            plt.close(fig)
        except Exception as e:
            print(f"Failed to log confusion matrix: {e}")
    
    def log_model_weights(self, model: Any, epoch: int, sample_interval: int = 5):
        """记录模型权重分布（每 N 个 epoch）"""
        if not TENSORBOARD_AVAILABLE or self.writer is None:
            return
        
        if (epoch + 1) % sample_interval != 0:
            return
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.writer.add_histogram(f'Weights/{name}', param.data.cpu().numpy(), epoch)
    
    def log_gradients(self, model: Any, epoch: int, sample_interval: int = 5):
        """记录梯度分布（每 N 个 epoch）"""
        if not TENSORBOARD_AVAILABLE or self.writer is None:
            return
        
        if (epoch + 1) % sample_interval != 0:
            return
        
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                self.writer.add_histogram(f'Gradients/{name}', param.grad.data.cpu().numpy(), epoch)
    
    def update_best_metrics(self, best_val_acc: float, best_val_loss: float, best_epoch: int):
        """更新最佳指标到 HPARAMS"""
        if not TENSORBOARD_AVAILABLE or self.writer is None:
            return
        
        self.writer.add_hparams(
            {},
            {
                'hparam/best_val_acc': best_val_acc,
                'hparam/best_val_loss': best_val_loss,
                'hparam/best_epoch': best_epoch,
            }
        )
    
    def close(self):
        """关闭 TensorBoard writer"""
        if TENSORBOARD_AVAILABLE and self.writer is not None:
            self.writer.close()


# ============================================================================
# DDA Training Visualization  # DDA 训练可视化
# ============================================================================

def plot_composite_loss_curves(
    train_total: List[float],
    val_total: List[float],
    train_cls: List[float],
    val_cls: List[float],
    train_sep: List[float],
    val_sep: List[float],
    train_ortho: List[float],
    val_ortho: List[float],
    save_dir: str,
    filename_prefix: str = ''
):
    """
    绘制复合损失曲线（用于 DDA 训练）
    
    Args:
        train_total: 训练总损失列表
        val_total: 验证总损失列表
        train_cls: 训练分类损失列表
        val_cls: 验证分类损失列表
        train_sep: 训练分离损失列表
        val_sep: 验证分离损失列表
        train_ortho: 训练正交损失列表
        val_ortho: 验证正交损失列表
        save_dir: 保存目录
        filename_prefix: 文件名前缀（用于区分不同场景，如中断保存）
    """
    epochs = range(1, len(train_total) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].plot(epochs, train_total, 'b-', label='Training Total Loss')
    axes[0, 0].plot(epochs, val_total, 'r-', label='Validation Total Loss')
    axes[0, 0].set_xlabel('Epochs')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(epochs, train_cls, 'b-', label='Training Cls Loss')
    axes[0, 1].plot(epochs, val_cls, 'r-', label='Validation Cls Loss')
    axes[0, 1].set_xlabel('Epochs')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Classification Loss (Focal)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(epochs, train_sep, 'b-', label='Training Sep Loss')
    axes[1, 0].plot(epochs, val_sep, 'r-', label='Validation Sep Loss')
    axes[1, 0].set_xlabel('Epochs')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].set_title('Feature Separation Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(epochs, train_ortho, 'b-', label='Training Ortho Loss')
    axes[1, 1].plot(epochs, val_ortho, 'r-', label='Validation Ortho Loss')
    axes[1, 1].set_xlabel('Epochs')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].set_title('Orthogonal Constraint Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Composite Loss Training Curves', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{filename_prefix}composite_loss_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()


# ============================================================================
# Performance Analysis  # 性能分析
# ============================================================================

def plot_performance_summary(
    metrics: Dict[str, float],
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    save_path: str,
    title: str = 'Performance Summary'
):
    """
    绘制性能汇总面板
    
    Args:
        metrics: 性能指标字典
        labels: 真实标签
        preds: 预测标签
        probs: 预测概率
        save_path: 保存路径
        title: 图表标题
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    values = [
        metrics['accuracy'],
        metrics['precision'],
        metrics['recall'],
        metrics['f1_score']
    ]
    
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6']
    bars = axes[0, 0].bar(metric_names, values, color=colors)
    axes[0, 0].set_title('Performance Metrics')
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set_ylabel('Score')
    
    for bar, value in zip(bars, values):
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.4f}', ha='center', va='bottom')
    
    axes[0, 1].hist(probs[:, 1][labels == 0], bins=50, alpha=0.7,
                    label='Real', color='blue')
    axes[0, 1].hist(probs[:, 1][labels == 1], bins=50, alpha=0.7,
                    label='AI', color='orange')
    axes[0, 1].set_title('Prediction Probability Distribution')
    axes[0, 1].set_xlabel('Probability (AI class)')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].legend()
    
    confidences = probs[np.arange(len(probs)), preds]
    correct_conf = confidences[preds == labels]
    wrong_conf = confidences[preds != labels]
    
    axes[1, 0].boxplot([correct_conf, wrong_conf],
                       labels=['Correct', 'Misclassified'])
    axes[1, 0].set_title('Confidence Distribution')
    axes[1, 0].set_ylabel('Confidence')
    axes[1, 0].set_ylim(0, 1)
    
    unique_labels, counts = np.unique(labels, return_counts=True)
    axes[1, 1].pie(counts, labels=unique_labels, autopct='%1.1f%%')
    axes[1, 1].set_title('Class Distribution')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_threshold_evaluation(
    thresholds: np.ndarray,
    accuracies: np.ndarray,
    precisions: np.ndarray,
    recalls: np.ndarray,
    save_path: str,
    title: str = 'Accuracy / Precision / Recall vs Threshold'
):
    """
    绘制阈值评估曲线
    
    Args:
        thresholds: 阈值列表
        accuracies: 准确率列表
        precisions: 精确率列表
        recalls: 召回率列表
        save_path: 保存路径
        title: 图表标题
    """
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, accuracies, label="Accuracy", linewidth=2)
    plt.plot(thresholds, precisions, label="Precision", linewidth=2)
    plt.plot(thresholds, recalls, label="Recall", linewidth=2)
    
    plt.xlabel("Threshold")
    plt.ylabel("Metric")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_model_comparison(
    teacher_metrics: Dict,
    student_metrics: Dict,
    teacher_speed: Dict,
    student_speed: Dict,
    teacher_model_info: Dict,
    student_model_info: Dict,
    save_path: str,
    teacher_model_type: str = 'Teacher',
    student_model_type: str = 'Student'
):
    """
    绘制教师模型和学生模型对比图
    
    Args:
        teacher_metrics: 教师模型性能指标
        student_metrics: 学生模型性能指标
        teacher_speed: 教师模型速度指标
        student_speed: 学生模型速度指标
        teacher_model_info: 教师模型信息
        student_model_info: 学生模型信息
        save_path: 保存路径
        teacher_model_type: 教师模型类型名称
        student_model_type: 学生模型类型名称
    """
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.35)
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
    teacher_values = [
        teacher_metrics['accuracy'],
        teacher_metrics['precision'],
        teacher_metrics['recall'],
        teacher_metrics['f1_score'],
        teacher_metrics['auc']
    ]
    student_values = [
        student_metrics['accuracy'],
        student_metrics['precision'],
        student_metrics['recall'],
        student_metrics['f1_score'],
        student_metrics['auc']
    ]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    ax1 = fig.add_subplot(gs[0, 0])
    bars1 = ax1.bar(x - width/2, teacher_values, width=width, color='#3498db', alpha=0.8, label='Teacher')
    bars2 = ax1.bar(x + width/2, student_values, width=width, color='#2ecc71', alpha=0.8, label='Student')
    ax1.set_xlabel('Metrics', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax1.set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, rotation=15)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')
    
    y_min = min(min(teacher_values), min(student_values)) * 0.98
    y_max = max(max(teacher_values), max(student_values)) * 1.02
    ax1.set_ylim(y_min, y_max)
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > (y_max - y_min) * 0.1:
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.4f}',
                        ha='center', va='bottom', fontsize=7)
            else:
                ax1.text(bar.get_x() + bar.get_width()/2., height + (y_max - y_min) * 0.01,
                        f'{height:.4f}',
                        ha='center', va='bottom', fontsize=7)
    
    ax2 = fig.add_subplot(gs[0, 1])
    speed_metrics = ['Mean Time (ms)', 'FPS']
    teacher_speed_vals = [
        teacher_speed['mean_time_ms'],
        teacher_speed['fps']
    ]
    student_speed_vals = [
        student_speed['mean_time_ms'],
        student_speed['fps']
    ]
    
    x_speed = np.arange(len(speed_metrics))
    bars3 = ax2.bar(x_speed - width/2, teacher_speed_vals, width=width, color='#3498db', alpha=0.8, label='Teacher')
    bars4 = ax2.bar(x_speed + width/2, student_speed_vals, width=width, color='#2ecc71', alpha=0.8, label='Student')
    ax2.set_xlabel('Speed Metrics', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Value', fontsize=12, fontweight='bold')
    ax2.set_title('Inference Speed Comparison', fontsize=14, fontweight='bold')
    ax2.set_xticks(x_speed)
    ax2.set_xticklabels(speed_metrics)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    y_range_speed = max(max(teacher_speed_vals), max(student_speed_vals)) - min(min(teacher_speed_vals), min(student_speed_vals))
    for bars in [bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            if height > y_range_speed * 0.1:
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.2f}',
                        ha='center', va='bottom', fontsize=8)
            else:
                ax2.text(bar.get_x() + bar.get_width()/2., height + y_range_speed * 0.01,
                        f'{height:.2f}',
                        ha='center', va='bottom', fontsize=8)
    
    ax3 = fig.add_subplot(gs[1, 0])
    efficiency_metrics = ['Parameters (M)', 'Size (MB)', 'FLOPs (G)']
    teacher_efficiency = [
        teacher_model_info['total_params'] / 1e6,
        teacher_model_info['model_size_mb'],
        teacher_model_info['flops_g']
    ]
    student_efficiency = [
        student_model_info['total_params'] / 1e6,
        student_model_info['model_size_mb'],
        student_model_info['flops_g']
    ]
    
    x_eff = np.arange(len(efficiency_metrics))
    bars5 = ax3.bar(x_eff - width/2, teacher_efficiency, width=width, color='#3498db', alpha=0.8, label='Teacher')
    bars6 = ax3.bar(x_eff + width/2, student_efficiency, width=width, color='#2ecc71', alpha=0.8, label='Student')
    ax3.set_xlabel('Efficiency Metrics', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Value', fontsize=12, fontweight='bold')
    ax3.set_title('Model Efficiency Comparison', fontsize=14, fontweight='bold')
    ax3.set_xticks(x_eff)
    ax3.set_xticklabels(efficiency_metrics)
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.set_yscale('log')
    
    for bars in [bars5, bars6]:
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}',
                    ha='center', va='bottom', fontsize=9)
    
    ax4 = fig.add_subplot(gs[1, 1])
    improvement_metrics = ['Params Reduction', 'Size Reduction', 'FLOPs Reduction', 'Speed Up']
    
    params_reduction = (1 - student_model_info['total_params'] / teacher_model_info['total_params']) * 100
    size_reduction = (1 - student_model_info['model_size_mb'] / teacher_model_info['model_size_mb']) * 100
    flops_reduction = (1 - student_model_info['flops_g'] / teacher_model_info['flops_g']) * 100
    speed_up = (student_speed['fps'] / teacher_speed['fps'] - 1) * 100
    
    improvements = [params_reduction, size_reduction, flops_reduction, speed_up]
    colors = ['#e74c3c' if imp > 0 else '#95a5a6' for imp in improvements]
    
    x_imp = np.arange(len(improvement_metrics))
    bars7 = ax4.bar(x_imp, improvements, width=0.6, color=colors, alpha=0.8)
    ax4.set_xlabel('Improvement Metrics', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Improvement (%)', fontsize=12, fontweight='bold')
    ax4.set_title('Student Model Efficiency Improvements', fontsize=14, fontweight='bold')
    ax4.set_xticks(x_imp)
    ax4.set_xticklabels(improvement_metrics, rotation=15)
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax4.grid(True, alpha=0.3, axis='y')
    
    for bar, imp in zip(bars7, improvements):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{imp:.1f}%',
                ha='center', va='bottom' if height > 0 else 'top', fontsize=10)
    
    plt.suptitle(f'{teacher_model_type} vs {student_model_type} Model Comparison',
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ============================================================================
# Comparison Visualization  # 对比可视化
# ============================================================================

def plot_confusion_matrix_comparison(
    labels: np.ndarray,
    model_preds: np.ndarray,
    logreg_preds: Optional[np.ndarray],
    class_names: List[str],
    save_path: Optional[str] = None,
    model_title: str = 'Model Head',
    return_buffer: bool = False,
    logreg_cm: Optional[np.ndarray] = None
) -> Optional[io.BytesIO]:
    """
    绘制混淆矩阵对比图（模型头和 LogReg 都使用完整数据集）
    
    Args:
        labels: 真实标签
        model_preds: 模型预测
        logreg_preds: LogReg 预测（可选）
        class_names: 类别名称
        save_path: 保存路径
        model_title: 模型标题
        return_buffer: 是否返回图像缓冲区而非保存到文件
        logreg_cm: LogReg 混淆矩阵（可选）
    
    Returns:
        如果 return_buffer=True，返回 BytesIO 对象；否则返回 None
    """
    from sklearn.metrics import confusion_matrix
    
    model_cm = confusion_matrix(labels, model_preds)
    
    if logreg_cm is None and logreg_preds is not None:
        logreg_cm = confusion_matrix(labels, logreg_preds)
    
    if logreg_cm is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        sns.heatmap(model_cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names, ax=ax1)
        ax1.set_title(f'{model_title} Confusion Matrix', fontsize=14, fontweight='bold')
        ax1.set_ylabel('True Label', fontsize=12)
        ax1.set_xlabel('Predicted Label', fontsize=12)
        
        sns.heatmap(logreg_cm, annot=True, fmt='d', cmap='Greens', 
                   xticklabels=class_names, yticklabels=class_names, ax=ax2)
        ax2.set_title('LogReg Confusion Matrix', fontsize=14, fontweight='bold')
        ax2.set_ylabel('True Label', fontsize=12)
        ax2.set_xlabel('Predicted Label', fontsize=12)
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(7, 6))
        sns.heatmap(model_cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names, ax=ax1)
        ax1.set_title(f'{model_title} Confusion Matrix', fontsize=14, fontweight='bold')
        ax1.set_ylabel('True Label', fontsize=12)
        ax1.set_xlabel('Predicted Label', fontsize=12)
    
    plt.tight_layout()
    
    if return_buffer:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return buf
    else:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return None


def plot_roc_pr_comparison(
    labels: np.ndarray,
    model_probs: np.ndarray,
    logreg_probs: Optional[np.ndarray],
    save_path: Optional[str] = None,
    model_title: str = 'Model Head',
    return_buffer: bool = False
) -> Optional[io.BytesIO]:
    """
    绘制 ROC 和 PR 曲线对比图（模型头和 LogReg 都使用完整数据集）
    
    Args:
        labels: 真实标签
        model_probs: 模型预测概率
        logreg_probs: LogReg 预测概率（可选）
        save_path: 保存路径
        model_title: 模型标题
        return_buffer: 是否返回图像缓冲区而非保存到文件
    
    Returns:
        如果 return_buffer=True，返回 BytesIO 对象；否则返回 None
    """
    from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score
    logger = setup_logger('visualization')
    
    if len(np.unique(labels)) != 2:
        logger.warning("Skipped: not binary classification")
        return None
    
    model_fpr, model_tpr, _ = roc_curve(labels, model_probs[:, 1])
    model_auc = roc_auc_score(labels, model_probs[:, 1])
    
    model_precision, model_recall, _ = precision_recall_curve(labels, model_probs[:, 1])
    model_avg_precision = average_precision_score(labels, model_probs[:, 1])
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    ax1.plot(model_fpr, model_tpr, label=f'{model_title} (AUC = {model_auc:.4f})', 
            linewidth=2, color='#3498db')
    
    if logreg_probs is not None:
        logreg_fpr, logreg_tpr, _ = roc_curve(labels, logreg_probs[:, 1])
        logreg_auc = roc_auc_score(labels, logreg_probs[:, 1])
        ax1.plot(logreg_fpr, logreg_tpr, label=f'LogReg (AUC = {logreg_auc:.4f})', 
                linewidth=2, color='#2ecc71')
    
    ax1.plot([0, 1], [0, 1], 'k--', linewidth=1)
    ax1.set_xlabel('False Positive Rate', fontsize=12)
    ax1.set_ylabel('True Positive Rate', fontsize=12)
    ax1.set_title('ROC Curve Comparison', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(model_recall, model_precision, label=f'{model_title} (AP = {model_avg_precision:.4f})', 
            linewidth=2, color='#3498db')
    
    if logreg_probs is not None:
        logreg_precision, logreg_recall, _ = precision_recall_curve(labels, logreg_probs[:, 1])
        logreg_avg_precision = average_precision_score(labels, logreg_probs[:, 1])
        ax2.plot(logreg_recall, logreg_precision, label=f'LogReg (AP = {logreg_avg_precision:.4f})', 
                linewidth=2, color='#2ecc71')
    
    ax2.set_xlabel('Recall', fontsize=12)
    ax2.set_ylabel('Precision', fontsize=12)
    ax2.set_title('Precision-Recall Curve Comparison', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if return_buffer:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return buf
    else:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return None


def plot_umap_comparison(
    features: np.ndarray,
    labels: np.ndarray,
    model_preds: np.ndarray,
    logreg_preds: Optional[np.ndarray],
    save_path: Optional[str] = None,
    model_title: str = 'Model Head',
    n_neighbors: int = 50,
    n_epochs: int = 1000,
    random_state: int = 42,
    return_buffer: bool = False
) -> Optional[io.BytesIO]:
    """
    绘制 UMAP 特征可视化对比图
    
    Args:
        features: 特征向量
        labels: 真实标签
        model_preds: 模型预测
        logreg_preds: LogReg 预测（可选）
        save_path: 保存路径
        model_title: 模型标题
        n_neighbors: UMAP 邻居数
        n_epochs: UMAP 训练轮数
        random_state: 随机种子
        return_buffer: 是否返回图像缓冲区而非保存到文件
    
    Returns:
        如果 return_buffer=True，返回 BytesIO 对象；否则返回 None
    """
    logger = setup_logger('visualization')
    try:
        import umap.umap_ as umap
    except ImportError:
        try:
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=2, random_state=random_state)
        except ImportError:
            logger.warning("UMAP and PCA not available. Skipping UMAP visualization.")
            return None
    else:
        reducer = umap.UMAP(
            n_neighbors=min(n_neighbors, len(features) - 1),
            n_components=2,
            n_epochs=n_epochs,
            random_state=random_state
        )
    
    embedding = reducer.fit_transform(features)
    
    if logreg_preds is not None:
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 7))
    
    scatter1 = axes[0, 0].scatter(embedding[:, 0], embedding[:, 1], 
                               c=labels, cmap='viridis', alpha=0.6, s=20)
    axes[0, 0].set_title('Ground Truth', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('UMAP 1', fontsize=12)
    axes[0, 0].set_ylabel('UMAP 2', fontsize=12)
    plt.colorbar(scatter1, ax=axes[0, 0], label='True Label')
    
    model_correct_mask = (model_preds == labels)
    axes[0, 1].scatter(embedding[model_correct_mask, 0], embedding[model_correct_mask, 1],
                   c=labels[model_correct_mask], cmap='viridis', alpha=0.6, s=20, label='Correct')
    model_wrong_mask = ~model_correct_mask
    if model_wrong_mask.sum() > 0:
        axes[0, 1].scatter(embedding[model_wrong_mask, 0], embedding[model_wrong_mask, 1],
                       c='red', marker='x', s=50, linewidths=2, label='Misclassified')
    
    axes[0, 1].set_title(f'{model_title} Predictions', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('UMAP 1', fontsize=12)
    axes[0, 1].set_ylabel('UMAP 2', fontsize=12)
    axes[0, 1].legend(fontsize=10)
    
    if logreg_preds is not None:
        logreg_correct_mask = (logreg_preds == labels)
        axes[1, 0].scatter(embedding[logreg_correct_mask, 0], embedding[logreg_correct_mask, 1],
                           c=labels[logreg_correct_mask], cmap='viridis', alpha=0.6, s=20, label='LogReg Correct')
        logreg_wrong_mask = ~logreg_correct_mask
        if logreg_wrong_mask.sum() > 0:
            axes[1, 0].scatter(embedding[logreg_wrong_mask, 0], embedding[logreg_wrong_mask, 1],
                               c='blue', marker='s', s=50, linewidths=2, label='LogReg Misclassified')
        
        axes[1, 0].set_title('LogReg Predictions', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('UMAP 1', fontsize=12)
        axes[1, 0].set_ylabel('UMAP 2', fontsize=12)
        axes[1, 0].legend(fontsize=10)
    
    plt.tight_layout(pad=2.0)
    
    if return_buffer:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return buf
    else:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return None


def plot_summary_comparison(
    labels: np.ndarray,
    model_preds: np.ndarray,
    model_probs: np.ndarray,
    model_metrics: Dict[str, float],
    logreg_preds: Optional[np.ndarray],
    logreg_probs: Optional[np.ndarray],
    logreg_metrics: Optional[Dict[str, float]],
    save_path: Optional[str] = None,
    model_title: str = 'Model Head',
    return_buffer: bool = False
) -> Optional[io.BytesIO]:
    """
    绘制性能汇总对比面板（模型头和 LogReg 都使用完整数据集）
    
    Args:
        labels: 真实标签
        model_preds: 模型预测
        model_probs: 模型预测概率
        model_metrics: 模型性能指标
        logreg_preds: LogReg 预测（可选）
        logreg_probs: LogReg 预测概率（可选）
        logreg_metrics: LogReg 性能指标（可选）
        save_path: 保存路径
        model_title: 模型标题
        return_buffer: 是否返回图像缓冲区而非保存到文件
    
    Returns:
        如果 return_buffer=True，返回 BytesIO 对象；否则返回 None
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    model_values = [
        model_metrics['accuracy'],
        model_metrics['precision'],
        model_metrics['recall'],
        model_metrics['f1_score']
    ]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, model_values, width, label=model_title, color='#3498db')
    
    if logreg_metrics is not None:
        logreg_values = [
            logreg_metrics['accuracy'],
            logreg_metrics['precision'],
            logreg_metrics['recall'],
            logreg_metrics['f1_score']
        ]
        axes[0, 0].bar(x + width/2, logreg_values, width, label='LogReg', color='#2ecc71')
    
    axes[0, 0].set_title('Performance Metrics Comparison', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Score', fontsize=11)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(metrics)
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    axes[0, 1].hist(model_probs[:, 1][labels == 0], bins=50, alpha=0.5, 
                    label=f'{model_title} (Real)', color='#3498db', density=True)
    axes[0, 1].hist(model_probs[:, 1][labels == 1], bins=50, alpha=0.5, 
                    label=f'{model_title} (AI)', color='#e74c3c', density=True)
    
    if logreg_probs is not None:
        axes[0, 1].hist(logreg_probs[:, 1][labels == 0], bins=50, alpha=0.3, 
                                label='LogReg (Real)', color='#2ecc71', density=True, histtype='step', linewidth=2)
        axes[0, 1].hist(logreg_probs[:, 1][labels == 1], bins=50, alpha=0.3, 
                                label='LogReg (AI)', color='#f39c12', density=True, histtype='step', linewidth=2)
    
    axes[0, 1].set_title('Prediction Probability Distribution', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Probability (AI class)', fontsize=11)
    axes[0, 1].set_ylabel('Density', fontsize=11)
    axes[0, 1].legend(fontsize=10)
    
    model_confidences = model_probs[np.arange(len(model_probs)), model_preds]
    model_correct_conf = model_confidences[model_preds == labels]
    model_wrong_conf = model_confidences[model_preds != labels]
    
    if logreg_preds is not None and logreg_probs is not None:
        logreg_confidences = logreg_probs[np.arange(len(logreg_probs)), logreg_preds]
        logreg_correct_conf = logreg_confidences[logreg_preds == labels]
        logreg_wrong_conf = logreg_confidences[logreg_preds != labels]
        
        axes[1, 0].boxplot([model_correct_conf, model_wrong_conf, 
                              logreg_correct_conf, logreg_wrong_conf],
                             labels=[f'{model_title} Correct', f'{model_title} Wrong',
                                     'LogReg Correct', 'LogReg Wrong'])
    else:
        axes[1, 0].boxplot([model_correct_conf, model_wrong_conf],
                             labels=[f'{model_title} Correct', f'{model_title} Wrong'])
    
    axes[1, 0].set_title('Confidence Distribution', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Confidence', fontsize=11)
    axes[1, 0].set_ylim(0, 1)
    
    unique_labels, counts = np.unique(labels, return_counts=True)
    axes[1, 1].pie(counts, labels=unique_labels, autopct='%1.1f%%')
    axes[1, 1].set_title('Class Distribution', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    if return_buffer:
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return buf
    else:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return None
