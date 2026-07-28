"""
阈值搜索工具函数
================

用于在验证阶段自动搜索最佳分类阈值，以优化 F1 Score 或 Accuracy。

主要功能：
- 搜索指定范围内的最佳阈值
- 支持自定义搜索范围和步长
- 返回最佳阈值及其对应的性能指标
- 可选的详细日志输出

使用示例：
--------
from src.tools.threshold_search import search_optimal_threshold, format_threshold_results

# 执行阈值搜索
best_threshold, results = search_optimal_threshold(
    all_probs=all_probs,
    all_labels=all_labels,
    search_range=(0.2, 0.8),
    search_step=0.05
)

# 格式化输出
formatted = format_threshold_results(results, best_threshold)
print(formatted)

作者：DeepFake Detection Team
版本：1.0
最后更新：2026
"""

import numpy as np
from typing import Tuple, Dict, List, Optional, Any
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score


def search_optimal_threshold(
    all_probs: np.ndarray,
    all_labels: np.ndarray,
    search_range: Tuple[float, float] = (0.2, 0.8),
    search_step: float = 0.05,
    optimize_metric: str = 'f1'
) -> Tuple[float, Dict[str, Any]]:
    """
    搜索最佳分类阈值
    
    Args:
        all_probs: 预测概率数组 (N,)
        all_labels: 真实标签数组 (N,)
        search_range: 搜索范围 (min, max)，默认 (0.2, 0.8)
        search_step: 搜索步长，默认 0.05
        optimize_metric: 优化目标，支持 'f1' 或 'accuracy'
        
    Returns:
        best_threshold: 最佳阈值
        results: 包含所有阈值搜索结果的字典
            {
                'best_threshold': float,
                'best_f1': float,
                'best_acc': float,
                'threshold_results': List[Dict],
                'default_f1': float,
                'default_acc': float
            }
    
    Example:
        >>> probs = np.array([0.1, 0.4, 0.6, 0.9])
        >>> labels = np.array([0, 0, 1, 1])
        >>> best_thresh, results = search_optimal_threshold(probs, labels)
        >>> print(f"最佳阈值：{best_thresh:.3f}")
    """
    # 输入验证
    if len(all_probs) != len(all_labels):
        raise ValueError(f"all_probs 和 all_labels 长度不匹配：{len(all_probs)} vs {len(all_labels)}")
    
    if len(all_probs) == 0:
        raise ValueError("all_probs 和 all_labels 不能为空")
    
    # 确保是 numpy 数组
    all_probs = np.asarray(all_probs)
    all_labels = np.asarray(all_labels)
    
    # 确保都是 1 维的（sklearn metrics 要求）
    # 使用 flatten() 确保完全展平，因为 extend 可能保留了数组结构
    if all_labels.ndim > 1:
        all_labels = all_labels.flatten()
    if all_probs.ndim > 1:
        all_probs = all_probs.flatten()
    
    # 确保长度匹配
    if len(all_labels) != len(all_probs):
        raise ValueError(f"all_probs 和 all_labels 长度不匹配：{len(all_probs)} vs {len(all_labels)} (shapes: {all_probs.shape} vs {all_labels.shape})")
    
    # 生成搜索范围
    thresholds = np.arange(search_range[0], search_range[1] + search_step/2, search_step)
    
    # 默认阈值 0.5 的结果（确保也是 1 维）
    default_preds = (all_probs >= 0.5).astype(int)
    if default_preds.ndim > 1:
        default_preds = default_preds.flatten()
    default_f1 = f1_score(all_labels, default_preds)
    default_acc = accuracy_score(all_labels, default_preds)
    
    # 搜索最佳阈值
    best_threshold = 0.5
    best_metric = 0
    best_f1 = default_f1
    best_acc = default_acc
    threshold_results = []
    
    for thresh in thresholds:
        preds = (all_probs >= thresh).astype(int)
        
        # 计算指标
        f1 = f1_score(all_labels, preds)
        acc = accuracy_score(all_labels, preds)
        
        # 根据优化目标选择最佳阈值
        if optimize_metric == 'f1':
            metric = f1
        elif optimize_metric == 'accuracy':
            metric = acc
        else:
            raise ValueError(f"不支持的优化目标：{optimize_metric}，支持 'f1' 或 'accuracy'")
        
        # 记录结果
        threshold_results.append({
            'threshold': float(thresh),
            'f1': float(f1),
            'accuracy': float(acc),
            'precision': float(precision_score(all_labels, preds, zero_division=0)),
            'recall': float(recall_score(all_labels, preds, zero_division=0))
        })
        
        # 更新最佳阈值
        if metric > best_metric:
            best_metric = metric
            best_threshold = thresh
            best_f1 = f1
            best_acc = acc
    
    # 返回结果
    return float(best_threshold), {
        'best_threshold': float(best_threshold),
        'best_f1': float(best_f1),
        'best_acc': float(best_acc),
        'threshold_results': threshold_results,
        'default_f1': float(default_f1),
        'default_acc': float(default_acc),
        'improvement_f1': float(best_f1 - default_f1),
        'improvement_acc': float(best_acc - default_acc)
    }


def format_threshold_results(
    results: Dict[str, Any],
    epoch: Optional[int] = None,
    use_rich: bool = False
) -> str:
    """
    格式化阈值搜索结果
    
    Args:
        results: search_optimal_threshold 返回的结果字典
        epoch: 可选的 epoch 编号
        use_rich: 是否使用 Rich 格式化（需要安装 rich 库）
        
    Returns:
        格式化后的字符串
        
    Example:
        >>> formatted = format_threshold_results(results, epoch=10)
        >>> print(formatted)
    """
    best_thresh = results['best_threshold']
    best_f1 = results['best_f1']
    best_acc = results['best_acc']
    default_f1 = results['default_f1']
    default_acc = results['default_acc']
    improvement_f1 = results['improvement_f1']
    improvement_acc = results['improvement_acc']
    
    # 基础信息
    lines = []
    
    if epoch is not None:
        lines.append(f"🔍 Threshold Search (Epoch {epoch+1}):")
    else:
        lines.append("🔍 Threshold Search:")
    
    lines.append(f"  Best threshold: {best_thresh:.3f} (F1={best_f1:.4f}, Acc={best_acc:.4f})")
    lines.append(f"  Default threshold (0.5): F1={default_f1:.4f}, Acc={default_acc:.4f}")
    
    # 改进幅度
    f1_sign = "+" if improvement_f1 > 0 else ""
    acc_sign = "+" if improvement_acc > 0 else ""
    lines.append(f"  Improvement: F1 {f1_sign}{improvement_f1:.4f}, Acc {acc_sign}{improvement_acc:.4f}")
    
    # 如果使用 Rich 格式化
    if use_rich:
        try:
            from rich.table import Table
            from rich import box
            
            # 创建表格
            table = Table(
                title=f"🔍 Threshold Search Results" + (f" (Epoch {epoch+1})" if epoch is not None else ""),
                box=box.ROUNDED,
                border_style="cyan",
                show_header=True,
                padding=(0, 2)
            )
            
            # 添加列
            table.add_column("Threshold", style="cyan", width=12)
            table.add_column("F1 Score", style="green", width=12)
            table.add_column("Accuracy", style="yellow", width=12)
            table.add_column("Precision", style="blue", width=12)
            table.add_column("Recall", style="magenta", width=12)
            table.add_column("Best", style="white", width=8)
            
            # 添加行
            for result in results['threshold_results']:
                is_best = abs(result['threshold'] - best_thresh) < 0.001
                best_mark = "⭐" if is_best else ""
                table.add_row(
                    f"{result['threshold']:.3f}",
                    f"{result['f1']:.4f}",
                    f"{result['accuracy']:.4f}",
                    f"{result['precision']:.4f}",
                    f"{result['recall']:.4f}",
                    best_mark
                )
            
            # 转换为字符串（需要 Rich 的 Console）
            # 这里返回表格对象，由调用者负责打印
            return table
            
        except ImportError:
            # Rich 不可用，回退到普通文本
            pass
    
    return '\n'.join(lines)


def get_threshold_improvement(
    results: Dict[str, Any],
    min_improvement: float = 0.001
) -> Dict[str, Any]:
    """
    分析阈值搜索的改进效果
    
    Args:
        results: search_optimal_threshold 返回的结果字典
        min_improvement: 最小改进阈值，小于此值认为改进不显著
        
    Returns:
        包含改进分析的字典
            {
                'significant': bool,  # 改进是否显著
                'f1_improvement': float,
                'acc_improvement': float,
                'recommendation': str  # 建议
            }
    
    Example:
        >>> analysis = get_threshold_improvement(results)
        >>> if analysis['significant']:
        ...     print(f"建议使用最佳阈值：{best_thresh:.3f}")
    """
    improvement_f1 = results['improvement_f1']
    improvement_acc = results['improvement_acc']
    
    significant = (abs(improvement_f1) > min_improvement or 
                   abs(improvement_acc) > min_improvement)
    
    # 生成建议
    if improvement_f1 > min_improvement and improvement_acc > min_improvement:
        recommendation = "强烈建议使用最佳阈值，F1 和 Acc 都有显著提升"
    elif improvement_f1 > min_improvement:
        recommendation = "建议使用最佳阈值，F1 有显著提升"
    elif improvement_acc > min_improvement:
        recommendation = "建议使用最佳阈值，Acc 有显著提升"
    elif improvement_f1 < -min_improvement or improvement_acc < -min_improvement:
        recommendation = "警告：最佳阈值表现不如默认阈值，建议检查数据分布"
    else:
        recommendation = "改进不显著，可以使用默认阈值 0.5"
    
    return {
        'significant': significant,
        'f1_improvement': improvement_f1,
        'acc_improvement': improvement_acc,
        'recommendation': recommendation
    }


# 便捷的日志输出函数
def log_threshold_search(
    logger: Any,
    results: Dict[str, Any],
    epoch: Optional[int] = None
):
    """
    将阈值搜索结果记录到日志
    
    Args:
        logger: 日志记录器（需要有 info 方法）
        results: search_optimal_threshold 返回的结果字典
        epoch: 可选的 epoch 编号
        
    Example:
        >>> log_threshold_search(logger, results, epoch=10)
    """
    best_thresh = results['best_threshold']
    best_f1 = results['best_f1']
    best_acc = results['best_acc']
    default_f1 = results['default_f1']
    default_acc = results['default_acc']
    improvement_f1 = results['improvement_f1']
    improvement_acc = results['improvement_acc']
    
    if epoch is not None:
        logger.info(f"🔍 Threshold Search (Epoch {epoch+1}):")
    else:
        logger.info("🔍 Threshold Search:")
    
    logger.info(f"  Best threshold: {best_thresh:.3f} (F1={best_f1:.4f}, Acc={best_acc:.4f})")
    logger.info(f"  Default threshold (0.5): F1={default_f1:.4f}, Acc={default_acc:.4f}")
    
    # 改进幅度
    f1_sign = "+" if improvement_f1 > 0 else ""
    acc_sign = "+" if improvement_acc > 0 else ""
    logger.info(f"  Improvement: F1 {f1_sign}{improvement_f1:.4f}, Acc {acc_sign}{improvement_acc:.4f}")
    
    # 分析建议
    analysis = get_threshold_improvement(results)
    logger.info(f"  Recommendation: {analysis['recommendation']}")
