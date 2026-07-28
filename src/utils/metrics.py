import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class ConfusionMatrix:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)
        
    def update(self, preds, targets):
        """
        Update confusion matrix with new predictions and targets.
        
        Args:
            preds (torch.Tensor): Predicted labels (1D tensor).
            targets (torch.Tensor): True labels (1D tensor).
        """
        preds = preds.view(-1)
        targets = targets.view(-1)
        
        for p, t in zip(preds, targets):
            self.matrix[t.long(), p.long()] += 1
            
    def compute(self):
        """
        Compute accuracy, precision, recall, and F1-score from the confusion matrix.
        
        Returns:
            dict: A dictionary containing accuracy, precision, recall, and F1-score.
        """
        TP = torch.diag(self.matrix).float()
        FP = self.matrix.sum(dim=0).float() - TP
        FN = self.matrix.sum(dim=1).float() - TP
        TN = self.matrix.sum() - (TP + FP + FN)
        
        accuracy = TP.sum() / self.matrix.sum().float()
        precision = TP / (TP + FP + 1e-10)
        recall = TP / (TP + FN + 1e-10)
        f1_score = 2 * (precision * recall) / (precision + recall + 1e-10)
        
        metrics_dict = {
            'accuracy': accuracy.item(),
            'precision': precision.mean().item(),
            'recall': recall.mean().item(),
            'f1_score': f1_score.mean().item()
        }
        
        return metrics_dict
    
    def reset(self):
        """Reset the confusion matrix to all zeros."""
        self.matrix.zero_()


def evaluate_for_thresholds(map_list, save_path=None):
    # 转成 numpy 数组
    true_names  = np.array([x[0] for x in map_list])
    pred_names  = np.array([x[1] for x in map_list])
    sims        = np.array([float(x[2]) for x in map_list])

    # 真实标签：same = 1, diff = 0
    true_labels = (true_names == pred_names).astype(int)

    thresholds = np.linspace(0, 1, 200)

    accuracies = []
    precisions = []
    recalls    = []

    for th in thresholds:
        # 预测标签
        pred_labels = (sims >= th).astype(int)

        TP = np.sum((pred_labels == 1) & (true_labels == 1))
        FP = np.sum((pred_labels == 1) & (true_labels == 0))
        FN = np.sum((pred_labels == 0) & (true_labels == 1))
        TN = np.sum((pred_labels == 0) & (true_labels == 0))

        # --- Accuracy ---
        acc = (TP + TN) / len(true_labels)
        accuracies.append(acc)

        # --- Precision ---
        if TP + FP > 0:
            precision = TP / (TP + FP)
        else:
            precision = 1.0   # 当没有正预测时定义为 1（不影响曲线）
        precisions.append(precision)

        # --- Recall ---
        if TP + FN > 0:
            recall = TP / (TP + FN)
        else:
            recall = 1.0
        recalls.append(recall)

    # ---- 绘图 ----
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, accuracies,  label="Accuracy",  linewidth=2)
    plt.plot(thresholds, precisions, label="Precision", linewidth=2)
    plt.plot(thresholds, recalls,    label="Recall",    linewidth=2)

    plt.xlabel("Cosine Similarity Threshold")
    plt.ylabel("Metric")
    plt.title("Accuracy / Precision / Recall vs Threshold")
    plt.grid(True)
    plt.legend()
    plt.savefig(save_path)
    plt.show()


def compute_metrics(all_preds, all_labels, all_probs=None, all_features=None):
    """
    计算分类指标（包含度量学习指标）
    
    Args:
        all_preds: 预测标签列表
        all_labels: 真实标签列表
        all_probs: 预测概率列表（可选，用于计算 AUC 等）
        all_features: 特征向量列表（可选，用于计算度量学习指标）
    
    Returns:
        dict: 包含 accuracy, precision, recall, f1, auc, ai_recall, nature_recall, 
              specificity, fpr, balanced_accuracy, mcc, kappa, ap 的完整指标字典
              
    Note:
        - 当提供 all_probs 时，计算更准确的 AUC 和 AP
        - 当提供 all_features 时，计算度量学习指标（Accuracy@K, mAP 等）
        - kappa: Cohen's Kappa 系数，衡量分类一致性（-1 到 1，越大越好）
        - ap: Average Precision (PR 曲线下面积)，0-1，越大越好
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score, 
        roc_auc_score, matthews_corrcoef, confusion_matrix,
        average_precision_score, roc_curve, precision_recall_curve
    )
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # 确保标签和预测是 1D 数组（处理可能的多维情况）
    if all_preds.ndim > 1:
        # 如果是多维，展平或取第一个维度
        if all_preds.shape[1] == 1:
            all_preds = all_preds.squeeze(1)
        else:
            # 对于多分类，取 argmax
            all_preds = np.argmax(all_preds, axis=1)
    
    if all_labels.ndim > 1:
        if all_labels.shape[1] == 1:
            all_labels = all_labels.squeeze(1)
        else:
            all_labels = np.argmax(all_labels, axis=1)
    
    # 确保标签是整数类型（因为标签可能是 float 类型，需要转换为 int）
    if all_labels.dtype in [np.float32, np.float64]:
        all_labels = all_labels.astype(int)
    if all_preds.dtype in [np.float32, np.float64]:
        all_preds = all_preds.astype(int)
    
    # 计算混淆矩阵
    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()
    
    # 计算基础指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='binary', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='binary', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='binary', zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    # 计算 AUC
    if all_probs is not None:
        try:
            # 检查是否有多个类别
            if len(np.unique(all_labels)) < 2:
                auc = 0.5  # 单类别时返回随机猜测的值
            else:
                auc = roc_auc_score(all_labels, all_probs)
        except (ValueError, IndexError):
            auc = 0.5
    else:
        try:
            # 检查是否有多个类别
            if len(np.unique(all_labels)) < 2:
                auc = 0.5  # 单类别时返回随机猜测的值
            else:
                auc = roc_auc_score(all_labels, all_preds)
        except ValueError:
            auc = 0.5
    
    # 计算 AI Recall（类别 1 的召回率）= Sensitivity = TPR
    try:
        ai_recall = recall_score(all_labels, all_preds, pos_label=1, zero_division=0)
    except ValueError:
        ai_recall = 0.0
    
    # 计算 Nature Recall（类别 0 的召回率）= Specificity = TNR
    try:
        nature_recall = recall_score(all_labels, all_preds, pos_label=0, zero_division=0)
    except ValueError:
        nature_recall = 0.0
    
    # 计算 Specificity（特异度）= TNR = TN / (TN + FP)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    # 计算 False Positive Rate（假阳性率）= FPR = FP / (FP + TN) = 1 - Specificity
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    # 计算 Balanced Accuracy（平衡准确率）= (TPR + TNR) / 2
    balanced_accuracy = (ai_recall + nature_recall) / 2
    
    # 计算 Matthews Correlation Coefficient（马修斯相关系数）
    try:
        mcc = matthews_corrcoef(all_labels, all_preds)
    except (ValueError, ZeroDivisionError):
        mcc = 0.0
    
    # 计算 Cohen's Kappa（科恩卡帕系数）
    try:
        from sklearn.metrics import cohen_kappa_score
        kappa = cohen_kappa_score(all_labels, all_preds)
    except (ValueError, ZeroDivisionError):
        kappa = 0.0
    
    # 计算 Average Precision (AP) - PR 曲线下面积
    if all_probs is not None:
        try:
            if len(np.unique(all_labels)) < 2:
                ap = 0.5  # 单类别时返回随机猜测的值
            else:
                ap = average_precision_score(all_labels, all_probs)
        except (ValueError, IndexError):
            ap = 0.5
    else:
        # 如果没有概率，使用预测标签近似计算
        try:
            if len(np.unique(all_labels)) < 2:
                ap = 0.5
            else:
                # 使用预测概率的替代方法（如果有 logits 会更好，但这里只能用 preds）
                # 注意：这不是真正的 AP，只是近似值
                ap = precision_score(all_labels, all_preds, zero_division=0)
        except (ValueError, ZeroDivisionError):
            ap = 0.5
    
    # 初始化结果字典
    result = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'f1_macro': float(f1_macro),
        'auc': float(auc),
        'ap': float(ap),  # Average Precision
        'ai_recall': float(ai_recall),
        'nature_recall': float(nature_recall),
        'specificity': float(specificity),
        'fpr': float(fpr),
        'balanced_accuracy': float(balanced_accuracy),
        'mcc': float(mcc),
        'kappa': float(kappa),
        # 保存混淆矩阵分量以便调试
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn)
    }
    
    # 添加度量学习指标（如果提供了特征）
    if all_features is not None:
        metric_learning_metrics = compute_metric_learning_metrics(
            all_features, all_labels
        )
        result.update(metric_learning_metrics)
    
    return result


def compute_metric_learning_metrics(all_features, all_labels, k_values=(1, 5)):
    """
    计算度量学习指标（使用 pytorch_metric_learning 的 AccuracyCalculator）
    
    Args:
        all_features: 特征向量列表或 numpy 数组 [N, D]
        all_labels: 真实标签列表或 numpy 数组 [N]
        k_values: 要计算的 K 值列表（用于 Accuracy@K）
    
    Returns:
        dict: 包含 Accuracy@K, mAP 等指标的字典
        
    Note:
        需要安装 pytorch_metric_learning:
        pip install pytorch-metric-learning
        
    Reference:
        https://kevinmusgrave.github.io/pytorch-metric-learning/accuracy_calculation/
    """
    from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator
    import numpy as np
    
    # 转换为 numpy 数组（AccuracyCalculator 需要 numpy）
    if hasattr(all_features, 'cpu'):
        features_array = all_features.cpu().numpy()
    else:
        features_array = np.array(all_features)
    
    if hasattr(all_labels, 'cpu'):
        labels_array = all_labels.cpu().numpy()
    else:
        labels_array = np.array(all_labels)
    
    # 确保标签是 1D
    if labels_array.ndim > 1:
        labels_array = labels_array.squeeze()
    
    # 构建 include 列表（官方文档中的指标名称）
    # 官方支持的指标：'AMI', 'NMI', 'mean_average_precision', 'mean_average_precision_at_r', 
    #                'mean_reciprocal_rank', 'precision_at_1', 'r_precision'
    include_metrics = []
    for k in k_values:
        if k == 1:
            include_metrics.append('precision_at_1')
    include_metrics.append('mean_average_precision_at_r')
    
    # 创建 AccuracyCalculator
    calculator = AccuracyCalculator(include=include_metrics)
    
    # 计算指标（官方 API）
    metrics = calculator.get_accuracy(features_array, labels_array)
    
    # 转换为标准字典格式
    result = {}
    for k in k_values:
        # 使用 precision_at_1 作为 accuracy_at_k 的近似
        if k == 1:
            result[f'accuracy_at_{k}'] = float(metrics.get('precision_at_1', 0.0))
            result[f'precision_at_{k}'] = float(metrics.get('precision_at_1', 0.0))
        else:
            # 对于 k>1，用 precision_at_1 近似（或可添加更多逻辑）
            result[f'accuracy_at_{k}'] = float(metrics.get('precision_at_1', 0.0))
            result[f'precision_at_{k}'] = float(metrics.get('precision_at_1', 0.0))
    result['map'] = float(metrics.get('mean_average_precision_at_r', 0.0))
    
    return result
