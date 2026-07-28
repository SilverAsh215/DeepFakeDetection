"""
数据处理工具模块

提供数据加载和处理的工具函数：
- 批次数据解析
- 批次指标计算
- Logits 提取
- 数据诊断
"""
import torch
import torch.nn as nn
import logging
from typing import Any, Tuple, Optional, Dict
from contextlib import contextmanager

# 检测 PyTorch 版本
IS_TORCH_2_PLUS = torch.__version__ >= '2.0.0'

# 根据版本导入正确的 autocast
try:
    if IS_TORCH_2_PLUS:
        from torch.amp import autocast  # PyTorch 2.x
    else:
        from torch.cuda.amp import autocast  # PyTorch 1.x
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False


def parse_batch_data(batch_data: Any, is_training: bool = True,
                    logger: Optional[logging.Logger] = None) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    统一解析不同数据集返回的批次数据
    
    Args:
        batch_data: 批次数据（dict 或 tuple）
        is_training: 是否为训练模式
        logger: 日志器
        
    Returns:
        images, labels: 图像张量和标签张量
    """
    try:
        if isinstance(batch_data, dict):
            if "real" in batch_data and "fake" in batch_data and "label" in batch_data:
                real_tensor = batch_data["real"]
                fake_tensor = batch_data["fake"]
                
                if logger:
                    logger.debug(f"[Data Diagnostic] Batch shape - Real: {real_tensor.shape}, Fake: {fake_tensor.shape}")
                
                batch_size = real_tensor.shape[0]
                all_images = []
                batch_labels = []
                
                for i in range(batch_size):
                    real_img = real_tensor[i:i+1]
                    fake_img = fake_tensor[i:i+1]
                    
                    if isinstance(batch_data["label"], (list, tuple)):
                        label = batch_data["label"][i]
                    elif isinstance(batch_data["label"], torch.Tensor):
                        label = batch_data["label"][i].item()
                    else:
                        label = batch_data["label"]
                    
                    # 🔧 关键修复：验证集必须使用原始标签，不能根据 real==fake 判断
                    if is_training and torch.equal(real_img, fake_img):
                        # 训练集：real==fake 说明是降级处理的 Real 样本
                        all_images.append(real_img)
                        batch_labels.append(0)
                    else:
                        # 验证集 OR 训练集的配对样本：使用原始标签
                        # 🔧 关键修复：配对样本只添加一张图片，避免 batch size 翻倍
                        if not torch.equal(real_img, fake_img):
                            # 配对样本：只添加 real 图片，使用原始标签
                            all_images.append(real_img)
                            batch_labels.append(label)
                        else:
                            # 验证集：real==fake，但使用原始标签
                            all_images.append(real_img)
                            batch_labels.append(label)
                
                # 🔧 诊断：打印每个样本的处理情况
                if logger and len(all_images) != batch_size:
                    logger.info(f"[Data Diagnostic] Batch size mismatch: original={batch_size}, final images={len(all_images)}, final labels={len(batch_labels)}")
                
                if len(all_images) == 0:
                    raise ValueError("No images to process")
                images = torch.cat(all_images, dim=0)
                labels = torch.tensor(batch_labels, dtype=torch.long)
                
                if logger:
                    logger.info(f"[Data Diagnostic] Final batch - Images: {images.shape}, Labels: {labels.shape}, batch_labels count: {len(batch_labels)}")
            
            elif "image" in batch_data:
                images = batch_data["image"]
                labels = batch_data["label"]
                
                if logger:
                    logger.debug(f"[Data Diagnostic] Simple format - Images: {images.shape}, Labels: {labels.shape if hasattr(labels, 'shape') else len(labels)}")
            
            else:
                raise ValueError(f"Unknown dict format in batch_data: {batch_data.keys()}")
        
        elif isinstance(batch_data, (tuple, list)):
            if len(batch_data) != 2:
                raise ValueError(f"Expected tuple of (image, label), got {len(batch_data)} elements")
            images, labels = batch_data
            
            if logger:
                logger.debug(f"[Data Diagnostic] Tuple format - Images: {images.shape}, Labels: {labels.shape if hasattr(labels, 'shape') else len(labels)}")
        
        else:
            raise ValueError(f"Unknown batch_data type: {type(batch_data)}")
        
        if images is None or labels is None:
            raise ValueError("Parsed images or labels is None")
        
        return images, labels
    
    except Exception as e:
        if logger:
            logger.error(f"[Data Diagnostic] Failed to parse batch_data: {e}")
            logger.error(f"[Data Diagnostic] Batch data type: {type(batch_data)}")
            if isinstance(batch_data, dict):
                for key, value in batch_data.items():
                    if hasattr(value, 'shape'):
                        logger.error(f"[Data Diagnostic]   {key}: shape={value.shape}, dtype={value.dtype}")
                    else:
                        logger.error(f"[Data Diagnostic]   {key}: {value}")
        return None, None


@contextmanager
def autocast_context(device_type: Optional[str] = None):
    """统一的 AMP autocast 上下文管理器（兼容 PyTorch 不同版本）"""
    if AMP_AVAILABLE:
        if device_type:
            # PyTorch 2.x: torch.amp.autocast(device_type, dtype=...)
            # PyTorch 1.x: torch.cuda.amp.autocast(dtype=...)
            if IS_TORCH_2_PLUS:
                with autocast(device_type, dtype=torch.float16):
                    yield
            else:
                with autocast(dtype=torch.float16):
                    yield
        else:
            with autocast():
                yield
    else:
        yield


def extract_logits(outputs: Any) -> torch.Tensor:
    """
    从模型输出中提取 logits
    
    Args:
        outputs: 模型输出（可以是 tensor、tuple、dict）
        
    Returns:
        torch.Tensor: logits 张量 [B, num_classes]
    """
    if isinstance(outputs, torch.Tensor):
        return outputs
    elif isinstance(outputs, dict):
        if 'logits' in outputs:
            return outputs['logits']
        for key in ['preds', 'predictions', 'output']:
            if key in outputs:
                return outputs[key]
        if outputs:
            return list(outputs.values())[0]
        raise ValueError("Empty dict output")
    elif isinstance(outputs, (tuple, list)):
        if len(outputs) > 0:
            return outputs[0]
        raise ValueError("Empty tuple/list output")
    else:
        raise ValueError(f"Unknown output type: {type(outputs)}")


@torch.no_grad()
def compute_batch_metrics(
    outputs: Any,
    labels: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    计算批次指标（logits, probs_ai, preds）
    
    支持二分类（单通道）和多分类（多通道）输出。
    
    Args:
        outputs: 模型输出（dict、tensor、tuple 等）
        labels: 真实标签 [B]
        
    Returns:
        logits: 分类 logits [B, num_classes] 或 [B, 1]
        probs_ai: AI 类别的概率 [B]
        preds: 预测标签 [B]
        
    Raises:
        ValueError: 当 probs_ai 与 labels 维度不匹配时
    """
    logits = extract_logits(outputs)
    
    if logits.dim() == 1 or logits.size(1) == 1:
        # 二分类（单通道）
        squeezed = logits.squeeze(1) if logits.dim() > 1 else logits
        probs_ai = torch.sigmoid(squeezed)
        preds = (probs_ai > 0.5).long()
    else:
        # 多分类（多通道）
        probs = torch.softmax(logits, dim=1)
        probs_ai = probs[:, 1]
        preds = torch.argmax(probs, dim=1)
    
    # 确保 probs_ai 是 1 维的
    if probs_ai.dim() != 1:
        probs_ai = probs_ai.view(-1)
    
    # 验证维度匹配
    if probs_ai.shape[0] != labels.shape[0]:
        raise ValueError(f"Shape mismatch: probs_ai={probs_ai.shape}, labels={labels.shape}")
    
    return logits, probs_ai, preds


def log_data_loading_diagnostic(dataloader: Any, logger: logging.Logger, 
                               num_batches: int = 3) -> Dict[str, Any]:
    """
    记录数据加载的诊断信息
    
    Args:
        dataloader: 数据加载器
        logger: 日志器
        num_batches: 检查的批次数量
        
    Returns:
        Dict[str, Any]: 数据统计信息
    """
    data_stats = {
        'total_batches': 0,
        'total_samples': 0,
        'label_distribution': {0: 0, 1: 0},
        'image_shape': None,
        'has_nan': False,
        'has_inf': False
    }
    
    for batch_idx, batch_data in enumerate(dataloader):
        if batch_idx >= num_batches:
            break
        
        images, labels = parse_batch_data(batch_data, logger=logger)
        
        if images is not None and labels is not None:
            data_stats['total_batches'] += 1
            data_stats['total_samples'] += len(labels)
            
            if data_stats['image_shape'] is None:
                data_stats['image_shape'] = images.shape
            
            for label in labels:
                label_item = label.item() if isinstance(label, torch.Tensor) else label
                data_stats['label_distribution'][label_item] = \
                    data_stats['label_distribution'].get(label_item, 0) + 1
            
            if torch.isnan(images).any():
                data_stats['has_nan'] = True
            if torch.isinf(images).any():
                data_stats['has_inf'] = True
    
    logger.info(f"[Data Diagnostic] Sampled {data_stats['total_batches']} batches, "
               f"{data_stats['total_samples']} samples")
    logger.info(f"[Data Diagnostic] Image shape: {data_stats['image_shape']}")
    logger.info(f"[Data Diagnostic] Label distribution: {data_stats['label_distribution']}")
    
    if data_stats['has_nan']:
        logger.warning("[Data Diagnostic] ⚠️  NaN detected in input data!")
    if data_stats['has_inf']:
        logger.warning("[Data Diagnostic] ⚠️  Inf detected in input data!")
    
    return data_stats
