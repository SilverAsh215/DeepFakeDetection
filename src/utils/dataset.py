"""
数据集加载模块

提供多种数据集加载器：
- GenImageDataset: 通用图像数据集
- MSCOCOAIDataset: MS COCOAI 数据集（支持缓存和预加载）
- DDADataset: DDA 数据集
- DDACOCODataset: DDA-COCO 数据集
"""

import os
import logging
from typing import Dict, List, Optional, Tuple, Union, Any, Callable
from pathlib import Path
from functools import wraps
from collections import Counter
import time
import random

import torch
import numpy as np
import PIL.Image as Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import warnings
from PIL import ImageFile

# 配置警告和图像加载
ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore", message="Truncated File Read")

# 模块级常量
DEFAULT_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "mscocoai")
DEFAULT_MAX_PRELOAD_IMAGES = 10000
DEFAULT_RANDOM_SEED = 42

# 配置日志记录器
logger = logging.getLogger(__name__)


# ==================== 工具函数 ====================

def validate_transform(
    transform: Any,
    label_binary: Optional[int] = None,
    context: str = "sample"
) -> Any:
    """
    验证并返回合适的 transform 函数
    
    Args:
        transform: 待验证的 transform（可以是 callable 或 dict）
        label_binary: 可选的标签（0=Nature, 1=AI），用于选择合适的 transform
        context: 错误消息的上下文描述
        
    Returns:
        可用于应用变换的 callable
        
    Raises:
        KeyError: 当 transform 是字典但缺少必要的键
        TypeError: 当 transform 不是 callable 或字典中包含非 callable
        ValueError: 当使用字典 transform 但未提供 label_binary 时
    """
    if isinstance(transform, dict):
        # 验证字典键是否存在
        if 'nature' not in transform or 'ai' not in transform:
            missing_keys = []
            if 'nature' not in transform:
                missing_keys.append('nature')
            if 'ai' not in transform:
                missing_keys.append('ai')
            
            raise KeyError(
                f"Transform dict is missing required keys: {missing_keys}. "
                f"Current keys: {list(transform.keys())}. "
                f"Hint: When using label-aware augmentation, transform must be a dict with "
                f"both 'nature' (for real images) and 'ai' (for generated images) transforms."
            )
        
        # 根据 label 选择 transform
        if label_binary is None:
            raise ValueError(
                "label_binary is required when using dict transform. "
                "This indicates a bug in the dataset implementation. "
                "Please ensure label_binary is passed to validate_transform()."
            )
        
        transform_name = 'nature' if label_binary == 0 else 'ai'
        selected_transform = transform[transform_name]
        
        # 验证选择的 transform 是否可调用
        if not callable(selected_transform):
            raise TypeError(
                f"Transform for '{transform_name}' is not callable. "
                f"Got type: {type(selected_transform).__name__}. "
                f"Hint: Ensure transform['{transform_name}'] is an albumentations.Compose object "
                f"or other callable transform."
            )
        
        return selected_transform
    else:
        # 验证 transform 是否可调用
        if not callable(transform):
            raise TypeError(
                f"Transform must be callable (e.g., albumentations.Compose) or dict of callables, "
                f"but got type: {type(transform).__name__}. "
                f"Hint: Check your transform initialization code."
            )
        
        return transform


def validate_transform_output(
    image: Any,
    idx: Optional[Union[int, str]] = None,
    context: str = ""
) -> None:
    """
    验证 transform 输出是否有效
    
    Args:
        image: transform 输出的图像
        idx: 样本索引（用于错误消息）
        context: 额外上下文描述
        
    Raises:
        ValueError: 当图像为 None 或为空
        TypeError: 当图像既不是 numpy 数组也不是 torch.Tensor
    """
    idx_str = f" at index {idx}" if idx is not None else ""
    context_str = f" {context}" if context else ""
    
    if image is None:
        raise ValueError(
            f"Transform returned None{idx_str}.{context_str} "
            f"Hint: Check if your transform pipeline is correctly returning the 'image' key."
        )
    
    # 允许 numpy 数组或 torch.Tensor（albumentations 可以输出两者）
    if not isinstance(image, (np.ndarray, torch.Tensor)):
        raise TypeError(
            f"Transform output must be numpy array or torch.Tensor{idx_str},{context_str} "
            f"but got {type(image).__name__}. "
            f"Hint: Ensure your transform pipeline is valid."
        )
    
    # 只检查 numpy 数组的大小（Tensor 有 numel() 方法）
    if isinstance(image, np.ndarray) and image.size == 0:
        raise ValueError(
            f"Transform returned empty image{idx_str}.{context_str} "
            f"Hint: This may be caused by invalid crop parameters or corrupted input image."
        )
    
    if isinstance(image, torch.Tensor) and image.numel() == 0:
        raise ValueError(
            f"Transform returned empty image{idx_str}.{context_str} "
            f"Hint: This may be caused by invalid crop parameters or corrupted input image."
        )


def apply_transform_safe(
    transform: Any,
    image: np.ndarray,
    idx: Optional[int] = None,
    label_binary: Optional[int] = None,
    context: str = ""
) -> Union[np.ndarray, torch.Tensor]:
    """
    安全地应用 transform 并验证输出
    
    Args:
        transform: 可调用或字典形式的 transform
        image: 输入图像（numpy 数组）
        idx: 样本索引（用于日志和错误消息）
        label_binary: 标签（0=Nature, 1=AI），用于字典 transform 选择合适的变换
        context: 额外上下文描述
        
    Returns:
        变换后的图像（numpy 数组或 torch.Tensor，取决于 transform 配置）
        
    Raises:
        Exception: 当 transform 应用失败或输出无效时抛出异常
    """
    # 构建上下文信息
    context_str = context if context else f"index {idx}"
    
    # 验证并获取合适的 transform
    applied_transform = validate_transform(transform, label_binary=label_binary, context=context_str)
    
    # 应用 transform
    try:
        # torchvision.transforms.Compose 接受 PIL Image 或 Tensor
        # albumentations.Compose 接受 numpy array，返回 dict
        # 通过检查是否是 Compose 来判断
        import torchvision.transforms as T
        
        # 如果是 torchvision Compose 或包含 torchvision transforms，使用 PIL Image
        if isinstance(applied_transform, T.Compose):
            # torchvision Compose - 需要 PIL Image
            if isinstance(image, np.ndarray):
                from PIL import Image as PILImage
                image = PILImage.fromarray(image)
            result = applied_transform(image)
            result_image = result
        else:
            # albumentations 风格 - 接受 numpy array
            result = applied_transform(image=image)
            result_image = result['image'] if isinstance(result, dict) else result
    except Exception as e:
        logger.error(
            f"Transform failed for sample {context_str}: "
            f"{type(e).__name__}: {e}"
        )
        raise
    
    # 验证输出
    validate_transform_output(result_image, idx=idx, context=context)
    
    return result_image


def timing_decorator(func: Callable) -> Callable:
    """
    性能监控装饰器：记录函数执行时间
    
    Args:
        func: 被装饰的函数
        
    Returns:
        包装后的函数
        
    Example:
        @timing_decorator
        def slow_function():
            time.sleep(1)
        
        slow_function()  # 会打印执行时间
    """
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start_time = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            end_time = time.perf_counter()
            elapsed_time = end_time - start_time
            logger.debug(
                f"{func.__name__} executed in {elapsed_time:.4f}s "
                f"({elapsed_time*1000:.2f}ms)"
            )
    return wrapper


def benchmark_dataset_method(method_name: str = "") -> Callable:
    """
    Dataset 方法性能监控装饰器
    
    Args:
        method_name: 方法名称（用于日志，留空则自动获取）
        
    Returns:
        装饰器函数
        
    Example:
        class MyDataset:
            @benchmark_dataset_method("load_image")
            def __getitem__(self, idx):
                return self.load_image(idx)
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            name = method_name or func.__name__
            start_time = time.perf_counter()
            
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as e:
                logger.error(f"{name} failed after {time.perf_counter() - start_time:.4f}s: {e}")
                raise
            finally:
                elapsed = time.perf_counter() - start_time
                logger.debug(f"{name} completed in {elapsed:.4f}s ({elapsed*1000:.2f}ms)")
        
        return wrapper
    return decorator

class GenImageDataset(torch.utils.data.Dataset):
    def __init__(self, 
                 dataset_root="datasets/CelebDataProcessed",
                 class_yaml_path=None,
                 split='train',
                 num_classes=10,
                 train_size=0.98,
                 transform=None,
                 create_yaml=False,
                 use_paired_split=False,
                 use_dda_mixup=False,
                 dda_mixup_config=None,
                 use_jpeg_compression: bool = False,
                 jpeg_quality_json: Optional[str] = None,
                 max_samples: Optional[int] = None,
                 resample_per_epoch: bool = False,
                 use_multi_scale: bool = True,
                 multi_scale_down_range: Tuple[float, float] = (0.2, 1.0),
                 multi_scale_up_range: Tuple[float, float] = (1.0, 3.5)):
        """
        通用图像数据集
        
        Args:
            dataset_root: 数据集根目录
            class_yaml_path: 类别映射 YAML 文件路径（None 则自动从目录结构创建）
            split: 数据集划分 ('train', 'validation', 'test')
                  - 'train': 训练集模式，支持配对、Mixup、多尺度等增强
                  - 'validation': 验证集模式，简化处理，用于评估
                  - 'test': 测试集模式，加载所有图像，只应用基础变换
            num_classes: 使用的类别数量（None 则使用所有类别）
            train_size: 训练集比例（仅当 split='train' 或 'validation' 时有效）
            transform: 数据变换
            create_yaml: 是否创建 YAML 文件
            use_paired_split: 是否使用配对划分模式（防止相同文件名的图片被分到不同集合）
                           当数据集中存在配对样本（如 0_real/image001.jpg 和 1_fake/image001.jpg）时，
                           启用此选项可以确保配对的样本不会被分开到训练集和验证集
            use_dda_mixup: 是否使用 DDA Mixup 增强（在 Dataset 中应用像素和频域混合）
            dda_mixup_config: DDA Mixup 配置字典，包含：
                             - p_pixelmix: Pixel Mix 概率（默认 0.2）
                             - r_pixelmix: Pixel Mix 混合比例上限（默认 0.8）
                             - p_freqmix: Frequency Mix 概率（默认 0.2）
                             - r_freqmix: Frequency Mix 混合比例上限（默认 0.8）
                             - device: 设备（默认 'cpu'）
            use_jpeg_compression: 是否使用配对 JPEG 压缩（官方 DDA 核心步骤）
            jpeg_quality_json: JPEG 质量因子映射文件路径（如 MSCOCO_train2017.json）
                              用于存储每张 Real 图像的 JPEG 质量因子
            max_samples: 最大样本数限制（用于快速测试），None 则使用全部样本
            resample_per_epoch: 是否每个 epoch 重新采样（仅当 max_samples 设置时有效）
                              True: 训练集每个 epoch 重新随机采样
                              False: 只在初始化时采样一次
            use_multi_scale: 是否使用 DDA 多尺度缩放（强烈推荐！）
            multi_scale_down_range: 下缩放范围（默认 (0.2, 1.0)，DDA 官方配置）
            multi_scale_up_range: 上缩放范围（默认 (1.0, 3.5)，DDA 官方配置）
        """
        self.dataset_root = dataset_root
        self.transform = transform
        self.image_paths = []
        self.labels = []
        self.seed = 42
        self.max_samples = max_samples
        self.resample_per_epoch = resample_per_epoch
        self._original_image_paths = None  # 保存原始数据用于重新采样
        self._current_epoch = 1  # 当前 epoch
        
        # DDA 多尺度缩放配置（核心功能！）
        self.use_multi_scale = use_multi_scale
        self.multi_scale_down_range = multi_scale_down_range
        self.multi_scale_up_range = multi_scale_up_range
        
        if use_multi_scale:
            logger.info(f"✓ DDA Multi-scale enabled: down={multi_scale_down_range}, up={multi_scale_up_range}")
            logger.info(f"  Reference: Dual-Data-Alignment/Training/data/datasets.py line 243-256")
        
        # 配对 JPEG 压缩配置（官方 DDA 核心步骤）
        self.use_jpeg_compression = use_jpeg_compression
        self.jpeg_quality_mapping = {}
        if use_jpeg_compression and jpeg_quality_json:
            import json
            logger.info(f'Loading JPEG quality mapping from {jpeg_quality_json}')
            with open(jpeg_quality_json, 'r') as f:
                self.jpeg_quality_mapping = json.load(f)
            logger.info(f'Loaded JPEG quality mapping for {len(self.jpeg_quality_mapping)} images')
        elif use_jpeg_compression:
            logger.warning('use_jpeg_compression=True but jpeg_quality_json not provided, disabling JPEG compression')
            self.use_jpeg_compression = False
        
        # DDA Mixup 配置
        self.use_dda_mixup = use_dda_mixup
        if use_dda_mixup:
            from src.tools.dda_alignment import DualDataAlignment
            
            default_config = {
                'p_pixelmix': 0.2,
                'r_pixelmix': 0.8,
                'p_freqmix': 0.2,
                'r_freqmix': 0.8,
                'device': 'cpu',
            }
            if dda_mixup_config:
                default_config.update(dda_mixup_config)
            
            self.dda_aligner = DualDataAlignment(
                device=default_config['device'],
                use_dct_freqmix=True,
                dct_freqmix_prob=default_config['p_freqmix'],
                dct_freqmix_ratio=(0.0, default_config['r_freqmix']),
                dct_freqmix_patch=-1,  # 全局 DCT
                use_pixel_mixup=True,
                pixel_mixup_prob=default_config['p_pixelmix'],
                pixel_mixup_ratio=(0.0, default_config['r_pixelmix']),
                use_pixel_alignment=False,  # 数据集已对齐
                use_multi_resolution=False,
                jpeg_probability=0.0,  # 不使用 JPEG 压缩（在 Transform 中处理）
                mixup_probability=0.0,  # 不使用标准 Mixup（使用 DDA Mixup）
            )
        else:
            self.dda_aligner = None
        
        assert split in ['train', 'validation', 'test'], "split must be 'train', 'validation' or 'test'"
        self.split = split
        
        # 加载 label_map（所有模式都需要）
        if class_yaml_path is None:
            logger.info(f"No class_yaml_path provided, auto-creating from dataset structure")
            self._create_label_yaml_auto(dataset_root, num_classes=num_classes)
        elif create_yaml:
            self._create_label_yaml(dataset_root, class_yaml_path)
            self.label_map = self._load_label_yaml(class_yaml_path)
        else:
            self.label_map = self._load_label_yaml(class_yaml_path)
        
        # 加载图像路径（所有模式都需要）
        for label_idx, person_name in tqdm(self.label_map.items(), desc="Loading dataset"):
            person_dir = os.path.join(dataset_root, person_name)
            
            if os.path.isdir(person_dir):
                for img_name in os.listdir(person_dir):
                    if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        img_path = os.path.join(person_dir, img_name)
                        if os.path.getsize(img_path) > 0:
                            self.image_paths.append(img_path)
                            self.labels.append(label_idx)
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No valid images found in {dataset_root}")
        
        # 根据 split 模式处理数据划分
        if self.split == 'test':
            # 测试集模式：使用所有图像，不进行划分
            logger.info(f"Test mode: Loading all {len(self.image_paths):,} images without splitting")
            self.test_paths = self.image_paths.copy()
            self.test_labels = self.labels.copy()
        elif self.split in ['train', 'validation']:
            # 训练集/验证集模式：进行划分
            # 使用配对划分模式：确保相同文件名的图片不会被分开
            if use_paired_split:
                logger.info(f"Using paired split mode to prevent data leakage...")
                self._paired_train_val_split(train_size)
            else:
                self.train_paths, self.val_paths, self.train_labels, self.val_labels = train_test_split(
                    self.image_paths, 
                    self.labels, 
                    test_size=1-train_size, 
                    random_state=self.seed, 
                    stratify=self.labels
                )
            
            print(f"Dataset loaded: {len(self.image_paths)} total images")
            print(f"Train: {len(self.train_paths)}, Val: {len(self.val_paths)}")
            
            # 🔧 性能优化：预计算配对关系（避免在 __getitem__ 中重复查找）
            if self.split == 'train' and use_paired_split:
                self._build_pairing_map()
            
            # max_samples 采样（在划分之后，只对训练集采样）
            if max_samples is not None and max_samples > 0 and self.split == 'train':
                logger.info(f"Randomly sampling {max_samples} training samples from {len(self.train_paths)} total training samples...")
                
                # 保存原始训练集（用于后续 epoch 重新采样）
                if resample_per_epoch:
                    self._original_train_paths = self.train_paths.copy()
                    self._original_train_labels = self.train_labels.copy()
                    logger.info(f"✓ Saved original training set ({len(self.train_paths)} samples) for per-epoch resampling")
                
                if len(self.train_paths) > max_samples:
                    # 分层采样，保持类别分布
                    try:
                        self.train_paths, _, self.train_labels, _ = train_test_split(
                            self.train_paths, self.train_labels,
                            train_size=max_samples,
                            stratify=self.train_labels,
                            random_state=self.seed + (self._current_epoch - 1)
                        )
                        logger.info(f"✓ Sampled {max_samples} training samples with stratified sampling (epoch {self._current_epoch})")
                    except Exception as e:
                        logger.warning(f"Stratified sampling failed: {e}, using random sampling")
                        # Fallback: 简单随机采样
                        import random
                        random.seed(self.seed + (self._current_epoch - 1))
                        indices = random.sample(range(len(self.train_paths)), max_samples)
                        self.train_paths = [self.train_paths[i] for i in indices]
                        self.train_labels = [self.train_labels[i] for i in indices]
                        logger.info(f"✓ Sampled {max_samples} training samples with random sampling (epoch {self._current_epoch})")
                else:
                    logger.info(f"Training set already has {len(self.train_paths)} samples (<= {max_samples}), no sampling needed")
    
    def _apply_dda_mixup(self, real_image: Image.Image, fake_image: Image.Image) -> Image.Image:
        """
        应用官方 DDA Mixup（像素域 + 频域）
        
        参考：Dual-Data-Alignment/Training/data/datasets.py line 210-236
        
        Args:
            real_image: 真实图像（PIL）
            fake_image: AI 图像（PIL）
        
        Returns:
            enhanced_fake: 增强后的 AI 图像
        """
        if not self.use_dda_mixup or self.dda_aligner is None:
            return fake_image
        
        from src.utils.dda_alignment import pixel_blend_mix, freq_blend_mix
        
        # 从配置中获取参数
        pixel_mixup_prob = getattr(self.dda_aligner, 'pixel_mixup_prob', 0.2)
        pixel_mixup_ratio = getattr(self.dda_aligner, 'pixel_mixup_ratio', (0.0, 0.8))
        dct_freqmix_prob = getattr(self.dda_aligner, 'dct_freqmix_prob', 0.2)
        dct_freqmix_ratio = getattr(self.dda_aligner, 'dct_freqmix_ratio', (0.0, 0.8))
        
        blending_operations = []
        
        # 决定应用哪些 Mixup
        if pixel_mixup_prob > 0 and random.random() < pixel_mixup_prob:
            blending_operations.append("pixel")
        
        if dct_freqmix_prob > 0 and random.random() < dct_freqmix_prob:
            blending_operations.append("frequency")
        
        # 应用 Mixup
        enhanced_fake = fake_image
        for operation in blending_operations:
            if operation == "pixel":
                # 调整 fake 图像尺寸与 real 一致
                if real_image.size != enhanced_fake.size:
                    resize_methods = [
                        Image.NEAREST, Image.BOX, Image.BILINEAR,
                        Image.HAMMING, Image.BICUBIC, Image.LANCZOS
                    ]
                    resize_method = random.choice(resize_methods)
                    enhanced_fake = enhanced_fake.resize(real_image.size, resize_method)
                
                # 应用 Pixel Mix
                enhanced_fake = pixel_blend_mix(
                    real_img=real_image,
                    fake_img=enhanced_fake,
                    ratios=[0, pixel_mixup_ratio[1]],
                )
            
            elif operation == "frequency":
                enhanced_fake = freq_blend_mix(
                    real_img=real_image,
                    fake_img=enhanced_fake,
                    ratios=[0, dct_freqmix_ratio[1]],
                    patch=-1,  # 全局 DCT
                )
        
        return enhanced_fake
    
    def _apply_dda_multi_scale(self, img_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        应用 DDA 风格的多尺度缩放（核心功能！）
        
        参考实现：Dual-Data-Alignment/Training/data/datasets.py line 243-256
        
        实现细节：
        1. 对每个样本应用 2 次缩放（下缩放 + 上缩放）
        2. 下缩放因子：random(0.2, 1.0)
        3. 上缩放因子：random(1.0, 3.5)
        4. 随机插值方法：从 6 种插值方法中随机选择 2 种
        
        Args:
            img_dict: {
                'real': PIL Image,
                'fake': PIL Image,
                ...
            }
        
        Returns:
            img_dict: {
                'real': PIL Image,
                'fake': PIL Image,
                'real_resized': [PIL_down, PIL_up],  # 2 个缩放版本
                'fake_resized': [PIL_down, PIL_up],  # 2 个缩放版本
            }
        """
        from PIL import Image
        
        # 6 种插值方法（与 DDA 官方一致）
        resampling_methods = [
            Image.NEAREST,      # 最近邻
            Image.BOX,          # 盒式滤波
            Image.BILINEAR,     # 双线性
            Image.HAMMING,      # 汉明窗
            Image.BICUBIC,      # 双三次
            Image.LANCZOS,      # Lanczos
        ]
        
        # 获取缩放范围（从配置中读取）
        down_range = getattr(self, 'multi_scale_down_range', (0.2, 1.0))
        up_range = getattr(self, 'multi_scale_up_range', (1.0, 3.5))
        
        # 生成缩放因子
        down_resize_factor = random.uniform(*down_range)
        upper_resize_factor = random.uniform(*up_range)
        
        # 随机选择 2 种不同的插值方法
        resize_methods = random.sample(resampling_methods, 2)
        
        # 对 real 和 fake 都应用相同的缩放
        img_dict['real_resized'] = []
        img_dict['fake_resized'] = []
        
        for resize_factor, resize_method in zip(
            [down_resize_factor, upper_resize_factor], resize_methods
        ):
            # 缩放 real 图像
            real_resized = self._apply_resize(
                img_dict['real'], resize_factor, resize_method
            )
            img_dict['real_resized'].append(real_resized)
            
            # 缩放 fake 图像
            fake_resized = self._apply_resize(
                img_dict['fake'], resize_factor, resize_method
            )
            img_dict['fake_resized'].append(fake_resized)
        
        return img_dict
    
    def _apply_resize(self, img: Image.Image, resize_factor: float, 
                     resize_method: int) -> Image.Image:
        """
        应用缩放操作
        
        Args:
            img: PIL Image
            resize_factor: 缩放因子（<1 缩小，>1 放大）
            resize_method: 插值方法（PIL.Image.*）
        
        Returns:
            resized_img: PIL Image
        """
        # 计算新的尺寸
        w, h = img.size
        new_w = int(w * resize_factor)
        new_h = int(h * resize_factor)
        
        # 确保最小尺寸（防止过小）
        new_w = max(new_w, 16)
        new_h = max(new_h, 16)
        
        # 应用缩放
        resized = img.resize((new_w, new_h), resize_method)
        
        return resized
    
    def _apply_transform_to_dict(self, img_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        对字典格式的图像应用 Transform（支持官方 DDA 数据流）
        
        ⚠️ 重要：DDA 数据集的核心价值是消除 real/fake 之间的系统性差异
        因此，对 real 和 fake 应使用**完全相同的 Transform**，避免重新引入人工偏差
        
        Args:
            img_dict: {
                'real': PIL Image,
                'fake': PIL Image,
                'real_resized': [PIL, PIL],
                'fake_resized': [PIL, PIL],
            }
        
        Returns:
            transformed_dict: {
                'real': Tensor [C, H, W],
                'fake': Tensor [C, H, W],
                'real_resized': [Tensor, Tensor],
                'fake_resized': [Tensor, Tensor],
            }
        """
        result = {}
        
        # ⚠️ 关键修改：对 real 和 fake 使用相同的 Transform
        # 原因：DDA 数据集已经对齐了 real/fake，不应再引入人工差异
        # 如果 transform 是字典（label-aware），只使用其中一个（例如 'nature'）
        if isinstance(self.transform, dict):
            # 使用相同的 transform（避免引入人工偏差）
            # 选择 'nature' 作为标准 transform
            common_transform = self.transform.get('nature', self.transform.get('ai'))
        else:
            common_transform = self.transform
        
        # 处理 real 和 fake（使用相同的 transform）
        for key in ['real', 'fake']:
            pil_img = img_dict.get(key)
            if pil_img is not None and common_transform is not None:
                img = np.array(pil_img) if isinstance(pil_img, Image.Image) else pil_img
                # 如果是 torchvision Compose，需要 PIL Image
                import torchvision.transforms as T
                if isinstance(common_transform, T.Compose):
                    # torchvision Compose - 需要 PIL Image
                    if isinstance(img, np.ndarray):
                        from PIL import Image as PILImage
                        img = PILImage.fromarray(img)
                    result[key] = common_transform(img)
                else:
                    # albumentations 风格
                    transformed = common_transform(image=img)
                    result[key] = transformed['image'] if isinstance(transformed, dict) else transformed
            else:
                result[key] = None
        
        # 处理 real_resized 和 fake_resized（列表，也使用相同的 transform）
        # ⚠️ 关键：即使列表为空也要返回，保持字典结构完整
        for key in ['real_resized', 'fake_resized']:
            result[key] = []  # 先初始化为空列表
            if key in img_dict and img_dict[key]:
                for pil_img in img_dict[key]:
                    if pil_img is not None and common_transform is not None:
                        img = np.array(pil_img)
                        # 如果是 torchvision Compose，需要 PIL Image
                        import torchvision.transforms as T
                        if isinstance(common_transform, T.Compose):
                            # torchvision Compose - 需要 PIL Image
                            if isinstance(img, np.ndarray):
                                from PIL import Image as PILImage
                                img = PILImage.fromarray(img)
                            result[key].append(common_transform(img))
                        else:
                            # albumentations 风格 - 直接使用 PIL 图像
                            # ⚠️ 关键：albumentations 支持直接传入 PIL 图像
                            transformed = common_transform(image=pil_img)
                            result[key].append(transformed['image'] if isinstance(transformed, dict) else transformed)
        
        return result
    
    def __len__(self):
        if self.split == 'train':
            return len(self.train_paths)
        elif self.split == 'validation':
            return len(self.val_paths)
        elif self.split == 'test':
            return len(self.test_paths)
        return 0
    
    def __getitem__(self, idx):
        """
        获取样本（支持官方 DDA 数据流）
        
        返回格式：
        - 训练集：{'real': Tensor, 'fake': Tensor, 'label': int, ...}（支持配对、Mixup、多尺度）
        - 验证集：{'real': Tensor, 'fake': Tensor, 'label': int}（简化模式，real=fake）
        - 测试集：{'image': Tensor, 'label': int, 'path': str}（单张图像，用于评估）
        """
        try:
            # 根据 split 获取数据
            if self.split == 'train':
                img_path = self.train_paths[idx]
                label = self.train_labels[idx]
            elif self.split == 'validation':
                img_path = self.val_paths[idx]
                label = self.val_labels[idx]
            elif self.split == 'test':
                img_path = self.test_paths[idx]
                label = self.test_labels[idx]
            else:
                raise ValueError(f"Invalid split: {self.split}")
            
            # 测试集模式：简化处理，直接返回单张图像
            if self.split == 'test':
                # 1. 加载图像
                with Image.open(img_path) as img:
                    image = img.convert('RGB')
                
                # 2. 应用基础变换
                if self.transform is not None:
                    import torchvision.transforms as T
                    if isinstance(self.transform, T.Compose):
                        # torchvision Compose - 需要 PIL Image
                        image = self.transform(image)
                    else:
                        # albumentations 风格
                        img_np = np.array(image)
                        transformed = self.transform(image=img_np)
                        image = transformed['image'] if isinstance(transformed, dict) else transformed
                    
                    # 确保是 tensor 格式
                    if isinstance(image, np.ndarray):
                        image = torch.from_numpy(image).permute(2, 0, 1).float()
                
                # 3. 返回简化格式
                return {
                    'image': image,
                    'label': label,
                    'path': img_path
                }
            
            # 训练集/验证集模式：原有逻辑
            # 1. 加载主图像
            with Image.open(img_path) as img:
                image = img.convert('RGB')
            
            # 初始化返回字典
            img_dict = {
                'real': None,
                'fake': None,
                'real_resized': [],
                'fake_resized': [],
            }
            
            # 2. ✅ 修复：验证集直接跳过配对逻辑，避免"降级处理"警告
            # 训练集：构建 real-fake 配对（官方 DDA 流程）
            if self.split == 'train':
                if label == 1:  # AI 样本：需要找到配对的 real 图像
                    real_image = None
                    
                    # 🔧 性能优化：使用预计算的 pairing_map（避免文件系统 I/O）
                    if hasattr(self, 'pairing_map') and img_path in self.pairing_map:
                        paired_path = self.pairing_map[img_path]
                        if os.path.exists(paired_path):
                            with Image.open(paired_path) as r_img:
                                real_image = r_img.convert('RGB')
                        else:
                            logging.warning(f"[配对失败] AI 样本找不到配对的 real: {img_path} → {paired_path}")
                    
                    # 如果找到配对的真实图像
                    if real_image is not None:
                        img_dict['real'] = real_image
                        fake_img = image  # fake 图像
                        
                        # 应用配对 JPEG 压缩（官方 DDA 核心步骤）
                        # 参考：Dual-Data-Alignment/Training/data/datasets.py line 204-206
                        if self.use_jpeg_compression and self.jpeg_quality_mapping:
                            from src.utils.dda_alignment import JPEG_Compression
                            
                            img_name = os.path.basename(img_path)
                            jpeg_quality = self.jpeg_quality_mapping.get(img_name, 96)
                            
                            # 50% 概率应用 JPEG 压缩（与官方 DDA 一致）
                            if random.random() < 0.5:
                                fake_img = JPEG_Compression(fake_img, int(jpeg_quality))
                        
                        img_dict['fake'] = fake_img
                        
                        # 应用 DDA Mixup（如果启用）
                        if self.use_dda_mixup and self.dda_aligner is not None:
                            img_dict['fake'] = self._apply_dda_mixup(real_image, img_dict['fake'])
                        
                        # 应用 DDA 多尺度缩放（核心功能！）
                        # 参考：Dual-Data-Alignment/Training/data/datasets.py line 243-256
                        is_multi_scale = False
                        if self.use_multi_scale:
                            img_dict = self._apply_dda_multi_scale(img_dict)
                            is_multi_scale = True  # 标记已应用多尺度
                        
                        # 添加多尺度标记到返回字典
                        img_dict['is_multi_scale'] = is_multi_scale
                    else:
                        # 没有找到配对，使用原始图像（降级处理）
                        logging.warning(f"[降级处理] AI 样本使用退化模式（real=fake）：{img_path}")
                        img_dict['real'] = image.copy()
                        img_dict['fake'] = image
                        
                        # 应用 DDA 多尺度缩放（核心功能！）
                        # 即使在降级模式下也要应用多尺度缩放
                        is_multi_scale = False
                        if self.use_multi_scale:
                            img_dict = self._apply_dda_multi_scale(img_dict)
                            is_multi_scale = True
                        
                        # 添加多尺度标记到返回字典
                        img_dict['is_multi_scale'] = is_multi_scale
                        
                else:  # Nature 样本：尝试找到配对的 fake 图像
                    fake_image = None
                    
                    # 🔧 性能优化：使用预计算的 pairing_map（避免文件系统 I/O）
                    if hasattr(self, 'pairing_map') and img_path in self.pairing_map:
                        paired_path = self.pairing_map[img_path]
                        if os.path.exists(paired_path):
                            with Image.open(paired_path) as f_img:
                                fake_image = f_img.convert('RGB')
                        else:
                            logging.warning(f"[配对失败] Nature 样本找不到配对的 fake: {img_path} → {paired_path}")
                    
                    # 如果找到配对的 AI 图像
                    if fake_image is not None:
                        img_dict['real'] = image  # real 是 Nature 图像
                        fake_img = fake_image
                        
                        # 应用配对 JPEG 压缩（官方 DDA 核心步骤）
                        # 参考：Dual-Data-Alignment/Training/data/datasets.py line 204-206
                        if self.use_jpeg_compression and self.jpeg_quality_mapping:
                            from src.utils.dda_alignment import JPEG_Compression
                            
                            img_name = os.path.basename(img_path)
                            jpeg_quality = self.jpeg_quality_mapping.get(img_name, 96)
                            
                            # 50% 概率应用 JPEG 压缩（与官方 DDA 一致）
                            if random.random() < 0.5:
                                fake_img = JPEG_Compression(fake_img, int(jpeg_quality))
                                logger.debug(f'Applied JPEG compression to {img_name} with quality {jpeg_quality}')
                        
                        img_dict['fake'] = fake_img
                        
                        # 应用 DDA Mixup（如果启用）
                        if self.use_dda_mixup and self.dda_aligner is not None:
                            img_dict['fake'] = self._apply_dda_mixup(image, img_dict['fake'])
                        
                        # 应用 DDA 多尺度缩放（核心功能！）
                        # 参考：Dual-Data-Alignment/Training/data/datasets.py line 243-256
                        is_multi_scale = False
                        if self.use_multi_scale:
                            img_dict = self._apply_dda_multi_scale(img_dict)
                            is_multi_scale = True
                        
                        # 添加多尺度标记到返回字典
                        img_dict['is_multi_scale'] = is_multi_scale
                    else:
                        # 没有找到配对，使用原始图像（降级处理）
                        logging.warning(f"[降级处理] Nature 样本使用退化模式（real=fake）：{img_path}")
                        img_dict['real'] = image
                        img_dict['fake'] = image.copy()
                        
                        # 应用 DDA 多尺度缩放（核心功能！）
                        # 即使在降级模式下也要应用多尺度缩放
                        is_multi_scale = False
                        if self.use_multi_scale:
                            img_dict = self._apply_dda_multi_scale(img_dict)
                            is_multi_scale = True
                        
                        # 添加多尺度标记到返回字典
                        img_dict['is_multi_scale'] = is_multi_scale
            
            else:
                # ✅ 验证集：直接跳过配对逻辑，real 和 fake 使用同一张图像
                # 这是评估模式的标准行为，避免"降级处理"警告
                img_dict['real'] = image
                img_dict['fake'] = image.copy()
                img_dict['is_multi_scale'] = False  # 验证集不使用多尺度标记
            
            # 4. 应用 Transform（对 real 和 fake 分别处理）
            transformed_dict = self._apply_transform_to_dict(img_dict)
            
            # 转换主图像
            real_tensor = transformed_dict['real']
            fake_tensor = transformed_dict['fake']
            
            if isinstance(real_tensor, np.ndarray):
                real_tensor = torch.from_numpy(real_tensor).permute(2, 0, 1).float()
            if isinstance(fake_tensor, np.ndarray):
                fake_tensor = torch.from_numpy(fake_tensor).permute(2, 0, 1).float()
            
            # 处理 real_resized 和 fake_resized（DDA 多尺度缩放的核心数据）
            # 参考：Dual-Data-Alignment/Training/networks/trainer.py
            resized_dict = {}
            
            if 'real_resized' in transformed_dict and transformed_dict['real_resized']:
                resized_dict['real_resized'] = []
                for img in transformed_dict['real_resized']:
                    if isinstance(img, np.ndarray):
                        resized_dict['real_resized'].append(
                            torch.from_numpy(img).permute(2, 0, 1).float()
                        )
                    else:
                        resized_dict['real_resized'].append(img)
            
            if 'fake_resized' in transformed_dict and transformed_dict['fake_resized']:
                resized_dict['fake_resized'] = []
                for img in transformed_dict['fake_resized']:
                    if isinstance(img, np.ndarray):
                        resized_dict['fake_resized'].append(
                            torch.from_numpy(img).permute(2, 0, 1).float()
                        )
                    else:
                        resized_dict['fake_resized'].append(img)
            
            # 确保即使没有多尺度图像，也返回空列表（保持格式一致）
            if 'real_resized' not in resized_dict:
                resized_dict['real_resized'] = []
            if 'fake_resized' not in resized_dict:
                resized_dict['fake_resized'] = []
            
            # 返回完整的数据字典（包含多尺度缩放后的图像）
            result = {
                'real': real_tensor,
                'fake': fake_tensor,
                'label': label,
                'is_multi_scale': img_dict.get('is_multi_scale', False),
            }
            result.update(resized_dict)
            
            return result
        
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            next_idx = (idx + 1) % len(self)
            if next_idx == idx:
                raise RuntimeError(f"Cannot load any valid image starting from index {idx}")
            return self.__getitem__(next_idx)
    
    def _create_label_yaml_auto(self, dataset_root, num_classes=None):
        """
        自动从数据集文件夹结构创建标签映射（不保存到文件）
        
        Args:
            dataset_root: 数据集根目录
            num_classes: 使用的类别数量（None 则使用所有类别）
                        注意：当 num_classes=2 时，会智能选择最符合语义的 2 个类别
        """
        person_dirs = [d for d in os.listdir(dataset_root) 
                      if os.path.isdir(os.path.join(dataset_root, d))]
        
        # 智能排序：确保 nature/real 类为 0，ai/fake 类为 1
        # 这是 DeepFake 检测的标准约定
        nature_keywords = ['nature', 'real', 'natural', 'authentic', 'genuine']
        ai_keywords = ['ai', 'fake', 'synthetic', 'generated', 'deepfake']
        
        nature_dirs = []
        ai_dirs = []
        other_dirs = []
        
        for d in person_dirs:
            d_lower = d.lower()
            if any(kw in d_lower for kw in nature_keywords):
                nature_dirs.append(d)
            elif any(kw in d_lower for kw in ai_keywords):
                ai_dirs.append(d)
            else:
                other_dirs.append(d)
        
        # 按语义排序：nature 在前 (label=0)，ai 在后 (label=1)
        # 其他类别按字母顺序排在最后
        sorted_dirs = sorted(nature_dirs) + sorted(ai_dirs) + sorted(other_dirs)
        
        # 智能类别选择：当 num_classes=2 时，优先选择 0_real 和 1_fake
        if num_classes == 2:
            # 查找最符合语义的 2 个类别
            preferred_nature = None
            preferred_ai = None
            
            # 优先选择包含数字前缀的目录（如 0_real, 1_fake）
            for d in sorted(nature_dirs):
                if d.startswith('0_'):
                    preferred_nature = d
                    break
            
            for d in sorted(ai_dirs):
                if d.startswith('1_'):
                    preferred_ai = d
                    break
            
            # 如果没有找到带前缀的，使用第一个
            if preferred_nature is None and nature_dirs:
                preferred_nature = nature_dirs[0]
            if preferred_ai is None and ai_dirs:
                preferred_ai = ai_dirs[0]
            
            # 构建最终的 2 类别映射
            if preferred_nature and preferred_ai:
                final_dirs = [preferred_nature, preferred_ai]
                logger.info(f"Smart category selection for num_classes=2:")
                logger.info(f"  - Selected Nature: {preferred_nature}")
                logger.info(f"  - Selected AI: {preferred_ai}")
                logger.info(f"  - Excluded: {[d for d in sorted_dirs if d not in final_dirs]}")
            else:
                # Fallback: 使用前 2 个类别
                final_dirs = sorted_dirs[:2]
                logger.warning(f"Could not find preferred categories, using first 2: {final_dirs}")
        elif num_classes is not None:
            final_dirs = sorted_dirs[:num_classes]
        else:
            final_dirs = sorted_dirs
        
        self.label_map = {}
        for idx, person_name in enumerate(final_dirs):
            self.label_map[idx] = person_name
        
        logger.info(f"Auto-created label mapping with {len(self.label_map)} classes from {dataset_root}")
        logger.info(f"  All categories found: nature={sorted(nature_dirs)}, ai={sorted(ai_dirs)}, other={sorted(other_dirs)}")
        logger.info(f"  Selected categories: {final_dirs}")
        for idx, name in self.label_map.items():
            logger.info(f"  {idx}: {name}")
    
    def _create_label_yaml(self, dataset_root, class_yaml_path):
        idx2name = []
        person_dirs = sorted([d for d in os.listdir(dataset_root) 
                             if os.path.isdir(os.path.join(dataset_root, d))])
        
        for idx, person_name in enumerate(person_dirs):
            idx2name.append((idx, person_name))
        
        os.makedirs(os.path.dirname(class_yaml_path), exist_ok=True)
        
        with open(class_yaml_path, 'w') as f:
            for idx, name in idx2name:
                f.write(f"{idx}: {name}\n")
        
        print(f"Label mapping created. {len(idx2name)} classes saved to {class_yaml_path}")
    
    def _load_label_yaml(self, class_yaml_path):
        label_map = {}
        
        if not os.path.exists(class_yaml_path):
            raise FileNotFoundError(f"Label mapping file not found: {class_yaml_path}")
        
        with open(class_yaml_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and ':' in line:
                    idx_str, name = line.split(':', 1)
                    try:
                        idx = int(idx_str.strip())
                        name = name.strip()
                        label_map[idx] = name
                    except ValueError:
                        print(f"Warning: Skipping invalid line: {line}")
        
        if not label_map:
            raise ValueError(f"No valid labels found in {class_yaml_path}")
        
        print(f"Loaded {len(label_map)} classes from {class_yaml_path}")
        return label_map
    
    def _paired_train_val_split(self, train_size: float = 0.7):
        """
        配对模式的训练集/验证集划分
        
        当数据集中存在配对样本（相同文件名但在不同类别目录）时，
        确保配对的样本不会被分开到训练集和验证集，防止数据泄露。
        
        实现思路：
        1. 提取所有图像的文件名（不含路径和类别信息）
        2. 按文件名分组，将相同文件名的图像归为一组
        3. 以组为单位进行划分，确保同组图像要么都在训练集，要么都在验证集
        
        Args:
            train_size: 训练集比例
        """
        import hashlib
        from collections import defaultdict
        
        logger.info(f"Grouping images by filename for paired split...")
        
        # 步骤 1: 按文件名分组
        filename_groups = defaultdict(list)
        for img_path, label in zip(self.image_paths, self.labels):
            # 提取文件名（不含扩展名）
            filename = os.path.splitext(os.path.basename(img_path))[0]
            filename_groups[filename].append((img_path, label))
        
        # 步骤 2: 检查是否有配对样本
        num_pairs = sum(1 for group in filename_groups.values() if len(group) > 1)
        if num_pairs > 0:
            logger.info(f"Found {num_pairs} paired samples (same filename, different classes)")
            logger.info(f"Ensuring paired samples are not split between train and val")
        else:
            logger.warning(f"No paired samples found. All images have unique filenames.")
        
        # 步骤 3: 以组为单位进行划分
        unique_filenames = list(filename_groups.keys())
        num_train_groups = int(len(unique_filenames) * train_size)
        
        # 使用固定随机种子确保可复现性
        rng = np.random.RandomState(seed=self.seed)
        rng.shuffle(unique_filenames)
        
        train_filenames = set(unique_filenames[:num_train_groups])
        
        # 步骤 4: 根据文件名分配图像到训练集或验证集
        self.train_paths = []
        self.val_paths = []
        self.train_labels = []
        self.val_labels = []
        
        for filename, group in filename_groups.items():
            for img_path, label in group:
                if filename in train_filenames:
                    self.train_paths.append(img_path)
                    self.train_labels.append(label)
                else:
                    self.val_paths.append(img_path)
                    self.val_labels.append(label)
        
        # 步骤 5: 打印统计信息
        logger.info(f"Paired split completed:")
        logger.info(f"  - Train: {len(self.train_paths)} images ({len(train_filenames)} groups)")
        logger.info(f"  - Val: {len(self.val_paths)} images ({len(unique_filenames) - len(train_filenames)} groups)")
        
        # 验证类别分布
        train_dist = Counter(self.train_labels)
        val_dist = Counter(self.val_labels)
        logger.info(f"  - Train class distribution: {dict(train_dist)}")
        logger.info(f"  - Val class distribution: {dict(val_dist)}")
    
    def _build_pairing_map(self):
        """
        🔧 性能优化：预构建配对映射表
        
        在训练集初始化时建立配对关系映射，避免在 __getitem__ 中重复进行文件系统 I/O 操作。
        配对关系基于文件名匹配（如 0_real/xxx.jpg ↔ 1_fake/xxx.jpg）
        
        加速效果：2-3x（消除所有 os.path.exists 调用）
        """
        logger.info("Building pairing map for training set...")
        self.pairing_map = {}
        
        # 收集所有训练样本的文件名和路径
        filename_to_paths = {}
        for img_path, label in zip(self.train_paths, self.train_labels):
            filename = os.path.basename(img_path)
            if filename not in filename_to_paths:
                filename_to_paths[filename] = []
            filename_to_paths[filename].append((img_path, label))
        
        # 构建配对映射
        paired_count = 0
        for filename, paths in filename_to_paths.items():
            if len(paths) == 2:
                # 找到配对：同一文件名，两个不同类别
                path1, label1 = paths[0]
                path2, label2 = paths[1]
                
                if label1 != label2:
                    # 建立双向映射
                    self.pairing_map[path1] = path2
                    self.pairing_map[path2] = path1
                    paired_count += 1
        
        logger.info(f"Pairing map built: {paired_count} pairs found out of {len(self.train_paths)} images")
    
    def get_class_distribution(self):
        if self.split == 'train':
            labels = self.train_labels
        else:
            labels = self.val_labels
        
        distribution = Counter(labels)
        return dict(sorted(distribution.items()))
    
    def set_epoch(self, epoch: int) -> None:
        """
        设置当前 epoch 并重新采样（如果启用 resample_per_epoch）
        
        Args:
            epoch: 当前 epoch（从 1 开始）
        
        Note:
            该方法应在每个 epoch 开始时调用
            仅当 resample_per_epoch=True 且 split='train' 时生效
            只对训练集重新采样，验证集保持不变
        """
        if not self.resample_per_epoch or not hasattr(self, '_original_train_paths'):
            return
        
        if self.split != 'train':
            return  # 验证集和测试集不重新采样
        
        logger.info(f"[Epoch {epoch}] Resampling training data with max_samples={self.max_samples}...")
        self._current_epoch = epoch
        
        # 使用原始训练集重新采样
        if len(self._original_train_paths) > self.max_samples:
            try:
                # 分层采样
                self.train_paths, _, self.train_labels, _ = train_test_split(
                    self._original_train_paths, self._original_train_labels,
                    train_size=self.max_samples,
                    stratify=self._original_train_labels,
                    random_state=self.seed + (epoch - 1)  # 每个 epoch 不同的随机种子
                )
                logger.info(f"✓ Resampled {self.max_samples} training samples for epoch {epoch} (stratified)")
            except Exception as e:
                logger.warning(f"Resampling failed: {e}, using random sampling")
                import random
                random.seed(self.seed + (epoch - 1))
                indices = random.sample(range(len(self._original_train_paths)), self.max_samples)
                self.train_paths = [self._original_train_paths[i] for i in indices]
                self.train_labels = [self._original_train_labels[i] for i in indices]
                logger.info(f"✓ Resampled {self.max_samples} training samples for epoch {epoch} (random)")
        else:
            logger.info(f"Training set has {len(self._original_train_paths)} samples (<= {self.max_samples}), no resampling needed")
            self.train_paths = self._original_train_paths.copy()
            self.train_labels = self._original_train_labels.copy()

class MSCOCOAIDataset(torch.utils.data.Dataset):
    """
    MS COCOAI 数据集加载器
    
    支持从 HuggingFace 加载 MS COCOAI 数据集，提供多种优化特性：
    - 磁盘缓存：避免重复下载
    - 内存缓存：加速重复加载
    - 图像预加载：极致性能（内存充足时）
    - 多任务学习：支持二分类和 6 分类
    
    Attributes:
        split (str): 数据集分割 ('train', 'validation', 'test')
        transform: 数据变换
        use_multitask (bool): 多任务学习模式
        return_6class (bool): 返回 6 分类标签
    
    Example:
        >>> # 基本使用
        >>> dataset = MSCOCOAIDataset(split='train', transform=train_transforms)
        >>> 
        >>> # 启用缓存和预加载
        >>> dataset = MSCOCOAIDataset(
        ...     split='train',
        ...     transform=train_transforms,
        ...     use_cache=True,
        ...     preload_images=True,
        ...     max_preload_images=10000
        ... )
        >>> 
    """
    
    # 类变量：内存缓存
    _dataset_cache: Dict[str, Any] = {}
    
    def __init__(
        self,
        split: str = 'train',
        transform: Optional[Any] = None,
        use_multitask: bool = False,
        return_6class: bool = False,
        cache_dir: Optional[str] = "./hf_cache",
        use_cache: bool = True,
        preload_images: bool = False,
        max_preload_images: int = DEFAULT_MAX_PRELOAD_IMAGES,
        max_samples: Optional[int] = None,
        resample_per_epoch: bool = False,
    ) -> None:
        """
        初始化 MS COCOAI 数据集
        
        Args:
            split: 数据集分割，可选 'train', 'validation', 'test'
            transform: Albumentations 变换（返回包含'image'的字典）
            use_multitask: 是否启用多任务学习模式（返回两个标签）
            return_6class: 是否返回 6 分类标签（用于分析）
            cache_dir: 缓存目录路径，None 则使用默认缓存 (~/.cache/mscocoai)
            use_cache: 是否使用缓存加速加载（默认 True）
            preload_images: 是否预加载所有图像到内存（更快但占用更多内存）
            max_preload_images: 预加载图像的最大数量限制，防止内存溢出（默认 10000）
            max_samples: 最大样本数限制（用于快速测试），None 则使用全部样本
            resample_per_epoch: 是否每个 epoch 重新采样（仅当 max_samples 设置时有效）
                              True: 训练集每个 epoch 重新随机采样
                              False: 只在初始化时采样一次
        
        Raises:
            ValueError: 当 split 参数无效时
            RuntimeError: 当无法加载任何有效图像时
        """
        self.split = split
        self.transform = transform
        self.use_multitask = use_multitask
        self.return_6class = return_6class
        self.cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "mscocoai")
        self.use_cache = use_cache
        self.preload_images = preload_images
        self.max_preload_images = max_preload_images
        self.max_samples = max_samples
        self.resample_per_epoch = resample_per_epoch
        self._image_cache = {}
        self._original_data = None  # 保存原始数据集用于重新采样
        self._current_epoch = 1  # 当前 epoch

        logger.info(f"Loading MS COCOAI {split} split...")
        
        # 使用细粒度的缓存键，包含关键参数
        cache_key = f"{split}_multitask{use_multitask}_6class{return_6class}"
        
        if use_cache and cache_key in MSCOCOAIDataset._dataset_cache:
            logger.info(f"✓ Using cached MS COCOAI {split} dataset (key={cache_key})")
            self.data = MSCOCOAIDataset._dataset_cache[cache_key]
        else:
            from datasets import load_dataset
            os.makedirs(self.cache_dir, exist_ok=True)
            
            logger.info(f"Loading MS COCOAI dataset (cache: {self.cache_dir})...")
            
            start_time = time.time()
            
            full_dataset = load_dataset(
                "Rajarshi-Roy-research/Defactify_Image_Dataset",
                cache_dir=self.cache_dir
            )
            self.data = full_dataset[split]
            
            load_time = time.time() - start_time
            logger.info(f"✓ Loaded {len(self.data)} samples in {load_time:.2f}s")
            
            if use_cache:
                MSCOCOAIDataset._dataset_cache[cache_key] = self.data
                logger.info(f"✓ Cached MS COCOAI {split} dataset in memory (key={cache_key})")

        logger.debug(f"Sample keys: {self.data[0].keys()}")
        
        # 保存原始数据集（用于后续 epoch 重新采样）
        if resample_per_epoch and split == 'train':
            self._original_data = self.data
            logger.info(f"✓ Saved original training set ({len(self.data)} samples) for per-epoch resampling")
        
        # 检查是否有 Label 或 Label_B 列（6 分类）
        # MS COCOAI 数据集：Label_B 包含 6 分类标签
        if 'Label_B' in self.data.column_names:
            label_column = 'Label_B'
        elif 'Label' in self.data.column_names:
            label_column = 'Label'
        else:
            label_column = None
        
        if label_column:
            # 使用 HuggingFace 的列操作，避免遍历整个数据集
            logger.info(f"Computing label distribution for column '{label_column}'...")
            try:
                # 直接使用 dataset.column 获取所有标签（更快）
                labels_6 = self.data[label_column]
                label_6_dist = Counter(labels_6)
                logger.info(f"6-class label distribution (using {label_column}): {dict(label_6_dist)}")
            except Exception as e:
                logger.warning(f"Failed to compute label distribution efficiently: {e}")
                # Fallback: 使用列表推导
                labels_6 = [item[label_column] for item in self.data]
                label_6_dist = Counter(labels_6)
                logger.info(f"6-class label distribution (using {label_column}): {dict(label_6_dist)}")
        else:
            logger.warning("No 6-class label column found, using Label_A as fallback")
        
        # 预加载图像（可选，适用于内存充足的情况）
        if preload_images and len(self.data) <= max_preload_images:
            logger.info(f"Preloading {len(self.data)} images (limit: {max_preload_images})...")
            self._preload_images()
        elif preload_images and len(self.data) > max_preload_images:
            logger.warning(
                f"Dataset too large ({len(self.data)} images) for preloading. "
                f"Skipping to prevent memory overflow (limit: {max_preload_images}). "
                f"Set max_preload_images={len(self.data)} to force preloading."
            )
        
        # Calculate class distribution for weighted sampling
        # 优化：一次性获取 labels 并计算分布，避免重复遍历
        logger.info("Caching labels and computing distribution...")
        start_time = time.time()
        try:
            self._labels = self.data['Label_A']
            # 直接使用缓存的 labels 计算分布，避免二次遍历
            self.class_counts = Counter(self._labels)
            logger.info(f"✓ Labels cached and distribution computed in {time.time() - start_time:.2f}s")
        except Exception as e:
            logger.warning(f"Failed to cache labels efficiently: {e}")
            self._labels = [item['Label_A'] for item in self.data]
            self.class_counts = Counter(self._labels)
        
        # 计算权重策略
        self._calculate_class_distribution()

    def set_epoch(self, epoch: int) -> None:
        """
        设置当前 epoch 并重新采样（如果启用 resample_per_epoch）
        
        Args:
            epoch: 当前 epoch（从 1 开始）
        
        Note:
            该方法应在每个 epoch 开始时调用
            仅当 resample_per_epoch=True 且 split='train' 时生效
        """
        if not self.resample_per_epoch or self._original_data is None:
            return
        
        if self.split != 'train':
            return  # 验证集和测试集不重新采样
        
        logger.info(f"[Epoch {epoch}] Resampling training data with max_samples={self.max_samples}...")
        self._current_epoch = epoch
        
        # 使用不同的随机种子进行采样
        from sklearn.model_selection import train_test_split
        
        try:
            # 分层采样
            labels = self._original_data['Label_A']
            _, _, _, _, train_idx, _ = train_test_split(
                range(len(self._original_data)), labels,
                train_size=self.max_samples,
                stratify=labels,
                random_state=42 + (epoch - 1)  # 每个 epoch 不同的随机种子
            )
            self.data = self._original_data.select(train_idx)
            logger.info(f"✓ Resampled {self.max_samples} samples for epoch {epoch} (stratified)")
        except Exception as e:
            logger.warning(f"Resampling failed: {e}, using random sampling")
            import random
            random.seed(42 + (epoch - 1))
            indices = random.sample(range(len(self._original_data)), self.max_samples)
            self.data = self._original_data.select(indices)
            logger.info(f"✓ Resampled {self.max_samples} samples for epoch {epoch} (random)")
        
        # 重新计算标签缓存
        try:
            self._labels = self.data['Label_A']
            self.class_counts = Counter(self._labels)
        except Exception as e:
            logger.warning(f"Failed to update labels after resampling: {e}")
            self._labels = [item['Label_A'] for item in self.data]
            self.class_counts = Counter(self._labels)

    def _calculate_class_distribution(self) -> List[float]:
        """
        Calculate class distribution and weights for balanced sampling
        
        优化：假设 class_counts 已在 __init__ 中计算，避免重复遍历
        
        Returns:
            List of sample weights for balanced sampling
        """
        import numpy as np
        import time
        
        # 优化：如果 class_counts 已存在，直接使用（避免重复遍历）
        if hasattr(self, 'class_counts') and self.class_counts is not None:
            logger.info("Using cached class counts (skipping redundant traversal)...")
            start_time = time.time()
        else:
            # Fallback: 只有在未缓存时才重新计算
            logger.info("Computing class distribution for Label_A...")
            start_time = time.time()
            
            try:
                labels = self.data['Label_A']
            except Exception as e:
                logger.warning(f"Failed to get labels efficiently: {e}, using fallback method")
                labels = [item['Label_A'] for item in self.data]
            
            self.class_counts = Counter(labels)
        
        total_samples = len(self.data)
        num_classes = len(self.class_counts)
        
        # 计算多种权重策略
        self._compute_weight_strategies(total_samples, num_classes)
        
        # 默认使用 balanced 方法
        self.class_weights = self.class_weights_balanced
        # 优化：使用已缓存的 _labels，避免再次遍历 data
        if hasattr(self, '_labels'):
            self.sample_weights = [self.class_weights[label] for label in self._labels]
        else:
            try:
                labels = self.data['Label_A']
            except Exception:
                labels = [item['Label_A'] for item in self.data]
            self.sample_weights = [self.class_weights[label] for label in labels]
        
        # 打印分布
        self._print_class_distribution()
        
        elapsed = time.time() - start_time
        logger.info(f"✓ Computed class distribution in {elapsed:.2f}s")
        
        return self.sample_weights
    
    def _compute_weight_strategies(
        self, 
        total_samples: int, 
        num_classes: int
    ) -> None:
        """
        Compute different weight calculation strategies
        
        Args:
            total_samples: Total number of samples
            num_classes: Number of classes
        """
        import numpy as np
        
        self.class_weights_balanced = {}
        self.class_weights_inverse = {}
        self.class_weights_effective = {}
        self.class_weights_sqrt = {}
        
        for cls, count in self.class_counts.items():
            # Balanced: 逆频率权重（归一化）
            self.class_weights_balanced[cls] = total_samples / (num_classes * count)
            
            # Inverse: 简单逆频率
            self.class_weights_inverse[cls] = 1.0 / (count / total_samples)
            
            # Effective: 有效样本数权重
            self.class_weights_effective[cls] = 1.0 / (1.0 - (0.9 ** count))
            
            # Sqrt: 平方根逆频率（更温和）
            self.class_weights_sqrt[cls] = 1.0 / np.sqrt(count / total_samples)
    
    def _print_class_distribution(self) -> None:
        """Print class distribution information"""
        print(f"\nClass distribution for {self.split}:")
        for cls in sorted(self.class_counts.keys()):
            print(f"  Class {cls}: {self.class_counts[cls]} samples "
                  f"(weight: {self.class_weights[cls]:.4f})")
    
    def get_class_weights_for_loss(self, method='balanced'):
        """
        计算用于损失函数的类别权重
        
        Args:
            method (str): 计算方法
                - 'balanced': 逆频率权重（归一化）
                - 'inverse': 简单逆频率
                - 'effective': 有效样本数权重
        
        Returns:
            list: [weight_class0, weight_class1]
        """
        # 复用已计算的 self.class_counts，避免重复遍历数据集
        if not hasattr(self, 'class_counts') or self.class_counts is None:
            # 只有在 __init__ 中未计算时才重新计算（不应该发生）
            labels = self.data['Label_A']
            self.class_counts = Counter(labels)
        
        class_counts = self.class_counts.copy()
        
        # 确保两个类别都存在
        for cls in [0, 1]:
            if cls not in class_counts:
                class_counts[cls] = 0
        
        total = sum(class_counts.values())
        num_classes = len(class_counts)
        
        if method == 'balanced':
            # 逆频率权重（归一化）
            weights = []
            for cls in range(num_classes):
                if class_counts[cls] > 0:
                    weight = total / (num_classes * class_counts[cls])
                    weights.append(weight)
                else:
                    weights.append(1.0)
            
            # 归一化到 [5.0, 1.0] 或保持原值
            max_weight = max(weights)
            weights = [w * 5.0 / max_weight for w in weights]
            
            logger.info(f"Class weights for loss (balanced): [{weights[0]:.2f}, {weights[1]:.2f}]")
            return weights
            
        elif method == 'inverse':
            # 简单逆频率
            weights = []
            for cls in range(num_classes):
                if class_counts[cls] > 0:
                    weight = 1.0 / (class_counts[cls] / total)
                    weights.append(weight)
                else:
                    weights.append(1.0)
            
            logger.info(f"Class weights for loss (inverse): [{weights[0]:.2f}, {weights[1]:.2f}]")
            return weights
            
        elif method == 'effective':
            # 有效样本数权重（更激进）
            weights = [10.0, 1.0]  # Nature 权重是 AI 的 10 倍
            logger.warning(f"⚠️  WARNING: Using AGGRESSIVE class weights for loss (effective): [{weights[0]:.1f}, {weights[1]:.1f}]")
            logger.warning(f"   This is designed to improve Nature class recall at the cost of some AI class accuracy.")
            logger.warning(f"   If Nature recall is still low, consider increasing to [15.0, 1.0] or [20.0, 1.0]")
            return weights
        else:
            raise ValueError(f"Unknown method: {method}")

    def get_sample_weights(self, method='balanced'):
        """
        获取采样权重
        
        Args:
            method (str): 权重计算方法
                - 'balanced': 逆频率权重（归一化）
                - 'inverse': 简单逆频率
                - 'effective': 有效样本数权重
                - 'sqrt': 平方根逆频率（更温和）
        
        Returns:
            list: 每个样本的权重
        """
        # 根据方法选择权重
        if method == 'balanced':
            weights_dict = self.class_weights_balanced
        elif method == 'inverse':
            weights_dict = self.class_weights_inverse
        elif method == 'effective':
            weights_dict = self.class_weights_effective
        elif method == 'sqrt':
            weights_dict = self.class_weights_sqrt
        else:
            weights_dict = self.class_weights_balanced
        
        # 复用 __init__ 中计算的 sample_weights，避免重复遍历
        # 如果 method 是 'balanced'，直接返回已缓存的 self.sample_weights
        if method == 'balanced' and hasattr(self, 'sample_weights') and self.sample_weights is not None:
            return self.sample_weights
        
        # 对于其他方法，使用已缓存的 labels（如果有）或重新获取
        if hasattr(self, '_labels') and self._labels is not None:
            labels = self._labels
        else:
            labels = self.data['Label_A']
            self._labels = labels  # 缓存 labels
        
        return [weights_dict[label] for label in labels]

    def _load_image(self, idx: int, item: Dict[str, Any]) -> np.ndarray:
        """
        Load image from cache or disk
        
        Args:
            idx: Sample index
            item: Data item containing image
            
        Returns:
            Loaded image as numpy array
            
        Raises:
            ValueError: If image is invalid
        """
        if self.preload_images and idx in self._image_cache:
            image = self._image_cache[idx].copy()
            image = np.array(image)
        else:
            image = item['Image']
            if image.mode != 'RGB':
                image = image.convert('RGB')
            image = np.array(image)
        
        if image is None or image.size == 0:
            raise ValueError(f"Invalid image at index {idx}")
        
        return image
    
    def _get_6class_label(self, item: Dict[str, Any], default: int) -> int:
        """
        Get 6-class label from item
        
        Args:
            item: Data item
            default: Default label if 6-class label not found
            
        Returns:
            6-class label
        """
        if 'Label_B' in item:
            return item['Label_B']
        elif 'Label' in item:
            return item['Label']
        else:
            return default
    
    def _preload_images(self) -> None:
        """
        预加载所有图像到内存缓存
        
        该方法遍历数据集中的所有图像，将其转换为 RGB 模式并缓存到内存中。
        适用于内存充足且追求极致加载速度的场景。
        
        Note:
            - 预加载会占用大量内存（约 2-4GB for 10000 张图像）
            - 建议在数据集较小（<10000 张图像）时使用
        """
        for idx in range(len(self.data)):
            try:
                item = self.data[idx]
                image = item['Image']
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                self._image_cache[idx] = image
            except Exception as e:
                logger.warning(f"Failed to preload image at index {idx}: {e}")
        logger.info(f"Preloaded {len(self._image_cache)} images to memory cache")
    
    def __len__(self) -> int:
        """返回数据集大小"""
        return len(self.data)

    def __getitem__(self, idx: int) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ]:
        """
        获取数据集中的单个样本
        
        Args:
            idx: 样本索引
        
        Returns:
            - 标准模式：(image, label_binary)
                - image: 图像张量 [C, H, W]
                - label_binary: 二分类标签 (0=real, 1=AI-generated)
            - 多任务模式：(image, label_binary, label_6class)
                - label_6class: 6 分类标签 (0-5)
        
        Raises:
            IndexError: 当索引超出范围时
            ValueError: 当图像无效或 transform 返回 None 时
            RuntimeError: 当无法加载任何有效图像时
        
        Note:
            - 如果加载失败，会自动跳过损坏的样本并尝试加载下一个
            - 预加载模式下会从内存缓存读取图像，速度更快
        """
        # 重置重试计数器
        self._retry_count = 0
        return self._get_item_impl(idx)
    
    def _get_item_impl(self, idx: int) -> Union[
        Tuple[Union[np.ndarray, torch.Tensor], torch.Tensor],
        Tuple[Union[np.ndarray, torch.Tensor], torch.Tensor, torch.Tensor]
    ]:
        """
        实际获取样本的实现（支持递归重试）
        
        Args:
            idx: 样本索引
        
        Returns:
            图像和标签（多任务模式下返回两个标签）
            图像可能是 numpy 数组或 torch.Tensor，取决于 transform 配置
        """
        try:
            item = self.data[idx]

            # 验证索引有效性
            if idx < 0 or idx >= len(self.data):
                raise IndexError(f"Index {idx} out of range (dataset size: {len(self.data)})")

            # 加载图像（优先使用缓存）
            image = self._load_image(idx, item)
            
            # 获取标签
            label_binary = item['Label_A']
            label_6class = self._get_6class_label(item, label_binary)
            
            # 应用数据变换
            if self.transform:
                if idx < 10:
                    logger.debug(f"Standard augment: transform type={type(self.transform).__name__}")
                
                # 使用工具函数安全地应用 transform
                image = apply_transform_safe(self.transform, image, idx)

            # 多任务学习模式：返回两个标签
            if self.use_multitask:
                return (
                    image,
                    torch.tensor(label_binary, dtype=torch.long),
                    torch.tensor(label_6class, dtype=torch.long)
                )
            
            # 标准模式：只返回二分类标签
            return image, torch.tensor(label_binary, dtype=torch.long)
            
        except Exception as e:
            logger.error(f"Error loading sample at index {idx}: {e}")
            # 跳过损坏的样本，尝试加载下一个（限制递归深度）
            self._retry_count += 1
            if self._retry_count > 10:  # 最多尝试 10 次
                raise RuntimeError(f"Failed to load any valid sample after 10 attempts starting from index {idx}")
            
            next_idx = (idx + 1) % len(self)
            if next_idx == idx:
                raise RuntimeError(f"Cannot load any valid sample starting from index {idx}")
            return self._get_item_impl(next_idx)


class DDACOCODataset(torch.utils.data.Dataset):
    """
    DDA-COCO 数据集加载器
    
    从 ModelScope 加载 DDA-COCO 数据集，支持缓存机制。
    DDA-COCO 是一个用于深度伪造检测的数据集，包含真实图像和 AI 生成图像。
    
    Attributes:
        split (str): 数据集分割 ('train', 'validation', 'test')
        transform: 数据变换
        cache_dir (str): 缓存目录路径
    
    Example:
        >>> # 基本使用
        >>> dataset = DDACOCODataset(split='train', transform=train_transforms)
        >>> 
        >>> # 使用自定义缓存路径
        >>> dataset = DDACOCODataset(
        ...     split='train',
        ...     transform=train_transforms,
        ...     cache_dir='./modelscope_cache'
        ... )
    """
    
    # 类变量：内存缓存
    _dataset_cache: Dict[str, Any] = {}
    
    def __init__(
        self,
        split: str = 'train',
        transform: Optional[Any] = None,
        cache_dir: Optional[str] = None,
        use_cache: bool = True,
        default_label: int = 1,  # DDA-COCO 全是 AI 生成图像，默认为 1
    ) -> None:
        """
        初始化 DDA-COCO 数据集
        
        Args:
            split: 数据集分割，可选 'train', 'validation', 'test'
            transform: Albumentations 变换（返回包含'image'的字典）
            cache_dir: 缓存目录路径，None 则使用默认缓存 (~/.cache/dda-coco)
            use_cache: 是否使用缓存加速加载（默认 True）
            default_label: 默认标签（0=real/nature, 1=AI-generated），当数据集中没有标签时使用
                          DDA-COCO 数据集全部由 AI 生成图像组成，默认为 1
        
        Raises:
            ValueError: 当 split 参数无效时
            RuntimeError: 当无法加载任何有效图像时
        """
        self.split = split
        self.transform = transform
        self.cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "dda-coco")
        self.use_cache = use_cache
        self.default_label = default_label  # 默认为 1（AI 生成）
        self._image_cache = {}
        
        logger.info(f"Loading DDA-COCO {split} split...")
        
        # 使用细粒度的缓存键
        cache_key = f"{split}"
        
        if use_cache and cache_key in DDACOCODataset._dataset_cache:
            logger.info(f"✓ Using cached DDA-COCO {split} dataset (key={cache_key})")
            self.data = DDACOCODataset._dataset_cache[cache_key]
        else:
            import os
            os.makedirs(self.cache_dir, exist_ok=True)
            
            logger.info(f"Loading DDA-COCO dataset (cache: {self.cache_dir})...")
            logger.info(f"  Note: First load may take a while to download/verify cached data")
            
            start_time = time.time()
            
            # 从 ModelScope 加载 DDA-COCO 数据集
            # 数据集地址：https://www.modelscope.cn/datasets/JunweiXi/DDA-COCO
            from modelscope.msdatasets import MsDataset
            
            logger.info(f"Loading DDA-COCO 'train' split from ModelScope cache...")
            
            # DDA-COCO 只有 'train' 一个划分
            loaded_data = MsDataset.load(
                dataset_name='JunweiXi/DDA-COCO',
                cache_dir=self.cache_dir,
                split='train'
            )
            
            # ✅ 优化方案：尝试使用更快的转换方法
            logger.info(f"Converting Dataset to list for multi-worker compatibility...")
            logger.info(f"  Note: Converting {len(loaded_data):,} samples")
            
            # 方法 1：尝试使用 to_list()（如果可用，会更快）
            if hasattr(loaded_data, 'to_list'):
                logger.info(f"  Using to_list() method for faster conversion...")
                try:
                    start_time = time.time()
                    self.data = loaded_data.to_list()
                    elapsed = time.time() - start_time
                    logger.info(f"✓ Converted to list in {elapsed:.2f}s ({len(self.data)/elapsed:.1f} samples/s)")
                except Exception as e:
                    logger.warning(f"to_list() failed: {e}, falling back to list()")
                    self.data = list(loaded_data)
            else:
                # 方法 2：使用普通 list() 转换
                logger.info(f"  Using list() conversion...")
                start_time = time.time()
                self.data = list(loaded_data)
                elapsed = time.time() - start_time
                logger.info(f"✓ Converted to list in {elapsed:.2f}s ({len(self.data)/elapsed:.1f} samples/s)")
            
            # 缓存数据集
            if use_cache:
                DDACOCODataset._dataset_cache[cache_key] = self.data
            
            total_elapsed = time.time() - start_time
            logger.info(f"✓ Loaded DDA-COCO {split} dataset in {total_elapsed:.2f}s ({len(self.data):,} samples)")
            logger.info(f"  Note: DDA-COCO contains only AI-generated images (default_label=1)")
            logger.info(f"  Note: DDA-COCO is used entirely as test set (no split)")
            logger.info(f"  ✓ Data is now in memory - evaluation will be FAST!")
        
        # 验证数据有效性
        if len(self.data) == 0:
            raise RuntimeError(f"DDA-COCO {split} dataset is empty")
        
        # 预加载图像（可选）
        if hasattr(self, 'preload_images') and self.preload_images:
            self._preload_images()
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[Union[np.ndarray, torch.Tensor], torch.Tensor]:
        """
        获取单个样本（带缓存优化）
        
        Args:
            idx: 样本索引
        
        Returns:
            (image, label): 图像和标签
        
        Raises:
            IndexError: 当索引超出范围时
            ValueError: 当图像无效或 transform 返回 None 时
        """
        try:
            # ✅ 检查缓存
            if hasattr(self, '_cache') and idx in self._cache:
                cached_item = self._cache[idx]
                # 缓存命中，直接使用
                if self.transform:
                    if isinstance(self.transform, dict):
                        label_key = 'ai'
                        if label_key in self.transform:
                            augmented = self.transform[label_key](image=cached_item['image'])
                            image = augmented['image']
                        else:
                            image = cached_item['image']
                    else:
                        augmented = self.transform(image=cached_item['image'])
                        image = augmented['image']
                else:
                    image = cached_item['image']
                
                return image, torch.tensor(cached_item['label'], dtype=torch.long)
            
            # 缓存未命中，从 Dataset 加载
            item = self.data[idx]
            
            # 验证索引有效性
            if idx < 0 or idx >= len(self.data):
                raise IndexError(f"Index {idx} out of range (dataset size: {len(self.data)})")
            
            # 加载图像（支持多种数据格式）
            # ModelScope 可能返回 PIL Image、numpy 数组或文件路径
            if isinstance(item, dict):
                # 尝试不同的图像字段名
                image = None
                for img_key in ['image', 'Image', 'img', 'images', 'data']:
                    if img_key in item:
                        image = item[img_key]
                        break
                
                if image is None:
                    raise ValueError(f"No image field found in sample {idx}")
                
                # 转换为 PIL Image
                if isinstance(image, str):
                    # 如果是文件路径
                    from PIL import Image as PILImage
                    image = PILImage.open(image).convert('RGB')
                elif hasattr(image, 'mode'):
                    # 已经是 PIL Image
                    if image.mode != 'RGB':
                        image = image.convert('RGB')
                else:
                    # 假设是 numpy 数组或其他格式
                    image = np.array(image)
                    if image.ndim == 2:  # 灰度图
                        image = np.stack([image] * 3, axis=-1)
                    from PIL import Image as PILImage
                    image = PILImage.fromarray(image)
                
                image = np.array(image)
                
            elif hasattr(item, 'image') and hasattr(item, 'label'):
                # 如果是命名元组或对象
                image = np.array(item.image.convert('RGB'))
            else:
                raise ValueError(f"Unexpected data format at index {idx}")
            
            if image is None or image.size == 0:
                raise ValueError(f"Invalid image at index {idx}")
            
            # DDA-COCO 数据集全部由 AI 生成图像组成，标签固定为 default_label（默认为 1）
            label = self.default_label
            
            # 缓存原始图像数据（在应用 transform 之前）
            if hasattr(self, '_cache'):
                if len(self._cache) >= self._cache_size:
                    # LRU：移除最旧的缓存项
                    oldest_key = next(iter(self._cache))
                    del self._cache[oldest_key]
                self._cache[idx] = {'image': image, 'label': label}
            
            # 应用数据变换
            if self.transform:
                if isinstance(self.transform, dict):
                    # 字典 transform（基于标签的增强）
                    label_key = 'ai'  # DDA-COCO 只有 AI 生成图像
                    if label_key in self.transform:
                        # 如果是 torchvision Compose，需要 PIL Image
                        import torchvision.transforms as T
                        transform_fn = self.transform[label_key]
                        if isinstance(transform_fn, T.Compose):
                            # torchvision Compose - 需要 PIL Image
                            if isinstance(image, np.ndarray):
                                from PIL import Image as PILImage
                                image = PILImage.fromarray(image)
                            image = transform_fn(image)
                        else:
                            # albumentations 风格
                            augmented = transform_fn(image=image)
                            image = augmented['image'] if isinstance(augmented, dict) else augmented
                    else:
                        logger.warning(f"Transform key '{label_key}' not found in transform dict")
                else:
                    # 标准 transform
                    # 如果是 torchvision Compose，需要 PIL Image
                    import torchvision.transforms as T
                    if isinstance(self.transform, T.Compose):
                        # torchvision Compose - 需要 PIL Image
                        if isinstance(image, np.ndarray):
                            from PIL import Image as PILImage
                            image = PILImage.fromarray(image)
                        image = self.transform(image)
                    else:
                        # albumentations 风格
                        augmented = self.transform(image=image)
                        image = augmented['image'] if isinstance(augmented, dict) else augmented
            
            return image, torch.tensor(label, dtype=torch.long)
            
        except Exception as e:
            logger.error(f"Error loading sample at index {idx}: {e}")
            # 尝试加载下一个样本
            next_idx = (idx + 1) % len(self)
            if next_idx == idx:
                raise RuntimeError(f"Cannot load any valid sample starting from index {idx}")
            return self.__getitem__(next_idx)


class MSCOCOAIWithCOCODomainAdaptation(torch.utils.data.Dataset):
    r"""
    MS COCOAI + COCO2017 域适应数据集
    
    每个 epoch 从 COCO2017 随机采样部分图像作为 Nature 类，与 MS COCOAI 混合训练。
    
    核心特点：
    - 每个 epoch 只加载部分 COCO2017（默认 20K），加快训练速度
    - 50 个 epoch 后覆盖 ~100K 张不同的 COCO 图像（85% 覆盖率）
    - 可控的 Nature:AI 比例（默认约 1:1.3）
    - 支持多任务学习（二分类 + 六分类）
    - 完全可复现（使用 epoch_index 作为随机种子）
    
    Args:
        mscocoai_split: MS COCOAI 的分割，可选 'train', 'validation', 'test'
        coco2017_num_per_epoch: 每个 epoch 从 COCO2017 采样的图像数量，默认 20000
        epoch_index: 当前 epoch 索引（从 1 开始），用于随机种子生成
        transform: 数据变换（Albumentations 格式）
        use_multitask: 是否启用多任务学习模式
        return_6class: 是否返回 6 分类标签
        mscocoai_cache_dir: MS COCOAI 缓存目录
        coco2017_root: COCO2017 数据集根目录
    
    Returns:
        - image: 变换后的图像（torch.Tensor）
        - label_binary: 二分类标签（0=Nature, 1=AI）
        - label_6class: 6 分类标签（0-5，仅在 return_6class=True 时返回）
    
    Example:
        >>> # 训练模式：每个 epoch 创建新实例
        >>> for epoch in range(1, 51):
        ...     train_dataset = MSCOCOAIWithCOCODomainAdaptation(
        ...         mscocoai_split='train',
        ...         coco2017_num_per_epoch=20000,
        ...         epoch_index=epoch,
        ...         transform=train_transforms,
        ...         use_multitask=True,
        ...         return_6class=True,
        ...     )
        ...     train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        ...     # 训练...
        >>> 
        >>> # 验证模式：不使用 COCO2017
        >>> val_dataset = MSCOCOAIDataset(split='validation', transform=val_transforms)
    """
    
    def __init__(
        self,
        mscocoai_split: str = 'train',
        coco2017_num_per_epoch: int = 20000,
        epoch_index: int = 0,
        transform: Optional[Any] = None,
        use_multitask: bool = False,
        return_6class: bool = False,
        mscocoai_cache_dir: Optional[str] = None,
        coco2017_root: Optional[str] = None,
        preload_coco2017: bool = False,
        max_preload_coco2017: int = 20000,
    ) -> None:
        r"""
        初始化域适应数据集
        
        Args:
            mscocoai_split: MS COCOAI 数据集分割
            coco2017_num_per_epoch: 每个 epoch 采样的 COCO2017 图像数量
            epoch_index: epoch 索引（用于随机种子，确保可复现性）
            transform: 数据变换函数
            use_multitask: 是否启用多任务学习
            return_6class: 是否返回 6 分类标签
            mscocoai_cache_dir: MS COCOAI 缓存目录路径
            coco2017_root: COCO2017 数据集根目录路径
            preload_coco2017: 是否预加载 COCO2017 图像到内存（更快但占用更多内存）
            max_preload_coco2017: 预加载 COCO2017 图像的最大数量限制，防止内存溢出（默认 20000）
        
        Raises:
            ValueError: 当 mscocoai_split 参数无效时
            FileNotFoundError: 当 COCO2017 目录不存在时
        """
        # 参数验证
        if mscocoai_split not in ['train', 'validation', 'test']:
            raise ValueError(f"Invalid split '{mscocoai_split}'. Must be 'train', 'validation', or 'test'.")
        
        if coco2017_num_per_epoch <= 0:
            raise ValueError(f"coco2017_num_per_epoch must be positive, got {coco2017_num_per_epoch}")
        
        if epoch_index < 0:
            raise ValueError(f"epoch_index must be non-negative, got {epoch_index}")
        
        # 保存配置参数
        self.mscocoai_split = mscocoai_split
        self.coco2017_num_per_epoch = coco2017_num_per_epoch
        self.epoch_index = epoch_index
        self.transform = transform
        self.use_multitask = use_multitask
        self.return_6class = return_6class
        self.mscocoai_cache_dir = mscocoai_cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "mscocoai")
        self.coco2017_root = coco2017_root or "./datasets/COCO2017"
        self.preload_coco2017 = preload_coco2017
        self.max_preload_coco2017 = max_preload_coco2017
        
        # 初始化 COCO2017 相关属性
        self.coco2017_image_paths: List[str] = []
        self.coco2017_indices: List[int] = []
        self._coco2017_image_cache: Dict[int, Any] = {}  # 内存缓存：index -> PIL.Image
        
        # 优化：缓存 MS COCOAI 的固定分布（不会随 epoch 变化）
        self._mscocoai_dist = None
        
        # 1. 加载 MS COCOAI 数据集
        logger.info(f"[MSCOCOAIWithCOCODomainAdaptation] Loading MS COCOAI '{mscocoai_split}' split...")
        try:
            self.mscocoai_dataset = MSCOCOAIDataset(
                split=mscocoai_split,
                transform=transform,  # 直接传入 transform，让 MSCOCOAIDataset 处理
                use_multitask=use_multitask,
                return_6class=return_6class,
                cache_dir=self.mscocoai_cache_dir,
                use_cache=True,
                preload_images=False,  # 避免内存溢出
            )
            logger.info(f"✓ MS COCOAI loaded: {len(self.mscocoai_dataset):,} images")
            
            # 优化：预计算 MS COCOAI 的分布（固定不变，避免每个 epoch 重复计算）
            logger.info(f"Pre-computing MS COCOAI class distribution (fixed)...")
            start_time = time.time()  # ← 添加 time 导入
            try:
                if hasattr(self.mscocoai_dataset.data, 'column_names') and 'Label_A' in self.mscocoai_dataset.data.column_names:
                    self._mscocoai_dist = Counter(self.mscocoai_dataset.data['Label_A'])
                else:
                    self._mscocoai_dist = Counter([item['Label_A'] for item in self.mscocoai_dataset.data])
                logger.info(f"✓ MS COCOAI distribution cached: {dict(self._mscocoai_dist)} (in {time.time() - start_time:.2f}s)")
            except Exception as e:
                logger.warning(f"Failed to cache MS COCOAI distribution: {e}")
                self._mscocoai_dist = {0: 0, 1: 0}
        except Exception as e:
            logger.error(f"Failed to load MS COCOAI dataset: {e}")
            raise
        
        # 2. 准备 COCO2017 索引（每个 epoch 随机采样）
        logger.info(f"[MSCOCOAIWithCOCODomainAdaptation] Preparing COCO2017 random sample (epoch={epoch_index}, n={coco2017_num_per_epoch:,})...")
        self._prepare_coco2017_sample()
        
        if len(self.coco2017_indices) > 0:
            logger.info(f"✓ COCO2017 sampled: {len(self.coco2017_indices):,} images")
        else:
            logger.warning("⚠️ No COCO2017 images found, using MS COCOAI only")
        
        # 3. 计算总长度
        self.total_length = len(self.mscocoai_dataset) + len(self.coco2017_indices)
        
        logger.info(f"[MSCOCOAIWithCOCODomainAdaptation] Dataset statistics:")
        logger.info(f"  └─ MS COCOAI:       {len(self.mscocoai_dataset):,} images")
        logger.info(f"  └─ COCO2017:        {len(self.coco2017_indices):,} images (sampled)")
        logger.info(f"  └─ Total:           {self.total_length:,} images")
        
        # 4. 计算类别分布
        logger.info(f"[MSCOCOAIWithCOCODomainAdaptation] Computing class distribution...")
        self._calculate_class_distribution()
        
        # 5. 预加载 COCO2017 图像（可选）
        # 注意：每个 epoch 都会重新预加载，因为每个 epoch 的采样不同
        # 预加载可以显著加速 DataLoader 的图像加载速度
        if preload_coco2017 and len(self.coco2017_indices) > 0:
            if len(self.coco2017_indices) <= max_preload_coco2017:
                logger.info(f"[MSCOCOAIWithCOCODomainAdaptation] Preloading COCO2017 images to memory (n={len(self.coco2017_indices):,})...")
                self._preload_coco2017_images()
            else:
                logger.warning(
                    f"⚠️ COCO2017 has too many images ({len(self.coco2017_indices):,}) for preloading. "
                    f"Skipping to prevent memory overflow (limit: {max_preload_coco2017}). "
                    f"Set max_preload_coco2017={len(self.coco2017_indices)} to force preloading."
                )
    
    def _prepare_coco2017_sample(self) -> None:
        r"""
        为当前 epoch 随机采样 COCO2017 图像索引
        
        使用 epoch_index 作为随机种子，确保每个 epoch 的采样不同但可复现。
        第 1 个 epoch 使用 seed=43，第 2 个 epoch 使用 seed=44，依此类推。
        
        性能优化：
        - 使用缓存避免重复加载 annotations
        - 使用缓存避免重复检查文件存在性
        - 只在第一次加载时进行完整扫描
        
        Raises:
            RuntimeError: 当 COCO2017 目录不存在时
        """
        import json
        from pathlib import Path
        import pickle
        import hashlib
        
        # 检查 COCO2017 目录
        coco2017_path = Path(self.coco2017_root)
        if not coco2017_path.exists():
            raise RuntimeError(f"COCO2017 directory not found: {coco2017_path}")
        
        coco_ann_file = coco2017_path / "annotations" / "instances_train2017.json"
        
        # 处理 COCO2017 文件不存在的情况（降级处理）
        if not coco_ann_file.exists():
            logger.warning(f"⚠️ COCO2017 annotation file not found: {coco_ann_file}")
            logger.warning("   Using empty COCO2017 sample (only MS COCOAI data will be used)")
            self.coco2017_image_paths = []
            self.coco2017_indices = []
            return
        
        # 创建缓存目录和缓存文件路径
        cache_dir = Path(self.mscocoai_cache_dir) / "coco2017_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        # 优化：生成包含文件修改时间的缓存键，避免 annotations 更新后仍使用旧缓存
        import os
        try:
            ann_mtime = os.path.getmtime(coco_ann_file)
            cache_key = hashlib.md5(f"{coco2017_path}_{ann_mtime}".encode()).hexdigest()
        except Exception:
            # Fallback: 如果无法获取修改时间，使用简单路径哈希
            cache_key = hashlib.md5(str(coco2017_path).encode()).hexdigest()
        
        cache_file = cache_dir / f"{cache_key}.pkl"
        
        # 尝试从缓存加载
        use_cache = True
        if use_cache and cache_file.exists():
            try:
                logger.info(f"Loading COCO2017 image paths from cache...")
                with open(cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                    self.coco2017_image_paths = cached_data['image_paths']
                    logger.info(f"✓ Loaded {len(self.coco2017_image_paths):,} COCO2017 image paths from cache")
                    use_cache = False  # 已成功加载，不需要重新扫描
            except Exception as e:
                logger.warning(f"Failed to load cache, rescanning: {e}")
                use_cache = True
        
        # 如果是第一次加载或缓存失败，扫描文件系统
        if use_cache:
            logger.info(f"Loading COCO2017 annotations...")
            try:
                with open(coco_ann_file, 'r', encoding='utf-8') as f:
                    coco_data = json.load(f)
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse COCO2017 annotations: {e}")
                raise
            except Exception as e:
                logger.error(f"Unexpected error loading COCO2017: {e}")
                raise
            
            # 提取所有图像路径（检查文件是否存在）
            logger.info(f"Scanning COCO2017 images...")
            self.coco2017_image_paths = []
            
            # 优化：使用并行文件检查加速扫描
            from concurrent.futures import ThreadPoolExecutor, as_completed
            
            def check_image_exists(img_info):
                """检查单个图像文件是否存在"""
                img_path = coco2017_path / "train2017" / img_info['file_name']
                if img_path.exists() and img_path.is_file():
                    return str(img_path)
                return None
            
            # 使用线程池并行检查（I/O 密集型任务）
            logger.info(f"Scanning {len(coco_data['images']):,} COCO2017 images (parallel)...")
            with ThreadPoolExecutor(max_workers=16) as executor:  # 16 个线程并行
                # 提交所有任务
                future_to_img = {
                    executor.submit(check_image_exists, img_info): img_info 
                    for img_info in coco_data['images']
                }
                
                # 收集结果
                for future in as_completed(future_to_img):
                    result = future.result()
                    if result is not None:
                        self.coco2017_image_paths.append(result)
            
            logger.info(f"COCO2017 total valid images: {len(self.coco2017_image_paths):,}")
            
            # 保存到缓存
            try:
                logger.info(f"Saving COCO2017 image paths to cache: {cache_file}")
                with open(cache_file, 'wb') as f:
                    pickle.dump({'image_paths': self.coco2017_image_paths}, f, protocol=pickle.HIGHEST_PROTOCOL)
                logger.info(f"✓ Cached {len(self.coco2017_image_paths):,} image paths")
            except Exception as e:
                logger.warning(f"Failed to save cache: {e}")
        
        # 随机采样
        if len(self.coco2017_image_paths) == 0:
            logger.warning("⚠️ No valid COCO2017 images found")
            self.coco2017_indices = []
            return
        
        if len(self.coco2017_image_paths) > self.coco2017_num_per_epoch:
            # 使用 epoch_index 作为随机种子，确保可复现性
            random_seed = 42 + self.epoch_index
            rng = np.random.RandomState(seed=random_seed)
            
            # 同时设置全局随机种子（保证其他随机操作的一致性）
            np.random.seed(random_seed)
            
            # 无放回采样
            self.coco2017_indices = rng.choice(
                len(self.coco2017_image_paths),
                size=self.coco2017_num_per_epoch,
                replace=False
            ).tolist()
            
            logger.info(
                f"✓ Randomly sampled {self.coco2017_num_per_epoch:,}/{len(self.coco2017_image_paths):,} "
                f"COCO2017 images (seed={random_seed})"
            )
        else:
            # COCO2017 图像数量不足，使用全部
            self.coco2017_indices = list(range(len(self.coco2017_image_paths)))
            logger.warning(
                f"⚠️ COCO2017 has fewer images ({len(self.coco2017_image_paths):,}) "
                f"than requested ({self.coco2017_num_per_epoch:,}). Using all available."
            )
    
    def _calculate_class_distribution(self) -> None:
        r"""
        计算数据集的类别分布
        
        统计 MS COCOAI 和 COCO2017 的 Nature/AI 分布，并计算比例。
        COCO2017 的所有图像都标记为 Nature (0)。
        
        性能优化：
        - 使用缓存的 MS COCOAI 分布（固定不变，避免每个 epoch 重复遍历）
        - 只重新计算 COCO2017 的分布（每个 epoch 不同）
        """
        
        # 优化：使用缓存的 MS COCOAI 分布（固定不变）
        if hasattr(self, '_mscocoai_dist') and self._mscocoai_dist is not None:
            mscocoai_dist = self._mscocoai_dist
            logger.debug("Using cached MS COCOAI distribution (fixed)")
        else:
            # Fallback: 只有在未缓存时才重新计算
            logger.warning("MS COCOAI distribution not cached, computing...")
            try:
                if hasattr(self.mscocoai_dataset.data, 'column_names') and 'Label_A' in self.mscocoai_dataset.data.column_names:
                    mscocoai_labels = self.mscocoai_dataset.data['Label_A']
                    mscocoai_dist = Counter(mscocoai_labels)
                else:
                    mscocoai_labels = [item['Label_A'] for item in self.mscocoai_dataset.data]
                    mscocoai_dist = Counter(mscocoai_labels)
            except Exception as e:
                logger.warning(f"Failed to calculate MS COCOAI distribution: {e}")
                mscocoai_dist = {0: 0, 1: 0}
        
        # COCO2017 全部标记为 Nature (0)
        coco2017_nature = len(self.coco2017_indices)
        coco2017_dist = {0: coco2017_nature}
        
        # 计算总计
        total_nature = mscocoai_dist.get(0, 0) + coco2017_dist.get(0, 0)
        total_ai = mscocoai_dist.get(1, 0)
        
        # 防止除零错误
        if total_ai == 0:
            ratio = float('inf')
            logger.warning("⚠️ No AI samples found! Nature:AI ratio is infinite.")
        else:
            ratio = total_nature / total_ai
        
        # 输出分布信息
        logger.info(f"📊 Class distribution:")
        logger.info(f"  └─ Nature (MS COCOAI): {mscocoai_dist.get(0, 0):>10,}")
        logger.info(f"  └─ Nature (COCO2017):  {coco2017_dist.get(0, 0):>10,}")
        logger.info(f"  └─ AI (MS COCOAI):     {mscocoai_dist.get(1, 0):>10,}")
        logger.info(f"  └─ Total Nature:       {total_nature:>10,}")
        logger.info(f"  └─ Total AI:           {total_ai:>10,}")
        logger.info(f"  └─ Nature:AI ratio:    {ratio:>10.2f}:1")
        
        # ✅ 修复：重写 _print_class_distribution 方法，打印正确的分布
        self._print_class_distribution = lambda: self._print_domain_adaptation_distribution(
            mscocoai_dist, coco2017_dist, total_nature, total_ai, ratio
        )
        self._print_class_distribution()
    
    def _print_domain_adaptation_distribution(
        self, mscocoai_dist, coco2017_dist, total_nature, total_ai, ratio
    ):
        """打印域适应数据集的类别分布"""
        print(f"\nClass distribution for train:")
        print(f"  Class 0 (Nature - MS COCOAI): {mscocoai_dist.get(0, 0):>10,} samples")
        print(f"  Class 0 (Nature - COCO2017):  {coco2017_dist.get(0, 0):>10,} samples")
        print(f"  Class 1 (AI - MS COCOAI):     {mscocoai_dist.get(1, 0):>10,} samples")
        
        # 计算权重（使用总样本数）
        total_samples = total_nature + total_ai
        if total_ai > 0:
            weight_0 = total_samples / (2.0 * total_nature)
            weight_1 = total_samples / (2.0 * total_ai)
        else:
            weight_0 = 1.0
            weight_1 = 1.0
        
        print(f"  Total Class 0: {total_nature:>10,} samples (weight: {weight_0:.4f})")
        print(f"  Total Class 1: {total_ai:>10,} samples (weight: {weight_1:.4f})")
    
    def __len__(self) -> int:
        return self.total_length
    
    def update_epoch(self, new_epoch: int) -> None:
        r"""
        更新 epoch 索引并重新采样 COCO2017 数据
        
        该方法用于域适应模式，在每个 epoch 开始时调用，只更新 COCO2017 的随机采样，
        而不重新加载整个 MS COCOAI 数据集，显著加速训练流程。
        
        Args:
            new_epoch: 新的 epoch 索引（从 1 开始）
        
        Note:
            - 该方法只重新采样 COCO2017 索引，不会重新加载 MS COCOAI 数据集
            - 使用 new_epoch 作为随机种子，确保每个 epoch 的采样不同但可复现
            - 第 1 个 epoch 使用 seed=43，第 2 个 epoch 使用 seed=44，依此类推
            - 如果启用了预加载，会重新预加载新的 COCO2017 图像到内存
            
        性能优化：
            - 避免重复加载 MS COCOAI 数据集（节省约 20 秒/epoch）
            - 避免重新创建 DataLoader worker 进程
            - 只重新采样和预加载 COCO2017 数据（约 0.5-1 秒/epoch）
        """
        # 更新 epoch 索引
        old_epoch = self.epoch_index
        self.epoch_index = new_epoch
        
        # 重新采样 COCO2017 索引
        logger.info(f"[MSCOCOAIWithCOCODomainAdaptation] Updating COCO2017 sample for epoch {new_epoch}...")
        self._prepare_coco2017_sample()
        
        # 更新总长度
        old_total = self.total_length
        self.total_length = len(self.mscocoai_dataset) + len(self.coco2017_indices)
        
        # 输出更新信息
        if len(self.coco2017_indices) > 0:
            logger.info(f"✓ COCO2017 sampled: {len(self.coco2017_indices):,} images (epoch {new_epoch})")
        else:
            logger.warning(f"⚠️ No COCO2017 images found for epoch {new_epoch}, using MS COCOAI only")
        
        logger.info(f"✓ Dataset updated for epoch {new_epoch}: {self.total_length:,} samples")
        
        # 重新预加载 COCO2017 图像（如果启用）
        if self.preload_coco2017 and len(self.coco2017_indices) > 0:
            if len(self.coco2017_indices) <= self.max_preload_coco2017:
                logger.info(f"Preloading COCO2017 images for epoch {new_epoch}...")
                self._preload_coco2017_images()
            else:
                logger.warning(
                    f"⚠️ COCO2017 has too many images ({len(self.coco2017_indices):,}) for preloading. "
                    f"Skipping to prevent memory overflow (limit: {self.max_preload_coco2017})."
                )
        
        # 重新计算类别分布
        self._calculate_class_distribution()
    
    def _preload_coco2017_images(self) -> None:
        r"""
        预加载 COCO2017 图像到内存缓存
        
        该方法将采样的 COCO2017 图像加载到内存中，加速 __getitem__ 的访问。
        适用于内存充足且追求极致加载速度的场景。
        
        Note:
            - 预加载会占用大量内存（约 2-4GB for 20000 张图像）
            - 建议在数据集较小（<20000 张图像）时使用
        """
        logger.info(f"Preloading COCO2017 images...")
        self._coco2017_image_cache = {}
        
        for i, coco_idx in enumerate(tqdm(self.coco2017_indices, desc="Preloading COCO2017", leave=False)):
            try:
                image_path = self.coco2017_image_paths[coco_idx]
                # 加载并缓存 PIL 图像
                image_pil = Image.open(image_path).convert('RGB')
                self._coco2017_image_cache[coco_idx] = image_pil
            except Exception as e:
                logger.warning(f"Failed to preload COCO2017 image at index {coco_idx}: {e}")
        
        logger.info(f"✓ Preloaded {len(self._coco2017_image_cache):,}/{len(self.coco2017_indices):,} COCO2017 images to memory cache")
    
    def __getitem__(self, idx: int) -> Union[
        Tuple[Union[np.ndarray, torch.Tensor], torch.Tensor],
        Tuple[Union[np.ndarray, torch.Tensor], torch.Tensor, torch.Tensor]
    ]:
        r"""
        获取数据项
        
        Args:
            idx: 数据索引（0 到 total_length-1）
        
        Returns:
            - 如果 use_multitask=False: (image, label_binary)
            - 如果 use_multitask=True 且 return_6class=False: (image, label_binary, label_binary)
            - 如果 use_multitask=True 且 return_6class=True: (image, label_binary, label_6class)
        
        Raises:
            IndexError: 当 idx 超出范围时
        
        Note:
            image 可能是 numpy 数组或 torch.Tensor，取决于 transform 配置
        """
        if idx < 0 or idx >= self.total_length:
            raise IndexError(f"Index {idx} out of range (0-{self.total_length-1})")
        
        # 从 MS COCOAI 获取
        if idx < len(self.mscocoai_dataset):
            # MSCOCOAIDataset 已经应用了 transform，直接返回
            result = self.mscocoai_dataset[idx]
            
            # ✅ 修复：添加 domain_labels（0=MS COCOAI, 1=COCO2017）
            # MSCOCOAIDataset 返回 (image, label_binary, label_6class) 或 (image, label_binary)
            # 需要添加 domain_label=0
            if len(result) == 3:
                # use_multitask=True: (image, label_binary, label_6class)
                image, label_binary, label_6class = result
                domain_label = torch.tensor(0, dtype=torch.long)  # MS COCOAI 样本
                return image, label_binary, label_6class, domain_label
            elif len(result) == 2:
                # use_multitask=False: (image, label_binary)
                image, label_binary = result
                domain_label = torch.tensor(0, dtype=torch.long)  # MS COCOAI 样本
                return image, label_binary, domain_label
            else:
                # 不应该到达这里
                raise ValueError(f"Unexpected result length from MSCOCOAIDataset: {len(result)}")
        
        # 从 COCO2017 获取
        coco_idx = idx - len(self.mscocoai_dataset)
        
        if coco_idx >= len(self.coco2017_indices):
            raise IndexError(f"COCO2017 index {coco_idx} out of range (0-{len(self.coco2017_indices)-1})")
        
        # 获取 COCO2017 图像索引
        image_index = self.coco2017_indices[coco_idx]
        
        # 加载图像（带错误处理）- 使用与 MS COCOAI 相同的格式
        try:
            # 优先从内存缓存加载（如果已预加载）
            if self.preload_coco2017 and image_index in self._coco2017_image_cache:
                image_pil = self._coco2017_image_cache[image_index].copy()
            else:
                # 从磁盘加载
                image_path = self.coco2017_image_paths[image_index]
                image_pil = Image.open(image_path).convert('RGB')
            
            # 验证图像有效性（与 MS COCOAI 相同的检查）
            if image_pil.size == 0:
                raise ValueError(f"Empty image: {image_path if not self.preload_coco2017 else 'cached image'}")
            
            # 转换为 numpy 数组（与 MS COCOAI 相同的处理流程）
            image = np.array(image_pil)
            
            # 确保数据类型为 uint8（与 MS COCOAI 一致）
            if image.dtype != np.uint8:
                logger.warning(f"Image has dtype {image.dtype}, converting to uint8")
                if image.dtype == np.float32 or image.dtype == np.float64:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)
            
            # 确保图像有 3 个通道（RGB）
            if len(image.shape) == 2:
                # 灰度图转换为 RGB
                image = np.stack([image, image, image], axis=-1)
            elif image.shape[2] == 4:
                # RGBA 转换为 RGB
                image = image[:, :, :3]
                
        except FileNotFoundError:
            image_path = self.coco2017_image_paths[image_index]
            logger.error(f"Image not found: {image_path}")
            # 返回空白图像（保持与正常图像相同的格式）
            image = np.zeros((224, 224, 3), dtype=np.uint8)
        except Exception as e:
            image_path = self.coco2017_image_paths[image_index] if not self.preload_coco2017 else 'cached image'
            logger.error(f"Error loading COCO2017 image {image_path}: {type(e).__name__}: {e}")
            image = np.zeros((224, 224, 3), dtype=np.uint8)
        
        # COCO2017 全部标记为 Nature
        label_binary = 0  # Nature
        label_6class = 0  # Nature（6 分类中也是 0）
        
        # 应用数据增强（使用统一的工具函数）
        if self.transform is not None:
            try:
                # 使用工具函数安全地应用 transform（支持标签感知增强）
                # COCO2017 都是 Nature 样本，传递 label_binary=0
                image = apply_transform_safe(
                    self.transform, 
                    image, 
                    idx=coco_idx,
                    label_binary=label_binary,  # COCO2017 全部是 Nature
                    context=f"COCO2017 idx={coco_idx}"
                )
            except Exception as e:
                logger.error(f"Transform failed for COCO2017 image {image_path}: {type(e).__name__}: {e}")
                # 抛出异常，让 DataLoader 跳过这个样本
                raise
        
        # 返回格式（标签转换为 tensor，与 MSCOCOAIDataset 保持一致）
        # ✅ 修复：添加 domain_labels（0=MS COCOAI, 1=COCO2017）
        domain_label = torch.tensor(1, dtype=torch.long)  # COCO2017 样本
        
        if self.use_multitask and self.return_6class:
            return image, torch.tensor(label_binary, dtype=torch.long), torch.tensor(label_6class, dtype=torch.long), domain_label
        elif self.use_multitask:
            return image, torch.tensor(label_binary, dtype=torch.long), torch.tensor(label_binary, dtype=torch.long), domain_label
        else:
            return image, torch.tensor(label_binary, dtype=torch.long), domain_label
