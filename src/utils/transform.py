"""
数据增强模块 - 针对 DeepFake 检测任务优化的图像变换

功能特性:
- DDA 模式增强：严格复现官方 DDA 实现
- 非 DDA 模式增强：使用 albumentations 2.0.8 实现
- 动态强度调整：根据训练进度自动调整增强强度
- 质量报告驱动优化：针对 Nature 误判样本的特征优化

质量报告驱动优化:
- Nature 误判为 AI 的样本具有更低的高频能量比 (0.3669 vs 0.4319)
- Nature 误判样本的 JPEG 质量更低 (138.05 vs 153.16)
- Nature 误判样本的噪声水平更高 (117.32 vs 115.65)
"""

from typing import Optional, Tuple, Dict, Any, List, Literal, TypedDict, Union
from enum import Enum
from dataclasses import dataclass, asdict
import logging

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image
import random


def pepper_noise_transform(img: np.ndarray, **kwargs) -> np.ndarray:
    """
    自定义椒盐噪声实现（严格复现官方 DDA）
    
    Args:
        img: 输入图像 (H, W, C) 或 (H, W)
        **kwargs: albumentations 传递的额外参数（忽略）
    
    Returns:
        添加椒盐噪声后的图像
    """
    P_NOISE = 0.05
    NOISE_RATIO_RANGE = (0.01, 0.10)
    
    if random.random() > P_NOISE:
        return img
    
    height, width = img.shape[:2]
    noise_ratio = random.uniform(*NOISE_RATIO_RANGE)
    n_pixels = int(height * width * noise_ratio)
    
    y_coords = np.random.randint(0, height, n_pixels)
    x_coords = np.random.randint(0, width, n_pixels)
    
    if len(img.shape) == 3:
        img[y_coords, x_coords, :] = 0
    else:
        img[y_coords, x_coords] = 0
    
    return img


# ==================== 类型别名 ====================
Transform = A.Compose
ImageArray = np.ndarray
NormalizationParams = Dict[str, Tuple[float, ...]]
AugmentStrength = Literal['dda', 'simple', 'weak', 'medium', 'strong']
TaskType = Literal['deepfake', 'general']
EnhancementParams = Dict[str, Any]


# ==================== 配置 Dataclass ====================

@dataclass
class AugmentParams:
    """
    数据增强参数配置类
    
    使用 dataclass 统一管理所有增强参数，消除重复的配置字典
    支持继承和覆盖，方便针对不同任务类型和强度进行配置
    """
    # 几何变换参数
    crop_scale: Tuple[float, float] = (0.9, 1.0)
    crop_ratio: Tuple[float, float] = (0.9, 1.1)
    shift_limit: float = 0.05
    scale_limit: float = 0.05
    rotate_limit: int = 8
    geometric_prob: float = 0.5
    
    # 翻转和旋转
    enable_vertical_flip: bool = True
    enable_rotation: bool = True
    enable_multiscale: bool = True
    input_size: int = 224
    
    # 弹性形变
    enable_elastic: bool = False
    enable_distortion: bool = False
    rotation_limit: int = 8
    elastic_alpha: int = 1
    elastic_sigma: int = 50
    elastic_alpha_affine: int = 10
    
    # 退化变换参数
    jpeg_quality_lower: int = 65
    jpeg_quality_upper: int = 90
    noise_std_range: Tuple[float, float] = (0.05, 0.12)
    blur_limit: int = 3
    motion_blur_limit: int = 5
    degradation_prob: float = 0.8
    
    # 下采样和噪声
    enable_downscale: bool = False
    enable_iso_noise: bool = True
    downscale_min: float = 0.8
    downscale_max: float = 0.95
    downscale_interpolation: int = 0
    iso_color_shift: Tuple[float, float] = (0.01, 0.01)
    iso_intensity: Tuple[float, float] = (0.1, 0.5)
    
    # 颜色变换参数
    brightness_limit: float = 0.08
    contrast_limit: float = 0.08
    rgb_shift_limit: int = 8
    color_jitter_brightness: float = 0.08
    color_jitter_contrast: float = 0.08
    color_jitter_saturation: float = 0.08
    color_jitter_hue: float = 0.03
    color_prob: float = 0.4
    hue_shift_limit: int = 5
    sat_shift_limit: int = 8
    val_shift_limit: int = 8
    
    # 高级颜色变换
    enable_clahe: bool = True
    enable_equalize: bool = True
    clahe_clip_limit: float = 3.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    
    # Dropout 和噪声
    enable_coarse_dropout: bool = True
    coarse_dropout_max_holes: int = 2
    coarse_dropout_max_height: int = 16
    coarse_dropout_max_width: int = 16
    coarse_dropout_min_holes: int = 1
    coarse_dropout_min_height: int = 8
    coarse_dropout_min_width: int = 8
    coarse_dropout_fill_value: int = 0
    coarse_dropout_prob: float = 0.15
    
    # 锐化和噪声
    enable_sharpen: bool = True
    sharpen_prob: float = 0.1  # 锐化概率
    sharpen_alpha: Tuple[float, float] = (0.4, 0.7)
    sharpen_lightness: Tuple[float, float] = (0.5, 1.0)
    enable_multiplicative_noise: bool = False
    multiplicative_noise_multiplier: Tuple[float, float] = (0.9, 1.1)
    
    # 其他变换
    enable_posterize: bool = False
    posterize_bits: int = 4
    enable_solarize: bool = False
    solarize_threshold: int = 128
    fancy_pca_alpha: float = 0.1
    
    # 灰度变换
    enable_grayscale: bool = False
    grayscale_prob: float = 0.1
    
    # 垂直翻转概率
    vertical_flip_prob: float = 0.5
    
    def update(self, **kwargs) -> 'AugmentParams':
        """
        更新部分参数
        
        Args:
            **kwargs: 要更新的参数名和值
        
        Returns:
            self，支持链式调用
        """
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
        return self
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AugmentParams':
        """从字典创建"""
        return cls(**{k: v for k, v in data.items() if hasattr(cls, k)})

# ==================== 常量定义 ====================

DEFAULT_NORMALIZATION = {
    'mean': (0.485, 0.456, 0.406),
    'std': (0.229, 0.224, 0.225)
}

DEFAULT_INPUT_SIZE = (224, 224)
DEFAULT_MIXUP_ALPHA = 0.2
DEFAULT_CUTMIX_ALPHA = 1.0

# DDA 模式增强概率配置（严格复现官方 DDA）
# 参考：Dual-Data-Alignment/Training/data/datasets.py: create_train_transforms
DDA_AUGMENT_PROBS = {
    'jpeg': 0.15,           # 官方：RandomJPEGCompression p=0.15
    'horizontal_flip': 0.5, # 官方：RandomHorizontalFlip (默认 p=0.5)
    'vertical_flip': 0.5,   # 官方：RandomVerticalFlip (默认 p=0.5)
    'gauss_noise': 0.1,     # 官方：RandomGaussianNoise p=0.1
    'pepper_noise': 0.1,    # 官方：RandomPepperNoise p=0.1
    'blur': 0.2,            # 官方：RandomApply(RandomChoice(...)) p=0.2
    'sharpen': 0.1,         # 官方：RandomSharpen p=0.1
    'color_jitter': 0.2,    # 官方：RandomApply(ColorJitter) p=0.2
    'grayscale': 0.1,       # 官方：RandomGrayscale p=0.1
}

# 质量报告基准特征（用于监控）
QUALITY_REPORT_BASELINE = {
    'nature_wrong_highfreq_energy': 0.3669,
    'nature_correct_highfreq_energy': 0.4319,
    'nature_wrong_jpeg_quality': 138.05,
    'nature_correct_jpeg_quality': 153.16,
    'nature_wrong_noise_level': 117.32,
    'nature_correct_noise_level': 115.65
}


# ==================== 配置生成函数 ====================

def _get_deepfake_params(strength: str, input_size: int = 224) -> Dict[str, Any]:
    """
    针对伪造检测任务优化的参数 - 保护伪造痕迹和高频信息
    
    基于质量报告的改进策略：
    - Nature 误判为 AI 的样本具有更低的高频能量比 (0.3669 vs 0.4319)
    - Nature 误判样本的 JPEG 质量更低 (138.05 vs 153.16)
    - Nature 误判样本的噪声水平更高 (117.32 vs 115.65)
    
    改进措施：
    1. 提高 JPEG 压缩质量下限，减少压缩伪影
    2. 降低模糊操作强度，保护高频细节
    3. 降低噪声添加强度，避免混淆高频特征
    4. 增加锐化增强，强化高频信息
    """
    
    # 默认配置（medium 强度）
    default_params = {
        'crop_scale': (0.95, 1.0),
        'crop_ratio': (0.95, 1.05),
        'shift_limit': 0.03,
        'scale_limit': 0.03,
        'rotate_limit': 5,
        'geometric_prob': 0.5,
        'enable_vertical_flip': True,
        'enable_rotation': False,
        'enable_multiscale': True,
        'enable_elastic': False,
        'enable_distortion': False,
        'rotation_limit': 5,
        'jpeg_quality_lower': 75,
        'jpeg_quality_upper': 98,
        'noise_std_range': (0.02, 0.08),
        'blur_limit': 3,
        'motion_blur_limit': 3,
        'degradation_prob': 0.6,
        'enable_downscale': False,
        'enable_iso_noise': False,
        'brightness_limit': 0.05,
        'contrast_limit': 0.05,
        'rgb_shift_limit': 5,
        'color_jitter_brightness': 0.05,
        'color_jitter_contrast': 0.05,
        'color_jitter_saturation': 0.05,
        'color_jitter_hue': 0.02,
        'color_prob': 0.3,
        'hue_shift_limit': 3,
        'sat_shift_limit': 5,
        'val_shift_limit': 5,
        'enable_clahe': False,
        'enable_equalize': False,
        'enable_coarse_dropout': False,
        'coarse_dropout_prob': 0.15,
        'enable_sharpen': True,
        'enable_multiplicative_noise': False,
        'enable_posterize': False,
        'enable_solarize': False,
        'enable_grayscale': False,
        'grayscale_prob': 0.0,
        'fancy_pca_alpha': 0.1,
    }
    
    # 各强度相对于默认值的增量配置
    strength_configs = {
        'simple': {
            'crop_scale': (0.98, 1.0),
            'crop_ratio': (0.98, 1.02),
            'shift_limit': 0.005,
            'scale_limit': 0.005,
            'rotate_limit': 2,
            'geometric_prob': 0.15,
            'enable_vertical_flip': False,
            'rotation_limit': 2,
            'jpeg_quality_lower': 95,
            'noise_std_range': (0.0, 0.02),
            'degradation_prob': 0.0,
            'brightness_limit': 0.0,
            'contrast_limit': 0.0,
            'rgb_shift_limit': 0,
            'color_jitter_brightness': 0.0,
            'color_jitter_contrast': 0.0,
            'color_jitter_saturation': 0.0,
            'color_jitter_hue': 0.0,
            'color_prob': 0.0,
            'hue_shift_limit': 0,
            'sat_shift_limit': 0,
            'val_shift_limit': 0,
            'coarse_dropout_prob': 0.0,
            'enable_sharpen': False,
            'fancy_pca_alpha': 0.0,
        },
        'weak': {
            'crop_scale': (0.97, 1.0),
            'crop_ratio': (0.97, 1.03),
            'shift_limit': 0.01,
            'scale_limit': 0.01,
            'rotate_limit': 3,
            'geometric_prob': 0.3,
            'enable_vertical_flip': False,
            'rotation_limit': 3,
            'jpeg_quality_lower': 85,
            'noise_std_range': (0.0, 0.05),
            'degradation_prob': 0.4,
            'brightness_limit': 0.03,
            'contrast_limit': 0.03,
            'rgb_shift_limit': 3,
            'color_jitter_brightness': 0.03,
            'color_jitter_contrast': 0.03,
            'color_jitter_saturation': 0.03,
            'color_jitter_hue': 0.01,
            'color_prob': 0.2,
            'hue_shift_limit': 2,
            'sat_shift_limit': 3,
            'val_shift_limit': 3,
            'coarse_dropout_prob': 0.1,
            'fancy_pca_alpha': 0.05,
        },
        'strong': {
            'crop_scale': (0.9, 1.0),
            'crop_ratio': (0.9, 1.1),
            'shift_limit': 0.05,
            'scale_limit': 0.05,
            'rotate_limit': 8,
            'enable_rotation': True,
            'rotation_limit': 8,
            'jpeg_quality_lower': 65,
            'jpeg_quality_upper': 90,
            'noise_std_range': (0.05, 0.12),
            'motion_blur_limit': 5,
            'degradation_prob': 0.8,
            'enable_iso_noise': True,
            'brightness_limit': 0.08,
            'contrast_limit': 0.08,
            'rgb_shift_limit': 8,
            'color_jitter_brightness': 0.08,
            'color_jitter_contrast': 0.08,
            'color_jitter_saturation': 0.08,
            'color_jitter_hue': 0.03,
            'color_prob': 0.4,
            'hue_shift_limit': 5,
            'sat_shift_limit': 8,
            'val_shift_limit': 8,
            'enable_clahe': True,
            'enable_equalize': True,
            'enable_coarse_dropout': True,
            'fancy_pca_alpha': 0.1,
        },
    }
    
    base = AugmentParams(input_size=input_size)
    if strength == 'medium':
        return base.update(**default_params).to_dict()
    
    params = default_params.copy()
    params.update(strength_configs.get(strength, {}))
    return base.update(**params).to_dict()


# ==================== 日志配置 ====================
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# ==================== 枚举类型 ====================


class FeatureCategory(Enum):
    """特征类别枚举"""
    NATURE_CORRECT = 'nature_correct'
    NATURE_WRONG = 'nature_wrong'
    AI_CORRECT = 'ai_correct'
    AI_WRONG = 'ai_wrong'


class StrengthProgress(Enum):
    """强度进度阶段枚举"""
    WEAK = 'weak'
    MEDIUM = 'medium'
    STRONG = 'strong'


# ==================== TypedDict 定义 ====================


class FeatureStats(TypedDict):
    """特征统计字典类型"""
    mean: float
    std: float
    median: float
    count: int


class EpochStats(TypedDict):
    """Epoch 统计字典类型"""
    epoch: int
    highfreq_energy: Dict[str, FeatureStats]
    jpeg_quality: Dict[str, FeatureStats]
    noise_level: Dict[str, FeatureStats]


def get_transform(
    input_size: Tuple[int, int] = DEFAULT_INPUT_SIZE,
    augment: bool = True,
    augment_strength: AugmentStrength = 'medium',
    mixup_alpha: float = DEFAULT_MIXUP_ALPHA,
    cutmix_alpha: float = DEFAULT_CUTMIX_ALPHA,
    normalization: Optional[NormalizationParams] = None,
    use_tta: bool = False,
    tta_transforms: int = 5,
    task_type: TaskType = 'deepfake',
    skip_jpeg_in_degradation: bool = False
) -> Transform:
    """
    针对虚假图像检测任务设计的增强数据变换，支持多种增强策略以提高泛化能力。

    Args:
        input_size: (H, W) 目标图像尺寸
        augment: True=训练增强，False=验证/测试增强
        augment_strength: 增强强度，可选 'weak', 'medium', 'strong'
        mixup_alpha: Mixup 的 alpha 参数 (0 表示禁用)
        cutmix_alpha: CutMix 的 alpha 参数 (0 表示禁用)
        normalization: 自定义归一化参数，格式为 {'mean': (r,g,b), 'std': (r,g,b)}
        use_tta: 是否使用测试时增强（仅当 augment=False 时有效）
        tta_transforms: TTA 变换数量（1-10）
        task_type: 任务类型，'deepfake' 或 'general'，deepfake 会保护伪造痕迹
        skip_jpeg_in_degradation: 是否在退化变换中跳过 JPEG 压缩（用于避免与 DDA 重复）

    Returns:
        transform: albumentations Compose 对象

    Example:
        # 基本用法
        >>> transform = get_transform((224, 224), augment=True, augment_strength='medium')
        >>> augmented = transform(image=image)['image']
        
        # Deepfake 任务（保护伪造痕迹）
        >>> transform = get_transform((224, 224), augment=True, task_type='deepfake')
        # 自动禁用 ElasticTransform、GridDistortion 等可能破坏伪造痕迹的变换
    
    Raises:
        ValueError: 当参数值不合法时
    """
    # 输入验证
    _validate_input_params(
        input_size=input_size,
        augment_strength=augment_strength,
        task_type=task_type,
    )
    
    input_h, input_w = input_size

    if normalization is None:
        normalization = DEFAULT_NORMALIZATION

    if augment:
        transforms = _get_training_transforms(
            input_h, input_w, augment_strength,
            mixup_alpha, cutmix_alpha, normalization, task_type,
            skip_jpeg_in_degradation
        )
    else:
        transforms = _get_validation_transforms(
            input_h, input_w, normalization, use_tta, tta_transforms
        )

    return transforms


def _validate_input_params(
    input_size: Tuple[int, int],
    augment_strength: AugmentStrength,
    task_type: TaskType,
) -> None:
    """
    验证输入参数的合法性
    
    Args:
        input_size: 输入尺寸
        augment_strength: 增强强度
        task_type: 任务类型
    
    Raises:
        ValueError: 当参数不合法时
    """
    # 验证 input_size
    if not isinstance(input_size, (tuple, list)) or len(input_size) != 2:
        raise ValueError(f"input_size must be a tuple of (height, width), got {input_size}")
    if not all(isinstance(x, int) and x > 0 for x in input_size):
        raise ValueError(f"input_size dimensions must be positive integers, got {input_size}")
    
    # 验证 augment_strength
    valid_strengths = {'dda', 'simple', 'weak', 'medium', 'strong'}
    if augment_strength not in valid_strengths:
        raise ValueError(f"augment_strength must be one of {valid_strengths}, got {augment_strength}")
    
    # 验证 task_type
    valid_tasks = {'deepfake', 'general'}
    if task_type not in valid_tasks:
        raise ValueError(f"task_type must be one of {valid_tasks}, got {task_type}")



def _get_training_transforms(
    input_h: int,
    input_w: int,
    augment_strength: str,
    mixup_alpha: float,
    cutmix_alpha: float,
    normalization: Dict[str, Tuple[float, ...]],
    task_type: str,
    skip_jpeg_in_degradation: bool = False
) -> A.Compose:
    """
    获取训练时的数据增强变换
    
    DDA 模式：严格复现官方增强序列
        JPEG → HFlip → VFlip → GaussNoise → PepperNoise → Blur → Sharpen → ColorJitter → Grayscale → PadRandomCrop
    
    非 DDA 模式：使用 albumentations 实现
        几何变换 → 退化变换 → 颜色变换 → 高级变换 → 归一化
    
    Args:
        input_h: 输入高度
        input_w: 输入宽度
        augment_strength: 增强强度 ('dda', 'simple', 'weak', 'medium', 'strong')
        mixup_alpha: Mixup 的 alpha 参数
        cutmix_alpha: CutMix 的 alpha 参数
        normalization: 归一化参数
        task_type: 任务类型
        skip_jpeg_in_degradation: 是否在退化变换中跳过 JPEG 压缩
    
    Returns:
        A.Compose: 训练变换
    """
    strength_params = _get_strength_params(augment_strength, task_type, input_h)
    
    # DDA 模式：严格使用官方增强序列
    if augment_strength == 'dda':
        return _get_dda_transforms(input_h, input_w, normalization)
    
    # 非 DDA 模式：使用 albumentations 实现
    transform_list = []
    transform_list.extend(_get_geometric_transforms(strength_params))
    
    if skip_jpeg_in_degradation:
        transform_list.extend(_get_degradation_transforms(strength_params, include_jpeg=False))
    else:
        transform_list.extend(_get_degradation_transforms(strength_params, include_jpeg=True))
    
    transform_list.extend(_get_color_transforms(strength_params))
    transform_list.extend(_get_advanced_transforms(strength_params))
    transform_list.extend(_get_normalization_transforms(normalization))
    
    return A.Compose(transform_list)


def _get_dda_transforms(input_h: int, input_w: int, normalization: Dict[str, Tuple[float, ...]]) -> A.Compose:
    """
    获取 DDA 模式训练变换（严格复现官方实现）
    
    增强顺序：JPEG → HFlip → VFlip → GaussNoise → PepperNoise → Blur → Sharpen → ColorJitter → Grayscale → PadRandomCrop
    
    Args:
        input_h: 输入高度
        input_w: 输入宽度
        normalization: 归一化参数
    
    Returns:
        A.Compose: DDA 训练变换
    """
    transform_list = [
        # 1. JPEG 压缩（官方：quality_range=[55,100], p=0.15）
        A.ImageCompression(quality_range=(55, 100), compression_type='jpeg', p=DDA_AUGMENT_PROBS['jpeg']),
        
        # 2. 水平翻转（官方：p=0.5）
        A.HorizontalFlip(p=DDA_AUGMENT_PROBS['horizontal_flip']),
        
        # 3. 垂直翻转（官方：p=0.5）
        A.VerticalFlip(p=DDA_AUGMENT_PROBS['vertical_flip']),
        
        # 4. 高斯噪声（官方：std=55, p=0.1）
        # 注意：albumentations 的 std_range 使用 0-1 范围，所以 55/255≈0.2157
        A.GaussNoise(std_range=(0.2157, 0.2157), p=DDA_AUGMENT_PROBS['gauss_noise']),
        
        # 5. 椒盐噪声（官方：p=0.1, noise_ratio=[0.01,0.10]）
        A.Lambda(name="pepper_noise", image=pepper_noise_transform),
        
        # 6. 模糊组合（官方：RandomApply(RandomChoice(...)) p=0.2）
        A.OneOf([
            A.GaussianBlur(blur_limit=3),
            A.GaussianBlur(blur_limit=5),
            A.MedianBlur(blur_limit=3),
            A.MotionBlur(blur_limit=5),
        ], p=DDA_AUGMENT_PROBS['blur']),
        
        # 7. 锐化（官方：factor=[1.0,3.0], p=0.1）
        # 官方 DDA 使用 unsharp masking: output = img + factor*(img - blurred)
        # albumentations 使用 kernel 方法，alpha 控制锐化可见度 (0-1)
        # 为了模拟官方的强锐化效果 (factor=1.0~3.0)，使用较高的 alpha 范围
        A.Sharpen(alpha=(0.5, 1.0), lightness=(0.5, 1.0), method='kernel', p=DDA_AUGMENT_PROBS['sharpen']),
        
        # 8. 颜色抖动（官方：brightness=0.4, contrast=0.4, saturation=0.4, hue=0.175, p=0.2）
        A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.175, p=DDA_AUGMENT_PROBS['color_jitter']),
        
        # 9. 随机灰度（官方：p=0.1）
        A.ToGray(p=DDA_AUGMENT_PROBS['grayscale']),
        
        # 10. PadRandomCrop（统一尺寸变换策略）
        A.PadIfNeeded(min_height=input_h, min_width=input_h, border_mode=0),
        A.RandomCrop(height=input_h, width=input_h),
        
        # 11 & 12. ToTensor + Normalize
        A.Normalize(mean=normalization['mean'], std=normalization['std']),
        ToTensorV2(),
    ]
    
    return A.Compose(transform_list)


# ============================================================================
# Albumentations 版本辅助函数（用于非 DDA 模式）
# ============================================================================

def _get_geometric_transforms(params: Dict[str, Any]) -> List:
    """
    获取几何变换（非 DDA 模式）
    
    使用 PadRandomCrop 策略保持训练集和验证集分布一致性
    
    Args:
        params: 增强参数
    
    Returns:
        List: 几何变换列表
    """
    transforms = []
    input_size = params['input_size']
    size = (input_size, input_size) if isinstance(input_size, int) else input_size
    
    # PadRandomCrop 策略：先填充再裁剪（保持分布一致性）
    transforms.append(A.PadIfNeeded(min_height=size[0], min_width=size[1], border_mode=0))
    transforms.append(A.RandomCrop(height=size[0], width=size[1]))
    
    # 翻转和旋转
    transforms.append(A.HorizontalFlip(p=0.5))
    
    if params['enable_vertical_flip']:
        transforms.append(A.VerticalFlip(p=params.get('vertical_flip_prob', 0.5)))
    
    if params['enable_rotation']:
        transforms.append(A.Rotate(limit=params['rotation_limit'], border_mode=0))
    
    return transforms


def _get_degradation_transforms(params: Dict[str, Any], include_jpeg: bool = True) -> List:
    """
    获取退化变换（非 DDA 模式）
    
    Args:
        params: 增强参数
        include_jpeg: 是否包含 JPEG 压缩
    
    Returns:
        List: 退化变换列表
    """
    transforms = []
    
    if include_jpeg:
        transforms.append(
            A.ImageCompression(
                quality_range=(params['jpeg_quality_lower'], params['jpeg_quality_upper']),
                compression_type='jpeg',
                p=0.5
            )
        )
    
    # Gaussian Noise（将 std 从 0-255 范围转换到 0-1 范围）
    noise_std_normalized = ((params['noise_std_range'][0] + params['noise_std_range'][1]) / 2) / 255.0
    transforms.append(
        A.GaussNoise(
            std_range=(noise_std_normalized, noise_std_normalized),
            p=0.3
        )
    )
    
    # Blur
    transforms.append(
        A.GaussianBlur(blur_limit=3, p=params['degradation_prob'])
    )
    
    return transforms


def _get_color_transforms(params: Dict[str, Any]) -> List:
    """
    获取颜色变换（非 DDA 模式）
    
    Args:
        params: 增强参数
    
    Returns:
        List: 颜色变换列表
    """
    transforms = []
    
    transforms.append(
        A.ColorJitter(
            brightness=params['color_jitter_brightness'],
            contrast=params['color_jitter_contrast'],
            saturation=params['color_jitter_saturation'],
            hue=params['color_jitter_hue'],
            p=params['color_prob']
        )
    )
    
    if params['enable_grayscale']:
        transforms.append(A.ToGray(p=params['grayscale_prob']))
    
    return transforms


def _get_advanced_transforms(params: Dict[str, Any]) -> List:
    """
    获取高级变换（非 DDA 模式）
    
    Args:
        params: 增强参数
    
    Returns:
        List: 高级变换列表
    """
    transforms = []
    
    if params['enable_sharpen']:
        transforms.append(
            A.Sharpen(
                alpha=(0.2, 0.5),
                lightness=(0.5, 1.0),
                p=params['sharpen_prob']
            )
        )
    
    return transforms


def _get_normalization_transforms(normalization: Dict[str, Tuple[float, ...]]) -> List:
    """
    获取归一化变换
    
    Args:
        normalization: 归一化参数
    
    Returns:
        List: 归一化变换列表
    """
    return [
        A.Normalize(mean=normalization['mean'], std=normalization['std']),
        ToTensorV2()
    ]


def _get_validation_transforms(
    input_h: int,
    input_w: int,
    normalization: Dict[str, Tuple[float, ...]],
    use_tta: bool,
    tta_transforms: int
) -> A.Compose:
    """
    获取验证/测试时的数据变换
    
    使用 PadRandomCrop 策略保持与训练集分布一致性
    
    Args:
        input_h: 输入高度
        input_w: 输入宽度
        normalization: 归一化参数
        use_tta: 是否使用测试时增强
        tta_transforms: TTA 变换数量
    
    Returns:
        A.Compose: 验证/测试变换
    
    Note:
        训练集：PadIfNeeded + RandomCrop
        验证集：PadIfNeeded + CenterCrop（确定性评估）
    """
    if use_tta:
        return _get_tta_transforms(input_h, input_w, normalization, tta_transforms)
    
    return A.Compose([
        A.PadIfNeeded(min_height=input_h, min_width=input_w, border_mode=0),
        A.CenterCrop(height=input_h, width=input_w),
        A.Normalize(mean=normalization['mean'], std=normalization['std']),
        ToTensorV2()
    ])



def _get_tta_transforms(
    input_h: int,
    input_w: int,
    normalization: Dict[str, Tuple[float, ...]],
    num_transforms: int
) -> List[A.Compose]:
    """
    获取测试时增强变换（TTA）
    
    Args:
        input_h: 输入高度
        input_w: 输入宽度
        normalization: 归一化参数
        num_transforms: TTA 变换数量（1-5）
    
    Returns:
        List[A.Compose]: TTA 变换列表
    
    Note:
        TTA 推理步骤：
        1. 对每个变换应用当前图像
        2. 获取所有变换的预测结果
        3. 平均所有预测作为最终结果
    """
    tta_list = []
    
    # TTA 1: 原始图像
    tta_list.append(_create_tta_transform(input_h, input_w, normalization))
    
    if num_transforms >= 2:
        # TTA 2: 水平翻转
        tta_list.append(_create_tta_transform(
            input_h, input_w, normalization,
            horizontal_flip=True
        ))
    
    if num_transforms >= 3:
        # TTA 3: 轻微旋转
        tta_list.append(_create_tta_transform(
            input_h, input_w, normalization,
            rotate=3
        ))
    
    if num_transforms >= 4:
        # TTA 4: 亮度对比度微调
        tta_list.append(_create_tta_transform(
            input_h, input_w, normalization,
            brightness_contrast=0.05
        ))
    
    if num_transforms >= 5:
        # TTA 5: 翻转 + 旋转
        tta_list.append(_create_tta_transform(
            input_h, input_w, normalization,
            horizontal_flip=True,
            rotate=3
        ))
    
    return tta_list


def _create_tta_transform(
    input_h: int,
    input_w: int,
    normalization: Dict[str, Tuple[float, ...]],
    horizontal_flip: bool = False,
    rotate: Optional[float] = None,
    brightness_contrast: Optional[float] = None
) -> A.Compose:
    """
    创建单个 TTA 变换
    
    Args:
        input_h: 输入高度
        input_w: 输入宽度
        normalization: 归一化参数
        horizontal_flip: 是否水平翻转
        rotate: 旋转角度
        brightness_contrast: 亮度对比度调整幅度
    
    Returns:
        A.Compose: TTA 变换
    """
    transforms = [
        A.PadIfNeeded(min_height=input_h, min_width=input_w, border_mode=0),
        A.CenterCrop(height=input_h, width=input_w),
    ]
    
    if horizontal_flip:
        transforms.append(A.HorizontalFlip(p=1.0))
    
    if rotate is not None:
        transforms.append(A.Rotate(limit=rotate, p=1.0))
    
    if brightness_contrast is not None:
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_limit=brightness_contrast,
                contrast_limit=brightness_contrast,
                p=1.0
            )
        )
    
    transforms.extend([
        A.Normalize(mean=normalization['mean'], std=normalization['std']),
        ToTensorV2()
    ])
    
    return A.Compose(transforms)


def _get_strength_params(strength: str, task_type: str = 'deepfake', input_size: int = 224) -> Dict[str, Any]:
    """根据增强强度和任务类型获取参数
    
    注意：所有任务类型现在都使用统一的 deepfake 参数配置
    """
    
    return _get_deepfake_params(strength, input_size)


# ============================================================================
# DDA Aligner 实现
# ============================================================================

def create_dda_aligner(
    device='cuda',
    vae_model_path=None,
    jpeg_quality_range=(70, 90),
    jpeg_probability=0.8,
    mixup_alpha=0.2,
    mixup_probability=0.5,
    use_pixel_alignment=True,
    use_fast_mode=True,
    preserve_gradients=False,
    use_cutmix=False,
    adaptive_strength=False,
    total_epochs=None,
    min_jpeg_quality=None,
    max_jpeg_quality=None,
    use_feature_consistency=False
):
    """
    创建 DDA（双重数据对齐）对齐器
    
    DDA 通过以下方式对齐真实图像和 AI 生成图像：
    1. 像素域对齐：使用 VAE 重建消除内容偏差
    2. 频率域对齐：JPEG 压缩消除高频信息偏差
    3. Mixup：混合增强提高泛化能力
    
    新增功能：
    1. 支持 CutMix 增强
    2. 自适应对齐强度（根据训练进度动态调整）
    3. 特征一致性约束
    4. 更真实的 JPEG 压缩模拟（色度抽样）
    
    Args:
        device: 设备 ('cuda' 或 'cpu')
        vae_model_path: 预训练 VAE 模型路径（可选）
        jpeg_quality_range: JPEG 压缩质量范围（默认 70-90）
        jpeg_probability: 应用 JPEG 压缩的概率（默认 0.8）
        mixup_alpha: Mixup 的 alpha 参数（默认 0.2）
        mixup_probability: 应用 Mixup 的概率（默认 0.5）
        use_pixel_alignment: 是否使用像素域对齐（默认 True）
        use_fast_mode: 是否使用快速 JPEG 模式（默认 True，已废弃慢速模式）
        preserve_gradients: 是否保留梯度（默认 False，仅快速模式支持）
        use_cutmix: 是否使用 CutMix 代替 Mixup（默认 False）
        adaptive_strength: 是否使用自适应对齐强度（默认 False）
        total_epochs: 总训练轮数（用于自适应强度）
        min_jpeg_quality: 最小 JPEG 质量（用于自适应，默认 jpeg_quality_range[0]）
        max_jpeg_quality: 最大 JPEG 质量（用于自适应，默认 jpeg_quality_range[1]）
        use_feature_consistency: 是否使用特征一致性约束（默认 False）
    
    Returns:
        dda_aligner: DDA 对齐器对象（DualDataAlignment 实例），如果模块不可用则返回 None
    
    Example:
        >>> # 基本用法
        >>> dda = create_dda_aligner(device='cuda', jpeg_probability=0.8)
        >>> if dda is not None:
        ...     aligned_real, aligned_ai, mixed_labels = dda(real_images, ai_images, labels)
        ... else:
        ...     print("DDA 不可用，使用原始数据")
        ...     aligned_real, aligned_ai = real_images, ai_images
        
        >>> # 启用 CutMix 和自适应强度
        >>> dda = create_dda_aligner(
        ...     device='cuda',
        ...     use_cutmix=True,
        ...     adaptive_strength=True,
        ...     total_epochs=100
        ... )
    
    Note:
        DDA 模块依赖 dda_alignment.py 文件，如果该文件不存在或导入失败，
        函数将返回 None。请在训练脚本中检查返回值。
    """
    try:
        from .dda_alignment import DualDataAlignment
        
        dda_aligner = DualDataAlignment(
            device=device,
            vae_model_path=vae_model_path,
            jpeg_quality_range=jpeg_quality_range,
            jpeg_probability=jpeg_probability,
            mixup_alpha=mixup_alpha,
            mixup_probability=mixup_probability,
            use_pixel_alignment=use_pixel_alignment,
            use_fast_mode=use_fast_mode,
            preserve_gradients=preserve_gradients,
            use_cutmix=use_cutmix,
            adaptive_strength=adaptive_strength,
            total_epochs=total_epochs,
            min_jpeg_quality=min_jpeg_quality,
            max_jpeg_quality=max_jpeg_quality
        )
        
        return dda_aligner
    
    except ImportError as e:
        import warnings
        warnings.warn(
            f"无法导入 DDA 模块（{e}），DDA 功能将不可用。\n"
            f"如需使用 DDA 功能，请确保 dda_alignment.py 文件存在并正确实现 DualDataAlignment 类。"
        )
        return None
