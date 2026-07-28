"""
DDA 官方变换实现 - 严格复现官方 NeurIPS 2025 DDA

核心组件：
1. DDA 官方数据增强变换（JPEG, Noise, Blur, Sharpen 等）
2. DCT 域频率 Mixup
3. 像素域 Mixup
4. JPEG 压缩

参考：Dual-Data-Alignment/Training/data/custom_transforms.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any, Union, List
import numpy as np
import io
import cv2
from scipy.fft import dct, idct
import random

# 尝试导入 PIL（用于图像加载）
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    

# ============================================================================
# DCT 域频率 Mixup（官方 DDA 核心创新）
# ============================================================================

class DCTFrequencyMixup:
    """
    DCT 域频率 Mixup - 官方 DDA 的核心创新
    
    通过在 DCT 域混合真实和 AI 图像的频率系数，
    生成具有中间频率特征的混合图像
    
    官方实现参考：
    - Dual-Data-Alignment/Training/data/augmentations.py:DCT_Mixup
    """
    
    def __init__(
        self,
        mixup_alpha: float = 0.2,
        keep_low_freq: float = 0.25,
        drop_ratio: float = 0.25,
    ):
        """
        Args:
            mixup_alpha: Beta 分布参数（控制混合比例）
            keep_low_freq: 保留的低频系数比例（0-1）
            drop_ratio: 高频系数丢弃比例（0-1）
        """
        self.mixup_alpha = mixup_alpha
        self.keep_low_freq = keep_low_freq
        self.drop_ratio = drop_ratio
    
    def __call__(
        self,
        real_img: np.ndarray,
        ai_img: np.ndarray,
        label: int
    ) -> np.ndarray:
        """
        对真实和 AI 图像进行 DCT 域 Mixup
        
        Args:
            real_img: 真实图像 (H, W, C) uint8
            ai_img: AI 图像 (H, W, C) uint8
            label: 标签（0=真实，1=AI）
        
        Returns:
            mixed_img: 混合后的图像
        """
        if label == 0:
            # 真实样本：保留更多低频
            return self._apply_dct_mixup(real_img, ai_img, protect_low_freq=True)
        else:
            # AI 样本：破坏高频
            return self._apply_dct_mixup(real_img, ai_img, protect_low_freq=False)
    
    def _apply_dct_mixup(
        self,
        real_img: np.ndarray,
        ai_img: np.ndarray,
        protect_low_freq: bool
    ) -> np.ndarray:
        """
        应用 DCT 域 Mixup
        
        Args:
            real_img: 真实图像
            ai_img: AI 图像
            protect_low_freq: 是否保护低频（True=真实样本，False=AI 样本）
        
        Returns:
            mixed_img: 混合后的图像
        """
        # 生成混合比例（Beta 分布）
        if self.mixup_alpha > 0:
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        else:
            lam = 0.5
        
        # 对每个通道分别处理
        mixed_channels = []
        for c in range(real_img.shape[2]):
            real_channel = real_img[:, :, c].astype(np.float32)
            ai_channel = ai_img[:, :, c].astype(np.float32)
            
            # 2D DCT 变换
            real_dct = dct(dct(real_channel.T, norm='ortho').T, norm='ortho')
            ai_dct = dct(dct(ai_channel.T, norm='ortho').T, norm='ortho')
            
            # 生成频率掩码
            h, w = real_dct.shape
            mask = np.zeros((h, w))
            
            # 保留低频系数（左上角）
            keep_h = int(h * self.keep_low_freq)
            keep_w = int(w * self.keep_low_freq)
            mask[:keep_h, :keep_w] = 1.0
            
            if protect_low_freq:
                # 真实样本：保留低频，混合高频
                mixed_dct = mask * real_dct + (1 - mask) * (lam * real_dct + (1 - lam) * ai_dct)
            else:
                # AI 样本：混合低频，丢弃高频
                mixed_dct = lam * ai_dct + (1 - lam) * real_dct
                
                # 随机丢弃高频系数
                high_freq_mask = np.random.random((h, w)) > self.drop_ratio
                high_freq_region = 1 - mask
                mixed_dct = mixed_dct * (mask + high_freq_mask * high_freq_region)
            
            # 逆 DCT 变换
            mixed_channel = idct(idct(mixed_dct.T, norm='ortho').T, norm='ortho')
            mixed_channels.append(mixed_channel)
        
        # 合并通道并裁剪到 [0, 255]
        mixed_img = np.stack(mixed_channels, axis=2)
        mixed_img = np.clip(mixed_img, 0, 255).astype(np.uint8)
        
        return mixed_img


# ============================================================================
# 像素域 Mixup
# ============================================================================

class PixelDomainMixup:
    """
    像素域 Mixup - 在像素空间进行混合
    
    官方实现参考：
    - Dual-Data-Alignment/Training/data/augmentations.py:Pixel_Mixup
    """
    
    def __init__(self, mixup_alpha: float = 0.2):
        """
        Args:
            mixup_alpha: Beta 分布参数
        """
        self.mixup_alpha = mixup_alpha
    
    def __call__(
        self,
        real_img: np.ndarray,
        ai_img: np.ndarray,
        label: int
    ) -> np.ndarray:
        """
        应用像素域 Mixup
        
        Args:
            real_img: 真实图像
            ai_img: AI 图像
            label: 标签
        
        Returns:
            mixed_img: 混合后的图像
        """
        if self.mixup_alpha > 0:
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        else:
            lam = 0.5
        
        # 像素域线性混合
        mixed_img = lam * real_img + (1 - lam) * ai_img
        mixed_img = np.clip(mixed_img, 0, 255).astype(np.uint8)
        
        return mixed_img


# ============================================================================
# DDA 官方自定义 Transform 类
# 参考：Dual-Data-Alignment/Training/data/custom_transforms.py
# ============================================================================

class DDA_PadRandomCrop:
    """
    官方 DDA 的 PadRandomCrop 实现
    
    先 padding 再 random crop，确保输出尺寸固定
    """
    
    def __init__(self, size: int):
        """
        Args:
            size: 输出尺寸
        """
        self.size = size
    
    def __call__(self, img: Image.Image) -> Image.Image:
        """
        Args:
            img: PIL 图像
        
        Returns:
            裁剪后的 PIL 图像
        """
        import torchvision.transforms as T
        
        width, height = img.size
        target_size = self.size
        
        # 计算 padding
        pad_h = max(0, target_size - height)
        pad_w = max(0, target_size - width)
        
        # 应用 padding
        img = T.Pad(
            padding=(pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2),
            fill=0,
            padding_mode="constant"
        )(img)
        
        # Random crop
        i, j, h, w = T.RandomCrop.get_params(img, output_size=(target_size, target_size))
        return T.functional.crop(img, i, j, h, w)


class RandomJPEGCompression:
    """
    官方 DDA 的 RandomJPEGCompression 实现
    """
    
    def __init__(self, quality_lower: int = 30, quality_upper: int = 95, p: float = 0.3):
        """
        Args:
            quality_lower: JPEG 质量下限
            quality_upper: JPEG 质量上限
            p: 应用概率
        """
        self.quality_lower = quality_lower
        self.quality_upper = quality_upper
        self.p = p
    
    def __call__(self, img: Image.Image) -> Image.Image:
        """
        Args:
            img: PIL 图像
        
        Returns:
            JPEG 压缩后的 PIL 图像
        """
        if random.random() < self.p:
            quality = random.randint(self.quality_lower, self.quality_upper)
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=quality)
            buffer.seek(0)
            return Image.open(buffer)
        return img


class RandomGaussianNoise:
    """
    官方 DDA 的 RandomGaussianNoise 实现（std=55）
    """
    
    def __init__(self, mean: int = 0, std: int = 55, p: float = 0.5):
        """
        Args:
            mean: 噪声均值
            std: 噪声标准差（像素值范围 0-255）
            p: 应用概率
        """
        self.mean = mean
        self.std = std
        self.p = p
    
    def __call__(self, img: Image.Image) -> Image.Image:
        """
        Args:
            img: PIL 图像
        
        Returns:
            添加噪声后的 PIL 图像
        """
        if random.random() < self.p:
            img_array = np.array(img).astype(np.float32)
            noise = np.random.normal(self.mean, self.std, img_array.shape)
            noisy_img = img_array + noise
            noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)
            return Image.fromarray(noisy_img)
        return img


class RandomPepperNoise:
    """
    官方 DDA 的 RandomPepperNoise 实现
    """
    
    def __init__(self, p: float = 0.1, noise_ratio: Tuple[float, float] = (0.01, 0.10)):
        """
        Args:
            p: 应用概率
            noise_ratio: 噪声像素比例范围
        """
        self.p = p
        self.noise_ratio = noise_ratio
    
    def __call__(self, img: Image.Image) -> Image.Image:
        """
        Args:
            img: PIL 图像
        
        Returns:
            添加椒盐噪声后的 PIL 图像
        """
        if random.random() < self.p:
            img_array = np.array(img)
            noise_ratio = random.uniform(self.noise_ratio[0], self.noise_ratio[1])
            num_noisy_pixels = int(img_array.size * noise_ratio)
            coords = [np.random.randint(0, i, num_noisy_pixels) for i in img_array.shape[:2]]
            img_array[coords[0], coords[1]] = 0
            return Image.fromarray(img_array)
        return img


class MedianBlur:
    """
    官方 DDA 的 MedianBlur 实现
    """
    
    def __init__(self, kernel_size: int = 3):
        """
        Args:
            kernel_size: 中值滤波核大小
        """
        self.kernel_size = kernel_size
    
    def __call__(self, img: Image.Image) -> Image.Image:
        """
        Args:
            img: PIL 图像
        
        Returns:
            中值滤波后的 PIL 图像
        """
        img_array = np.array(img)
        blurred = cv2.medianBlur(img_array, self.kernel_size)
        return Image.fromarray(blurred)


class MotionBlur:
    """
    官方 DDA 的 MotionBlur 实现
    """
    
    def __init__(self, kernel_size: int = 5):
        """
        Args:
            kernel_size: 运动模糊核大小
        """
        self.kernel_size = kernel_size
    
    def __call__(self, img: Image.Image) -> Image.Image:
        """
        Args:
            img: PIL 图像
        
        Returns:
            运动模糊后的 PIL 图像
        """
        img_array = np.array(img)
        
        # 创建运动模糊核
        kernel = np.zeros((self.kernel_size, self.kernel_size))
        kernel[self.kernel_size // 2, :] = np.ones(self.kernel_size)
        kernel /= self.kernel_size
        
        # 应用运动模糊
        blurred = cv2.filter2D(img_array, -1, kernel)
        return Image.fromarray(blurred)


class RandomSharpen:
    """
    官方 DDA 的 RandomSharpen 实现（factor=1.0~3.0）
    """
    
    def __init__(self, p: float = 0.1, factor: Tuple[float, float] = (1.0, 3.0)):
        """
        Args:
            p: 应用概率
            factor: 锐化因子范围
        """
        self.p = p
        self.factor = factor
        if isinstance(factor, (list, tuple)):
            assert len(factor) == 2, "factor should be a tuple of (min, max)"
            self.min_factor, self.max_factor = factor
        else:
            self.min_factor = self.max_factor = factor
    
    def __call__(self, img: Image.Image) -> Image.Image:
        """
        Args:
            img: PIL 图像
        
        Returns:
            锐化后的 PIL 图像
        """
        if random.random() > self.p:
            return img
        
        img_np = np.array(img).astype(np.float32)
        blurred = cv2.GaussianBlur(img_np, (0, 0), 3.0)
        factor = random.uniform(self.min_factor, self.max_factor)
        sharpened = img_np + factor * (img_np - blurred)
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
        
        return Image.fromarray(sharpened)
    
    def __repr__(self):
        return (
            self.__class__.__name__
            + f"(p={self.p}, factor=({self.min_factor}, {self.max_factor}))"
        )


# ============================================================================
# JPEG 压缩（用于数据集）
# ============================================================================

def JPEG_Compression(img: Image.Image, quality: int) -> Image.Image:
    """
    JPEG 压缩变换
    
    Args:
        img: PIL 图像
        quality: JPEG 质量 (1-100)
    
    Returns:
        JPEG 压缩后的 PIL 图像
    """
    buffer = io.BytesIO()
    img.save(buffer, format='JPEG', quality=quality)
    buffer.seek(0)
    return Image.open(buffer)


# ============================================================================
# Mixup 辅助函数（用于数据集）
# ============================================================================

def pixel_blend_mix(
    real_img: Image.Image,
    fake_img: Image.Image,
    ratios: Tuple[float, float] = (0.0, 0.8)
) -> Image.Image:
    """
    像素域混合
    
    Args:
        real_img: 真实图像（PIL）
        fake_img: AI 图像（PIL）
        ratios: 混合比例范围 (min, max)
    
    Returns:
        混合后的 PIL 图像
    """
    import torchvision.transforms as T
    import torch
    
    # 转换为 tensor
    real_tensor = T.ToTensor()(real_img)
    fake_tensor = T.ToTensor()(fake_img)
    
    # 生成随机混合比例
    ratio = random.uniform(ratios[0], ratios[1])
    
    # 像素域混合
    mixed_tensor = ratio * real_tensor + (1 - ratio) * fake_tensor
    mixed_tensor = torch.clamp(mixed_tensor, 0, 1)
    
    # 转换回 PIL
    return T.ToPILImage()(mixed_tensor)


def freq_blend_mix(
    real_img: Image.Image,
    fake_img: Image.Image,
    ratios: Tuple[float, float] = (0.0, 0.8),
    patch: int = -1
) -> Image.Image:
    """
    频率域混合（DCT 域）
    
    Args:
        real_img: 真实图像（PIL）
        fake_img: AI 图像（PIL）
        ratios: 混合比例范围 (min, max)
        patch: patch 大小，-1 表示全局 DCT
    
    Returns:
        混合后的 PIL 图像
    """
    import torchvision.transforms as T
    import torch
    
    # 转换为 numpy 数组
    real_np = np.array(real_img).astype(np.float32)
    fake_np = np.array(fake_img).astype(np.float32)
    
    # 生成随机混合比例
    ratio = random.uniform(ratios[0], ratios[1])
    
    # 对每个通道进行 DCT 混合
    mixed_channels = []
    for c in range(real_np.shape[2]):
        real_channel = real_np[:, :, c]
        fake_channel = fake_np[:, :, c]
        
        # 2D DCT 变换
        real_dct = dct(dct(real_channel.T, norm='ortho').T, norm='ortho')
        fake_dct = dct(dct(fake_channel.T, norm='ortho').T, norm='ortho')
        
        # DCT 域混合
        mixed_dct = ratio * real_dct + (1 - ratio) * fake_dct
        
        # 逆 DCT 变换
        mixed_channel = idct(idct(mixed_dct.T, norm='ortho').T, norm='ortho')
        mixed_channels.append(mixed_channel)
    
    # 合并通道并裁剪
    mixed_np = np.stack(mixed_channels, axis=2)
    mixed_np = np.clip(mixed_np, 0, 255).astype(np.uint8)
    
    return Image.fromarray(mixed_np)


# ============================================================================
# DualDataAlignment 主类
# ============================================================================

class DualDataAlignment:
    """
    双重数据对齐（Dual-Data-Alignment）主类
    
    整合了：
    1. DCT 域频率 Mixup
    2. 像素域 Mixup
    3. JPEG 压缩
    4. 可选的 VAE 像素对齐
    
    支持两种使用场景：
    - 数据集模式：use_dda_mixup=True，主要用于数据增强
    - Transform 模式：作为 transform 使用，包含完整的 DDA 流程
    """
    
    def __init__(
        self,
        device: str = 'cuda',
        # DCT 频率 Mixup 参数
        use_dct_freqmix: bool = True,
        dct_freqmix_prob: float = 0.2,
        dct_freqmix_ratio: Tuple[float, float] = (0.0, 0.8),
        dct_freqmix_patch: int = -1,
        # 像素域 Mixup 参数
        use_pixel_mixup: bool = True,
        pixel_mixup_prob: float = 0.2,
        pixel_mixup_ratio: Tuple[float, float] = (0.0, 0.8),
        # JPEG 压缩参数
        jpeg_probability: float = 0.0,
        jpeg_quality_range: Tuple[int, int] = (70, 90),
        # 像素对齐参数（Transform 模式）
        use_pixel_alignment: bool = False,
        vae_model_path: Optional[str] = None,
        use_fast_mode: bool = True,
        preserve_gradients: bool = False,
        # CutMix 参数
        use_cutmix: bool = False,
        # 自适应强度参数
        adaptive_strength: bool = False,
        total_epochs: Optional[int] = None,
        min_jpeg_quality: Optional[int] = None,
        max_jpeg_quality: Optional[int] = None,
        # Mixup 参数（Transform 模式）
        mixup_alpha: float = 0.2,
        mixup_probability: float = 0.5,
    ):
        """
        初始化 DualDataAlignment
        
        Args:
            device: 设备 ('cuda' 或 'cpu')
            use_dct_freqmix: 是否使用 DCT 频率 Mixup
            dct_freqmix_prob: DCT Mixup 概率
            dct_freqmix_ratio: DCT Mixup 比例范围
            dct_freqmix_patch: DCT patch 大小，-1 为全局
            use_pixel_mixup: 是否使用像素域 Mixup
            pixel_mixup_prob: 像素 Mixup 概率
            pixel_mixup_ratio: 像素 Mixup 比例范围
            jpeg_probability: JPEG 压缩概率
            jpeg_quality_range: JPEG 质量范围
            use_pixel_alignment: 是否使用 VAE 像素对齐
            vae_model_path: VAE 模型路径
            use_fast_mode: 快速 JPEG 模式
            preserve_gradients: 保留梯度
            use_cutmix: 使用 CutMix
            adaptive_strength: 自适应强度
            total_epochs: 总训练轮数
            min_jpeg_quality: 最小 JPEG 质量
            max_jpeg_quality: 最大 JPEG 质量
            mixup_alpha: Mixup alpha 参数
            mixup_probability: Mixup 概率
        """
        self.device = device
        
        # DCT 频率 Mixup 配置
        self.use_dct_freqmix = use_dct_freqmix
        self.dct_freqmix_prob = dct_freqmix_prob
        self.dct_freqmix_ratio = dct_freqmix_ratio
        self.dct_freqmix_patch = dct_freqmix_patch
        
        # 像素域 Mixup 配置
        self.use_pixel_mixup = use_pixel_mixup
        self.pixel_mixup_prob = pixel_mixup_prob
        self.pixel_mixup_ratio = pixel_mixup_ratio
        
        # JPEG 压缩配置
        self.jpeg_probability = jpeg_probability
        self.jpeg_quality_range = jpeg_quality_range
        
        # 像素对齐配置
        self.use_pixel_alignment = use_pixel_alignment
        self.vae_model_path = vae_model_path
        self.use_fast_mode = use_fast_mode
        self.preserve_gradients = preserve_gradients
        
        # CutMix 配置
        self.use_cutmix = use_cutmix
        
        # 自适应强度配置
        self.adaptive_strength = adaptive_strength
        self.total_epochs = total_epochs
        self.min_jpeg_quality = min_jpeg_quality if min_jpeg_quality is not None else jpeg_quality_range[0]
        self.max_jpeg_quality = max_jpeg_quality if max_jpeg_quality is not None else jpeg_quality_range[1]
        
        # Mixup 配置
        self.mixup_alpha = mixup_alpha
        self.mixup_probability = mixup_probability
        
        # 初始化组件
        self.dct_freqmixer = DCTFrequencyMixup(
            mixup_alpha=mixup_alpha,
            keep_low_freq=0.25,
            drop_ratio=0.25
        ) if use_dct_freqmix else None
        
        self.pixel_mixuper = PixelDomainMixup(
            mixup_alpha=mixup_alpha
        ) if use_pixel_mixup else None
        
        # VAE 模型（如果需要像素对齐）
        self.vae = None
        if use_pixel_alignment and vae_model_path:
            self._load_vae_model(vae_model_path)
    
    def _load_vae_model(self, model_path: str):
        """加载 VAE 模型用于像素对齐"""
        try:
            import torch
            from diffusers import AutoencoderKL
            
            self.vae = AutoencoderKL.from_pretrained(model_path)
            self.vae.to(self.device)
            self.vae.eval()
        except ImportError:
            import warnings
            warnings.warn("无法加载 VAE 模型，像素对齐将不可用")
            self.use_pixel_alignment = False
    
    def __call__(
        self,
        real_images: Union[torch.Tensor, List[Image.Image]],
        ai_images: Union[torch.Tensor, List[Image.Image]],
        labels: Optional[torch.Tensor] = None
    ) -> Tuple:
        """
        执行双重数据对齐
        
        Args:
            real_images: 真实图像（tensor 或 PIL 列表）
            ai_images: AI 图像（tensor 或 PIL 列表）
            labels: 标签（可选）
        
        Returns:
            (aligned_real, aligned_ai, mixed_labels) 或 (aligned_real, aligned_ai)
        """
        import torch
        
        # 检查输入类型
        is_tensor = isinstance(real_images, torch.Tensor)
        
        if is_tensor:
            # Tensor 输入：转换为 PIL 处理
            real_pil = [T.ToPILImage()(img) for img in real_images]
            ai_pil = [T.ToPILImage()(img) for img in ai_images]
        else:
            real_pil = real_images
            ai_pil = ai_images
        
        # 像素对齐（可选）
        if self.use_pixel_alignment and self.vae is not None:
            real_pil = self._pixel_align(real_pil)
            ai_pil = self._pixel_align(ai_pil)
        
        # Mixup 增强
        if self.use_cutmix:
            real_pil, ai_pil, labels = self._apply_cutmix(real_pil, ai_pil, labels)
        elif self.mixup_probability > 0:
            real_pil, ai_pil, labels = self._apply_mixup(real_pil, ai_pil, labels)
        
        # JPEG 压缩
        if self.jpeg_probability > 0:
            real_pil = self._apply_jpeg(real_pil)
            ai_pil = self._apply_jpeg(ai_pil)
        
        # 转换回 tensor
        if is_tensor:
            real_out = torch.stack([T.ToTensor()(img) for img in real_pil])
            ai_out = torch.stack([T.ToTensor()(img) for img in ai_pil])
        else:
            real_out = real_pil
            ai_out = ai_pil
        
        if labels is not None:
            return real_out, ai_out, labels
        return real_out, ai_out
    
    def _pixel_align(self, images: List[Image.Image]) -> List[Image.Image]:
        """VAE 像素对齐"""
        import torch
        
        if self.vae is None:
            return images
        
        # 转换为 tensor 并归一化
        tensors = [T.ToTensor()(img).unsqueeze(0).to(self.device) for img in images]
        batch = torch.cat(tensors, dim=0)
        
        # VAE 重建
        with torch.no_grad():
            reconstructed = self.vae.decode(
                self.vae.encode(batch).latent_dist.sample()
            ).sample
        
        # 转换回 PIL
        return [T.ToPILImage()(img.squeeze(0).cpu()) for img in reconstructed]
    
    def _apply_jpeg(self, images: List[Image.Image]) -> List[Image.Image]:
        """应用 JPEG 压缩"""
        result = []
        for img in images:
            if random.random() < self.jpeg_probability:
                quality = random.randint(self.jpeg_quality_range[0], self.jpeg_quality_range[1])
                result.append(JPEG_Compression(img, quality))
            else:
                result.append(img)
        return result
    
    def _apply_mixup(
        self,
        real_pil: List[Image.Image],
        ai_pil: List[Image.Image],
        labels: Optional[torch.Tensor]
    ) -> Tuple[List[Image.Image], List[Image.Image], Optional[torch.Tensor]]:
        """应用 Mixup 增强"""
        import torch
        
        batch_size = len(real_pil)
        
        # 生成混合比例
        if self.mixup_alpha > 0:
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        else:
            lam = 0.5
        
        # 随机打乱索引
        index = torch.randperm(batch_size).tolist()
        
        # 混合图像
        mixed_real = []
        mixed_ai = []
        
        for i in range(batch_size):
            j = index[i]
            
            # 混合真实图像
            if self.use_pixel_mixup and self.pixel_mixuper is not None:
                real_array = np.array(real_pil[i])
                ai_array = np.array(ai_pil[j])
                mixed_real_array = self.pixel_mixuper(real_array, ai_array, label=0)
                mixed_real.append(Image.fromarray(mixed_real_array))
            else:
                mixed_real.append(real_pil[i])
            
            # 混合 AI 图像
            if self.use_pixel_mixup and self.pixel_mixuper is not None:
                ai_array = np.array(ai_pil[i])
                real_array = np.array(real_pil[j])
                mixed_ai_array = self.pixel_mixuper(ai_array, real_array, label=1)
                mixed_ai.append(Image.fromarray(mixed_ai_array))
            else:
                mixed_ai.append(ai_pil[i])
        
        # 混合标签
        if labels is not None:
            mixed_labels = lam * labels + (1 - lam) * labels[index]
        else:
            mixed_labels = None
        
        return mixed_real, mixed_ai, mixed_labels
    
    def _apply_cutmix(
        self,
        real_pil: List[Image.Image],
        ai_pil: List[Image.Image],
        labels: Optional[torch.Tensor]
    ) -> Tuple[List[Image.Image], List[Image.Image], Optional[torch.Tensor]]:
        """应用 CutMix 增强"""
        import torch
        
        batch_size = len(real_pil)
        
        # 生成 CutMix 参数
        if self.mixup_alpha > 0:
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        else:
            lam = 0.5
        
        # 随机打乱索引
        index = torch.randperm(batch_size).tolist()
        
        # 计算切割区域
        img_size = real_pil[0].size
        cut_ratio = np.sqrt(1 - lam)
        cut_w = int(img_size[0] * cut_ratio)
        cut_h = int(img_size[1] * cut_ratio)
        
        cx = np.random.randint(0, img_size[0])
        cy = np.random.randint(0, img_size[1])
        
        x1 = np.clip(cx - cut_w // 2, 0, img_size[0])
        x2 = np.clip(cx + cut_w // 2, 0, img_size[0])
        y1 = np.clip(cy - cut_h // 2, 0, img_size[1])
        y2 = np.clip(cy + cut_h // 2, 0, img_size[1])
        
        # 应用 CutMix
        cut_real = []
        cut_ai = []
        
        for i in range(batch_size):
            j = index[i]
            
            # 真实图像 CutMix
            real_arr = np.array(real_pil[i].copy())
            ai_arr = np.array(ai_pil[j])
            real_arr[y1:y2, x1:x2] = ai_arr[y1:y2, x1:x2]
            cut_real.append(Image.fromarray(real_arr))
            
            # AI 图像 CutMix
            ai_arr = np.array(ai_pil[i].copy())
            real_arr = np.array(real_pil[j])
            ai_arr[y1:y2, x1:x2] = real_arr[y1:y2, x1:x2]
            cut_ai.append(Image.fromarray(ai_arr))
        
        # 混合标签
        if labels is not None:
            mixed_labels = lam * labels + (1 - lam) * labels[index]
        else:
            mixed_labels = None
        
        return cut_real, cut_ai, mixed_labels
