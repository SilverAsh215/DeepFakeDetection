"""
DataLoader Utilities

Shared data loading and input-size parsing helpers used by training scripts.
"""

from typing import Tuple, Union

from torch.utils.data import DataLoader

from .dataset import GenImageDataset, MSCOCOAIDataset
from ..training.config import TrainingConfig


def parse_input_size(input_size: Union[tuple, list, str, int, float]) -> Tuple[int, int]:
    """Parse input_size to (height, width) tuple.

    Handles various input formats: tuple, list, comma-separated string,
    single integer (square), or float.
    """
    if isinstance(input_size, tuple):
        return (int(input_size[0]), int(input_size[1]))
    if isinstance(input_size, list):
        return (int(input_size[0]), int(input_size[1]))
    if isinstance(input_size, str) and ',' in input_size:
        h, w = input_size.split(',', 1)
        return (int(h.strip()), int(w.strip()))
    if isinstance(input_size, float):
        return (int(input_size), int(input_size))
    return (int(input_size), int(input_size))


def build_dataloaders(
    config: TrainingConfig,
    device: str = 'cuda'
) -> Tuple[DataLoader, DataLoader]:
    """Build training and validation data loaders.

    Supports MS COCOAI and folder/GenImage dataset types with optional
    DDA Mixup, multi-scale augmentation, JPEG compression, and COCO
    domain adaptation.

    Args:
        config: TrainingConfig instance
        device: Device string for DCT precomputation

    Returns:
        (train_loader, val_loader): DataLoader for training and validation
    """
    input_size = parse_input_size(config.input_size)

    # ---- Data transforms ----
    if config.disable_augmentation:
        from torchvision.transforms import transforms
        train_transforms = transforms.Compose([
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        from .transform import _get_dda_transforms
        size = input_size[0]
        train_transforms = _get_dda_transforms(
            input_h=size, input_w=size,
            normalization={'mean': (0.485, 0.456, 0.406), 'std': (0.229, 0.224, 0.225)}
        )

    from .transform import get_transform
    val_transforms = get_transform(input_size=input_size, augment=False)

    # ---- Build datasets ----
    if config.dataset_type == 'mscocoai':
        train_dataset = MSCOCOAIDataset(
            split='train', transform=train_transforms,
            max_samples=getattr(config, 'max_samples', None),
            resample_per_epoch=getattr(config, 'resample_per_epoch', False))
        val_dataset = MSCOCOAIDataset(split='validation', transform=val_transforms)

    elif config.dataset_type == 'folder':
        train_dataset = GenImageDataset(
            dataset_root=config.dataset_root, split='train', transform=train_transforms,
            num_classes=2, max_samples=config.max_samples,
            resample_per_epoch=config.resample_per_epoch,
            use_dda_mixup=config.use_dda_mixup,
            dda_mixup_config={
                'p_pixelmix': config.dda_pixelmix_prob,
                'r_pixelmix': config.dda_r_pixelmix,
                'r_pixelmix_min': config.dda_r_pixelmix_min,
                'p_freqmix': config.dda_freqmix_prob,
                'r_freqmix': config.dda_r_freqmix,
                'r_freqmix_min': config.dda_r_freqmix_min,
                'device': config.device,
            } if config.use_dda_mixup else None,
            use_multi_scale=config.use_multi_scale,
            multi_scale_down_range=config.multi_scale_down_range,
            multi_scale_up_range=config.multi_scale_up_range,
            use_jpeg_compression=config.use_jpeg_compression,
            jpeg_quality_json=config.jpeg_quality_json if config.use_jpeg_compression else None,
            use_paired_split=config.use_paired_split,
        )
        val_dataset = GenImageDataset(
            dataset_root=config.dataset_root, split='validation', transform=val_transforms,
            num_classes=2, max_samples=None, resample_per_epoch=False,
            use_dda_mixup=False, use_multi_scale=False, use_jpeg_compression=False,
            multi_scale_down_range=config.multi_scale_down_range,
            multi_scale_up_range=config.multi_scale_up_range,
            jpeg_quality_json=config.jpeg_quality_json if config.use_jpeg_compression else None,
            use_paired_split=config.use_paired_split,
        )

        # DCT precomputation (optional GPU acceleration)
        if config.use_dda_mixup and config.dda_gpu_accelerated and config.dda_precompute_dct:
            from ..tools.gpu_dda_mixup import DCTPrecomputeDataset
            train_dataset = DCTPrecomputeDataset(
                train_dataset, device=device,
                batch_size=config.batch_size, num_workers=config.num_workers)

        # COCO domain adaptation
        if config.use_coco_domain_adaptation:
            raise NotImplementedError(
                "COCO domain adaptation is not yet implemented. "
                "Set use_coco_domain_adaptation=False to skip this feature.")

    else:
        raise ValueError(f"Unknown dataset type: {config.dataset_type}")

    # ---- Create DataLoaders ----
    loader_kwargs = {
        'batch_size': config.batch_size,
        'num_workers': config.num_workers,
        'pin_memory': config.pin_memory,
        'persistent_workers': config.persistent_workers if config.num_workers > 0 else False,
        'prefetch_factor': config.prefetch_factor if config.num_workers > 0 else None,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    return train_loader, val_loader
