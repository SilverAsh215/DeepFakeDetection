"""
Model Utilities

Shared model loading and building helpers used across training scripts.
"""

import torch
import torch.nn as nn
import logging
from typing import Callable


def load_teacher_model(
    checkpoint_path: str,
    model_builder: Callable,
    device: torch.device,
    is_dino: bool,
    logger: logging.Logger
) -> nn.Module:
    """Load a teacher model from checkpoint, auto-detecting LoRA configuration.

    Reads the saved TrainingConfig from the checkpoint to determine whether
    LoRA was used during training, and rebuilds the teacher with matching
    configuration before loading weights.

    Args:
        checkpoint_path: Path to the saved .pth checkpoint
        model_builder:   Factory function to construct the model (e.g. build_dino_teacher)
        device:          Target device
        is_dino:         True for DinoTeacher, False for SwinTeacher
        logger:          Logger instance

    Returns:
        Loaded teacher model in eval mode on the target device.
    """
    logger.info(f"Loading teacher model from {checkpoint_path}")

    # 1. Load checkpoint to read config
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # 2. Extract LoRA configuration from saved config
    use_lora = False
    lora_r, lora_alpha, lora_dropout = 8, 16.0, 0.1

    if 'config' in checkpoint:
        train_config = checkpoint['config']
        if hasattr(train_config, '__dict__'):
            use_lora = getattr(train_config, 'use_lora', False)
            lora_r = getattr(train_config, 'lora_r', 8)
            lora_alpha = getattr(train_config, 'lora_alpha', 16.0)
            lora_dropout = getattr(train_config, 'lora_dropout', 0.1)
        else:
            use_lora = train_config.get('use_lora', False)
            lora_r = train_config.get('lora_r', 8)
            lora_alpha = train_config.get('lora_alpha', 16.0)
            lora_dropout = train_config.get('lora_dropout', 0.1)

    # 3. Build model with matching LoRA config
    if is_dino:
        teacher = model_builder(
            pretrained=None,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        logger.info(f"  LoRA: {'Enabled' if use_lora else 'Disabled'}"
                     f"{' (r='+str(lora_r)+', alpha='+str(lora_alpha)+')' if use_lora else ''}")
    else:
        teacher = model_builder(
            pretrained=True,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        logger.info(f"  LoRA: {'Enabled' if use_lora else 'Disabled'}"
                     f"{' (r='+str(lora_r)+', alpha='+str(lora_alpha)+')' if use_lora else ''}")

    # 4. Load weights
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']

        # Handle PEFT/LoRA key prefixes
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('backbone.base_model.model.') and 'lora' not in key:
                new_key = key.replace('backbone.base_model.model.', 'backbone.')
                new_state_dict[new_key] = value
            else:
                new_state_dict[key] = value

        result = teacher.load_state_dict(new_state_dict, strict=False)

        if result.missing_keys or result.unexpected_keys:
            logger.debug(f"  Missing keys ({len(result.missing_keys)}): {result.missing_keys[:5]}...")
            logger.debug(f"  Unexpected keys ({len(result.unexpected_keys)}): {result.unexpected_keys[:5]}...")

        logger.info(f"  Loaded checkpoint: {checkpoint_path}")
    else:
        logger.warning(f"  Checkpoint not found: {checkpoint_path} (using random init)")

    # 5. Finalize
    teacher.to(device)
    teacher.eval()

    total_params = sum(p.numel() for p in teacher.parameters())
    logger.info(f"  Total params: {total_params:,}")

    return teacher
