"""
Student Models for EKD (Evidence Knowledge Distillation)
=========================================================

This module contains student models designed for EKD knowledge distillation from
DinoV3 + SwinV2 dual-teachers.

Models:
-------
1. EKDDistillModel: Full EKD distillation with evidence loss
2. LogitsFusionBaseline: Lightweight dual-encoder fusion baseline (Dino + Swin)
"""

from .ekd_distill_model import EKDDistillModel, build_ekd_distill_model
from .logits_fusion_baseline import LogitsFusionBaseline, build_logits_fusion_baseline

__all__ = [
    'EKDDistillModel',
    'build_ekd_distill_model',
    'LogitsFusionBaseline',
    'build_logits_fusion_baseline',
]
