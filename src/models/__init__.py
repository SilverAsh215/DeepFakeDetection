"""
Models module for DeepFake Detection
EKD (Evidence Knowledge Distillation) Framework
"""
from .student.ekd_distill_model import EKDDistillModel
from .student.logits_fusion_baseline import LogitsFusionBaseline

__all__ = [
    'EKDDistillModel',
    'LogitsFusionBaseline',
]
