"""
Teacher Models for EKD Knowledge Distillation
双教师：DinoV3 + SwinV2
"""
from .dino_teacher import DinoTeacher, build_dino_teacher
from .swin_teacher import SwinTeacher, build_swin_teacher

__all__ = [
    'DinoTeacher',
    'build_dino_teacher',
    'SwinTeacher',
    'build_swin_teacher',
]
