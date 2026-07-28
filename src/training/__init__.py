"""
Training module for DeepFake Detection
"""

from src.training.config import TrainingConfig, OptunaConfig
from src.training.ekd_config import EKDDistillationConfig, EKDConfig
from src.training.trainer import Trainer
from src.training.ekd_trainer import EKDDistillationTrainer

__all__ = [
    'TrainingConfig',
    'EKDDistillationConfig',
    'EKDConfig',
    'OptunaConfig',
    'Trainer',
    'EKDDistillationTrainer',
]
