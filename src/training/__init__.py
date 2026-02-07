"""Training loop and DeepSpeed strategy for knowledge distillation."""

from src.training.kd_trainer import KDTrainer
from src.training.strategy import DeepSpeedStrategy

__all__ = ["KDTrainer", "DeepSpeedStrategy"]
