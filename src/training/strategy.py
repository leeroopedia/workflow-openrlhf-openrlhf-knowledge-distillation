"""DeepSpeed training strategy for distributed knowledge distillation.

Provides configuration generation for DeepSpeed ZeRO stages and manages
distributed training setup. Handles optimizer creation, model preparation,
and checkpoint saving.
Based on OpenRLHF's DeepspeedStrategy.
"""

import json
import logging
import os
from typing import Any, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def get_deepspeed_train_config(
    zero_stage: int = 3,
    param_dtype: str = "bf16",
    micro_batch_size: int = 2,
    train_batch_size: int = 256,
    gradient_accumulation_steps: Optional[int] = None,
    adam_offload: bool = False,
    grad_accum_dtype: Optional[str] = None,
    overlap_comm: bool = False,
) -> Dict[str, Any]:
    """Generate a DeepSpeed training configuration.

    Args:
        zero_stage: ZeRO optimization stage (0, 1, 2, or 3).
        param_dtype: Parameter data type ("bf16" or "fp16").
        micro_batch_size: Per-GPU batch size.
        train_batch_size: Global training batch size.
        gradient_accumulation_steps: Number of gradient accumulation steps.
            Computed automatically if None.
        adam_offload: Offload Adam optimizer state to CPU.
        grad_accum_dtype: Data type for gradient accumulation.
        overlap_comm: Enable communication overlap with computation.

    Returns:
        DeepSpeed configuration dictionary.
    """
    if gradient_accumulation_steps is None:
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        gradient_accumulation_steps = max(
            1, train_batch_size // (micro_batch_size * world_size)
        )

    use_bf16 = param_dtype == "bf16"

    config = {
        "train_micro_batch_size_per_gpu": micro_batch_size,
        "train_batch_size": train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "steps_per_print": 10,
        "gradient_clipping": 1.0,
        "zero_optimization": {
            "stage": zero_stage,
            "overlap_comm": overlap_comm,
            "contiguous_gradients": True,
            "reduce_bucket_size": 5e8,
        },
    }

    if use_bf16:
        config["bf16"] = {"enabled": True}
    else:
        config["fp16"] = {"enabled": True, "loss_scale": 0, "loss_scale_window": 500}

    if zero_stage == 3:
        config["zero_optimization"].update({
            "stage3_prefetch_bucket_size": 5e8,
            "stage3_param_persistence_threshold": 1e6,
            "stage3_max_live_parameters": 3e9,
            "stage3_max_reuse_distance": 3e9,
        })

    if adam_offload:
        config["zero_optimization"]["offload_optimizer"] = {
            "device": "cpu",
            "pin_memory": True,
        }

    return config


def get_deepspeed_eval_config(
    zero_stage: int = 3,
    param_dtype: str = "bf16",
    offload: bool = False,
) -> Dict[str, Any]:
    """Generate a DeepSpeed evaluation/inference configuration.

    Used for the teacher model which only needs inference (no optimizer state).

    Args:
        zero_stage: ZeRO stage for parameter sharding.
        param_dtype: Parameter data type.
        offload: Offload parameters to CPU memory.

    Returns:
        DeepSpeed configuration dictionary.
    """
    use_bf16 = param_dtype == "bf16"

    config = {
        "train_micro_batch_size_per_gpu": 1,
        "train_batch_size": 1,
        "steps_per_print": 10,
        "zero_optimization": {
            "stage": zero_stage,
        },
    }

    if use_bf16:
        config["bf16"] = {"enabled": True}
    else:
        config["fp16"] = {"enabled": True}

    if offload and zero_stage == 3:
        config["zero_optimization"]["offload_param"] = {
            "device": "cpu",
            "pin_memory": True,
        }

    return config


class DeepSpeedStrategy:
    """Wrapper for DeepSpeed distributed training.

    Manages the lifecycle of DeepSpeed: configuration, model initialization,
    optimizer creation, and distributed training.

    Args:
        zero_stage: ZeRO optimization stage.
        param_dtype: Model precision ("bf16" or "fp16").
        micro_batch_size: Per-GPU batch size.
        train_batch_size: Global training batch size.
        adam_offload: Offload optimizer to CPU.
        seed: Random seed.
    """

    def __init__(
        self,
        zero_stage: int = 3,
        param_dtype: str = "bf16",
        micro_batch_size: int = 2,
        train_batch_size: int = 256,
        adam_offload: bool = False,
        seed: int = 42,
    ) -> None:
        self.zero_stage = zero_stage
        self.param_dtype = param_dtype
        self.micro_batch_size = micro_batch_size
        self.train_batch_size = train_batch_size
        self.adam_offload = adam_offload
        self.seed = seed

        self.train_config = get_deepspeed_train_config(
            zero_stage=zero_stage,
            param_dtype=param_dtype,
            micro_batch_size=micro_batch_size,
            train_batch_size=train_batch_size,
            adam_offload=adam_offload,
        )
        self.eval_config = get_deepspeed_eval_config(
            zero_stage=zero_stage,
            param_dtype=param_dtype,
        )

    def get_train_ds_config(self) -> Dict[str, Any]:
        """Get the DeepSpeed training configuration."""
        return self.train_config

    def get_eval_ds_config(self, offload: bool = False) -> Dict[str, Any]:
        """Get the DeepSpeed evaluation configuration.

        Args:
            offload: Offload teacher model parameters to CPU.
        """
        return get_deepspeed_eval_config(
            zero_stage=self.zero_stage,
            param_dtype=self.param_dtype,
            offload=offload,
        )

    def setup_distributed(self) -> None:
        """Initialize DeepSpeed distributed backend."""
        import deepspeed

        deepspeed.init_distributed()
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        logger.info(
            f"Distributed training initialized: "
            f"world_size={int(os.environ.get('WORLD_SIZE', 1))}, "
            f"ZeRO stage={self.zero_stage}"
        )

    def prepare(self, model, optimizer, scheduler, ds_config=None):
        """Wrap model with DeepSpeed engine.

        Args:
            model: The model to wrap.
            optimizer: The optimizer.
            scheduler: The learning rate scheduler.
            ds_config: DeepSpeed config (uses self.train_config if None).

        Returns:
            Tuple of (model_engine, optimizer, scheduler).
        """
        import deepspeed

        if ds_config is None:
            ds_config = self.train_config

        model_engine, optimizer, _, scheduler = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            lr_scheduler=scheduler,
            config=ds_config,
        )
        return model_engine, optimizer, scheduler

    @staticmethod
    def save_model(model, tokenizer, output_dir: str) -> None:
        """Save model weights and tokenizer.

        Args:
            model: The trained model to save.
            tokenizer: The tokenizer to save alongside the model.
            output_dir: Directory to save to.
        """
        os.makedirs(output_dir, exist_ok=True)

        # Handle DeepSpeed wrapped models
        if hasattr(model, "module"):
            model_to_save = model.module
        else:
            model_to_save = model

        # Handle Actor wrapper
        if hasattr(model_to_save, "model"):
            model_to_save = model_to_save.model

        model_to_save.save_pretrained(output_dir)
        if tokenizer is not None:
            tokenizer.save_pretrained(output_dir)

        logger.info(f"Model saved to {output_dir}")
