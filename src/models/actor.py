"""Actor model wrapper for loading and managing causal language models.

Wraps HuggingFace AutoModelForCausalLM with support for LoRA, quantization,
DeepSpeed ZeRO, and mixed precision. Used to load both the student (trainable)
and teacher (frozen) models in knowledge distillation.
Based on OpenRLHF's Actor class.
"""

import logging
from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

logger = logging.getLogger(__name__)


class Actor(nn.Module):
    """Causal language model wrapper for knowledge distillation.

    Loads a pretrained model from HuggingFace Hub or a local path, with support
    for LoRA adaptation, 4-bit quantization, and DeepSpeed integration.

    Args:
        pretrain_or_model: HuggingFace model ID or path to a local checkpoint.
        attn_implementation: Attention implementation ("flash_attention_2", "eager", etc.).
        param_dtype: Model precision ("bf16" or "fp16").
        load_in_4bit: Enable 4-bit quantization via bitsandbytes (QLoRA).
        lora_rank: LoRA rank. Set to 0 to disable LoRA.
        lora_alpha: LoRA scaling alpha parameter.
        lora_dropout: Dropout probability for LoRA layers.
        target_modules: Which modules to apply LoRA to. "all-linear" targets all linear layers.
        ds_config: DeepSpeed configuration dict. Required for ZeRO-3 model sharding.
        use_liger_kernel: Enable Liger kernel optimizations.

    Example:
        >>> student = Actor("meta-llama/Meta-Llama-3-8B-Instruct", lora_rank=64)
        >>> teacher = Actor("meta-llama/Meta-Llama-3-70B-Instruct", ds_config=eval_ds_config)
    """

    def __init__(
        self,
        pretrain_or_model: Union[str, nn.Module],
        attn_implementation: str = "flash_attention_2",
        param_dtype: str = "bf16",
        load_in_4bit: bool = False,
        lora_rank: int = 0,
        lora_alpha: int = 16,
        lora_dropout: float = 0,
        target_modules: Optional[Union[str, List[str]]] = None,
        ds_config: Optional[Dict] = None,
        use_liger_kernel: bool = False,
    ) -> None:
        super().__init__()

        if isinstance(pretrain_or_model, str):
            compute_dtype = torch.bfloat16 if param_dtype == "bf16" else torch.float16

            # DeepSpeed ZeRO-3 integration
            if ds_config is not None and ds_config.get("zero_optimization", {}).get("stage", 0) == 3:
                from transformers.integrations.deepspeed import HfDeepSpeedConfig
                dschf = HfDeepSpeedConfig(ds_config)  # noqa: F841 — kept alive for side effects

            # Quantization config for QLoRA
            quantization_config = None
            if load_in_4bit:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )

            logger.info(f"Loading model: {pretrain_or_model} (dtype={param_dtype})")
            self.model = AutoModelForCausalLM.from_pretrained(
                pretrain_or_model,
                attn_implementation=attn_implementation,
                torch_dtype=compute_dtype,
                quantization_config=quantization_config,
                trust_remote_code=True,
            )

            # Apply LoRA if configured
            if lora_rank > 0:
                from peft import LoraConfig, TaskType, get_peft_model

                lora_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=lora_rank,
                    lora_alpha=lora_alpha,
                    lora_dropout=lora_dropout,
                    target_modules=target_modules,
                )
                self.model = get_peft_model(self.model, lora_config)
                logger.info(
                    f"LoRA applied: rank={lora_rank}, alpha={lora_alpha}, "
                    f"target_modules={target_modules}"
                )

            if use_liger_kernel:
                try:
                    from liger_kernel.transformers import apply_liger_kernel_to_llama
                    apply_liger_kernel_to_llama()
                    logger.info("Liger kernel enabled")
                except ImportError:
                    logger.warning("liger-kernel not installed, skipping")

        else:
            self.model = pretrain_or_model

        # Offload flag for teacher model CPU offloading
        self._offload = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_output: bool = False,
    ) -> Union[torch.Tensor, Dict]:
        """Forward pass through the causal language model.

        Args:
            input_ids: Token IDs of shape (batch_size, seq_len).
            attention_mask: Attention mask of shape (batch_size, seq_len).
            return_output: If True, return the full model output (includes logits).

        Returns:
            If return_output is True, returns the full model output object.
            Otherwise, returns logits tensor of shape (batch_size, seq_len, vocab_size).
        """
        output = self.model(input_ids, attention_mask=attention_mask)
        if return_output:
            return output
        return output.logits

    def gradient_checkpointing_enable(self, **kwargs) -> None:
        """Enable gradient checkpointing to reduce memory usage during training."""
        self.model.gradient_checkpointing_enable(**kwargs)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device
