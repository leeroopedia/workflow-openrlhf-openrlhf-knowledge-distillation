"""Helper utilities for tokenizer loading and common operations."""

import logging
from typing import Optional

from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


def get_tokenizer(
    pretrain: str,
    model=None,
    padding_side: str = "right",
    use_fast: bool = True,
) -> AutoTokenizer:
    """Load and configure a tokenizer from a pretrained model.

    Args:
        pretrain: HuggingFace model ID or local path.
        model: Optional model instance to resize embeddings if needed.
        padding_side: Which side to pad ("left" or "right").
        use_fast: Use the fast Rust-based tokenizer.

    Returns:
        Configured AutoTokenizer instance.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        pretrain,
        trust_remote_code=True,
        use_fast=use_fast,
    )
    tokenizer.padding_side = padding_side

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if model is not None and hasattr(model, "resize_token_embeddings"):
        model.resize_token_embeddings(
            int(8 * ((len(tokenizer) + 7) // 8)),  # pad to multiple of 8
            pad_to_multiple_of=8,
        )

    logger.info(
        f"Tokenizer loaded: vocab_size={len(tokenizer)}, "
        f"padding_side={padding_side}"
    )
    return tokenizer
