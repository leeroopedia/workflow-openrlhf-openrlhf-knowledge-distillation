#!/usr/bin/env python3
"""Evaluate a distilled student model on a test dataset.

Computes perplexity and cross-entropy loss on a held-out evaluation set.
Useful for comparing student model quality before and after distillation.

Usage:
    python scripts/evaluate.py \\
        --model_path ./checkpoint/llama3-8b-kd \\
        --dataset Open-Orca/OpenOrca \\
        --dataset_split test \\
        --max_samples 1000

    python scripts/evaluate.py --help
"""

import argparse
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from src.data.dataset import SFTDataset
from src.data.utils import blending_datasets
from src.models.actor import Actor
from src.models.loss import GPTLMLoss
from src.utils.helpers import get_tokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def evaluate(args: argparse.Namespace) -> None:
    """Evaluate a model on a test dataset."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Evaluating model: {args.model_path}")
    logger.info(f"Dataset: {args.dataset} (split={args.dataset_split})")

    # Load model
    model = Actor(args.model_path, param_dtype=args.param_dtype)
    model.to(device)
    model.eval()

    # Load tokenizer and dataset
    tokenizer = get_tokenizer(args.model_path)

    eval_data = blending_datasets(
        args.dataset,
        seed=args.seed,
        max_count=args.max_samples,
        dataset_split=args.dataset_split,
    )
    eval_data = eval_data.select(range(min(args.max_samples, len(eval_data))))

    eval_dataset = SFTDataset(
        eval_data,
        tokenizer,
        args.max_len,
        input_key=args.input_key,
        output_key=args.output_key,
        input_template=args.input_template,
    )

    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=eval_dataset.collate_fn,
    )

    # Evaluate
    loss_fn = GPTLMLoss()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for input_ids, attention_mask, loss_mask in eval_dataloader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            output = model(input_ids, attention_mask=attention_mask, return_output=True)
            logits = output.logits if hasattr(output, 'logits') else output["logits"]

            labels = torch.where(
                attention_mask.bool(),
                input_ids,
                loss_fn.IGNORE_INDEX,
            )
            prompt_lengths = (loss_mask != 0).int().argmax(dim=-1)
            for label, source_len in zip(labels, prompt_lengths):
                label[:source_len] = loss_fn.IGNORE_INDEX

            loss = loss_fn(logits, labels)
            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    perplexity = math.exp(avg_loss)

    logger.info("=" * 40)
    logger.info(f"Evaluation Results:")
    logger.info(f"  Samples: {len(eval_dataset)}")
    logger.info(f"  Avg CE Loss: {avg_loss:.4f}")
    logger.info(f"  Perplexity: {perplexity:.2f}")
    logger.info("=" * 40)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a distilled student model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model_path", type=str, required=True, help="Path to saved model")
    parser.add_argument("--dataset", type=str, default="Open-Orca/OpenOrca")
    parser.add_argument("--dataset_split", type=str, default="test")
    parser.add_argument("--max_samples", type=int, default=1000)
    parser.add_argument("--max_len", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--input_key", type=str, default="question")
    parser.add_argument("--output_key", type=str, default="response")
    parser.add_argument("--input_template", type=str, default="User: {}\nAssistant: ")
    parser.add_argument("--param_dtype", type=str, default="bf16")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
