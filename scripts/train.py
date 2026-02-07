#!/usr/bin/env python3
"""Knowledge Distillation training script.

Train a smaller student model to mimic a larger teacher model using a combination
of cross-entropy loss (ground truth) and KL divergence loss (teacher distribution).

Usage:
    # With YAML config:
    python scripts/train.py --config config/default.yaml

    # With CLI arguments:
    python scripts/train.py \\
        --student_model meta-llama/Meta-Llama-3-8B-Instruct \\
        --teacher_model meta-llama/Meta-Llama-3-70B-Instruct \\
        --dataset Open-Orca/OpenOrca \\
        --kd_coef 0.4

    # With DeepSpeed (distributed):
    deepspeed scripts/train.py --config config/default.yaml

    python scripts/train.py --help
"""

import argparse
import logging
import math
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoTokenizer
from transformers.trainer import get_scheduler

from src.data.dataset import SFTDataset
from src.data.utils import blending_datasets
from src.models.actor import Actor
from src.models.loss import GPTLMLoss, KDLoss
from src.training.kd_trainer import KDTrainer
from src.utils.config import load_config
from src.utils.helpers import get_tokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def train(args: argparse.Namespace) -> None:
    """Execute the knowledge distillation training pipeline.

    Steps:
        1. Load configuration
        2. Load student and teacher models
        3. Prepare dataset and dataloader
        4. Configure optimizer and scheduler
        5. Train with combined CE + KD objective
        6. Save the distilled student model
    """
    logger.info("=" * 60)
    logger.info("Knowledge Distillation Training")
    logger.info("=" * 60)
    logger.info(f"Student model: {args.student_model}")
    logger.info(f"Teacher model: {args.teacher_model}")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"KD coefficient: {args.kd_coef}")
    logger.info(f"Learning rate: {args.learning_rate}")
    logger.info(f"Max epochs: {args.max_epochs}")
    logger.info("=" * 60)

    # Determine device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Step 1: Load student model
    logger.info("Step 1/6: Loading student model...")
    student = Actor(
        args.student_model,
        attn_implementation=args.attn_implementation,
        param_dtype=args.param_dtype,
        load_in_4bit=args.load_in_4bit,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=args.target_modules,
        lora_dropout=args.lora_dropout,
        use_liger_kernel=args.use_liger_kernel,
    )

    # Step 2: Load teacher model (frozen)
    logger.info("Step 2/6: Loading teacher model...")
    teacher = Actor(
        args.teacher_model,
        attn_implementation=args.attn_implementation,
        param_dtype=args.param_dtype,
    )
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    if args.teacher_offload:
        teacher._offload = True
        logger.info("Teacher model will be offloaded to CPU")

    # Step 3: Prepare tokenizer and dataset
    logger.info("Step 3/6: Preparing tokenizer and dataset...")
    tokenizer = get_tokenizer(args.student_model, student.model)

    train_data = blending_datasets(
        args.dataset,
        probabilities=args.dataset_probs,
        seed=args.seed,
        max_count=args.max_samples,
        dataset_split=args.dataset_split,
    )
    train_data = train_data.select(range(min(args.max_samples, len(train_data))))

    train_dataset = SFTDataset(
        train_data,
        tokenizer,
        args.max_len,
        input_template=args.input_template,
        input_key=args.input_key,
        output_key=args.output_key,
        pretrain_mode=args.pretrain_mode,
        apply_chat_template=args.apply_chat_template,
    )

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.micro_train_batch_size,
        shuffle=True,
        collate_fn=train_dataset.collate_fn,
        num_workers=4,
        pin_memory=True,
    )

    # Optional eval dataset
    eval_dataloader = None
    if args.eval_dataset:
        eval_data = blending_datasets(
            args.eval_dataset,
            seed=args.seed,
            dataset_split=args.eval_split,
        )
        eval_dataset = SFTDataset(
            eval_data,
            tokenizer,
            args.max_len,
            input_template=args.input_template,
            input_key=args.input_key,
            output_key=args.output_key,
            pretrain_mode=args.pretrain_mode,
            apply_chat_template=args.apply_chat_template,
        )
        eval_dataloader = torch.utils.data.DataLoader(
            eval_dataset,
            batch_size=args.micro_train_batch_size,
            shuffle=False,
            collate_fn=eval_dataset.collate_fn,
            num_workers=2,
        )

    logger.info(f"Training samples: {len(train_dataset)}")

    # Step 4: Setup optimizer and scheduler
    logger.info("Step 4/6: Setting up optimizer and scheduler...")
    num_update_steps_per_epoch = len(train_dataloader)
    max_steps = math.ceil(args.max_epochs * num_update_steps_per_epoch)

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=args.learning_rate,
        betas=tuple(args.adam_betas),
        weight_decay=args.weight_decay,
    )

    scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer,
        num_warmup_steps=math.ceil(max_steps * args.lr_warmup_ratio),
        num_training_steps=max_steps,
        scheduler_specific_kwargs={"min_lr": args.learning_rate * 0.1},
    )

    # Move models to device
    student.to(device)
    if not args.teacher_offload:
        teacher.to(device)

    # Enable gradient checkpointing if requested
    if args.gradient_checkpointing:
        student.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    # Step 5: Train with distillation objective
    logger.info("Step 5/6: Training with distillation objective...")
    trainer = KDTrainer(
        model=student,
        teacher_model=teacher,
        strategy=None,
        optim=optimizer,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        scheduler=scheduler,
        max_norm=args.max_norm,
        pretrain_mode=args.pretrain_mode,
        batch_size=args.train_batch_size,
        max_epochs=args.max_epochs,
        tokenizer=tokenizer,
        kd_coef=args.kd_coef,
    )

    # Configure logging
    trainer.setup_logging(
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_org=args.wandb_org,
        use_tensorboard=args.use_tensorboard,
    )

    metrics = trainer.fit(
        kd_coef=args.kd_coef,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        logging_steps=args.logging_steps,
        save_path=args.save_path,
        num_update_steps_per_epoch=num_update_steps_per_epoch,
    )

    # Step 6: Save the distilled student model
    logger.info("Step 6/6: Saving student model...")
    os.makedirs(args.save_path, exist_ok=True)

    model_to_save = student.model
    if hasattr(model_to_save, "module"):
        model_to_save = model_to_save.module
    model_to_save.save_pretrained(args.save_path)
    tokenizer.save_pretrained(args.save_path)

    logger.info(f"Student model saved to {args.save_path}")
    logger.info(f"Final metrics: {metrics}")
    logger.info("Knowledge distillation complete!")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Knowledge Distillation: compress a large teacher model into a smaller student",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Config file
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file. CLI args override config values.",
    )

    # Models
    parser.add_argument("--student_model", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--teacher_model", type=str, default="meta-llama/Meta-Llama-3-70B-Instruct")

    # Dataset
    parser.add_argument("--dataset", type=str, default="Open-Orca/OpenOrca")
    parser.add_argument("--dataset_probs", type=str, default=None)
    parser.add_argument("--eval_dataset", type=str, default=None)
    parser.add_argument("--dataset_split", type=str, default="train")
    parser.add_argument("--eval_split", type=str, default="test")
    parser.add_argument("--max_samples", type=int, default=500000)
    parser.add_argument("--input_key", type=str, default="question")
    parser.add_argument("--output_key", type=str, default="response")
    parser.add_argument("--input_template", type=str, default="User: {}\nAssistant: ")
    parser.add_argument("--apply_chat_template", action="store_true", default=False)
    parser.add_argument("--max_len", type=int, default=2048)

    # Knowledge Distillation
    parser.add_argument("--kd_coef", type=float, default=0.4)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--lr_warmup_ratio", type=float, default=0.03)
    parser.add_argument("--lr_scheduler", type=str, default="cosine_with_min_lr")
    parser.add_argument("--adam_betas", type=float, nargs=2, default=[0.9, 0.95])
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_norm", type=float, default=1.0)
    parser.add_argument("--max_epochs", type=int, default=1)
    parser.add_argument("--pretrain_mode", action="store_true", default=False)

    # Training
    parser.add_argument("--train_batch_size", type=int, default=256)
    parser.add_argument("--micro_train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher_offload", action="store_true", default=False)

    # Model config
    parser.add_argument("--param_dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2")
    parser.add_argument("--use_liger_kernel", action="store_true", default=False)
    parser.add_argument("--load_in_4bit", action="store_true", default=False)
    parser.add_argument("--lora_rank", type=int, default=0)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--target_modules", type=str, nargs="*", default="all-linear")
    parser.add_argument("--zero_stage", type=int, default=3)

    # Checkpoints
    parser.add_argument("--save_path", type=str, default="./checkpoint/student-kd")
    parser.add_argument("--save_steps", type=int, default=-1)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--eval_steps", type=int, default=-1)

    # Logging
    parser.add_argument("--use_wandb", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default="knowledge-distillation")
    parser.add_argument("--wandb_org", type=str, default=None)
    parser.add_argument("--use_tensorboard", type=str, default=None)

    # DeepSpeed
    parser.add_argument("--local_rank", type=int, default=-1)

    args = parser.parse_args()

    # Load YAML config and use as defaults (CLI args take precedence)
    if args.config:
        config = load_config(args.config)
        for key, value in config.items():
            if not hasattr(args, key) or getattr(args, key) == parser.get_default(key):
                setattr(args, key, value)

    return args


if __name__ == "__main__":
    args = parse_args()
    train(args)
