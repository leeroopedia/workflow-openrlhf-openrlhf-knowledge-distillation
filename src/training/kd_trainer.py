"""Knowledge Distillation Trainer.

Implements the training loop that optimizes a student model to match both
the teacher model's output distribution (KD loss) and the ground truth labels
(cross-entropy loss). The combined loss is:

    loss = (1 - kd_coef) * CE_loss + kd_coef * KD_loss

Based on OpenRLHF's KDTrainer.
"""

import logging
import os
from typing import Dict, Optional

import torch
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.loss import GPTLMLoss, KDLoss

logger = logging.getLogger(__name__)


class KDTrainer:
    """Trainer for knowledge distillation from a teacher to a student model.

    Handles the training loop including:
    - Forward passes through both teacher (frozen) and student models
    - Computing combined CE + KD loss
    - Gradient accumulation and clipping
    - Evaluation on a validation set
    - Checkpoint saving
    - Logging to W&B or TensorBoard

    Args:
        model: Student model (trainable).
        teacher_model: Teacher model (frozen, no gradients).
        strategy: DeepSpeed training strategy for distributed training.
        optim: Optimizer for the student model.
        train_dataloader: DataLoader for training data.
        eval_dataloader: DataLoader for evaluation data (optional).
        scheduler: Learning rate scheduler.
        max_norm: Maximum gradient norm for clipping.
        pretrain_mode: If True, compute loss on all tokens.
        batch_size: Global training batch size.
        max_epochs: Number of training epochs.
        tokenizer: Tokenizer (used for saving checkpoints).
        kd_coef: Coefficient balancing KD loss vs CE loss.
        save_hf_ckpt: Whether to save HuggingFace format checkpoints.
        disable_ds_ckpt: Whether to disable DeepSpeed checkpoints.
    """

    def __init__(
        self,
        model,
        teacher_model,
        strategy,
        optim: Optimizer,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader],
        scheduler,
        max_norm: float = 1.0,
        pretrain_mode: bool = False,
        batch_size: int = 1,
        max_epochs: int = 2,
        tokenizer=None,
        kd_coef: float = 0.4,
        save_hf_ckpt: bool = False,
        disable_ds_ckpt: bool = False,
    ) -> None:
        self.strategy = strategy
        self.model = model
        self.teacher_model = teacher_model
        self.optimizer = optim
        self.scheduler = scheduler
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.tokenizer = tokenizer

        self.max_norm = max_norm
        self.pretrain_mode = pretrain_mode
        self.batch_size = batch_size
        self.epochs = max_epochs
        self.kd_coef = kd_coef
        self.save_hf_ckpt = save_hf_ckpt
        self.disable_ds_ckpt = disable_ds_ckpt

        self.ce_loss_fn = GPTLMLoss()
        self.kd_loss_fn = KDLoss()

        self._wandb = None
        self._tensorboard = None

    def setup_logging(
        self,
        use_wandb: Optional[str] = None,
        wandb_project: str = "knowledge-distillation",
        wandb_org: Optional[str] = None,
        wandb_group: Optional[str] = None,
        wandb_run_name: Optional[str] = None,
        use_tensorboard: Optional[str] = None,
    ) -> None:
        """Configure W&B or TensorBoard logging.

        Args:
            use_wandb: W&B API key or "true" to use existing login.
            wandb_project: W&B project name.
            wandb_org: W&B organization/entity.
            wandb_group: W&B run group.
            wandb_run_name: W&B run name.
            use_tensorboard: Path for TensorBoard logs.
        """
        if use_wandb:
            try:
                import wandb

                self._wandb = wandb
                if not wandb.api.api_key:
                    wandb.login(key=use_wandb)
                wandb.init(
                    entity=wandb_org,
                    project=wandb_project,
                    group=wandb_group,
                    name=wandb_run_name,
                    reinit=True,
                )
                wandb.define_metric("train/global_step")
                wandb.define_metric("train/*", step_metric="train/global_step", step_sync=True)
                wandb.define_metric("eval/global_step")
                wandb.define_metric("eval/*", step_metric="eval/global_step", step_sync=True)
                logger.info("W&B logging enabled")
            except ImportError:
                logger.warning("wandb not installed, skipping W&B logging")

        if use_tensorboard and self._wandb is None:
            from torch.utils.tensorboard import SummaryWriter

            os.makedirs(use_tensorboard, exist_ok=True)
            log_dir = os.path.join(use_tensorboard, wandb_run_name or "kd_run")
            self._tensorboard = SummaryWriter(log_dir=log_dir)
            logger.info(f"TensorBoard logging enabled at {log_dir}")

    def fit(
        self,
        kd_coef: float = 0.4,
        save_steps: int = -1,
        eval_steps: int = -1,
        logging_steps: int = 1,
        save_path: Optional[str] = None,
        num_update_steps_per_epoch: Optional[int] = None,
    ) -> Dict[str, float]:
        """Run the knowledge distillation training loop.

        Args:
            kd_coef: Coefficient for KD loss (overrides constructor value).
            save_steps: Save checkpoint every N global steps (-1 to disable).
            eval_steps: Evaluate every N global steps (-1 for once per epoch).
            logging_steps: Log metrics every N global steps.
            save_path: Directory for saving checkpoints.
            num_update_steps_per_epoch: Number of optimizer steps per epoch.

        Returns:
            Dictionary of final training metrics.
        """
        if num_update_steps_per_epoch is None:
            num_update_steps_per_epoch = len(self.train_dataloader)

        if eval_steps == -1:
            eval_steps = num_update_steps_per_epoch
        if save_steps == -1:
            save_steps = float("inf")

        self.kd_coef = kd_coef
        device = torch.cuda.current_device() if torch.cuda.is_available() else torch.device("cpu")
        global_step = 0
        total_ce_loss = 0.0
        total_kd_loss = 0.0

        for epoch in range(self.epochs):
            logger.info(f"Starting epoch {epoch + 1}/{self.epochs}")
            self.model.train()
            self.teacher_model.eval()

            step_bar = tqdm(
                self.train_dataloader,
                desc=f"Epoch {epoch + 1}/{self.epochs}",
            )

            for input_ids, attention_mask, loss_mask in step_bar:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)

                # Student forward pass
                student_output = self.model(
                    input_ids, attention_mask=attention_mask, return_output=True
                )
                student_logits = student_output.logits if hasattr(student_output, 'logits') else student_output["logits"]

                # Build labels with IGNORE_INDEX for prompt tokens
                labels = torch.where(
                    attention_mask.bool(),
                    input_ids,
                    self.ce_loss_fn.IGNORE_INDEX,
                )
                if not self.pretrain_mode:
                    prompt_lengths = (loss_mask != 0).int().argmax(dim=-1)
                    for label, source_len in zip(labels, prompt_lengths):
                        label[:source_len] = self.ce_loss_fn.IGNORE_INDEX

                # Cross-entropy loss on ground truth
                ce_loss = self.ce_loss_fn(student_logits, labels)

                # Teacher forward pass (no gradients)
                with torch.no_grad():
                    teacher_output = self.teacher_model(
                        input_ids, attention_mask=attention_mask, return_output=True
                    )
                    teacher_logits = teacher_output.logits if hasattr(teacher_output, 'logits') else teacher_output["logits"]

                # KD loss (KL divergence)
                kd_loss = self.kd_loss_fn(student_logits, teacher_logits, labels)

                # Combined loss
                loss = ce_loss * (1 - self.kd_coef) + kd_loss * self.kd_coef

                # Backward + optimizer step
                loss.backward()
                if self.max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_norm
                    )
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()

                global_step += 1
                total_ce_loss += ce_loss.item()
                total_kd_loss += kd_loss.item()

                # Progress bar
                step_bar.set_postfix({
                    "ce_loss": f"{ce_loss.item():.4f}",
                    "kd_loss": f"{kd_loss.item():.4f}",
                    "lr": f"{self.scheduler.get_last_lr()[0]:.2e}",
                })

                # Logging
                if global_step % logging_steps == 0:
                    metrics = {
                        "train/ce_loss": ce_loss.item(),
                        "train/kd_loss": kd_loss.item(),
                        "train/total_loss": loss.item(),
                        "train/lr": self.scheduler.get_last_lr()[0],
                        "train/global_step": global_step,
                    }
                    self._log_metrics(metrics, global_step)

                # Evaluation
                if global_step % eval_steps == 0 and self.eval_dataloader is not None:
                    self._evaluate(global_step, device)

                # Checkpointing
                if save_path and global_step % save_steps == 0:
                    ckpt_path = os.path.join(save_path, f"checkpoint-{global_step}")
                    os.makedirs(ckpt_path, exist_ok=True)
                    self.model.model.save_pretrained(ckpt_path)
                    if self.tokenizer:
                        self.tokenizer.save_pretrained(ckpt_path)
                    logger.info(f"Saved checkpoint to {ckpt_path}")

        avg_ce = total_ce_loss / max(global_step, 1)
        avg_kd = total_kd_loss / max(global_step, 1)
        logger.info(
            f"Training complete: {global_step} steps, "
            f"avg CE loss={avg_ce:.4f}, avg KD loss={avg_kd:.4f}"
        )

        if self._wandb is not None:
            self._wandb.finish()
        if self._tensorboard is not None:
            self._tensorboard.close()

        return {"ce_loss": avg_ce, "kd_loss": avg_kd, "global_steps": global_step}

    def _evaluate(self, global_step: int, device: torch.device) -> float:
        """Run evaluation on the validation set.

        Args:
            global_step: Current global step (for logging).
            device: Device to run evaluation on.

        Returns:
            Average evaluation loss.
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for input_ids, attention_mask, loss_mask in self.eval_dataloader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)

                logits = self.model(input_ids, attention_mask=attention_mask, return_output=True)
                if hasattr(logits, 'logits'):
                    logits = logits.logits
                elif isinstance(logits, dict):
                    logits = logits["logits"]

                labels = torch.where(
                    attention_mask.bool(),
                    input_ids,
                    self.ce_loss_fn.IGNORE_INDEX,
                )
                if not self.pretrain_mode:
                    prompt_lengths = (loss_mask != 0).int().argmax(dim=-1)
                    for label, source_len in zip(labels, prompt_lengths):
                        label[:source_len] = self.ce_loss_fn.IGNORE_INDEX

                loss = self.ce_loss_fn(logits, labels)
                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        logger.info(f"Eval step {global_step}: loss={avg_loss:.4f}")

        metrics = {"eval/loss": avg_loss, "eval/global_step": global_step}
        self._log_metrics(metrics, global_step)

        self.model.train()
        return avg_loss

    def _log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        """Log metrics to W&B or TensorBoard."""
        if self._wandb is not None:
            self._wandb.log(metrics)
        elif self._tensorboard is not None:
            for key, value in metrics.items():
                if key.endswith("global_step"):
                    continue
                self._tensorboard.add_scalar(key, value, step)
