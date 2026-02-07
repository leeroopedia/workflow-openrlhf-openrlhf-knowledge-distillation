"""Loss functions for knowledge distillation.

Implements GPTLMLoss (standard cross-entropy) and KDLoss (KL divergence between
teacher and student distributions). These are combined during training as:
    loss = (1 - kd_coef) * GPTLMLoss + kd_coef * KDLoss

Based on OpenRLHF's loss implementations and adapted from Microsoft LMOps.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GPTLMLoss(nn.Module):
    """Standard causal language model loss (cross-entropy).

    Computes cross-entropy loss between shifted logits and shifted labels,
    following the standard autoregressive language modeling objective.
    Tokens marked with IGNORE_INDEX (-100) are excluded from the loss.
    """

    IGNORE_INDEX = -100

    def __init__(self) -> None:
        super().__init__()
        self.loss = nn.CrossEntropyLoss(ignore_index=self.IGNORE_INDEX)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute cross-entropy loss for causal language modeling.

        Args:
            logits: Model output logits of shape (batch_size, seq_len, vocab_size).
            labels: Target token IDs of shape (batch_size, seq_len).
                Positions with value -100 are ignored.

        Returns:
            Scalar loss tensor.
        """
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        return self.loss(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )


class KDLoss(nn.Module):
    """Knowledge Distillation loss via KL divergence.

    Computes the token-level KL divergence between the teacher's output
    distribution and the student's output distribution. Only response tokens
    (not marked as IGNORE_INDEX) contribute to the loss.

    The KL divergence is computed as:
        KD_loss = -sum(teacher_probs * log(student_probs)) / num_valid_tokens

    This is the forward KL divergence, which encourages the student to be
    mode-covering (assigning probability mass wherever the teacher does).

    Adapted from: https://github.com/microsoft/LMOps/blob/main/minillm/finetune.py
    """

    IGNORE_INDEX = -100

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute KL divergence distillation loss.

        Args:
            logits: Student model logits of shape (batch_size, seq_len, vocab_size).
            teacher_logits: Teacher model logits of shape (batch_size, seq_len, vocab_size).
            labels: Target labels of shape (batch_size, seq_len).
                Used to determine which tokens to include in the loss
                (tokens with IGNORE_INDEX are excluded).

        Returns:
            Scalar distillation loss tensor.
        """
        # Compute teacher probabilities and student log-probabilities
        teacher_probs = F.softmax(teacher_logits, dim=-1, dtype=torch.float32)
        inf_mask = torch.isinf(logits)
        logprobs = F.log_softmax(logits, dim=-1, dtype=torch.float32)

        # Element-wise product, masking out infinite logits
        prod_probs = torch.masked_fill(teacher_probs * logprobs, inf_mask, 0)
        x = torch.sum(prod_probs, dim=-1).view(-1)

        # Only compute loss on valid (non-ignored) tokens
        mask = (labels != self.IGNORE_INDEX).int()
        distil_loss = -torch.sum(x * mask.view(-1), dim=0) / torch.sum(
            mask.view(-1), dim=0
        )

        return distil_loss
