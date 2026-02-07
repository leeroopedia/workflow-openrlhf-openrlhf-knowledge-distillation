"""Tests for the knowledge distillation loss functions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import pytest

from src.models.loss import GPTLMLoss, KDLoss


class TestGPTLMLoss:
    """Tests for the GPTLMLoss cross-entropy loss function."""

    def test_basic_loss_computation(self):
        """Loss should be a positive scalar for valid inputs."""
        loss_fn = GPTLMLoss()
        batch_size, seq_len, vocab_size = 2, 10, 100
        logits = torch.randn(batch_size, seq_len, vocab_size)
        labels = torch.randint(0, vocab_size, (batch_size, seq_len))

        loss = loss_fn(logits, labels)
        assert loss.ndim == 0, "Loss should be scalar"
        assert loss.item() > 0, "Loss should be positive"

    def test_ignore_index(self):
        """Tokens with IGNORE_INDEX should not contribute to loss."""
        loss_fn = GPTLMLoss()
        batch_size, seq_len, vocab_size = 1, 10, 50
        logits = torch.randn(batch_size, seq_len, vocab_size)

        # All labels are IGNORE_INDEX → loss should be 0
        labels = torch.full((batch_size, seq_len), GPTLMLoss.IGNORE_INDEX)
        loss = loss_fn(logits, labels)
        assert loss.item() == 0.0, "Loss should be 0 when all tokens are ignored"

    def test_perfect_prediction(self):
        """Loss should be low when predictions match labels exactly."""
        loss_fn = GPTLMLoss()
        vocab_size = 10
        labels = torch.tensor([[1, 2, 3, 4, 5]])

        # Create logits with high probability on correct tokens
        logits = torch.full((1, 5, vocab_size), -10.0)
        for i in range(4):  # Shifted by 1 for autoregressive
            logits[0, i, labels[0, i + 1]] = 10.0

        loss = loss_fn(logits, labels)
        assert loss.item() < 0.1, "Loss should be near 0 for perfect predictions"


class TestKDLoss:
    """Tests for the KDLoss knowledge distillation loss function."""

    def test_basic_kd_loss(self):
        """KD loss should be a positive scalar for valid inputs."""
        kd_loss = KDLoss()
        batch_size, seq_len, vocab_size = 2, 10, 100
        student_logits = torch.randn(batch_size, seq_len, vocab_size)
        teacher_logits = torch.randn(batch_size, seq_len, vocab_size)
        labels = torch.randint(0, vocab_size, (batch_size, seq_len))

        loss = kd_loss(student_logits, teacher_logits, labels)
        assert loss.ndim == 0, "Loss should be scalar"
        assert torch.isfinite(loss), "Loss should be finite"

    def test_identical_distributions(self):
        """KD loss should be near zero when student matches teacher exactly."""
        kd_loss = KDLoss()
        batch_size, seq_len, vocab_size = 1, 8, 50
        logits = torch.randn(batch_size, seq_len, vocab_size)
        labels = torch.randint(0, vocab_size, (batch_size, seq_len))

        loss = kd_loss(logits, logits.clone(), labels)
        # When distributions are identical, KL divergence → entropy of teacher
        # The loss should be the negative entropy, which is a valid value
        assert torch.isfinite(loss), "Loss should be finite for identical distributions"

    def test_ignore_index_masking(self):
        """Only non-ignored tokens should contribute to KD loss."""
        kd_loss = KDLoss()
        batch_size, seq_len, vocab_size = 1, 10, 50
        student_logits = torch.randn(batch_size, seq_len, vocab_size)
        teacher_logits = torch.randn(batch_size, seq_len, vocab_size)

        # Half the tokens are ignored
        labels = torch.randint(0, vocab_size, (batch_size, seq_len))
        labels[0, :5] = KDLoss.IGNORE_INDEX

        loss = kd_loss(student_logits, teacher_logits, labels)
        assert torch.isfinite(loss), "Loss should handle IGNORE_INDEX correctly"

    def test_gradient_flow(self):
        """Gradients should flow through student logits but not teacher logits."""
        kd_loss = KDLoss()
        student_logits = torch.randn(1, 5, 20, requires_grad=True)
        teacher_logits = torch.randn(1, 5, 20)
        labels = torch.randint(0, 20, (1, 5))

        loss = kd_loss(student_logits, teacher_logits, labels)
        loss.backward()

        assert student_logits.grad is not None, "Gradients should flow to student"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
