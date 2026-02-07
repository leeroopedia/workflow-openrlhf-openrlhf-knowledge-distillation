# Knowledge Distillation for Large Language Models

> Compress a large teacher LLM into a smaller student model using token-level knowledge distillation with KL divergence, based on the OpenRLHF framework.

## Overview

### What is this?

Knowledge distillation trains a smaller "student" model to reproduce the output behavior of a larger "teacher" model. Instead of learning only from ground truth labels, the student also learns from the teacher's full probability distribution over tokens, capturing richer information about language patterns. This produces a smaller model that retains more of the teacher's quality than training from scratch on the same data.

### Why use this?

Large language models (70B+ parameters) often deliver the best quality but are impractical for production deployment due to latency, cost, and hardware requirements. Knowledge distillation bridges this gap: you can deploy an 8B student model that captures much of a 70B teacher's capabilities. Without distillation, you'd be limited to either expensive large-model inference or lower-quality small models trained only on labeled data.

### When to use this?

Use this workflow when you have:
- A high-quality large model that's too expensive for production inference
- A smaller model architecture you want to deploy
- Sufficient compute for a training run with both models loaded

**Example use cases:**
- Distill Llama-3-70B-Instruct into Llama-3-8B-Instruct for cost-effective deployment
- Create a fast student model for latency-sensitive applications
- Combine distillation with LoRA for parameter-efficient compression

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA 11.8+ with NVIDIA GPU(s)
- At least 80GB GPU memory per GPU (for teacher model with CPU offloading)
- For 70B teacher models: 8x A100 80GB recommended

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-openrlhf-openrlhf-knowledge-distillation.git
cd workflow-openrlhf-openrlhf-knowledge-distillation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Single-GPU (small models only)
python scripts/train.py \
    --student_model meta-llama/Meta-Llama-3-8B-Instruct \
    --teacher_model meta-llama/Meta-Llama-3-70B-Instruct \
    --dataset Open-Orca/OpenOrca \
    --kd_coef 0.4 \
    --save_path ./checkpoint/student-kd

# Multi-GPU with DeepSpeed (recommended)
bash scripts/train_deepspeed.sh
```

---

## Project Structure

```
workflow-openrlhf-openrlhf-knowledge-distillation/
├── README.md
├── requirements.txt
├── config/
│   ├── default.yaml                  # Default hyperparameters
│   └── experiments/
│       └── llama3_8b_from_70b.yaml   # Llama-3 70B → 8B experiment
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py                # SFT dataset with loss masking
│   │   └── utils.py                  # Dataset loading and blending
│   ├── models/
│   │   ├── __init__.py
│   │   ├── actor.py                  # Model wrapper (student/teacher)
│   │   └── loss.py                   # GPTLMLoss + KDLoss
│   ├── training/
│   │   ├── __init__.py
│   │   ├── kd_trainer.py             # Knowledge distillation trainer
│   │   └── strategy.py               # DeepSpeed configuration
│   └── utils/
│       ├── __init__.py
│       ├── config.py                 # YAML config loading
│       └── helpers.py                # Tokenizer utilities
├── scripts/
│   ├── train.py                      # Main training entry point
│   ├── train_deepspeed.sh            # DeepSpeed launch script
│   └── evaluate.py                   # Model evaluation
└── tests/
    ├── __init__.py
    └── test_loss.py                  # Loss function tests
```

**Why this structure?** This follows standard ML training project conventions: `src/` separates concerns by responsibility (data, models, training, utils), `config/` holds reproducible experiment configurations, `scripts/` provides clear entry points, and `tests/` ensures correctness. The structure mirrors the OpenRLHF source organization while being self-contained.

---

## Configuration

### Using YAML Configs

```bash
python scripts/train.py --config config/default.yaml
```

CLI arguments override config file values, so you can use a base config and customize specific parameters:

```bash
python scripts/train.py --config config/default.yaml --kd_coef 0.6 --max_epochs 2
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `student_model` | HuggingFace model ID for the student | `meta-llama/Meta-Llama-3-8B-Instruct` |
| `teacher_model` | HuggingFace model ID for the teacher | `meta-llama/Meta-Llama-3-70B-Instruct` |
| `kd_coef` | Balance between KD loss and CE loss (0.0–1.0) | `0.4` |
| `learning_rate` | Peak learning rate | `5e-6` |
| `max_epochs` | Number of training epochs | `1` |
| `max_len` | Maximum sequence length in tokens | `2048` |
| `train_batch_size` | Global training batch size | `256` |
| `micro_train_batch_size` | Per-GPU batch size | `2` |
| `zero_stage` | DeepSpeed ZeRO stage (2 or 3) | `3` |
| `teacher_offload` | Offload teacher model to CPU | `false` |
| `gradient_checkpointing` | Enable gradient checkpointing | `false` |
| `lora_rank` | LoRA rank (0 to disable) | `0` |

### Understanding `kd_coef`

The `kd_coef` parameter controls the training objective:

```
total_loss = (1 - kd_coef) * CE_loss + kd_coef * KD_loss
```

- `kd_coef=0.0`: Pure supervised fine-tuning (no teacher)
- `kd_coef=0.4`: Balanced distillation (default, recommended)
- `kd_coef=1.0`: Pure imitation of teacher (ignores ground truth)

---

## Detailed Usage

### Step-by-Step Guide

The training pipeline executes these steps:

1. **Configure distributed strategy** — Initialize DeepSpeed ZeRO-3 for model sharding
2. **Load teacher and student models** — Teacher is frozen; student is trainable
3. **Prepare dataset** — Tokenize instruction-response pairs with loss masking
4. **Setup optimizer** — AdamW with cosine learning rate schedule
5. **Train** — Forward both models per batch, compute combined CE + KD loss
6. **Save** — Export the distilled student model

### DeepSpeed Multi-GPU Training

For production use with large models, use DeepSpeed:

```bash
# Edit scripts/train_deepspeed.sh to customize, then:
bash scripts/train_deepspeed.sh

# Or use deepspeed directly:
deepspeed --num_gpus 8 scripts/train.py \
    --config config/experiments/llama3_8b_from_70b.yaml
```

### Teacher Model CPU Offloading

When the teacher model is too large to fit in GPU memory alongside the student:

```bash
python scripts/train.py \
    --teacher_offload \
    --zero_stage 3 \
    ...
```

This moves the teacher's parameters to CPU memory and loads them to GPU only during forward passes.

### LoRA-based Distillation

For parameter-efficient distillation, apply LoRA to the student:

```bash
python scripts/train.py \
    --lora_rank 64 \
    --lora_alpha 128 \
    --target_modules all-linear \
    ...
```

### Evaluating the Student

After training, evaluate the student model's perplexity:

```bash
python scripts/evaluate.py \
    --model_path ./checkpoint/student-kd \
    --dataset Open-Orca/OpenOrca \
    --dataset_split test \
    --max_samples 1000
```

### Logging

Enable Weights & Biases or TensorBoard:

```bash
# W&B
python scripts/train.py --use_wandb YOUR_API_KEY --wandb_project my-kd-project

# TensorBoard
python scripts/train.py --use_tensorboard ./runs
tensorboard --logdir ./runs
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows PEP 8 conventions. All public functions include docstrings with Args/Returns sections.

---

## References

- [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) — Source framework for RLHF and distillation training
- [Knowledge Distillation (Hinton et al., 2015)](https://arxiv.org/abs/1503.02531) — Original KD paper
- [MiniLLM (Gu et al., 2023)](https://arxiv.org/abs/2306.08543) — KD approach for language models (loss adapted from [Microsoft LMOps](https://github.com/microsoft/LMOps))
- [DeepSpeed ZeRO](https://www.deepspeed.ai/tutorials/zero/) — Memory-efficient distributed training
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) — Model loading and tokenization

---

## License

This project is based on [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) which is licensed under the Apache License 2.0.
