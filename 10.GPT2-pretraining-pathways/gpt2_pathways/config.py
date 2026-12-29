"""Model and training configuration presets for GPT-2 variants on Pathways."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GPT2Config:
  """Architecture hyperparameters for a GPT-2 model variant."""

  name: str
  vocab_size: int = 50257
  seqlen: int = 1024
  num_transformer_blocks: int = 12
  embed_dim: int = 768
  num_heads: int = 12
  feed_forward_dim: int = 3072
  dropout_rate: float = 0.0
  layer_norm_eps: float = 1e-6
  dtype: str = "bfloat16"
  param_dtype: str = "float32"

  @property
  def head_dim(self) -> int:
    if self.embed_dim % self.num_heads != 0:
      raise ValueError(
          f"embed_dim ({self.embed_dim}) must be divisible by num_heads"
          f" ({self.num_heads})"
      )
    return self.embed_dim // self.num_heads

  def estimate_flops_per_token(self) -> int:
    """Estimates training FLOPs (forward + backward) per token (PaLM / Kaplan)."""
    d = self.embed_dim
    l = self.num_transformer_blocks
    n_non_emb = l * (12 * d * d + 13 * d) + 2 * d
    return 6 * n_non_emb + 12 * l * self.num_heads * self.head_dim * self.seqlen


# Default batch sizes fit cleanly on 2x v5e-8 (16 chips) WITHOUT activation
# checkpointing (remat) using vanilla nnx.MultiHeadAttention, while keeping the
# batch size small enough for strong token efficiency (many optimizer updates).
MODEL_PRESETS: dict[str, dict[str, int | float | str]] = {
    "gpt2": {
        "name": "gpt2",
        "num_transformer_blocks": 12,
        "embed_dim": 768,
        "num_heads": 12,
        "feed_forward_dim": 3072,
        "default_batch_size": 128,
        "default_max_steps": 56250,  # ~7.37B tokens (matches 02.GPT2-pretraining)
        "default_lr": 6e-4,
    },
    "gpt2-medium": {
        "name": "gpt2-medium",
        "num_transformer_blocks": 24,
        "embed_dim": 1024,
        "num_heads": 16,
        "feed_forward_dim": 4096,
        "default_batch_size": 64,
        "default_max_steps": 112500,  # ~7.37B tokens (matches 02.GPT2-pretraining)
        "default_lr": 5e-4,
    },
    "gpt2-large": {
        "name": "gpt2-large",
        "num_transformer_blocks": 36,
        "embed_dim": 1280,
        "num_heads": 20,
        "feed_forward_dim": 5120,
        "default_batch_size": 32,
        "default_max_steps": 225000,  # ~7.37B tokens (override for 15B+ Chinchilla)
        "default_lr": 3e-4,
    },
    "gpt2-xl": {
        "name": "gpt2-xl",
        "num_transformer_blocks": 48,
        "embed_dim": 1600,
        "num_heads": 25,
        "feed_forward_dim": 6400,
        "default_batch_size": 16,
        "default_max_steps": 450000,  # ~7.37B tokens (override for 15B+ Chinchilla)
        "default_lr": 2.5e-4,
    },
}


def get_model_config(
    variant: str,
    *,
    seqlen: int = 1024,
    vocab_size: int = 50257,
    dropout_rate: float = 0.0,
    dtype: str = "bfloat16",
    param_dtype: str = "float32",
) -> GPT2Config:
  """Returns a GPT2Config for a named GPT-2 preset."""
  key = variant.lower().strip()
  if key not in MODEL_PRESETS:
    raise ValueError(
        f"Unknown GPT-2 variant {variant!r}. Choose from:"
        f" {sorted(MODEL_PRESETS)}"
    )
  preset = MODEL_PRESETS[key]
  return GPT2Config(
      name=str(preset["name"]),
      vocab_size=vocab_size,
      seqlen=seqlen,
      num_transformer_blocks=int(preset["num_transformer_blocks"]),
      embed_dim=int(preset["embed_dim"]),
      num_heads=int(preset["num_heads"]),
      feed_forward_dim=int(preset["feed_forward_dim"]),
      dropout_rate=dropout_rate,
      dtype=dtype,
      param_dtype=param_dtype,
  )


@dataclass
class TrainConfig:
  """End-to-end training configuration for Pathways single-controller runs."""

  model_variant: str = "gpt2"
  run_name: str = "gpt2-pathways"
  seed: int = 0

  # Model settings
  seqlen: int = 1024
  dropout_rate: float = 0.0
  dtype: str = "bfloat16"
  param_dtype: str = "float32"

  # Optimization
  batch_size: int = 128
  max_steps: int = 56250
  warmup_steps: int = 500
  learning_rate: float = 6e-4
  min_learning_rate_ratio: float = 0.0
  weight_decay: float = 0.1
  beta1: float = 0.9
  beta2: float = 0.95
  grad_clip_norm: float = 1.0

  # Data (Google Grain)
  data_mode: str = "openwebtext"  # "openwebtext" or "synthetic"
  data_dir: str = "/tmp/openwebtext"
  gcs_data_prefix: str = ""
  grain_workers: int = 4
  grain_read_threads: int = 4
  grain_prefetch_buffer_size: int = 8

  # Evaluation, logging, generation
  log_every: int = 100
  eval_every: int = 1000
  eval_steps: int = 10
  generate_tokens: int = 64
  generate_prompt: str = "Once upon a time"
  top_k: int = 10

  # Checkpointing (Orbax + Pathways direct GCS persistence)
  checkpoint_dir: str = ""
  checkpoint_every: int = 5000
  max_checkpoints_to_keep: int = 3
  resume_from_checkpoint: bool = True
  verify_restore_after_train: bool = False

  # Weights & Biases
  wandb_project: str = "GPT2-pretraining"
  wandb_mode: str = "auto"  # "auto", "online", "disabled"

  @property
  def tokens_per_step(self) -> int:
    return self.batch_size * self.seqlen
