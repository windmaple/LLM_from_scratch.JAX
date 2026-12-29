"""Single-controller Pathways training loop for GPT-2 in Flax NNX + Grain.

Structured to stay as close as possible to windmaple/LLM_from_scratch.JAX
(02.GPT2-pretraining) while scaling transparently across 2x v5e-8 slices via
Pathways on Cloud.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from typing import Any

# Initialize Pathways before any JAX device queries or array allocations.
try:
  import pathwaysutils  # type: ignore

  _HAS_PATHWAYS = True
except ImportError:
  pathwaysutils = None
  _HAS_PATHWAYS = False

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import optax
import tiktoken

from gpt2_pathways.checkpoint import (
    create_checkpoint_manager,
    restore_latest_checkpoint,
    save_checkpoint,
)
from gpt2_pathways.config import MODEL_PRESETS, TrainConfig, get_model_config
from gpt2_pathways.data import create_dataloaders
from gpt2_pathways.model import (
    GPT2,
    build_device_mesh,
    count_parameters,
    create_sharded_model_and_optimizer,
    generate_text,
)
from gpt2_pathways.tpu_metrics import CloudTPUMetricsCollector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=True,
)
logger = logging.getLogger("gpt2_pathways.train")

# Peak BF16 FLOP/s per TPU v5e chip (197 TFLOP/s)
TPU_V5E_PEAK_BF16_FLOPS = 197e12


def initialize_runtime() -> bool:
  """Initializes Pathways proxy backend when JAX_PLATFORMS=proxy is active."""
  is_proxy = os.environ.get("JAX_PLATFORMS", "").lower() == "proxy"
  if _HAS_PATHWAYS and is_proxy:
    pathwaysutils.initialize()
    logger.info(
        "Initialized Pathways runtime (JAX_BACKEND_TARGET=%s, persistence=%s)",
        os.environ.get("JAX_BACKEND_TARGET", "<unset>"),
        os.environ.get("ENABLE_PATHWAYS_PERSISTENCE", "0"),
    )
    return True
  logger.info(
      "Running without Pathways proxy (JAX_PLATFORMS=%s, pathwaysutils=%s)",
      os.environ.get("JAX_PLATFORMS", "<default>"),
      _HAS_PATHWAYS,
  )
  return False


def build_lr_schedule(cfg: TrainConfig) -> optax.Schedule:
  """Returns linear warmup + cosine decay learning rate schedule."""
  warmup_steps = min(cfg.warmup_steps, max(1, cfg.max_steps // 10))
  decay_steps = max(warmup_steps + 1, cfg.max_steps)
  return optax.warmup_cosine_decay_schedule(
      init_value=0.0,
      peak_value=cfg.learning_rate,
      warmup_steps=warmup_steps,
      decay_steps=decay_steps,
      end_value=cfg.learning_rate * cfg.min_learning_rate_ratio,
  )


def build_optimizer(cfg: TrainConfig) -> optax.GradientTransformation:
  """Creates AdamW with warmup + cosine decay and gradient clipping."""
  schedule = build_lr_schedule(cfg)

  # Apply weight decay only to 2D+ weight matrices/embeddings (not biases/LN).
  def wd_mask(params: Any) -> Any:
    return jax.tree_util.tree_map(lambda x: getattr(x, "ndim", 0) >= 2, params)

  return optax.chain(
      optax.clip_by_global_norm(cfg.grad_clip_norm),
      optax.adamw(
          learning_rate=schedule,
          b1=cfg.beta1,
          b2=cfg.beta2,
          weight_decay=cfg.weight_decay,
          mask=wd_mask,
      ),
  )


@nnx.jit
def loss_fn(model: GPT2, batch: tuple[jax.Array, jax.Array]) -> jax.Array:
  """Computes next-token cross-entropy loss in fp32 for numerical stability."""
  inputs, targets = batch
  logits = model(inputs, training=False)
  return optax.softmax_cross_entropy_with_integer_labels(
      logits=logits.astype(jnp.float32),
      labels=targets,
  ).mean()


@nnx.jit
def train_step(
    model: GPT2,
    optimizer: nnx.Optimizer,
    batch: tuple[jax.Array, jax.Array],
) -> jax.Array:
  """Single JIT-compiled forward, backward, and optimizer update step."""
  loss, grads = nnx.value_and_grad(loss_fn)(model, batch)
  optimizer.update(model, grads)
  return loss


@nnx.jit
def eval_step(model: GPT2, batch: tuple[jax.Array, jax.Array]) -> jax.Array:
  """Computes validation loss on a single batch."""
  return loss_fn(model, batch)


def maybe_init_wandb(cfg: TrainConfig, param_count: int, mesh: Mesh) -> Any:
  """Initializes Weights & Biases if enabled and WANDB_API_KEY is present."""
  if cfg.wandb_mode == "disabled":
    return None
  if cfg.wandb_mode == "auto" and not os.environ.get("WANDB_API_KEY"):
    logger.info("WANDB_API_KEY not set; skipping W&B logging.")
    return None

  import wandb

  wandb.login(key=os.environ["WANDB_API_KEY"], relogin=True)
  safe_id = re.sub(r"[^a-zA-Z0-9_-]", "-", cfg.run_name)[:64]

  return wandb.init(
      project=cfg.wandb_project,
      name=cfg.run_name,
      id=safe_id,
      resume="allow",
      config={
          "architecture": cfg.model_variant,
          "parameters": param_count,
          "dataset": cfg.data_mode,
          "data_loader": "grain",
          "attention": "vanilla_nnx_mha",
          "remat": False,
          "orchestrator": "pathways-on-cloud",
          "num_devices": len(jax.devices()),
          "mesh_shape": dict(mesh.shape),
          "seqlen": cfg.seqlen,
          "batch_size": cfg.batch_size,
          "tokens_per_step": cfg.tokens_per_step,
          "max_steps": cfg.max_steps,
          "total_tokens": cfg.max_steps * cfg.tokens_per_step,
          "learning_rate": cfg.learning_rate,
          "min_learning_rate_ratio": cfg.min_learning_rate_ratio,
          "weight_decay": cfg.weight_decay,
          "dtype": cfg.dtype,
          "param_dtype": cfg.param_dtype,
      },
  )


def _flush_metrics_to_gcs(
    checkpoint_dir: str, records: list[dict[str, float]]
) -> None:
  if not checkpoint_dir or not checkpoint_dir.startswith("gs://"):
    return
  try:
    from google.cloud import storage

    uri = checkpoint_dir.rstrip("/") + "/metrics.jsonl"
    bucket_name, blob_path = uri[len("gs://") :].split("/", 1)
    payload = "\n".join(json.dumps(r) for r in records) + "\n"
    storage.Client().bucket(bucket_name).blob(blob_path).upload_from_string(
        payload, content_type="application/x-ndjson"
    )
  except Exception as exc:
    logger.warning("Failed to flush metrics.jsonl to GCS: %s", exc)


def run_training(cfg: TrainConfig) -> dict[str, Any]:
  """Runs the complete single-controller GPT-2 training loop on Pathways."""
  initialize_runtime()

  devices = jax.devices()
  slices = sorted({getattr(d, "slice_index", 0) for d in devices})
  logger.info(
      "Connected to %d devices across %d slice(s) (process_index=%d)",
      len(devices),
      len(slices),
      jax.process_index(),
  )

  if cfg.batch_size % len(devices) != 0:
    raise ValueError(
        f"batch_size ({cfg.batch_size}) must be divisible by"
        f" num_devices ({len(devices)})"
    )

  mesh = build_device_mesh()
  batch_sharding = NamedSharding(mesh, P(("data", "fsdp"), None))
  logger.info("Device mesh: %s", dict(mesh.shape))

  tokenizer = tiktoken.get_encoding("gpt2")
  model_cfg = get_model_config(
      cfg.model_variant,
      seqlen=cfg.seqlen,
      vocab_size=tokenizer.n_vocab,
      dropout_rate=cfg.dropout_rate,
      dtype=cfg.dtype,
      param_dtype=cfg.param_dtype,
  )

  lr_schedule = build_lr_schedule(cfg)
  tx = build_optimizer(cfg)

  t_init = time.perf_counter()
  model, optimizer = create_sharded_model_and_optimizer(
      model_cfg, tx, mesh, seed=cfg.seed
  )
  param_count = count_parameters(model)
  logger.info(
      "Initialized %s with %s parameters (%.2fs)",
      model_cfg.name,
      f"{param_count:,}",
      time.perf_counter() - t_init,
  )

  ckpt_manager = create_checkpoint_manager(
      cfg.checkpoint_dir,
      max_to_keep=cfg.max_checkpoints_to_keep,
      save_interval_steps=cfg.checkpoint_every,
  )
  start_step = 0
  if cfg.resume_from_checkpoint and ckpt_manager is not None:
    start_step = restore_latest_checkpoint(ckpt_manager, model, optimizer)

  wandb_run = maybe_init_wandb(cfg, param_count, mesh)
  tpu_collector = (
      CloudTPUMetricsCollector(poll_interval_secs=60)
      if wandb_run is not None
      else None
  )

  train_loader, val_loader = create_dataloaders(
      mode=cfg.data_mode,
      seqlen=cfg.seqlen,
      batch_size=cfg.batch_size,
      vocab_size=tokenizer.n_vocab,
      data_dir=cfg.data_dir,
      gcs_data_prefix=cfg.gcs_data_prefix,
      seed=cfg.seed + start_step,
      worker_count=cfg.grain_workers,
      read_threads=cfg.grain_read_threads,
      prefetch_buffer_size=cfg.grain_prefetch_buffer_size,
  )
  train_iter = iter(train_loader)
  val_iter = iter(val_loader)

  flops_per_step = model_cfg.estimate_flops_per_token() * cfg.tokens_per_step
  cluster_peak_flops = TPU_V5E_PEAK_BF16_FLOPS * len(devices)

  history: list[dict[str, float]] = []
  window_losses: list[jax.Array] = []
  last_loss = float("nan")
  last_val_loss = float("nan")

  try:
    with jax.set_mesh(mesh):
      window_start = time.perf_counter()
      window_steps = 0

      for step in range(start_step + 1, cfg.max_steps + 1):
        batch = jax.device_put(next(train_iter), batch_sharding)

        t0 = time.perf_counter()
        loss = train_step(model, optimizer, batch)

        if step == start_step + 1:
          loss_val = float(loss)
          compile_s = time.perf_counter() - t0
          last_loss = loss_val
          logger.info(
              "Step %d/%d (compile+run) | train_loss=%.4f | elapsed=%.2fs",
              step,
              cfg.max_steps,
              loss_val,
              compile_s,
          )
          history.append({"step": float(step), "train_loss": loss_val})
          if wandb_run is not None:
            wandb_run.log(
                {
                    "train_loss": loss_val,
                    "lr": float(lr_schedule(step - 1)),
                    "tokens_seen": step * cfg.tokens_per_step,
                },
                step=step,
            )
          window_start = time.perf_counter()
          window_steps = 0
        else:
          window_losses.append(loss)
          window_steps += 1
          if step % cfg.log_every == 0 or step == cfg.max_steps:
            avg_loss = float(np.mean(jax.device_get(window_losses)))
            window_losses.clear()
            elapsed = max(1e-6, time.perf_counter() - window_start)
            sec_per_step = elapsed / max(1, window_steps)
            tok_per_sec = cfg.tokens_per_step / sec_per_step
            tok_per_sec_per_dev = tok_per_sec / len(devices)
            mfu = (flops_per_step / sec_per_step) / cluster_peak_flops
            last_loss = avg_loss

            logger.info(
                "Step %d/%d | train_loss=%.4f | %.3fs/step | %.0f tok/s"
                " (%.0f tok/s/dev) | MFU=%.1f%%",
                step,
                cfg.max_steps,
                avg_loss,
                sec_per_step,
                tok_per_sec,
                tok_per_sec_per_dev,
                100.0 * mfu,
            )
            history.append(
                {
                    "step": float(step),
                    "train_loss": avg_loss,
                    "tok_per_sec": tok_per_sec,
                    "mfu": mfu,
                }
            )
            if wandb_run is not None:
              wb_payload = {
                  "train_loss": avg_loss,
                  "lr": float(lr_schedule(step - 1)),
                  "tokens_seen": step * cfg.tokens_per_step,
                  "sec_per_step": sec_per_step,
                  "tokens_per_sec": tok_per_sec,
                  "tokens_per_sec_per_device": tok_per_sec_per_dev,
                  "mfu": mfu,
              }
              if tpu_collector is not None:
                wb_payload.update(tpu_collector.latest())
              wandb_run.log(wb_payload, step=step)
            window_start = time.perf_counter()
            window_steps = 0

        if cfg.eval_every > 0 and (
            step % cfg.eval_every == 0 or step == cfg.max_steps
        ):
          val_losses = [
              float(
                  eval_step(
                      model, jax.device_put(next(val_iter), batch_sharding)
                  )
              )
              for _ in range(cfg.eval_steps)
          ]
          last_val_loss = float(np.mean(val_losses))
          logger.info(
              "Step %d/%d | val_loss=%.4f (over %d batches)",
              step,
              cfg.max_steps,
              last_val_loss,
              cfg.eval_steps,
          )
          history.append({"step": float(step), "val_loss": last_val_loss})
          _flush_metrics_to_gcs(cfg.checkpoint_dir, history)
          if wandb_run is not None:
            wandb_run.log({"val_loss": last_val_loss}, step=step)
          window_start = time.perf_counter()
          window_steps = 0

        if ckpt_manager is not None and (
            step % cfg.checkpoint_every == 0 or step == cfg.max_steps
        ):
          save_checkpoint(
              ckpt_manager,
              step,
              model,
              optimizer,
              force=(step == cfg.max_steps),
          )

    if ckpt_manager is not None:
      ckpt_manager.wait_until_finished()
      logger.info("All checkpoints finished writing to %s.", cfg.checkpoint_dir)

    sample = generate_text(
        model,
        tokenizer,
        mesh,
        cfg.generate_prompt,
        max_tokens=cfg.generate_tokens,
        top_k=cfg.top_k,
        seed=cfg.seed,
    )
    logger.info("Final generated text:\n%s", sample)

    if cfg.verify_restore_after_train and ckpt_manager is not None:
      logger.info(
          "Verifying Orbax checkpoint restore from %s ...", cfg.checkpoint_dir
      )
      fresh_model, fresh_opt = create_sharded_model_and_optimizer(
          model_cfg, tx, mesh, seed=cfg.seed + 999
      )
      restored_step = restore_latest_checkpoint(
          ckpt_manager, fresh_model, fresh_opt
      )
      vbatch = jax.device_put(next(val_iter), batch_sharding)
      with jax.set_mesh(mesh):
        orig_v = float(eval_step(model, vbatch))
        rest_v = float(eval_step(fresh_model, vbatch))
      logger.info(
          "Checkpoint restore verified (step=%d): orig_loss=%.6f,"
          " restored_loss=%.6f",
          restored_step,
          orig_v,
          rest_v,
      )
      if abs(orig_v - rest_v) > 1e-4:
        raise RuntimeError(
            f"Restored checkpoint loss mismatch: {orig_v} vs {rest_v}"
        )

  finally:
    if tpu_collector is not None:
      tpu_collector.close()
    if ckpt_manager is not None:
      ckpt_manager.close()
    if wandb_run is not None:
      wandb_run.finish()

  return {
      "model_variant": cfg.model_variant,
      "param_count": param_count,
      "final_train_loss": last_loss,
      "final_val_loss": last_val_loss,
      "history": history,
  }


def parse_args(argv: list[str] | None = None) -> TrainConfig:
  parser = argparse.ArgumentParser(
      description="Pretrain GPT-2 with Flax NNX + Grain on Pathways on Cloud"
  )
  parser.add_argument(
      "--model",
      dest="model_variant",
      choices=sorted(MODEL_PRESETS.keys()),
      default="gpt2",
  )
  parser.add_argument("--run-name", default="")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--seqlen", type=int, default=1024)
  parser.add_argument("--dropout-rate", type=float, default=0.0)
  parser.add_argument("--dtype", default="bfloat16")
  parser.add_argument("--param-dtype", default="float32")

  parser.add_argument("--batch-size", type=int, default=0)
  parser.add_argument("--max-steps", type=int, default=0)
  parser.add_argument("--warmup-steps", type=int, default=500)
  parser.add_argument("--learning-rate", type=float, default=0.0)
  parser.add_argument("--min-learning-rate-ratio", type=float, default=0.0)
  parser.add_argument("--weight-decay", type=float, default=0.1)
  parser.add_argument("--grad-clip-norm", type=float, default=1.0)

  parser.add_argument(
      "--data-mode", choices=["openwebtext", "synthetic"], default="openwebtext"
  )
  parser.add_argument("--data-dir", default="/tmp/openwebtext")
  parser.add_argument("--gcs-data-prefix", default="")
  parser.add_argument("--grain-workers", type=int, default=4)
  parser.add_argument("--grain-read-threads", type=int, default=4)
  parser.add_argument("--grain-prefetch-buffer-size", type=int, default=8)

  parser.add_argument("--log-every", type=int, default=100)
  parser.add_argument("--eval-every", type=int, default=1000)
  parser.add_argument("--eval-steps", type=int, default=10)
  parser.add_argument("--generate-tokens", type=int, default=64)
  parser.add_argument("--generate-prompt", default="Once upon a time")

  parser.add_argument("--checkpoint-dir", default="")
  parser.add_argument("--checkpoint-every", type=int, default=5000)
  parser.add_argument("--max-checkpoints-to-keep", type=int, default=3)
  parser.add_argument("--no-resume", action="store_true")
  parser.add_argument("--verify-restore-after-train", action="store_true")

  parser.add_argument("--wandb-project", default="GPT2-pretraining")
  parser.add_argument(
      "--wandb-mode", choices=["auto", "online", "disabled"], default="auto"
  )

  args = parser.parse_args(argv)
  preset = MODEL_PRESETS[args.model_variant]

  return TrainConfig(
      model_variant=args.model_variant,
      run_name=args.run_name or f"{args.model_variant}-pathways",
      seed=args.seed,
      seqlen=args.seqlen,
      dropout_rate=args.dropout_rate,
      dtype=args.dtype,
      param_dtype=args.param_dtype,
      batch_size=(
          args.batch_size
          if args.batch_size > 0
          else int(preset["default_batch_size"])
      ),
      max_steps=(
          args.max_steps
          if args.max_steps > 0
          else int(preset["default_max_steps"])
      ),
      warmup_steps=args.warmup_steps,
      learning_rate=(
          args.learning_rate
          if args.learning_rate > 0.0
          else float(preset["default_lr"])
      ),
      min_learning_rate_ratio=args.min_learning_rate_ratio,
      weight_decay=args.weight_decay,
      grad_clip_norm=args.grad_clip_norm,
      data_mode=args.data_mode,
      data_dir=args.data_dir,
      gcs_data_prefix=args.gcs_data_prefix,
      grain_workers=args.grain_workers,
      grain_read_threads=args.grain_read_threads,
      grain_prefetch_buffer_size=args.grain_prefetch_buffer_size,
      log_every=args.log_every,
      eval_every=args.eval_every,
      eval_steps=args.eval_steps,
      generate_tokens=args.generate_tokens,
      generate_prompt=args.generate_prompt,
      checkpoint_dir=args.checkpoint_dir,
      checkpoint_every=args.checkpoint_every,
      max_checkpoints_to_keep=args.max_checkpoints_to_keep,
      resume_from_checkpoint=not args.no_resume,
      verify_restore_after_train=args.verify_restore_after_train,
      wandb_project=args.wandb_project,
      wandb_mode=args.wandb_mode,
  )


def main() -> None:
  cfg = parse_args()
  run_training(cfg)


if __name__ == "__main__":
  main()
