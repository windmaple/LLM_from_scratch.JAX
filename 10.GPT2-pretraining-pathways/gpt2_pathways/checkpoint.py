"""Orbax checkpointing integrated with Pathways direct GCS persistence.

When ENABLE_PATHWAYS_PERSISTENCE=1 and pathwaysutils.initialize() has been
called, Orbax routes checkpoint save/restore directly through Pathways workers
to Cloud Storage without funneling model tensors through the CPU controller.
"""

from __future__ import annotations

import logging
import os

import flax.nnx as nnx
import jax
import orbax.checkpoint as ocp

logger = logging.getLogger(__name__)


def create_checkpoint_manager(
    checkpoint_dir: str,
    *,
    max_to_keep: int = 3,
    save_interval_steps: int = 5000,
) -> ocp.CheckpointManager | None:
  """Creates an Orbax CheckpointManager for GCS or local storage."""
  if not checkpoint_dir:
    return None

  if not checkpoint_dir.startswith("gs://"):
    checkpoint_dir = os.path.abspath(checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)

  options = ocp.CheckpointManagerOptions(
      max_to_keep=max_to_keep,
      save_interval_steps=save_interval_steps,
      create=True,
  )
  logger.info("Initialized Orbax CheckpointManager at %s", checkpoint_dir)
  return ocp.CheckpointManager(checkpoint_dir, options=options)


def save_checkpoint(
    manager: ocp.CheckpointManager | None,
    step: int,
    model: nnx.Module,
    optimizer: nnx.Optimizer,
    *,
    force: bool = False,
) -> bool:
  """Saves sharded model and optimizer states via Orbax."""
  if manager is None:
    return False
  item = {
      "model": nnx.to_pure_dict(nnx.state(model)),
      "optimizer": nnx.to_pure_dict(nnx.state(optimizer)),
  }
  saved = manager.save(
      step,
      args=ocp.args.StandardSave(item),
      force=force,
  )
  if saved:
    logger.info("Scheduled checkpoint save at step %d", step)
  return bool(saved)


def restore_latest_checkpoint(
    manager: ocp.CheckpointManager | None,
    model: nnx.Module,
    optimizer: nnx.Optimizer,
) -> int:
  """Restores the latest checkpoint in-place if present, preserving sharding."""
  if manager is None:
    return 0

  latest_step = manager.latest_step()
  if latest_step is None:
    logger.info("No existing checkpoint found; starting from step 0.")
    return 0

  logger.info("Restoring checkpoint from step %d ...", latest_step)
  model_state = nnx.state(model)
  opt_state = nnx.state(optimizer)
  abstract_target = {
      "model": jax.tree_util.tree_map(
          ocp.utils.to_shape_dtype_struct, nnx.to_pure_dict(model_state)
      ),
      "optimizer": jax.tree_util.tree_map(
          ocp.utils.to_shape_dtype_struct, nnx.to_pure_dict(opt_state)
      ),
  }
  restored = manager.restore(
      latest_step,
      args=ocp.args.StandardRestore(abstract_target),
  )

  nnx.replace_by_pure_dict(model_state, restored["model"])
  nnx.replace_by_pure_dict(opt_state, restored["optimizer"])
  nnx.update(model, model_state)
  nnx.update(optimizer, opt_state)
  logger.info("Restored checkpoint from step %d.", latest_step)
  return int(latest_step)
