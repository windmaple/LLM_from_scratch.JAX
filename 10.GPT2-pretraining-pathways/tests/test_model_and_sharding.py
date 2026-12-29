"""Unit tests for simplified GPT-2 Flax NNX model, Grain loader, and training."""

from __future__ import annotations

import os
import tempfile

# Simulate 8 host CPU devices before importing JAX so we can test FSDP sharding.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import flax.nnx as nnx
import jax
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from gpt2_pathways.checkpoint import (
    create_checkpoint_manager,
    restore_latest_checkpoint,
    save_checkpoint,
)
from gpt2_pathways.config import GPT2Config, TrainConfig, get_model_config
from gpt2_pathways.data import (
    OpenWebTextDataSource,
    SyntheticTokenDataSource,
    create_grain_dataloader,
)
from gpt2_pathways.model import (
    GPT2,
    build_device_mesh,
    create_sharded_model_and_optimizer,
)
from gpt2_pathways.train import build_optimizer, eval_step, train_step


@pytest.mark.parametrize(
    ("variant", "expected_params"),
    [
        ("gpt2", 124_439_808),
        ("gpt2-medium", 354_823_168),
        ("gpt2-large", 774_030_080),
        ("gpt2-xl", 1_557_611_200),
    ],
)
def test_exact_gpt2_parameter_counts_and_fsdp_divisibility(
    variant: str, expected_params: int
) -> None:
  """Verifies exact OpenAI/HF param counts and FSDP-8/16 divisibility."""
  cfg = get_model_config(variant)
  mesh = build_device_mesh()
  with jax.set_mesh(mesh):
    abstract_model = nnx.eval_shape(lambda: GPT2(cfg, rngs=nnx.Rngs(0)))
  params = nnx.state(abstract_model, nnx.Param)
  pspecs = nnx.get_partition_spec(params)

  total = sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(params))
  assert total == expected_params

  # Verify every 'fsdp'-sharded axis is divisible by 8 and 16 (2x v5e-8).
  def _check(path, leaf, spec):
    if spec is None:
      return
    for axis_idx, axis_name in enumerate(spec):
      if axis_name == "fsdp":
        dim = leaf.shape[axis_idx]
        assert dim % 8 == 0, f"{variant} {path} dim {dim} not divisible by 8"
        assert dim % 16 == 0, f"{variant} {path} dim {dim} not divisible by 16"

  jax.tree_util.tree_map_with_path(_check, params, pspecs)


def test_grain_openwebtext_and_synthetic_dataloaders() -> None:
  """Tests Grain DataLoader over both a uint16 memmap file and synthetic data."""
  seqlen = 16
  batch_size = 4
  with tempfile.TemporaryDirectory() as tmpdir:
    bin_path = os.path.join(tmpdir, "train.bin")
    tokens = np.arange(500, dtype=np.uint16)
    tokens.tofile(bin_path)

    source = OpenWebTextDataSource(bin_path, seqlen=seqlen)
    assert len(source) == (500 - 1) // seqlen

    # Verify target is input shifted by +1 token.
    x0, y0 = source[0]
    assert np.array_equal(x0, np.arange(0, seqlen, dtype=np.int32))
    assert np.array_equal(y0, np.arange(1, seqlen + 1, dtype=np.int32))

    # Test with Grain worker processes (worker_count=2) to verify pickling.
    loader = create_grain_dataloader(
        source,
        batch_size=batch_size,
        seed=42,
        shuffle=True,
        num_epochs=1,
        worker_count=2,
        read_threads=2,
        prefetch_buffer_size=4,
    )
    bx, by = next(iter(loader))
    assert bx.shape == (batch_size, seqlen)
    assert by.shape == (batch_size, seqlen)
    assert bx.dtype == np.int32
    assert np.array_equal(by, bx + 1)

  synth = SyntheticTokenDataSource(seqlen=seqlen, vocab_size=257, num_records=32)
  synth_loader = create_grain_dataloader(
      synth, batch_size=batch_size, seed=0, worker_count=0
  )
  sx, sy = next(iter(synth_loader))
  assert sx.shape == (batch_size, seqlen)
  assert sy.shape == (batch_size, seqlen)


def test_vanilla_mha_training_step_and_checkpoint_restore() -> None:
  """Tests sharded init, vanilla nnx.MultiHeadAttention train_step, and Orbax."""
  assert len(jax.devices()) == 8
  mesh = build_device_mesh()
  assert mesh.shape == {"data": 1, "fsdp": 8}

  # Odd num_heads=5 (mirrors GPT-2 XL's 25 heads!) with embed_dim divisible by 8.
  model_cfg = GPT2Config(
      name="gpt2-tiny-odd-heads",
      vocab_size=257,
      seqlen=32,
      num_transformer_blocks=2,
      embed_dim=160,  # 5 heads * 32 head_dim; 160 % 8 == 0
      num_heads=5,
      feed_forward_dim=640,
      dropout_rate=0.0,
      dtype="bfloat16",
      param_dtype="float32",
  )
  train_cfg = TrainConfig(
      model_variant="gpt2",
      batch_size=8,
      max_steps=5,
      warmup_steps=1,
      learning_rate=1e-3,
  )

  tx = build_optimizer(train_cfg)
  model, optimizer = create_sharded_model_and_optimizer(model_cfg, tx, mesh, seed=0)

  batch_sharding = NamedSharding(mesh, P(("data", "fsdp"), None))
  synth = SyntheticTokenDataSource(
      seqlen=model_cfg.seqlen, vocab_size=model_cfg.vocab_size, num_records=32
  )
  loader = create_grain_dataloader(
      synth, batch_size=train_cfg.batch_size, seed=42, worker_count=0
  )
  fixed_batch = jax.device_put(next(iter(loader)), batch_sharding)

  losses = []
  with jax.set_mesh(mesh):
    for _ in range(4):
      loss = train_step(model, optimizer, fixed_batch)
      assert np.isfinite(float(loss))
      losses.append(float(loss))

    assert losses[-1] < losses[0], f"Expected loss to drop, got {losses}"

    with tempfile.TemporaryDirectory() as tmpdir:
      mgr = create_checkpoint_manager(tmpdir, max_to_keep=2, save_interval_steps=1)
      assert save_checkpoint(mgr, 4, model, optimizer, force=True)
      mgr.wait_until_finished()

      orig_eval = float(eval_step(model, fixed_batch))

      fresh_model, fresh_opt = create_sharded_model_and_optimizer(
          model_cfg, tx, mesh, seed=99
      )
      step_restored = restore_latest_checkpoint(mgr, fresh_model, fresh_opt)
      assert step_restored == 4
      restored_eval = float(eval_step(fresh_model, fixed_batch))
      assert abs(orig_eval - restored_eval) < 1e-5
      mgr.close()
