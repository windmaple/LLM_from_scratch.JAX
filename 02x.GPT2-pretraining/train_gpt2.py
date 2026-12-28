"""Train GPT-2 (Small / Medium / Large / XL) on Cloud TPU using Flax NNX.

Adapted from `GPT2_pretrain.ipynb` with memory and scaling optimizations so
GPT-2 Large (774M) and GPT-2 XL (1.55B) train cleanly on a TPU v5e-8 (16 GB
HBM/chip, 128 GB total):

  1. 1D FSDP (ZeRO-3) across all chips along `d_model` / `d_ff` / `vocab`
     (never sharding `num_heads`, so GPT-2 XL's 25 heads work natively).
  2. Gradient / activation checkpointing (`nnx.remat`) with configurable policy
     (`nothing`, `dots`, `offload`, or `none`).
  3. Scanned Transformer layers (`nnx.vmap` + `nnx.scan`) for ~15x faster XLA
     compilation and clean layer-wise rematerialization.
  4. Fused QKV + Pallas TPU FlashAttention (`flash_attention`, with automatic
     fallback to `jax.nn.dot_product_attention(..., is_causal=True)`).
  5. Chunked linear cross-entropy (`lax.scan` + `jax.checkpoint`) so the full
     `(B, T, V)` float32 logits tensor is never materialized in HBM.
  6. On-device gradient accumulation (`jax.lax.scan` microbatching inside
     `@nnx.jit`) to reach large effective batch sizes at low peak HBM.
  7. In-place state buffer donation (`donate_argnums=(0, 1)`) + BF16 Adam
     first-moment (`mu_dtype=jnp.bfloat16`) + sharded zero-copy initialization.
  8. Vocab padding to multiple of 128 (`50257 -> 50304`), linear warmup +
     cosine decay, global grad norm clipping, GPT-2 residual init scaling, and
     sharded Orbax checkpoint save/restore.

Example usage on TPU v5e-8 (`node-13`):
  python train_gpt2.py --variant GPT2-large --max_steps 100 --eval_every 50
  python train_gpt2.py --variant GPT2-xl    --max_steps 100 --eval_every 50
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import queue
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from typing import Literal

# Enable persistent XLA compilation cache before importing JAX.
_DEFAULT_CACHE_DIR = os.path.expanduser("~/data/jax_cache")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", _DEFAULT_CACHE_DIR)

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import tiktoken
from flax import nnx
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

try:
    from jax.experimental.pallas.ops.tpu import flash_attention as pallas_flash_attn
except Exception:
    pallas_flash_attn = None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RAW_VOCAB_SIZE = 50257
PADDED_VOCAB_SIZE = 50304  # 393 * 128: TPU MXU tile + 8-way FSDP friendly

GPT2_VARIANTS = {
    "GPT2": dict(
        num_layers=12,
        num_heads=12,
        embed_dim=768,
        init_lr=6e-4,
        microbatch_size=64,
        grad_accum_steps=8,
        remat_policy="none",
    ),
    "GPT2-medium": dict(
        num_layers=24,
        num_heads=16,
        embed_dim=1024,
        init_lr=3e-4,
        microbatch_size=32,
        grad_accum_steps=16,
        remat_policy="dots",
    ),
    "GPT2-large": dict(
        num_layers=36,
        num_heads=20,
        embed_dim=1280,
        init_lr=2.5e-4,
        microbatch_size=256,
        grad_accum_steps=2,
        remat_policy="nothing",
        ce_chunk_size=1024,
    ),
    "GPT2-xl": dict(
        num_layers=48,
        num_heads=25,
        embed_dim=1600,
        init_lr=2e-4,
        microbatch_size=40,
        grad_accum_steps=13,
        remat_policy="dots",
        ce_chunk_size=1024,
    ),
}


@dataclass(frozen=True)
class GPT2Config:
    variant: str = "GPT2-xl"
    vocab_size: int = PADDED_VOCAB_SIZE
    raw_vocab_size: int = RAW_VOCAB_SIZE
    seqlen: int = 1024
    num_layers: int = 48
    num_heads: int = 25
    embed_dim: int = 1600
    feed_forward_dim: int = 6400
    dropout_rate: float = 0.0
    remat_policy: str = "dots"     # "nothing" | "dots" | "offload" | "none"
    attention_impl: str = "xla"    # "xla" (fastest for head_dim=64) | "flash"
    ce_chunk_size: int = 1024      # chunk length along seqlen for linear CE


def get_remat_policy(name: str):
    if name == "nothing":
        return jax.checkpoint_policies.nothing_saveable
    if name == "dots":
        return jax.checkpoint_policies.dots_with_no_batch_dims_saveable
    if name == "offload":
        return jax.checkpoint_policies.offload_dot_with_no_batch_dims(
            "device", "pinned_host"
        )
    if name == "none":
        return None
    raise ValueError(f"Unknown remat_policy: {name!r}")


# ---------------------------------------------------------------------------
# Model (pure Flax NNX + 1D FSDP sharding + scanned layers + remat + FlashAttn)
# ---------------------------------------------------------------------------

def apply_dropout(
    x: jax.Array, rate: float, rng: jax.Array | None, training: bool
) -> jax.Array:
    if not training or rate == 0.0 or rng is None:
        return x
    keep_prob = 1.0 - rate
    mask = jax.random.bernoulli(rng, p=keep_prob, shape=x.shape)
    return jnp.where(mask, x / keep_prob, 0.0).astype(x.dtype)


class CausalSelfAttention(nnx.Module):
    """Fused QKV causal multi-head self-attention with FSDP-safe sharding.

    Shards kernels along `embed_dim` / `3 * embed_dim` (both always divisible by
    8 across all GPT-2 variants) rather than `num_heads` (25 for GPT-2 XL).
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        dropout_rate: float,
        attention_impl: str,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ):
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout_rate = dropout_rate
        self.attention_impl = attention_impl
        self.dtype = dtype

        std = 0.02
        resid_std = 0.02 / math.sqrt(2.0 * num_layers)

        self.qkv = nnx.Linear(
            in_features=embed_dim,
            out_features=3 * embed_dim,
            kernel_init=nnx.with_partitioning(
                nnx.initializers.normal(stddev=std), (None, "fsdp")
            ),
            bias_init=nnx.with_partitioning(
                nnx.initializers.zeros_init(), ("fsdp",)
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.proj = nnx.Linear(
            in_features=embed_dim,
            out_features=embed_dim,
            kernel_init=nnx.with_partitioning(
                nnx.initializers.normal(stddev=resid_std), ("fsdp", None)
            ),
            bias_init=nnx.with_partitioning(
                nnx.initializers.zeros_init(), ("fsdp",)
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(
        self, x: jax.Array, rng: jax.Array | None = None, training: bool = False
    ) -> jax.Array:
        bsz, seq_len, _ = x.shape
        x = jax.lax.with_sharding_constraint(x, P("fsdp", None, None))
        qkv = self.qkv(x)
        qkv = jax.lax.with_sharding_constraint(qkv, P("fsdp", None, None))
        q, k, v = jnp.split(qkv, 3, axis=-1)

        # (B, T, H, D)
        q = q.reshape(bsz, seq_len, self.num_heads, self.head_dim)
        k = k.reshape(bsz, seq_len, self.num_heads, self.head_dim)
        v = v.reshape(bsz, seq_len, self.num_heads, self.head_dim)

        use_pallas_flash = (
            self.attention_impl == "flash"
            and pallas_flash_attn is not None
            and jax.default_backend() == "tpu"
            and seq_len % 128 == 0
        )

        if use_pallas_flash:
            # Pallas TPU flash_attention expects (B, H, T, D)
            qt = jnp.transpose(q, (0, 2, 1, 3))
            kt = jnp.transpose(k, (0, 2, 1, 3))
            vt = jnp.transpose(v, (0, 2, 1, 3))
            scale = self.head_dim ** -0.5

            def _local_flash(ql, kl, vl):
                return pallas_flash_attn.flash_attention(
                    ql, kl, vl, causal=True, sm_scale=scale
                )

            out = jax.shard_map(
                _local_flash,
                in_specs=(
                    P("fsdp", None, None, None),
                    P("fsdp", None, None, None),
                    P("fsdp", None, None, None),
                ),
                out_specs=P("fsdp", None, None, None),
                check_vma=False,
            )(qt, kt, vt)
            out = jnp.transpose(out, (0, 2, 1, 3))  # back to (B, T, H, D)
        else:
            out = jax.nn.dot_product_attention(q, k, v, is_causal=True)

        out = out.reshape(bsz, seq_len, self.embed_dim)
        out = jax.lax.with_sharding_constraint(out, P("fsdp", None, None))
        out = self.proj(out)
        out = jax.lax.with_sharding_constraint(out, P("fsdp", None, None))
        out = apply_dropout(out, self.dropout_rate, rng, training)
        return out


class TransformerBlock(nnx.Module):
    """Pre-LayerNorm GPT-2 Transformer block."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        num_layers: int,
        dropout_rate: float,
        attention_impl: str,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ):
        self.dropout_rate = dropout_rate
        std = 0.02
        resid_std = 0.02 / math.sqrt(2.0 * num_layers)

        self.layer_norm1 = nnx.LayerNorm(
            num_features=embed_dim,
            epsilon=1e-5,
            scale_init=nnx.with_partitioning(
                nnx.initializers.ones_init(), ("fsdp",)
            ),
            bias_init=nnx.with_partitioning(
                nnx.initializers.zeros_init(), ("fsdp",)
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.attn = CausalSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout_rate=dropout_rate,
            attention_impl=attention_impl,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.layer_norm2 = nnx.LayerNorm(
            num_features=embed_dim,
            epsilon=1e-5,
            scale_init=nnx.with_partitioning(
                nnx.initializers.ones_init(), ("fsdp",)
            ),
            bias_init=nnx.with_partitioning(
                nnx.initializers.zeros_init(), ("fsdp",)
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.linear1 = nnx.Linear(
            in_features=embed_dim,
            out_features=ff_dim,
            kernel_init=nnx.with_partitioning(
                nnx.initializers.normal(stddev=std), (None, "fsdp")
            ),
            bias_init=nnx.with_partitioning(
                nnx.initializers.zeros_init(), ("fsdp",)
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.linear2 = nnx.Linear(
            in_features=ff_dim,
            out_features=embed_dim,
            kernel_init=nnx.with_partitioning(
                nnx.initializers.normal(stddev=resid_std), ("fsdp", None)
            ),
            bias_init=nnx.with_partitioning(
                nnx.initializers.zeros_init(), ("fsdp",)
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(
        self,
        inputs: jax.Array,
        rng: jax.Array | None = None,
        training: bool = False,
    ) -> jax.Array:
        if rng is not None and training and self.dropout_rate > 0.0:
            rng_attn, rng_mlp = jax.random.split(rng)
        else:
            rng_attn = rng_mlp = None

        inputs = jax.lax.with_sharding_constraint(inputs, P("fsdp", None, None))
        x = inputs + self.attn(
            self.layer_norm1(inputs), rng=rng_attn, training=training
        )
        x = jax.lax.with_sharding_constraint(x, P("fsdp", None, None))
        mlp = self.linear1(self.layer_norm2(x))
        mlp = jax.lax.with_sharding_constraint(mlp, P("fsdp", None, None))
        mlp = nnx.gelu(mlp, approximate=True)
        mlp = self.linear2(mlp)
        mlp = jax.lax.with_sharding_constraint(mlp, P("fsdp", None, None))
        mlp = apply_dropout(mlp, self.dropout_rate, rng_mlp, training)
        return jax.lax.with_sharding_constraint(x + mlp, P("fsdp", None, None))


class TokenAndPositionEmbedding(nnx.Module):
    def __init__(
        self,
        seqlen: int,
        vocab_size: int,
        embed_dim: int,
        dtype: jnp.dtype,
        param_dtype: jnp.dtype,
        rngs: nnx.Rngs,
    ):
        self.token_emb = nnx.Embed(
            num_embeddings=vocab_size,
            features=embed_dim,
            embedding_init=nnx.with_partitioning(
                nnx.initializers.normal(stddev=0.02), ("fsdp", None)
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        self.pos_emb = nnx.Embed(
            num_embeddings=seqlen,
            features=embed_dim,
            embedding_init=nnx.with_partitioning(
                nnx.initializers.normal(stddev=0.02), (None, "fsdp")
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        positions = jnp.arange(0, x.shape[1])[None, :]
        out = self.token_emb(x) + self.pos_emb(positions)
        return jax.lax.with_sharding_constraint(out, P("fsdp", None, None))


class GPT2(nnx.Module):
    """GPT-2 with scanned `TransformerBlock`s and `nnx.remat` checkpointing."""

    def __init__(
        self,
        cfg: GPT2Config,
        dtype: jnp.dtype = jnp.bfloat16,
        param_dtype: jnp.dtype = jnp.float32,
        *,
        rngs: nnx.Rngs,
    ):
        self.cfg = cfg
        self.dtype = dtype
        self.param_dtype = param_dtype

        self.embedding_layer = TokenAndPositionEmbedding(
            cfg.seqlen,
            cfg.vocab_size,
            cfg.embed_dim,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

        # Create `num_layers` blocks stacked along leading axis 0 via nnx.vmap.
        # `transform_metadata={nnx.PARTITION_NAME: None}` prepends `None` to
        # every block parameter's FSDP PartitionSpec for the layer axis.
        @nnx.split_rngs(splits=cfg.num_layers)
        @nnx.vmap(
            in_axes=(0,),
            out_axes=0,
            transform_metadata={nnx.PARTITION_NAME: None},
        )
        def create_blocks(block_rngs: nnx.Rngs):
            return TransformerBlock(
                embed_dim=cfg.embed_dim,
                num_heads=cfg.num_heads,
                ff_dim=cfg.feed_forward_dim,
                num_layers=cfg.num_layers,
                dropout_rate=cfg.dropout_rate,
                attention_impl=cfg.attention_impl,
                dtype=dtype,
                param_dtype=param_dtype,
                rngs=block_rngs,
            )

        self.blocks = create_blocks(rngs)

        self.layer_norm = nnx.LayerNorm(
            num_features=cfg.embed_dim,
            epsilon=1e-5,
            scale_init=nnx.with_partitioning(
                nnx.initializers.ones_init(), ("fsdp",)
            ),
            bias_init=nnx.with_partitioning(
                nnx.initializers.zeros_init(), ("fsdp",)
            ),
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )

    def encode(
        self,
        inputs: jax.Array,
        rng: jax.Array | None = None,
        training: bool = False,
    ) -> jax.Array:
        """Run embeddings + scanned/rematted Transformer blocks + final LN."""
        if rng is not None and training and self.cfg.dropout_rate > 0.0:
            emb_rng, blocks_rng = jax.random.split(rng)
            layer_rngs = jax.random.split(blocks_rng, self.cfg.num_layers)
        else:
            emb_rng = None
            layer_rngs = None

        x = self.embedding_layer(inputs)
        x = apply_dropout(x, self.cfg.dropout_rate, emb_rng, training)

        policy = get_remat_policy(self.cfg.remat_policy)
        use_remat = training and (self.cfg.remat_policy != "none")

        def run_block(block: TransformerBlock, carry: jax.Array, layer_rng):
            return block(carry, rng=layer_rng, training=training)

        if use_remat:
            run_block = nnx.remat(run_block, policy=policy)

        if layer_rngs is not None:
            @nnx.scan(in_axes=(0, nnx.Carry, 0), out_axes=nnx.Carry)
            def scan_blocks(block, carry, layer_rng):
                return run_block(block, carry, layer_rng)

            x = scan_blocks(self.blocks, x, layer_rngs)
        else:
            @nnx.scan(in_axes=(0, nnx.Carry), out_axes=nnx.Carry)
            def scan_blocks(block, carry):
                return run_block(block, carry, None)

            x = scan_blocks(self.blocks, x)

        return self.layer_norm(x)

    def __call__(
        self,
        inputs: jax.Array,
        rng: jax.Array | None = None,
        training: bool = False,
    ) -> jax.Array:
        """Full forward pass returning logits `(B, T, V)` (used for inference)."""
        h = self.encode(inputs, rng=rng, training=training)
        return self.embedding_layer.token_emb.attend(h)

    def loss(
        self,
        inputs: jax.Array,
        targets: jax.Array,
        rng: jax.Array | None = None,
        training: bool = False,
    ) -> jax.Array:
        """Memory-efficient chunked tied-embedding linear cross-entropy loss.

        Avoids materializing the full `(B_local, seqlen, vocab_size)` float32
        logits tensor in HBM while producing exact gradients.
        """
        h = self.encode(inputs, rng=rng, training=training)  # (B, T, D)
        h = jax.lax.with_sharding_constraint(h, P("fsdp", None, None))
        w_emb = self.embedding_layer.token_emb.embedding[...].astype(self.dtype)

        bsz, seq_len, dim = h.shape
        chunk_size = self.cfg.ce_chunk_size

        if chunk_size <= 0 or chunk_size >= seq_len or (seq_len % chunk_size != 0):
            logits = jnp.einsum("btd,vd->btv", h.astype(self.dtype), w_emb)
            logits = jax.lax.with_sharding_constraint(logits, P("fsdp", None, None))
            return optax.softmax_cross_entropy_with_integer_labels(
                logits=logits.astype(jnp.float32), labels=targets
            ).mean()

        num_chunks = seq_len // chunk_size
        # (num_chunks, B, chunk_size, D) and (num_chunks, B, chunk_size)
        h_chunks = jnp.swapaxes(
            h.reshape(bsz, num_chunks, chunk_size, dim), 0, 1
        )
        y_chunks = jnp.swapaxes(
            targets.reshape(bsz, num_chunks, chunk_size), 0, 1
        )

        @jax.checkpoint
        def chunk_ce(h_c, y_c):
            h_c = jax.lax.with_sharding_constraint(h_c, P("fsdp", None, None))
            y_c = jax.lax.with_sharding_constraint(y_c, P("fsdp", None))
            logits_c = jnp.einsum("btd,vd->btv", h_c.astype(self.dtype), w_emb)
            logits_c = jax.lax.with_sharding_constraint(logits_c, P("fsdp", None, None))
            return optax.softmax_cross_entropy_with_integer_labels(
                logits=logits_c.astype(jnp.float32), labels=y_c
            ).mean()

        def scan_ce(acc, chunk):
            h_c, y_c = chunk
            return acc + chunk_ce(h_c, y_c), None

        total_loss, _ = jax.lax.scan(
            scan_ce, jnp.array(0.0, dtype=jnp.float32), (h_chunks, y_chunks)
        )
        return total_loss / num_chunks


# ---------------------------------------------------------------------------
# Sharded initialization, optimizer, training / eval steps, generation
# ---------------------------------------------------------------------------

def make_lr_schedule(
    init_lr: float, warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.1
):
    warmup_steps = min(warmup_steps, max(1, max_steps // 2))
    decay_steps = max(1, max_steps - warmup_steps)
    warmup = optax.linear_schedule(
        init_value=init_lr * 1e-3,
        end_value=init_lr,
        transition_steps=warmup_steps,
    )
    cosine = optax.cosine_decay_schedule(
        init_value=init_lr,
        decay_steps=decay_steps,
        alpha=min_lr_ratio,
    )
    return optax.join_schedules([warmup, cosine], boundaries=[warmup_steps])


def create_sharded_model_and_optimizer(
    cfg: GPT2Config,
    mesh: jax.sharding.Mesh,
    *,
    init_lr: float,
    warmup_steps: int,
    max_steps: int,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    mu_bf16: bool = True,
    seed: int = 0,
):
    """Initialize GPT-2 + AdamW optimizer directly in FSDP-sharded layout."""
    schedule = make_lr_schedule(init_lr, warmup_steps, max_steps)

    # Apply weight decay only to >=2D weights (not LayerNorm scales / biases).
    def decay_mask(params):
        return jax.tree.map(lambda p: p.ndim >= 2, params)

    tx = optax.chain(
        optax.clip_by_global_norm(grad_clip),
        optax.adamw(
            learning_rate=schedule,
            b1=0.9,
            b2=0.95,
            eps=1e-8,
            weight_decay=weight_decay,
            mask=decay_mask,
            mu_dtype=jnp.bfloat16 if mu_bf16 else jnp.float32,
        ),
    )

    with jax.set_mesh(mesh):
        abstract_model = nnx.eval_shape(
            lambda: GPT2(cfg, rngs=nnx.Rngs(seed))
        )
        model_sharding = nnx.get_named_sharding(nnx.state(abstract_model), mesh)

        @nnx.jit
        def _init():
            m = GPT2(cfg, rngs=nnx.Rngs(seed))
            state = nnx.state(m)
            state = jax.lax.with_sharding_constraint(state, model_sharding)
            nnx.update(m, state)
            opt = nnx.Optimizer(m, tx, wrt=nnx.Param)
            return m, opt

        model, optimizer = _init()

    return model, optimizer, schedule


@functools.partial(nnx.jit, donate_argnums=(0, 1))
def train_step(
    model: GPT2,
    optimizer: nnx.Optimizer,
    x_micro: jax.Array,  # (grad_accum_steps, microbatch_size, seqlen)
    y_micro: jax.Array,  # (grad_accum_steps, microbatch_size, seqlen)
    step_rng: jax.Array,
):
    """Single optimizer step with on-device microbatch gradient accumulation."""
    grad_accum_steps = x_micro.shape[0]
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)

    def micro_loss(p, x_mb, y_mb, mb_rng):
        m = nnx.merge(graphdef, p, rest)
        return m.loss(x_mb, y_mb, rng=mb_rng, training=True)

    value_and_grad = jax.value_and_grad(micro_loss)
    mb_rngs = jax.random.split(step_rng, grad_accum_steps)

    if grad_accum_steps == 1:
        loss, grads = value_and_grad(params, x_micro[0], y_micro[0], mb_rngs[0])
    else:
        init_grads = jax.tree.map(jnp.zeros_like, params)
        init_loss = jnp.array(0.0, dtype=jnp.float32)

        def accum_body(carry, slc):
            acc_grads, acc_loss = carry
            x_mb, y_mb, mb_rng = slc
            l, g = value_and_grad(params, x_mb, y_mb, mb_rng)
            acc_grads = jax.tree.map(jnp.add, acc_grads, g)
            return (acc_grads, acc_loss + l), None

        (acc_grads, acc_loss), _ = jax.lax.scan(
            accum_body, (init_grads, init_loss), (x_micro, y_micro, mb_rngs)
        )
        grads = jax.tree.map(lambda g: g / grad_accum_steps, acc_grads)
        loss = acc_loss / grad_accum_steps

    grad_norm = optax.global_norm(grads)
    optimizer.update(model, grads)
    return loss, grad_norm


@nnx.jit
def eval_step(model: GPT2, x: jax.Array, y: jax.Array) -> jax.Array:
    return model.loss(x, y, rng=None, training=False)


def generate_text(
    model: GPT2,
    tokenizer,
    mesh: jax.sharding.Mesh,
    prompt: str,
    max_new_tokens: int = 64,
    top_k: int = 20,
    temperature: float = 0.8,
    seed: int = 0,
) -> str:
    """Simple top-k autoregressive sampling (pads batch to num_devices for FSDP)."""
    cfg = model.cfg
    num_devices = jax.device_count()
    eos_id = tokenizer.encode(
        "<|endoftext|>", allowed_special={"<|endoftext|>"}
    )[0]
    tokens = list(tokenizer.encode(prompt)[: cfg.seqlen - 1])
    rng = jax.random.PRNGKey(seed)

    @nnx.jit
    def next_token_step(m: GPT2, padded_batch: jax.Array, pos: jax.Array, key):
        logits = m(padded_batch, training=False)  # (num_devices, seqlen, V)
        # Mask out padded vocab slots >= raw_vocab_size
        token_logits = logits[0, pos, : cfg.raw_vocab_size].astype(jnp.float32)
        token_logits = token_logits / temperature
        top_logits, top_idx = jax.lax.top_k(token_logits, k=top_k)
        probs = jax.nn.softmax(top_logits)
        return jax.random.choice(key, top_idx, p=probs)

    batch_sharding = NamedSharding(mesh, P("fsdp", None))
    generated = []
    with jax.set_mesh(mesh):
        for _ in range(max_new_tokens):
            cur = tokens + generated
            if len(cur) >= cfg.seqlen:
                break
            pos = len(cur) - 1
            buf = np.zeros((num_devices, cfg.seqlen), dtype=np.int32)
            buf[0, : len(cur)] = cur
            buf_dev = jax.device_put(buf, batch_sharding)
            rng, sub = jax.random.split(rng)
            nxt = int(next_token_step(model, buf_dev, jnp.int32(pos), sub))
            if nxt == eos_id:
                break
            generated.append(nxt)

    return tokenizer.decode(tokens + generated)


# ---------------------------------------------------------------------------
# Data loading (memmap + background prefetch thread)
# ---------------------------------------------------------------------------

class MemmapBatchPrefetcher:
    """Samples random OpenWebText chunks in a background thread and shards them."""

    def __init__(
        self,
        bin_path: str,
        seqlen: int,
        microbatch_size: int,
        grad_accum_steps: int,
        sharding: NamedSharding,
        seed: int = 0,
        queue_size: int = 2,
    ):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.n_tokens = len(self.data)
        self.seqlen = seqlen
        self.microbatch_size = microbatch_size
        self.grad_accum_steps = grad_accum_steps
        self.sharding = sharding
        self.rng = np.random.default_rng(seed)
        self.q: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _sample_one(self):
        total = self.grad_accum_steps * self.microbatch_size
        ix = self.rng.integers(0, self.n_tokens - self.seqlen - 1, size=(total,))
        offsets = np.arange(self.seqlen, dtype=np.int64)[None, :]
        idx = ix[:, None] + offsets
        x = self.data[idx].astype(np.int32)
        y = self.data[idx + 1].astype(np.int32)
        x = x.reshape(self.grad_accum_steps, self.microbatch_size, self.seqlen)
        y = y.reshape(self.grad_accum_steps, self.microbatch_size, self.seqlen)
        return x, y

    def _worker(self):
        while not self._stop.is_set():
            batch = self._sample_one()
            while not self._stop.is_set():
                try:
                    self.q.put(batch, timeout=0.2)
                    break
                except queue.Full:
                    continue

    def next_batch(self):
        x, y = self.q.get()
        return jax.device_put((x, y), self.sharding)

    def close(self):
        self._stop.set()
        try:
            while not self.q.empty():
                self.q.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=2.0)


def sample_eval_batch(
    val_data: np.memmap,
    seqlen: int,
    batch_size: int,
    sharding: NamedSharding,
    rng: np.random.Generator,
):
    ix = rng.integers(0, len(val_data) - seqlen - 1, size=(batch_size,))
    offsets = np.arange(seqlen, dtype=np.int64)[None, :]
    idx = ix[:, None] + offsets
    x = val_data[idx].astype(np.int32)
    y = val_data[idx + 1].astype(np.int32)
    return jax.device_put((x, y), sharding)


# ---------------------------------------------------------------------------
# Diagnostics & Sharded Orbax Checkpointing
# ---------------------------------------------------------------------------

def summarize_model_and_sharding(model: GPT2, optimizer: nnx.Optimizer):
    param_leaves = jax.tree.leaves(nnx.state(model, nnx.Param))
    opt_leaves = [
        x for x in jax.tree.leaves(nnx.state(optimizer))
        if isinstance(x, jax.Array)
    ]
    total_params = sum(p.size for p in param_leaves)
    # Exclude positional embeddings for standard non-embedding count
    pos_params = model.embedding_layer.pos_emb.embedding[...].size
    local_param_bytes = sum(
        p.addressable_shards[0].data.nbytes for p in param_leaves
    )
    local_opt_bytes = sum(
        x.addressable_shards[0].data.nbytes for x in opt_leaves
    )
    unsharded_large = [
        (p.shape, str(p.sharding))
        for p in param_leaves
        if p.size > 1024 and "fsdp" not in str(p.sharding)
    ]
    print(f"Total params:           {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"Non-pos-emb params:     {total_params - pos_params:,}")
    print(
        f"Per-chip static HBM:    params={local_param_bytes/1e9:.2f} GB, "
        f"opt={local_opt_bytes/1e9:.2f} GB, "
        f"total={(local_param_bytes + local_opt_bytes)/1e9:.2f} GB"
    )
    if unsharded_large:
        print(f"WARNING: Unsharded large params found: {unsharded_large}")
    else:
        print("FSDP sharding check:    ALL model params sharded across 'fsdp'")
    return total_params


def get_hbm_stats_gb():
    stats = jax.devices()[0].memory_stats()
    if not stats:
        return None
    return {
        "in_use_gb": stats.get("bytes_in_use", 0) / 1e9,
        "peak_gb": stats.get("peak_bytes_in_use", 0) / 1e9,
        "limit_gb": stats.get("bytes_limit", 0) / 1e9,
    }


def save_sharded_checkpoint(
    ckpt_dir: str,
    model: GPT2,
    cfg: GPT2Config,
    step: int,
    optimizer: nnx.Optimizer | None = None,
):
    ckpt_dir = os.path.abspath(ckpt_dir)
    weights_dir = os.path.join(ckpt_dir, "weights")
    opt_dir = os.path.join(ckpt_dir, "opt")
    os.makedirs(ckpt_dir, exist_ok=True)
    if os.path.exists(weights_dir):
        shutil.rmtree(weights_dir)
    ckptr = ocp.StandardCheckpointer()
    ckptr.save(weights_dir, nnx.to_pure_dict(nnx.state(model, nnx.Param)), force=True)
    if optimizer is not None:
        if os.path.exists(opt_dir):
            shutil.rmtree(opt_dir)
        ckptr.save(opt_dir, nnx.to_pure_dict(nnx.state(optimizer)), force=True)
    ckptr.wait_until_finished()
    with open(os.path.join(ckpt_dir, "meta.json"), "w") as f:
        json.dump({"config": asdict(cfg), "step": step}, f, indent=2)
    print(f"Saved sharded Orbax checkpoint to {ckpt_dir} (step {step})")


def restore_training_state(
    ckpt_dir: str,
    model: GPT2,
    optimizer: nnx.Optimizer | None,
    mesh: jax.sharding.Mesh,
) -> int:
    ckpt_dir = os.path.abspath(ckpt_dir)
    with open(os.path.join(ckpt_dir, "meta.json")) as f:
        meta = json.load(f)
    ckptr = ocp.StandardCheckpointer()
    with jax.set_mesh(mesh):
        m_state = nnx.state(model, nnx.Param)
        m_target = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding),
            nnx.to_pure_dict(m_state),
        )
        restored_m = ckptr.restore(os.path.join(ckpt_dir, "weights"), m_target)
        nnx.replace_by_pure_dict(m_state, restored_m)
        nnx.update(model, m_state)

        opt_dir = os.path.join(ckpt_dir, "opt")
        if optimizer is not None and os.path.exists(opt_dir):
            o_state = nnx.state(optimizer)
            o_target = jax.tree.map(
                lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding)
                if isinstance(x, jax.Array)
                else x,
                nnx.to_pure_dict(o_state),
            )
            restored_o = ckptr.restore(opt_dir, o_target)
            nnx.replace_by_pure_dict(o_state, restored_o)
            nnx.update(optimizer, o_state)
    print(f"Resumed training state from {ckpt_dir} (step {meta['step']})")
    return int(meta["step"])


def restore_sharded_checkpoint(
    ckpt_dir: str, mesh: jax.sharding.Mesh, seed: int = 0
) -> GPT2:
    ckpt_dir = os.path.abspath(ckpt_dir)
    with open(os.path.join(ckpt_dir, "meta.json")) as f:
        meta = json.load(f)
    cfg = GPT2Config(**meta["config"])
    with jax.set_mesh(mesh):
        abstract_model = nnx.eval_shape(lambda: GPT2(cfg, rngs=nnx.Rngs(seed)))
        abstract_state = nnx.state(abstract_model, nnx.Param)
        shardings = nnx.get_named_sharding(abstract_state, mesh)
        target = jax.tree.map(
            lambda s, sh: jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=sh),
            nnx.to_pure_dict(abstract_state),
            nnx.to_pure_dict(shardings),
        )
        ckptr = ocp.StandardCheckpointer()
        restored = ckptr.restore(os.path.join(ckpt_dir, "weights"), target)
        nnx.replace_by_pure_dict(abstract_state, restored)
        nnx.update(abstract_model, abstract_state)
    print(f"Restored sharded checkpoint from {ckpt_dir} (step {meta['step']})")
    return abstract_model


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Pretrain GPT-2 Large/XL on TPU with Flax NNX")
    parser.add_argument("--variant", choices=list(GPT2_VARIANTS.keys()), default="GPT2-xl")
    parser.add_argument("--data_dir", default=os.path.expanduser("~/data/openwebtext"))
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--run_dir", default=None, help="Directory for metrics.jsonl and summary.json")
    parser.add_argument("--microbatch_size", type=int, default=None)
    parser.add_argument("--grad_accum_steps", type=int, default=None)
    parser.add_argument("--remat_policy", choices=["nothing", "dots", "offload", "none"], default=None)
    parser.add_argument("--attention_impl", choices=["xla", "flash"], default="xla")
    parser.add_argument("--ce_chunk_size", type=int, default=None)
    parser.add_argument("--dropout_rate", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--warmup_steps", type=int, default=700)
    parser.add_argument("--max_steps", type=int, default=14062)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--mu_fp32", action="store_true", help="Keep Adam mu in fp32 instead of bf16")
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--eval_every", type=int, default=250)
    parser.add_argument("--eval_batches", type=int, default=16)
    parser.add_argument("--final_eval_batches", type=int, default=64)
    parser.add_argument("--ckpt_every", type=int, default=0, help="Periodic checkpoint interval (0 = only at end if --save_ckpt)")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint_dir if meta.json exists")
    parser.add_argument("--save_ckpt", action="store_true")
    parser.add_argument("--test_restore_and_gen", action="store_true")
    parser.add_argument("--wandb", action="store_true", help="Log metrics to Weights & Biases")
    parser.add_argument("--wandb_run_id", default=None, help="Optional W&B run id to resume")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    preset = GPT2_VARIANTS[args.variant]
    microbatch_size = args.microbatch_size or preset["microbatch_size"]
    grad_accum_steps = args.grad_accum_steps or preset["grad_accum_steps"]
    remat_policy = args.remat_policy or preset["remat_policy"]
    ce_chunk_size = args.ce_chunk_size or preset.get("ce_chunk_size", 256)
    init_lr = args.lr or preset["init_lr"]
    ckpt_dir = args.checkpoint_dir or os.path.expanduser(
        f"~/data/checkpoints/{args.variant.lower()}"
    )
    run_dir = args.run_dir or os.path.expanduser(
        f"~/data/runs/{args.variant.lower()}"
    )
    os.makedirs(run_dir, exist_ok=True)
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    summary_path = os.path.join(run_dir, "summary.json")

    num_devices = jax.device_count()
    assert microbatch_size % num_devices == 0, (
        f"microbatch_size ({microbatch_size}) must be divisible by num_devices ({num_devices})"
    )

    cfg = GPT2Config(
        variant=args.variant,
        num_layers=preset["num_layers"],
        num_heads=preset["num_heads"],
        embed_dim=preset["embed_dim"],
        feed_forward_dim=4 * preset["embed_dim"],
        dropout_rate=args.dropout_rate,
        remat_policy=remat_policy,
        attention_impl=args.attention_impl,
        ce_chunk_size=ce_chunk_size,
    )

    eff_batch = microbatch_size * grad_accum_steps
    tokens_per_step = eff_batch * cfg.seqlen

    print("=" * 72)
    print(f"Variant: {cfg.variant} | Devices: {num_devices} ({jax.devices()[0].device_kind})")
    print(
        f"Layers={cfg.num_layers}, Heads={cfg.num_heads}, Dim={cfg.embed_dim}, "
        f"Seqlen={cfg.seqlen}, Vocab={cfg.vocab_size}"
    )
    print(
        f"Microbatch={microbatch_size} ({microbatch_size // num_devices}/chip) x "
        f"Accum={grad_accum_steps} => Effective batch={eff_batch} "
        f"({tokens_per_step:,} tok/step)"
    )
    print(
        f"Remat={cfg.remat_policy} | Attn={cfg.attention_impl} | "
        f"CE chunk={cfg.ce_chunk_size} | mu_dtype={'fp32' if args.mu_fp32 else 'bf16'}"
    )
    print("=" * 72)

    mesh = jax.make_mesh((num_devices,), ("fsdp",), axis_types=(AxisType.Auto,))
    train_sharding = NamedSharding(mesh, P(None, "fsdp", None))
    eval_sharding = NamedSharding(mesh, P("fsdp", None))

    t0 = time.time()
    model, optimizer, schedule = create_sharded_model_and_optimizer(
        cfg,
        mesh,
        init_lr=init_lr,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        mu_bf16=not args.mu_fp32,
        seed=args.seed,
    )
    total_params = summarize_model_and_sharding(model, optimizer)
    print(f"Sharded init time:      {time.time() - t0:.2f}s")

    # FLOPs/token estimate (6N + 12 * L * d_model * T) for MFU on TPU v5e (197 TF/chip)
    flops_per_token = 6.0 * total_params + 12.0 * cfg.num_layers * cfg.embed_dim * cfg.seqlen
    peak_tflops_total = 197.0 * num_devices  # TPU v5e BF16 peak

    use_wandb = args.wandb
    if use_wandb:
        import wandb
        wandb.init(
            project="GPT2-pretraining",
            id=args.wandb_run_id,
            resume="allow" if args.wandb_run_id else None,
            name=f"{cfg.variant}-v5e8-fsdp-{cfg.remat_policy}",
            config={
                **asdict(cfg),
                "microbatch_size": microbatch_size,
                "grad_accum_steps": grad_accum_steps,
                "effective_batch_size": eff_batch,
                "tokens_per_step": tokens_per_step,
                "init_lr": init_lr,
                "max_steps": args.max_steps,
                "total_params": total_params,
            },
        )

    train_bin = os.path.join(args.data_dir, "train.bin")
    val_bin = os.path.join(args.data_dir, "val.bin")
    if not os.path.exists(train_bin) or not os.path.exists(val_bin):
        raise FileNotFoundError(
            f"Missing train.bin or val.bin in {args.data_dir}. "
            "Stage OpenWebText there first."
        )

    start_step = 0
    if args.resume and os.path.exists(os.path.join(ckpt_dir, "meta.json")):
        start_step = restore_training_state(ckpt_dir, model, optimizer, mesh)

    prefetcher = MemmapBatchPrefetcher(
        train_bin,
        seqlen=cfg.seqlen,
        microbatch_size=microbatch_size,
        grad_accum_steps=grad_accum_steps,
        sharding=train_sharding,
        seed=args.seed + start_step,
    )
    train_memmap = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")

    def run_eval(split_arr=val_data, n_batches=None, eval_seed=1234):
        n_b = n_batches or args.eval_batches
        rng_ev = np.random.default_rng(args.seed + eval_seed)
        losses = []
        for _ in range(n_b):
            vx, vy = sample_eval_batch(
                split_arr, cfg.seqlen, microbatch_size, eval_sharding, rng_ev
            )
            losses.append(float(eval_step(model, vx, vy)))
        return float(np.mean(losses))

    def append_metric(record: dict):
        with open(metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    step_rng = jax.random.PRNGKey(args.seed + 42 + start_step)
    step_times = []
    recent_train_losses = []
    compile_time = None
    xla_peak_hbm_gb = None
    train_wall_start = time.time()
    last_val_loss = None

    with jax.set_mesh(mesh):
        for step in range(start_step + 1, args.max_steps + 1):
            x_micro, y_micro = prefetcher.next_batch()
            step_rng, sub_rng = jax.random.split(step_rng)

            is_first_step = (step == start_step + 1)
            if is_first_step:
                t_c0 = time.perf_counter()
                compiled = train_step.lower(
                    model, optimizer, x_micro, y_micro, sub_rng
                ).compile()
                ma = compiled.memory_analysis()
                if ma is not None:
                    xla_peak_hbm_gb = (
                        ma.temp_size_in_bytes
                        + ma.argument_size_in_bytes
                        + ma.output_size_in_bytes
                        - ma.alias_size_in_bytes
                    ) / 1e9
                compile_time = time.perf_counter() - t_c0

            t_start = time.perf_counter()
            loss, grad_norm = train_step(model, optimizer, x_micro, y_micro, sub_rng)
            loss_val = float(loss)
            gnorm_val = float(grad_norm)
            dt = time.perf_counter() - t_start
            recent_train_losses.append(loss_val)
            if len(recent_train_losses) > 100:
                recent_train_losses.pop(0)

            if is_first_step:
                hbm_str = (
                    f" | XLA peak HBM={xla_peak_hbm_gb:.2f} GB/chip"
                    if xla_peak_hbm_gb is not None else ""
                )
                print(
                    f"Step {step:5d} (first run) | loss={loss_val:.4f} | "
                    f"gnorm={gnorm_val:.3f} | compile={compile_time:.2f}s | "
                    f"run={dt:.2f}s{hbm_str}",
                    flush=True,
                )
                append_metric({"step": step, "train_loss": loss_val, "grad_norm": gnorm_val, "tokens": step * tokens_per_step})
            else:
                step_times.append(dt)
                if step % args.log_every == 0 or step == args.max_steps:
                    recent_dt = float(np.mean(step_times[-args.log_every:]))
                    tok_per_sec = tokens_per_step / recent_dt
                    achieved_tflops = (flops_per_token * tok_per_sec) / 1e12
                    mfu = 100.0 * achieved_tflops / peak_tflops_total
                    lr_now = float(schedule(step - 1))
                    elapsed_h = (time.time() - train_wall_start) / 3600.0
                    eta_h = ((args.max_steps - step) * recent_dt) / 3600.0
                    print(
                        f"Step {step:5d}/{args.max_steps} | loss={loss_val:.4f} | "
                        f"gnorm={gnorm_val:.3f} | lr={lr_now:.2e} | "
                        f"dt={recent_dt*1000:.1f}ms | {tok_per_sec:,.0f} tok/s | "
                        f"MFU={mfu:.1f}% | elapsed={elapsed_h:.2f}h | eta={eta_h:.2f}h",
                        flush=True,
                    )
                    append_metric(
                        {
                            "step": step,
                            "tokens": step * tokens_per_step,
                            "train_loss": loss_val,
                            "grad_norm": gnorm_val,
                            "lr": lr_now,
                            "step_ms": recent_dt * 1000.0,
                            "tokens_per_sec": tok_per_sec,
                            "mfu_pct": mfu,
                            "elapsed_sec": time.time() - train_wall_start,
                        }
                    )
                    if use_wandb:
                        wandb.log(
                            {
                                "train_loss": loss_val,
                                "grad_norm": gnorm_val,
                                "lr": lr_now,
                                "tokens_per_sec": tok_per_sec,
                                "mfu_pct": mfu,
                            },
                            step=step,
                        )

            if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.max_steps):
                val_loss = run_eval(val_data, args.eval_batches, eval_seed=1234)
                last_val_loss = val_loss
                print(f"  [eval] step={step} | val_loss={val_loss:.4f}", flush=True)
                append_metric({"step": step, "tokens": step * tokens_per_step, "val_loss": val_loss})
                if use_wandb:
                    wandb.log({"val_loss": val_loss}, step=step)

            if args.ckpt_every > 0 and step % args.ckpt_every == 0 and step < args.max_steps:
                save_sharded_checkpoint(ckpt_dir, model, cfg, step, optimizer=optimizer)

        # Thorough final train & val evaluation (matching nanoGPT estimate_loss)
        final_train_eval = run_eval(train_memmap, args.final_eval_batches, eval_seed=5678)
        final_val_eval = run_eval(val_data, args.final_eval_batches, eval_seed=1234)
        print(
            f"Final eval ({args.final_eval_batches} batches x {microbatch_size} seqs): "
            f"train_loss={final_train_eval:.4f} | val_loss={final_val_eval:.4f}",
            flush=True,
        )

    prefetcher.close()
    total_wall_sec = time.time() - train_wall_start

    avg_dt = float(np.mean(step_times)) if step_times else 0.0
    tok_s = (tokens_per_step / avg_dt) if avg_dt > 0 else 0.0
    mfu = (100.0 * (flops_per_token * tok_s / 1e12) / peak_tflops_total) if tok_s > 0 else 0.0
    if step_times:
        hbm_str = (
            f"{xla_peak_hbm_gb:.2f} GB/chip"
            if xla_peak_hbm_gb is not None
            else f"{get_hbm_stats_gb()['peak_gb']:.2f} GB/chip"
        )
        print("-" * 72)
        print(
            f"Summary ({cfg.variant}): compile={compile_time:.2f}s | "
            f"steady_step={avg_dt*1000:.1f}ms | throughput={tok_s:,.0f} tok/s | "
            f"MFU={mfu:.1f}% | XLA_peak_HBM={hbm_str} | wall={total_wall_sec/3600:.2f}h",
            flush=True,
        )
        print("-" * 72)

    summary = {
        "variant": cfg.variant,
        "total_params": total_params,
        "max_steps": args.max_steps,
        "tokens_seen": args.max_steps * tokens_per_step,
        "microbatch_size": microbatch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": eff_batch,
        "remat_policy": cfg.remat_policy,
        "ce_chunk_size": cfg.ce_chunk_size,
        "attention_impl": cfg.attention_impl,
        "final_train_loss": final_train_eval,
        "final_train_loss_rolling100": float(np.mean(recent_train_losses)) if recent_train_losses else None,
        "final_val_loss": final_val_eval,
        "compile_sec": compile_time,
        "steady_step_ms": avg_dt * 1000.0,
        "throughput_tok_s": tok_s,
        "mfu_pct": mfu,
        "xla_peak_hbm_gb": xla_peak_hbm_gb,
        "wall_time_sec": total_wall_sec,
        "wall_time_hr": total_wall_sec / 3600.0,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote run summary to {summary_path}", flush=True)

    if args.save_ckpt:
        save_sharded_checkpoint(ckpt_dir, model, cfg, args.max_steps, optimizer=optimizer)

    if args.test_restore_and_gen:
        tokenizer = tiktoken.get_encoding("gpt2")
        target_model = (
            restore_sharded_checkpoint(ckpt_dir, mesh, seed=args.seed)
            if args.save_ckpt
            else model
        )
        sample = generate_text(
            target_model, tokenizer, mesh, prompt="Once upon a time", max_new_tokens=32
        )
        print(f"Sample generation:\n{sample!r}")

    if use_wandb:
        wandb.summary.update(
            {
                "final_train_loss": final_train_eval,
                "final_val_loss": final_val_eval,
                "throughput_tok_s": tok_s,
                "mfu_pct": mfu,
                "xla_peak_hbm_gb": xla_peak_hbm_gb,
                "wall_time_hr": total_wall_sec / 3600.0,
            }
        )
        wandb.finish()


if __name__ == "__main__":
    main()
