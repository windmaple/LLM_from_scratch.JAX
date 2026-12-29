"""Educational Flax NNX GPT-2 model with simple FSDP sharding for Pathways.

Closely follows windmaple/LLM_from_scratch.JAX (02.GPT2-pretraining):
  - Vanilla nnx.MultiHeadAttention with explicit causal mask (no fused kernel)
  - Plain Python loop over TransformerBlock layers (no vmap, scan, or remat)
  - Simple nnx.with_partitioning annotations on embed_dim ('fsdp'), which is
    divisible by 8 and 16 for all 4 GPT-2 sizes including GPT-2 XL (25 heads).
"""

from __future__ import annotations

import math
from typing import Any

import flax.nnx as nnx
import jax
from jax.experimental import mesh_utils
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import optax

from gpt2_pathways.config import GPT2Config


def resolve_dtype(name: str) -> jnp.dtype:
  mapping = {
      "bfloat16": jnp.bfloat16,
      "bf16": jnp.bfloat16,
      "float32": jnp.float32,
      "fp32": jnp.float32,
  }
  key = name.lower()
  if key not in mapping:
    raise ValueError(f"Unsupported dtype: {name!r}")
  return mapping[key]


def build_device_mesh() -> Mesh:
  """Creates a simple 2D ('data', 'fsdp') mesh aligned to TPU slices.

  On 2x v5e-8 slices (16 chips): ('data', 'fsdp') = (2, 8) so FSDP stays inside
  each 8-chip slice over fast ICI while data parallelism spans the 2 slices.
  On a single host/slice: ('data', 'fsdp') = (1, num_devices).
  """
  devices = jax.devices()
  slice_ids = sorted({getattr(d, "slice_index", 0) for d in devices})
  num_slices = max(1, len(slice_ids))
  chips_per_slice = len(devices) // num_slices

  if num_slices > 1 and len(devices) % num_slices == 0:
    device_grid = mesh_utils.create_hybrid_device_mesh(
        (1, chips_per_slice),
        (num_slices, 1),
        devices=devices,
    )
  else:
    device_grid = np.array(devices).reshape((1, len(devices)))

  return Mesh(device_grid, ("data", "fsdp"))


def causal_attention_mask(seq_len: int) -> jax.Array:
  """Returns a lower-triangular causal attention mask of shape (seq_len, seq_len)."""
  return jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))


def _shard_batch(x: jax.Array) -> jax.Array:
  """Keeps activations sharded along the batch axis across all chips (FSDP)."""
  mesh = jax.sharding.get_abstract_mesh()
  if not mesh.empty and x.shape[0] % mesh.size == 0:
    return jax.lax.with_sharding_constraint(x, P(("data", "fsdp"), None, None))
  return x


class TransformerBlock(nnx.Module):
  """Pre-norm GPT-2 transformer block using vanilla nnx.MultiHeadAttention."""

  def __init__(
      self,
      embed_dim: int,
      num_heads: int,
      ff_dim: int,
      dropout_rate: float,
      num_layers: int,
      *,
      layer_norm_eps: float = 1e-6,
      dtype: jnp.dtype = jnp.bfloat16,
      param_dtype: jnp.dtype = jnp.float32,
      rngs: nnx.Rngs,
  ):
    init_std = 0.02
    # Scale residual output projections by 1/sqrt(2*N) per the GPT-2 paper so
    # deep models (36-48 layers for Large/XL) stay stable at initialization.
    residual_std = 0.02 / math.sqrt(2.0 * num_layers)

    self.layer_norm1 = nnx.LayerNorm(
        epsilon=layer_norm_eps,
        num_features=embed_dim,
        scale_init=nnx.with_partitioning(nnx.initializers.ones_init(), ("fsdp",)),
        bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), ("fsdp",)),
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    # Shard Q/K/V and Out along embed_dim ('fsdp') rather than num_heads so
    # every GPT-2 size (including GPT-2 XL with 25 heads) shards cleanly.
    self.mha = nnx.MultiHeadAttention(
        num_heads=num_heads,
        in_features=embed_dim,
        kernel_init=nnx.with_partitioning(
            nnx.initializers.normal(stddev=init_std), ("fsdp", None, None)
        ),
        out_kernel_init=nnx.with_partitioning(
            nnx.initializers.normal(stddev=residual_std), (None, None, "fsdp")
        ),
        bias_init=nnx.with_partitioning(
            nnx.initializers.zeros_init(), (None, None)
        ),
        out_bias_init=nnx.with_partitioning(
            nnx.initializers.zeros_init(), ("fsdp",)
        ),
        decode=False,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.dropout1 = nnx.Dropout(rate=dropout_rate, rngs=rngs)

    self.layer_norm2 = nnx.LayerNorm(
        epsilon=layer_norm_eps,
        num_features=embed_dim,
        scale_init=nnx.with_partitioning(nnx.initializers.ones_init(), ("fsdp",)),
        bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), ("fsdp",)),
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.linear1 = nnx.Linear(
        in_features=embed_dim,
        out_features=ff_dim,
        kernel_init=nnx.with_partitioning(
            nnx.initializers.normal(stddev=init_std), ("fsdp", None)
        ),
        bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), (None,)),
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.linear2 = nnx.Linear(
        in_features=ff_dim,
        out_features=embed_dim,
        kernel_init=nnx.with_partitioning(
            nnx.initializers.normal(stddev=residual_std), (None, "fsdp")
        ),
        bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), ("fsdp",)),
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.dropout2 = nnx.Dropout(rate=dropout_rate, rngs=rngs)

  def __call__(self, inputs: jax.Array, training: bool = False) -> jax.Array:
    inputs = _shard_batch(inputs)
    seq_len = inputs.shape[1]
    attention_output = self.mha(
        inputs_q=self.layer_norm1(inputs),
        mask=causal_attention_mask(seq_len),
        decode=False,
    )
    x = inputs + self.dropout1(attention_output, deterministic=not training)

    mlp_output = self.linear1(self.layer_norm2(x))
    mlp_output = nnx.gelu(mlp_output)
    mlp_output = self.linear2(mlp_output)
    mlp_output = self.dropout2(mlp_output, deterministic=not training)
    return _shard_batch(x + mlp_output)


class TokenAndPositionEmbedding(nnx.Module):
  """GPT-2 token + learned positional embeddings."""

  def __init__(
      self,
      seqlen: int,
      vocab_size: int,
      embed_dim: int,
      *,
      dtype: jnp.dtype = jnp.bfloat16,
      param_dtype: jnp.dtype = jnp.float32,
      rngs: nnx.Rngs,
  ):
    self.token_emb = nnx.Embed(
        num_embeddings=vocab_size,
        features=embed_dim,
        embedding_init=nnx.with_partitioning(
            nnx.initializers.normal(stddev=0.02), (None, "fsdp")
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

  def __call__(self, x: jax.Array) -> tuple[nnx.Embed, jax.Array]:
    positions = jnp.arange(0, x.shape[1])[None, :]
    return self.token_emb, self.token_emb(x) + self.pos_emb(positions)


class GPT2(nnx.Module):
  """GPT-2 language model closely matching 02.GPT2-pretraining in Flax NNX."""

  def __init__(self, config: GPT2Config, rngs: nnx.Rngs):
    self.config = config
    dtype = resolve_dtype(config.dtype)
    param_dtype = resolve_dtype(config.param_dtype)

    self.embedding_layer = TokenAndPositionEmbedding(
        config.seqlen,
        config.vocab_size,
        config.embed_dim,
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )
    self.dropout = nnx.Dropout(rate=config.dropout_rate, rngs=rngs)
    self.transformer_blocks = nnx.List([
        TransformerBlock(
            config.embed_dim,
            config.num_heads,
            config.feed_forward_dim,
            config.dropout_rate,
            config.num_transformer_blocks,
            layer_norm_eps=config.layer_norm_eps,
            dtype=dtype,
            param_dtype=param_dtype,
            rngs=rngs,
        )
        for _ in range(config.num_transformer_blocks)
    ])
    self.layer_norm = nnx.LayerNorm(
        epsilon=config.layer_norm_eps,
        num_features=config.embed_dim,
        scale_init=nnx.with_partitioning(nnx.initializers.ones_init(), ("fsdp",)),
        bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), ("fsdp",)),
        dtype=dtype,
        param_dtype=param_dtype,
        rngs=rngs,
    )

  def __call__(self, inputs: jax.Array, training: bool = False) -> jax.Array:
    token_embedding, x = self.embedding_layer(inputs)
    x = _shard_batch(x)
    x = self.dropout(x, deterministic=not training)
    for transformer_block in self.transformer_blocks:
      x = transformer_block(x, training=training)
    x = self.layer_norm(x)
    # Weight tying with token embedding matrix
    return token_embedding.attend(x)


def create_sharded_model_and_optimizer(
    config: GPT2Config,
    tx: optax.GradientTransformation,
    mesh: Mesh,
    seed: int = 0,
) -> tuple[GPT2, nnx.Optimizer]:
  """Initializes GPT2 and nnx.Optimizer directly in FSDP-sharded layout."""

  @nnx.jit
  def _init():
    model = GPT2(config, rngs=nnx.Rngs(seed))
    state = nnx.state(model)
    pspecs = nnx.get_partition_spec(state)
    nnx.update(model, jax.lax.with_sharding_constraint(state, pspecs))
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    return model, optimizer

  with jax.set_mesh(mesh):
    return _init()


def count_parameters(model: GPT2) -> int:
  """Returns exact total trainable parameter count."""
  params = nnx.state(model, nnx.Param)
  leaves = jax.tree_util.tree_leaves(params)
  return int(sum(int(np.prod(x.shape)) for x in leaves if hasattr(x, "shape")))


def generate_text(
    model: GPT2,
    tokenizer: Any,
    mesh: Mesh,
    prompt: str,
    *,
    max_tokens: int = 64,
    top_k: int = 10,
    seed: int = 0,
) -> str:
  """Autoregressively generates text from a GPT2 model using top-k sampling."""
  seqlen = model.config.seqlen
  start_tokens = tokenizer.encode(prompt)[:seqlen]
  eot_id = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]
  replicated = NamedSharding(mesh, P())

  @nnx.jit
  def _sample_next(m: GPT2, padded_tokens: jax.Array, sample_index: jax.Array, rng: jax.Array):
    logits = m(padded_tokens, training=False)
    step_logits = logits[0, sample_index].astype(jnp.float32)
    top_logits, top_indices = jax.lax.top_k(step_logits, k=top_k)
    probs = jax.nn.softmax(top_logits)
    return jax.random.choice(rng, top_indices, p=probs)

  generated: list[int] = []
  rng = jax.random.PRNGKey(seed)

  with jax.set_mesh(mesh):
    for _ in range(max_tokens):
      cur_len = len(start_tokens) + len(generated)
      if cur_len >= seqlen:
        break
      padded = np.zeros((1, seqlen), dtype=np.int32)
      padded[0, :cur_len] = start_tokens + generated
      rng, step_rng = jax.random.split(rng)
      next_tok = int(
          _sample_next(
              model,
              jax.device_put(padded, replicated),
              jax.device_put(np.int32(cur_len - 1), replicated),
              step_rng,
          )
      )
      if next_tok == eot_id:
        break
      generated.append(next_tok)

  return tokenizer.decode(start_tokens + generated)
