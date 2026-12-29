"""On-Policy Distillation (OPD) from Gemma 4 (31B / 26B-A4B) into Gemma 3 1B.

Distills Gemma 4's native thinking format (`<|channel>thought\\n...<channel|>`)
into Gemma 3 1B on GSM8K math reasoning using On-Policy Distillation
(https://thinkingmachines.ai/blog/on-policy-distillation/) in pure JAX +
Flax NNX + Optax + Qwix.

Strict Tunix inference-only boundary:
  - ONLY model definitions, safetensors loaders, and the rollout Sampler are
    imported from Tunix (`tunix.models.gemma3`, `tunix.models.gemma4`,
    `tunix.generate.sampler`).
  - ZERO Tunix training, RL, SFT, PEFT, or distillation modules are used.
  - LoRA adapters are applied via Qwix (`qwix.LoraProvider` +
    `qwix.apply_lora_to_model`), alongside a tiny 3-row trainable embedding
    delta for Gemma 4's thinking control tokens (`98=<|think|>`,
    `100=<|channel>`, `101=<channel|>`), which already exist as unused slots
    (`<unused92/94/95>`) in Gemma 3's 262,144-token vocabulary.
  - Chunked fp32 log-probs and top-K divergence computation, per-token
    reverse-KL objectives, microbatch gradient accumulation, stochastic-rounded
    bf16 AdamW updates, checkpointing, and GSM8K evaluation are implemented
    from scratch in `flax.nnx` + JAX + Optax.

How On-Policy Distillation works (Thinking Machines Lab):
  0. Label-free SFT cold-start (default 256 teacher rollouts):
     Because Gemma 3 1B has never seen Gemma 4's thinking control tokens
     (`98=<|think|>`, `100=<|channel>`, `101=<channel|>`, sitting ~43 logits
     below active tokens as `<unused92/94/95>`), we first sample a small set of
     native thinking completions from the frozen Gemma 4 teacher (using Tunix's
     inference `Sampler`, zero ground-truth labels) and run a brief 48-step pure
     `flax.nnx` SFT warmup so the student cleanly adopts
     `<|channel>thought\\n...<channel|>{answer}<turn|>` from token 0.
  1. Student rollout (on-policy): format each question with Gemma 4's native
     thinking chat template (`enable_thinking=True`) and sample completions
     y ~ pi_S(. | x) from Gemma 3 1B + Qwix LoRA using Tunix's `Sampler`.
     (Gemma 3 and Gemma 4 share identical IDs for all regular text tokens as
     well as <bos>=2, <eos>=1, <pad>=0, <start_of_turn>/<|turn>=105,
     <end_of_turn>/<turn|>=106, and slots 98/100/101.)
  2. Teacher scoring: evaluate frozen Gemma 4 31B-IT (or 26B-A4B-IT) on the
     exact student-generated tokens y_0..y_{C-1} to obtain its per-token
     next-token distribution pi_T(. | x, y_<t).
  3. Per-token OPD update (strictly label-free):
     - `topk_rkl` (default, analytic logit-level OPD):
       Teacher returns its top-K next-token distribution (with residual tail
       mass) at every position of the student's on-policy rollout y. The
       student minimizes skewed reverse KL `(1 - w) * D_KL(pi_S || pi_T) +
       w * D_KL(pi_T || pi_S)` directly through the student's softmax, paired
       with an optional label-free GKD teacher-trace replay microbatch.
     - `sampled_rkl` (single-sample RL-style OPD, discount = 0):
       A_t = stop_gradient(log pi_T(y_t | x, y_<t) - log pi_S(y_t | x, y_<t))
       L(theta) = -E_t[ min(rho_t * A_t, clip(rho_t, 1-eps, 1+eps) * A_t) ]

Note: Ground-truth GSM8K answers are NEVER used in Stage 1 SFT or Stage 2 OPD -
they are only used for passive accuracy logging and held-out test evaluation.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import re
import sys
import time

# Enable persistent XLA compilation cache if available.
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR", os.path.expanduser("~/data/jax_cache")
)

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import qwix
from datasets import load_dataset
from flax import nnx
from huggingface_hub import snapshot_download
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
from transformers import AutoTokenizer

# ONLY inference/model-loading modules from Tunix (NO Tunix training code).
from tunix.generate import sampler as tunix_sampler
from tunix.models.gemma3 import model as gemma3_lib
from tunix.models.gemma3 import params_safetensors as gemma3_st
from tunix.models.gemma4 import config as gemma4_cfg
from tunix.models.gemma4 import params_safetensors as gemma4_st


# ---------------------------------------------------------------------------
# Teacher presets
# ---------------------------------------------------------------------------

TEACHER_PRESETS = {
    "gemma4-31b": dict(
        repo_id="google/gemma-4-31B-it",
        default_dir=os.path.expanduser("~/ext_hdd/models/gemma-4-31B-it"),
        config_fn=gemma4_cfg.ModelConfig.gemma4_31b,
    ),
    "gemma4-26b-a4b": dict(
        repo_id="google/gemma-4-26B-A4B-it",
        default_dir=os.path.expanduser("~/ext_hdd/models/gemma-4-26B-A4B-it"),
        config_fn=gemma4_cfg.ModelConfig.gemma4_26b_a4b,
    ),
}

STUDENT_REPO_ID = "google/gemma-3-1b-it"
STUDENT_DEFAULT_DIR = os.path.expanduser("~/ext_hdd/models/gemma-3-1b-it")


# ---------------------------------------------------------------------------
# Gemma 4 native thinking template & GSM8K evaluator
# ---------------------------------------------------------------------------

# Shared token IDs between Gemma 3 (unused92/94/95) and Gemma 4 native thinking:
THINK_FLAG_ID = 98       # Gemma 4 <|think|>   (Gemma 3 <unused92>)
CHANNEL_START_ID = 100   # Gemma 4 <|channel>  (Gemma 3 <unused94>)
CHANNEL_END_ID = 101     # Gemma 4 <channel|>  (Gemma 3 <unused95>)
THOUGHT_WORD_ID = 45518  # 'thought' in both Gemma 3 and Gemma 4
NEWLINE_ID = 107         # '\n' in both Gemma 3 and Gemma 4
SPECIAL_THINK_IDS = (THINK_FLAG_ID, CHANNEL_START_ID, CHANNEL_END_ID)

SYSTEM_PROMPT = (
    "Think in a single short pass without double-checking or repeating steps. "
    "As soon as you compute the answer, immediately stop thinking and output "
    "ONLY the final number."
)

MATCH_NUMBER = re.compile(r"-?[\d,]*\.?\d+")


def to_number(text: str):
    found = MATCH_NUMBER.findall(text.replace("$", ""))
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


def score_gsm8k_tokens(
    token_ids: np.ndarray | list[int],
    answer: str,
    teacher_tok,
    pad_id: int = 0,
    eos_ids: tuple[int, ...] = (1, 106),
):
    """Score a completion using Gemma 4's unmodified native thinking format.

    Expected format generated from token 0:
      <|channel>thought\\n {non-empty reasoning} <channel|> {final answer}

    Returns (strict_correct, has_thinking_format, lenient_correct).
    """
    target = to_number(answer)
    eos_set = set(eos_ids)
    toks = []
    for x in token_ids:
        tid = int(x)
        if tid == pad_id or tid in eos_set:
            break
        toks.append(tid)

    has_prefix = (
        len(toks) >= 4
        and toks[0] == CHANNEL_START_ID
        and toks[1] == THOUGHT_WORD_ID
        and toks[2] == NEWLINE_ID
    )
    end_idx = toks.index(CHANNEL_END_ID) if CHANNEL_END_ID in toks else -1
    has_format = has_prefix and (end_idx > 3) and (end_idx + 1 < len(toks))

    if has_format:
        final_text = teacher_tok.decode(toks[end_idx + 1 :], skip_special_tokens=True)
        is_correct = to_number(final_text) == target
        lenient_correct = is_correct
    else:
        full_text = teacher_tok.decode(toks, skip_special_tokens=True)
        is_correct = False
        lenient_correct = to_number(full_text) == target

    return float(is_correct), float(has_format), float(lenient_correct)


def format_thinking_prompt_ids(teacher_tok, question: str) -> list[int]:
    """Format prompt with Gemma 4's unmodified `enable_thinking=True` template.

    Both Gemma 3 student and Gemma 4 teacher receive identical token IDs:
      <bos><|turn>system\\n<|think|>\\n{SYSTEM_PROMPT}<turn|>\\n
      <|turn>user\\n{question}<turn|>\\n<|turn>model\\n
    """
    text = teacher_tok.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    return teacher_tok.encode(text, add_special_tokens=False)


def load_gsm8k_examples(split: str, teacher_tok, max_prompt_len: int):
    ds = load_dataset("openai/gsm8k", "main", split=split)
    examples = []
    for row in ds:
        q = row["question"]
        p_ids = format_thinking_prompt_ids(teacher_tok, q)
        if len(p_ids) > max_prompt_len:
            continue
        examples.append(
            {
                "question": q,
                "prompt_ids": p_ids,
                "answer": row["answer"].split("####")[-1].strip(),
            }
        )
    print(
        f"GSM8K {split}: kept {len(examples)}/{len(ds)} examples "
        f"(prompt <= {max_prompt_len} tokens)"
    )
    return examples


def left_pad_prompts(id_lists: list[list[int]], max_prompt_len: int, pad_id: int):
    ids = np.full((len(id_lists), max_prompt_len), pad_id, dtype=np.int32)
    for i, seq in enumerate(id_lists):
        ids[i, -len(seq) :] = seq
    return ids, (ids != pad_id)


# ---------------------------------------------------------------------------
# LoRA adapters via Qwix + 3-row special-token embedding delta
# ---------------------------------------------------------------------------

LORA_MODULE_PATH = (
    ".*q_einsum|.*kv_einsum|.*attn_vec_einsum|.*gate_proj|.*up_proj|.*down_proj"
)


class SpecialTokenEmbedder(nnx.Module):
    """Wraps Gemma 3's Embedder with a trainable delta for Gemma 4 thinking tokens.

    In Gemma 3 1B, unused slots 98/100/101 have 0.83-0.89 cosine similarity with
    neighboring <unused*> embeddings. Adding a sparse (3, D) trainable delta
    marked as `nnx.LoRAParam` lets Gemma 3 cleanly learn `<|think|>`, `<|channel>`,
    and `<channel|>` without copying or unfreezing the full 262k embedding table,
    while keeping `nnx.split(model, nnx.LoRAParam, ...)` and Tunix's Sampler
    hot-swap working seamlessly.
    """

    def __init__(
        self,
        base_embedder,
        token_ids: tuple[int, ...] = SPECIAL_THINK_IDS,
    ):
        self.base = base_embedder
        self.token_ids = tuple(token_ids)
        self.delta = nnx.LoRAParam(
            jnp.zeros((len(self.token_ids), base_embedder.embed_dim), jnp.bfloat16)
        )

    @property
    def embed_dim(self):
        return self.base.embed_dim

    @property
    def num_embed(self):
        return self.base.num_embed

    def encode(self, x):
        out = self.base.encode(x)
        scale = jnp.sqrt(jnp.asarray(self.embed_dim, out.dtype))
        delta_scaled = self.delta[...] * scale
        for i, tid in enumerate(self.token_ids):
            out = out + (x == tid)[..., None].astype(out.dtype) * delta_scaled[i]
        return out

    def decode(self, x):
        logits = self.base.decode(x)
        idx = jnp.array(self.token_ids, dtype=jnp.int32)
        delta_logits = jnp.dot(x, self.delta[...].T)
        return logits.at[..., idx].add(delta_logits)


def apply_lora_to_gemma3(
    model: nnx.Module, rank: int, alpha: float, rngs: nnx.Rngs, mesh=None
) -> nnx.Module:
    """Apply Qwix LoRA to attention/MLP projections + special-token embed delta."""
    # Wrap embedder BEFORE qwix.apply_lora_to_model so Qwix stamps `qwix_path`
    # on SpecialTokenEmbedder (LORA_MODULE_PATH only matches attn/MLP modules).
    model.embedder = SpecialTokenEmbedder(model.embedder, SPECIAL_THINK_IDS)
    provider = qwix.LoraProvider(
        module_path=LORA_MODULE_PATH,
        rank=rank,
        alpha=alpha,
    )
    model = qwix.apply_lora_to_model(
        model, provider, rngs=rngs, **model.get_model_input()
    )
    if mesh is not None:
        state = nnx.state(model)
        pspecs = nnx.get_partition_spec(state)
        sharded_state = jax.tree.map(
            lambda x, p: jax.device_put(x, NamedSharding(mesh, p))
            if isinstance(x, jax.Array)
            else x,
            state,
            pspecs,
        )
        nnx.update(model, sharded_state)
    return model


# ---------------------------------------------------------------------------
# Pure Flax NNX chunked completion log-probs (uses model's own forward + softcap)
# ---------------------------------------------------------------------------

def completion_hidden(
    model: nnx.Module,
    tokens: jax.Array,       # [B, P + C]
    mask: jax.Array,         # [B, P + C] bool
    prompt_len: int,
) -> tuple[jax.Array, jax.Array]:
    """Run backbone once (`skip_lm_head=True`) and slice completion hidden states."""
    _, total_len = tokens.shape
    positions = jnp.maximum(jnp.cumsum(mask, axis=-1) - 1, 0)
    attn_mask = jnp.tril(jnp.ones((total_len, total_len), jnp.bool_))[None] & mask[:, None, :]

    hidden, _ = model(
        tokens,
        positions=positions,
        cache=None,
        attention_mask=attn_mask,
        skip_lm_head=True,
    )
    # Hidden state at position P - 1 + t predicts target token at position P + t.
    return hidden[:, prompt_len - 1 : -1, :], tokens[:, prompt_len:]


def completion_logprobs(
    model: nnx.Module,
    tokens: jax.Array,       # [B, P + C]
    mask: jax.Array,         # [B, P + C] bool
    prompt_len: int,
    chunk_size: int = 64,
) -> jax.Array:
    """Compute per-token log p(o_t | prompt, o_<t) for completion positions.

    Uses `model(..., skip_lm_head=True)` followed by chunked
    `model.compute_final_logits(h_chunk)` (which automatically applies Gemma 4's
    `final_logit_softcap=30.0` while keeping fp32 262k-vocab logits small in HBM).
    """
    h_comp, targets = completion_hidden(model, tokens, mask, prompt_len)
    bsz, comp_len, dim = h_comp.shape

    def _chunk_logp(h_c, t_c):
        logits_c = model.compute_final_logits(h_c).astype(jnp.float32)
        tgt_logits = jnp.take_along_axis(logits_c, t_c[..., None], axis=-1)[..., 0]
        return tgt_logits - jax.nn.logsumexp(logits_c, axis=-1)

    if chunk_size <= 0 or chunk_size >= comp_len or (comp_len % chunk_size != 0):
        return _chunk_logp(h_comp, targets)

    num_chunks = comp_len // chunk_size
    h_chunks = jnp.swapaxes(h_comp.reshape(bsz, num_chunks, chunk_size, dim), 0, 1)
    t_chunks = jnp.swapaxes(targets.reshape(bsz, num_chunks, chunk_size), 0, 1)

    @jax.checkpoint
    def _scan_body(_, chunk):
        h_c, t_c = chunk
        return None, _chunk_logp(h_c, t_c)

    _, logp_chunks = jax.lax.scan(_scan_body, None, (h_chunks, t_chunks))
    return jnp.swapaxes(logp_chunks, 0, 1).reshape(bsz, comp_len)


def teacher_completion_topk(
    model: nnx.Module,
    tokens: jax.Array,       # [B, P + C]
    mask: jax.Array,         # [B, P + C] bool
    prompt_len: int,
    topk: int = 64,
    chunk_size: int = 64,
    max_shared_vocab_id: int = 256000,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return (sampled_tok_logp, topk_ids, topk_logp) for frozen Gemma 4 teacher.

    Evaluates exact fp32 log-probs (including Gemma 4's final_logit_softcap=30.0)
    in chunks and extracts the teacher's top-K next-token distribution per
    position using TPU-friendly `approx_max_k`.
    """
    h_comp, targets = completion_hidden(model, tokens, mask, prompt_len)
    bsz, comp_len, dim = h_comp.shape

    def _chunk_teacher(h_c, t_c):
        logits_c = model.compute_final_logits(h_c).astype(jnp.float32)
        lse = jax.nn.logsumexp(logits_c, axis=-1, keepdims=True)
        logp_all = logits_c - lse
        tok_logp = jnp.take_along_axis(logp_all, t_c[..., None], axis=-1)[..., 0]
        # Mask Gemma-4-only <unused*> slots >= 256000 before top-K selection.
        shared_logp = logp_all.at[..., max_shared_vocab_id:].set(-1e9)
        top_logp, top_ids = jax.lax.approx_max_k(
            shared_logp, k=topk, recall_target=0.99
        )
        return tok_logp, top_ids.astype(jnp.int32), top_logp.astype(jnp.float32)

    if chunk_size <= 0 or chunk_size >= comp_len or (comp_len % chunk_size != 0):
        return _chunk_teacher(h_comp, targets)

    num_chunks = comp_len // chunk_size
    h_chunks = jnp.swapaxes(h_comp.reshape(bsz, num_chunks, chunk_size, dim), 0, 1)
    t_chunks = jnp.swapaxes(targets.reshape(bsz, num_chunks, chunk_size), 0, 1)

    def _scan_body(_, chunk):
        h_c, t_c = chunk
        return None, _chunk_teacher(h_c, t_c)

    _, (tok_lp, top_ids, top_lp) = jax.lax.scan(_scan_body, None, (h_chunks, t_chunks))
    return (
        jnp.swapaxes(tok_lp, 0, 1).reshape(bsz, comp_len),
        jnp.swapaxes(top_ids, 0, 1).reshape(bsz, comp_len, topk),
        jnp.swapaxes(top_lp, 0, 1).reshape(bsz, comp_len, topk),
    )


def student_topk_divergence(
    model: nnx.Module,
    tokens: jax.Array,       # [B, P + C]
    mask: jax.Array,         # [B, P + C] bool
    prompt_len: int,
    t_topk_ids: jax.Array,   # [B, C, K] int32
    t_topk_logp: jax.Array,  # [B, C, K] bf16/fp32
    loss_type: str,          # 'topk_rkl' | 'topk_fkl' | 'topk_jsd'
    fkl_weight: float = 0.0,
    chunk_size: int = 64,
) -> tuple[jax.Array, jax.Array]:
    """Chunked exact per-token divergence on teacher top-K + tail support.

    Returns (per_token_div [B, C], student_sampled_logp [B, C]).
    """
    h_comp, targets = completion_hidden(model, tokens, mask, prompt_len)
    bsz, comp_len, dim = h_comp.shape
    topk = t_topk_ids.shape[-1]

    def _chunk_div(h_c, t_c, ids_c, q_lp_c):
        logits_c = model.compute_final_logits(h_c).astype(jnp.float32)
        lse = jax.nn.logsumexp(logits_c, axis=-1, keepdims=True)
        s_tok_lp = jnp.take_along_axis(logits_c, t_c[..., None], axis=-1)[..., 0] - lse[..., 0]

        log_p_k = jnp.take_along_axis(logits_c, ids_c, axis=-1) - lse
        log_q_k = q_lp_c.astype(jnp.float32)
        p_k = jnp.exp(log_p_k)
        q_k = jnp.exp(log_q_k)

        # Residual probability mass outside teacher top-K (coarse-grained bucket).
        p_tail = jnp.clip(1.0 - jnp.sum(p_k, axis=-1), 1e-6, 1.0)
        q_tail = jnp.clip(1.0 - jnp.sum(q_k, axis=-1), 1e-6, 1.0)
        log_p_tail = jnp.log(p_tail)
        log_q_tail = jnp.log(q_tail)

        if loss_type == "topk_rkl":
            rkl = (
                jnp.sum(p_k * (log_p_k - log_q_k), axis=-1)
                + p_tail * (log_p_tail - log_q_tail)
            )
            if fkl_weight > 0.0:
                fkl = (
                    jnp.sum(q_k * (log_q_k - log_p_k), axis=-1)
                    + q_tail * (log_q_tail - log_p_tail)
                )
                div = (1.0 - fkl_weight) * rkl + fkl_weight * fkl
            else:
                div = rkl
        elif loss_type == "topk_fkl":
            div = (
                jnp.sum(q_k * (log_q_k - log_p_k), axis=-1)
                + q_tail * (log_q_tail - log_p_tail)
            )
        elif loss_type == "topk_jsd":
            log_2 = math.log(2.0)
            log_m_k = jnp.logaddexp(log_p_k, log_q_k) - log_2
            log_m_t = jnp.logaddexp(log_p_tail, log_q_tail) - log_2
            div = 0.5 * (
                jnp.sum(p_k * (log_p_k - log_m_k), axis=-1)
                + p_tail * (log_p_tail - log_m_t)
                + jnp.sum(q_k * (log_q_k - log_m_k), axis=-1)
                + q_tail * (log_q_tail - log_m_t)
            )
        else:
            raise ValueError(f"Unknown topk loss_type: {loss_type}")
        return jnp.maximum(div, 0.0), s_tok_lp

    if chunk_size <= 0 or chunk_size >= comp_len or (comp_len % chunk_size != 0):
        return _chunk_div(h_comp, targets, t_topk_ids, t_topk_logp)

    num_chunks = comp_len // chunk_size
    h_chunks = jnp.swapaxes(h_comp.reshape(bsz, num_chunks, chunk_size, dim), 0, 1)
    t_chunks = jnp.swapaxes(targets.reshape(bsz, num_chunks, chunk_size), 0, 1)
    id_chunks = jnp.swapaxes(t_topk_ids.reshape(bsz, num_chunks, chunk_size, topk), 0, 1)
    q_chunks = jnp.swapaxes(t_topk_logp.reshape(bsz, num_chunks, chunk_size, topk), 0, 1)

    @jax.checkpoint
    def _scan_body(_, chunk):
        h_c, t_c, ids_c, q_lp_c = chunk
        return None, _chunk_div(h_c, t_c, ids_c, q_lp_c)

    _, (div_chunks, lp_chunks) = jax.lax.scan(
        _scan_body, None, (h_chunks, t_chunks, id_chunks, q_chunks)
    )
    return (
        jnp.swapaxes(div_chunks, 0, 1).reshape(bsz, comp_len),
        jnp.swapaxes(lp_chunks, 0, 1).reshape(bsz, comp_len),
    )


# ---------------------------------------------------------------------------
# Stochastic rounding for bf16 LoRA params (matches 08.RLVR)
# ---------------------------------------------------------------------------

def stochastic_round(x: jax.Array, key: jax.Array) -> jax.Array:
    bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
    noise = jax.random.bits(key, x.shape, jnp.uint32) >> 16
    bits = (bits + noise) & jnp.uint32(0xFFFF0000)
    return jax.lax.bitcast_convert_type(bits, jnp.float32).astype(jnp.bfloat16)


def apply_updates_stochastic(params, updates, key: jax.Array):
    leaves, treedef = jax.tree.flatten(params)
    keys = jax.tree.unflatten(treedef, list(jax.random.split(key, len(leaves))))
    return jax.tree.map(
        lambda p, u, k: stochastic_round(
            p.astype(jnp.float32) + u.astype(jnp.float32), k
        ),
        params,
        updates,
        keys,
    )


# ---------------------------------------------------------------------------
# Completion post-processing & token alignment
# ---------------------------------------------------------------------------

def extract_completions(
    sampler_tokens: np.ndarray,
    pad_id: int,
    eos_ids: tuple[int, ...],
    eot_id: int,
    max_shared_vocab_id: int = 256000,
    mask_truncated: bool = True,
):
    """Build clean completion token & mask arrays from Tunix SamplerOutput.

    Tunix `Sampler` strips EOS tokens from `out.tokens` when `pad_output=True`,
    leaving trailing `pad_id` entries for sequences that terminated before
    `max_new_tokens`. Re-inserting `eot_id` (<end_of_turn>/<turn|>, ID 106 in
    both Gemma 3 and Gemma 4) on naturally terminated sequences ensures the
    teacher explicitly supervises when to stop generating.

    When `mask_truncated=True`, sequences that hit `max_new_tokens` without
    terminating are masked out of `loss_mask` so teacher induction heads cannot
    reinforce repetition loops.
    """
    toks = np.asarray(sampler_tokens, dtype=np.int32).copy()
    bsz, max_c = toks.shape
    mask = np.zeros((bsz, max_c), dtype=np.bool_)
    loss_mask = np.zeros((bsz, max_c), dtype=np.bool_)
    eos_set = set(eos_ids)

    for i in range(bsz):
        ended_with_eos = False
        length = 0
        for t in range(max_c):
            tid = int(toks[i, t])
            if tid == pad_id:
                break
            mask[i, t] = True
            if tid < max_shared_vocab_id:
                loss_mask[i, t] = True
            length = t + 1
            if tid in eos_set:
                ended_with_eos = True
                break
        # Sequence stopped early and Sampler stripped EOT -> re-insert EOT (106).
        if not ended_with_eos and length < max_c:
            toks[i, length] = eot_id
            mask[i, length] = True
            loss_mask[i, length] = True
            ended_with_eos = True
        if mask_truncated and not ended_with_eos:
            loss_mask[i, :] = False
    return toks, mask, loss_mask


def round_up(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


def ensure_checkpoint(repo_id: str, local_dir: str) -> str:
    if os.path.isdir(local_dir) and any(
        f.endswith(".safetensors") for f in os.listdir(local_dir)
    ):
        return local_dir
    print(f"Downloading {repo_id} to {local_dir} ...")
    os.makedirs(local_dir, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        ignore_patterns=["*.pth", "*.bin", "original/*"],
    )
    return local_dir


# ---------------------------------------------------------------------------
# Main OPD training script
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="On-Policy Distillation (Gemma 4 31B/26B -> Gemma 3 1B) in Flax NNX"
    )
    parser.add_argument(
        "--teacher",
        choices=list(TEACHER_PRESETS.keys()),
        default="gemma4-31b",
        help="Teacher model preset (default: gemma4-31b; fallback: gemma4-26b-a4b)",
    )
    parser.add_argument("--student_dir", type=str, default=STUDENT_DEFAULT_DIR)
    parser.add_argument("--teacher_dir", type=str, default=None)
    parser.add_argument("--num_steps", type=int, default=200)
    parser.add_argument("--batch_prompts", type=int, default=16, help="questions per step")
    parser.add_argument("--num_generations", type=int, default=4, help="on-policy rollouts per prompt")
    parser.add_argument("--micro_batch", type=int, default=8, help="sequences per microbatch (multiple of num_devices)")
    parser.add_argument(
        "--loss_type",
        choices=["topk_rkl", "topk_jsd", "topk_fkl", "sampled_rkl"],
        default="topk_rkl",
        help="On-policy distillation divergence: analytic top-K reverse KL (default), JSD, forward KL, or single-sample REINFORCE reverse KL",
    )
    parser.add_argument("--distill_topk", type=int, default=64, help="Teacher top-K support for analytic topk_* OPD losses")
    parser.add_argument("--fkl_weight", type=float, default=0.25, help="Forward-KL weight mixed into topk_rkl (0 = pure RKL, 0.25 = 0.75 RKL + 0.25 FKL)")
    parser.add_argument("--learning_rate", type=float, default=8e-6, help="Peak LR for Qwix LoRA adapters in Stage 2 OPD")
    parser.add_argument("--embed_lr", type=float, default=0.0, help="Peak LR for the 3-row special thinking token delta in Stage 2 OPD (0 = freeze after SFT)")
    parser.add_argument("--warmup_steps", type=int, default=20)
    # Stage 1: label-free cold-start SFT on Gemma 4 native thinking rollouts (zero ground-truth labels)
    parser.add_argument("--sft_samples", type=int, default=256, help="Teacher native thinking traces for Stage 1 cold-start SFT (0 = skip)")
    parser.add_argument("--sft_epochs", type=int, default=3, help="Epochs over cold-start SFT traces")
    parser.add_argument("--sft_batch", type=int, default=16, help="Batch size for Stage 1 SFT updates")
    parser.add_argument("--sft_lr", type=float, default=8e-5, help="Peak LoRA LR for Stage 1 SFT")
    parser.add_argument("--sft_embed_lr", type=float, default=1e-3, help="Peak special-token embed LR for Stage 1 SFT")
    parser.add_argument("--sft_teacher_batch", type=int, default=2, help="Teacher Sampler batch size for cold-start generation")
    parser.add_argument("--sft_replay_weight", type=float, default=0.2, help="GKD label-free teacher-trace replay weight mixed into each Stage 2 OPD step (0 = disable)")
    parser.add_argument("--coldstart_cache", type=str, default=None, help="Path to cache/load teacher cold-start JSON traces")
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--lora_alpha", type=float, default=64.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--adv_clip", type=float, default=10.0, help="Clip per-token advantage for sampled_rkl (0 = disable)")
    parser.add_argument("--epsilon", type=float, default=0.2, help="PPO clip range when num_iterations > 1")
    parser.add_argument("--num_iterations", type=int, default=1, help="Policy updates per rollout batch")
    parser.add_argument("--ref_kl_beta", type=float, default=0.05, help="KL anchor to post-SFT student (stabilizes native thinking format)")
    parser.add_argument("--temperature", type=float, default=1.0, help="On-policy rollout temperature (1.0 = exact on-policy)")
    parser.add_argument("--top_k", type=int, default=0, help="Rollout top-k (0 = disabled / exact full-vocab on-policy)")
    parser.add_argument("--max_prompt_len", type=int, default=256)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--completion_bucket", type=int, default=128)
    parser.add_argument("--ce_chunk_size", type=int, default=64, help="Chunk size along completion length for fp32 log-probs")
    parser.add_argument("--eval_every", type=int, default=25)
    parser.add_argument("--eval_size", type=int, default=0, help="GSM8K test questions to eval (0 = all 1319)")
    parser.add_argument("--eval_batch", type=int, default=128)
    parser.add_argument("--skip_initial_eval", action="store_true")
    parser.add_argument("--out_dir", type=str, default="artifacts")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sys.stdout.reconfigure(line_buffering=True)

    num_devices = jax.device_count()
    rollout_batch = args.batch_prompts * args.num_generations
    assert rollout_batch % args.micro_batch == 0, (
        f"rollout_batch ({rollout_batch}) must be divisible by micro_batch ({args.micro_batch})"
    )
    assert args.micro_batch % num_devices == 0, (
        f"micro_batch ({args.micro_batch}) must be divisible by num_devices ({num_devices})"
    )

    teacher_preset = TEACHER_PRESETS[args.teacher]
    student_dir = ensure_checkpoint(STUDENT_REPO_ID, args.student_dir)
    teacher_dir = ensure_checkpoint(
        teacher_preset["repo_id"], args.teacher_dir or teacher_preset["default_dir"]
    )

    # Single-host 1D FSDP mesh matching Tunix's ('fsdp', 'tp') sharding config.
    # tp=1 is required because Gemma 3 1B has num_kv_heads=1; all 3 models
    # shard cleanly across fsdp=8 (~0.25 GB/chip student, ~7.68 GB/chip 31B teacher).
    mesh = jax.make_mesh(
        (num_devices, 1),
        ("fsdp", "tp"),
        axis_types=(AxisType.Auto, AxisType.Auto),
    )
    jax.sharding.set_mesh(mesh)

    print("=" * 76)
    print(f"On-Policy Distillation (Gemma 4 native thinking) | Student: Gemma3-1B-IT | Teacher: {args.teacher}")
    print(f"Devices: {num_devices} ({jax.devices()[0].device_kind}) | Mesh: {mesh}")
    print(
        f"Rollout: {args.batch_prompts} prompts x {args.num_generations} gens = {rollout_batch} seqs | "
        f"micro_batch={args.micro_batch} | loss={args.loss_type} (fkl_w={args.fkl_weight}) | "
        f"lr={args.learning_rate:.1e} embed_lr={args.embed_lr:.1e} | LoRA r={args.lora_rank} | "
        f"max_new={args.max_new_tokens}"
    )
    print("=" * 76)

    # 1. Load tokenizers & verify shared vocabulary alignment for thinking tokens.
    student_tok = AutoTokenizer.from_pretrained(student_dir)
    teacher_tok = AutoTokenizer.from_pretrained(teacher_dir)
    pad_id = student_tok.pad_token_id
    eos_id = student_tok.eos_token_id
    eot_id = student_tok.convert_tokens_to_ids("<end_of_turn>")
    teacher_eot_id = teacher_tok.convert_tokens_to_ids("<turn|>")
    assert pad_id == teacher_tok.pad_token_id == 0
    assert eos_id == teacher_tok.eos_token_id == 1
    assert eot_id == teacher_eot_id == 106, f"EOT mismatch: {eot_id} vs {teacher_eot_id}"
    assert teacher_tok.convert_tokens_to_ids("<|think|>") == THINK_FLAG_ID
    assert teacher_tok.convert_tokens_to_ids("<|channel>") == CHANNEL_START_ID
    assert teacher_tok.convert_tokens_to_ids("<channel|>") == CHANNEL_END_ID
    eos_ids = (eos_id, eot_id)

    # 2. Load GSM8K train & test sets formatted with Gemma 4's native thinking template.
    train_data = load_gsm8k_examples("train", teacher_tok, args.max_prompt_len)
    test_data = load_gsm8k_examples("test", teacher_tok, args.max_prompt_len)
    if args.eval_size > 0:
        test_data = test_data[: args.eval_size]

    # 3. Load frozen teacher (Gemma 4 31B or 26B-A4B, text_only=True, bf16) from Tunix.
    t0 = time.time()
    teacher_cfg = teacher_preset["config_fn"]()
    print(f"Loading teacher {args.teacher} from {teacher_dir} (text_only=True, bf16)...")
    from absl import logging as absl_logging
    prev_verb = absl_logging.get_verbosity()
    absl_logging.set_verbosity(absl_logging.ERROR)
    try:
        teacher = gemma4_st.create_model_from_safe_tensors(
            teacher_dir, teacher_cfg, mesh=mesh, dtype=jnp.bfloat16, text_only=True
        )
    finally:
        absl_logging.set_verbosity(prev_verb)
    teacher_graphdef, teacher_state = nnx.split(teacher)
    teacher_bytes_local = sum(
        x.addressable_shards[0].data.nbytes
        for x in jax.tree.leaves(teacher_state)
        if isinstance(x, jax.Array)
    )
    print(
        f"Loaded teacher in {time.time() - t0:.1f}s | "
        f"per-chip HBM: {teacher_bytes_local / 1e9:.2f} GB"
    )

    # 3b. Stage 1 cold-start data: collect label-free Gemma 4 native thinking traces
    #     via Tunix inference Sampler (before loading student to maximize HBM).
    coldstart_examples = []
    if args.sft_samples > 0:
        cache_path = args.coldstart_cache or os.path.join(
            args.out_dir, f"{args.teacher}_coldstart_{args.sft_samples}.json"
        )
        if os.path.isfile(cache_path):
            with open(cache_path) as f:
                coldstart_examples = json.load(f)
            print(
                f"Loaded {len(coldstart_examples)} cached teacher thinking traces "
                f"from {cache_path}"
            )
        else:
            print(
                f"Generating {args.sft_samples} label-free {args.teacher} native thinking "
                f"traces for Stage 1 cold-start SFT (batch={args.sft_teacher_batch})..."
            )
            t_cs = time.time()
            t_sampler = tunix_sampler.Sampler(
                teacher,
                teacher_tok,
                cache_config=tunix_sampler.CacheConfig(
                    cache_size=args.max_prompt_len + args.max_new_tokens + 64,
                    num_layers=teacher_cfg.num_layers,
                    num_kv_heads=teacher_cfg.num_kv_heads,
                    head_dim=teacher_cfg.head_dim,
                ),
            )
            gen_idx = 0
            while len(coldstart_examples) < args.sft_samples and gen_idx < len(train_data):
                chunk = train_data[gen_idx : gen_idx + args.sft_teacher_batch]
                gen_idx += len(chunk)
                padded = chunk + [chunk[-1]] * (args.sft_teacher_batch - len(chunk))
                out_t = t_sampler(
                    prompt_token_ids=[ex["prompt_ids"] for ex in padded],
                    max_generation_steps=args.max_new_tokens,
                    max_prompt_length=args.max_prompt_len,
                    temperature=0.0,
                    top_k=1,
                    eos_tokens=list(eos_ids),
                    echo=False,
                    pad_output=True,
                    seed=0,
                )
                for j, ex in enumerate(chunk):
                    toks = [int(x) for x in out_t.tokens[j] if int(x) != pad_id]
                    # Keep traces that cleanly emit `<|channel>thought\n...<channel|>{answer}`
                    # within max_new_tokens (no ground-truth answer check!).
                    has_open = (
                        len(toks) >= 4
                        and toks[0] == CHANNEL_START_ID
                        and toks[1] == THOUGHT_WORD_ID
                        and toks[2] == NEWLINE_ID
                    )
                    end_i = toks.index(CHANNEL_END_ID) if CHANNEL_END_ID in toks else -1
                    if has_open and end_i > 3 and end_i + 1 < len(toks) and len(toks) < args.max_new_tokens:
                        coldstart_examples.append(
                            {
                                "prompt_ids": ex["prompt_ids"],
                                "comp_ids": toks + [eot_id],
                            }
                        )
                        if len(coldstart_examples) >= args.sft_samples:
                            break
                if gen_idx % 20 == 0 or len(coldstart_examples) >= args.sft_samples:
                    print(
                        f"  cold-start collected {len(coldstart_examples)}/{args.sft_samples} "
                        f"from {gen_idx} prompts ({time.time() - t_cs:.0f}s)"
                    )
            del t_sampler
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump(coldstart_examples, f)
            print(f"Saved {len(coldstart_examples)} cold-start traces to {cache_path}")
    del teacher

    # 4. Load student (Gemma 3 1B-IT, bf16) from Tunix & apply Qwix LoRA adapters.
    t0 = time.time()
    student_cfg = gemma3_lib.ModelConfig.gemma3_1b_it()
    print(f"Loading student Gemma3-1B-IT from {student_dir} (bf16)...")
    student = gemma3_st.create_model_from_safe_tensors(
        student_dir, student_cfg, mesh=mesh, dtype=jnp.bfloat16
    )
    student = apply_lora_to_gemma3(
        student, args.lora_rank, args.lora_alpha, nnx.Rngs(args.seed), mesh=mesh
    )

    # Create Tunix inference Sampler around the LoRA-wrapped student model.
    # Only Tunix inference code is used here; after every Flax NNX step we
    # update `student_sampler.transformer_state = lora_params` in-place.
    cache_size = args.max_prompt_len + args.max_new_tokens + 64
    student_sampler = tunix_sampler.Sampler(
        student,
        teacher_tok,
        cache_config=tunix_sampler.CacheConfig(
            cache_size=cache_size,
            num_layers=student_cfg.num_layers,
            num_kv_heads=student_cfg.num_kv_heads,
            head_dim=student_cfg.head_dim,
        ),
    )

    student_graphdef, lora_params, student_base_params = nnx.split(
        student, nnx.LoRAParam, ...
    )
    del student
    ref_lora_params = (
        jax.tree.map(jnp.zeros_like, lora_params) if args.ref_kl_beta > 0 else None
    )

    count_params = lambda tree: sum(
        x.size for x in jax.tree.leaves(tree) if isinstance(x, jax.Array)
    )
    print(
        f"Loaded student in {time.time() - t0:.1f}s | "
        f"trainable LoRA: {count_params(lora_params) / 1e6:.1f}M | "
        f"frozen base: {count_params(student_base_params) / 1e6:.0f}M"
    )

    # 5. Pure JAX / Flax NNX teacher scoring, OPD loss, and Optax training step.
    use_topk = args.loss_type.startswith("topk_")
    batch_sharding_2d = NamedSharding(mesh, P("fsdp", None))
    batch_sharding_3d = NamedSharding(mesh, P(None, "fsdp", None))
    batch_sharding_4d = NamedSharding(mesh, P(None, "fsdp", None, None))

    @jax.jit
    def score_teacher_batch(t_state, t_tokens, t_mask):
        """Evaluate frozen Gemma 4 teacher over microbatches."""
        def _micro(slc):
            tok_mb, mask_mb = slc
            t_model = nnx.merge(teacher_graphdef, t_state)
            if use_topk:
                return teacher_completion_topk(
                    t_model,
                    tok_mb,
                    mask_mb,
                    prompt_len=args.max_prompt_len,
                    topk=args.distill_topk,
                    chunk_size=args.ce_chunk_size,
                )
            return completion_logprobs(
                t_model,
                tok_mb,
                mask_mb,
                prompt_len=args.max_prompt_len,
                chunk_size=args.ce_chunk_size,
            )

        return jax.lax.map(_micro, (t_tokens, t_mask))

    @jax.jit
    def score_student_frozen(l_params, b_params, s_tokens, s_mask):
        """Evaluate fixed student log-probs (for old_logp or reference anchor)."""
        def _micro(slc):
            tok_mb, mask_mb = slc
            s_model = nnx.merge(student_graphdef, l_params, b_params)
            return completion_logprobs(
                s_model,
                tok_mb,
                mask_mb,
                prompt_len=args.max_prompt_len,
                chunk_size=args.ce_chunk_size,
            )

        return jax.lax.map(_micro, (s_tokens, s_mask))

    def opd_micro_loss(l_params, b_params, mb, use_old_logp: bool):
        """On-Policy Distillation loss (pure Flax NNX)."""
        s_model = nnx.merge(student_graphdef, l_params, b_params)
        teacher_logp = mb["teacher_logp"]
        loss_mask = mb["loss_mask"].astype(jnp.float32)

        if use_topk:
            div_t, student_logp = student_topk_divergence(
                s_model,
                mb["s_tokens"],
                mb["s_mask"],
                prompt_len=args.max_prompt_len,
                t_topk_ids=mb["teacher_topk_ids"],
                t_topk_logp=mb["teacher_topk_logp"],
                loss_type=args.loss_type,
                fkl_weight=args.fkl_weight,
                chunk_size=args.ce_chunk_size,
            )
            # Protect `<channel|>` (101) ONLY from wrong-trace teacher
            # suppression (where Gemma 4 31B assigns ~-13 log-prob trying to
            # force multi-pass self-correction that a 1B student turns into
            # repetition loops), while preserving positive `<channel|>`
            # teacher supervision whenever the teacher agrees to close the
            # thought channel (`teacher_logp >= -2.0`).
            comp_ids = mb["s_tokens"][:, args.max_prompt_len :]
            suppress_ch_end = (comp_ids == CHANNEL_END_ID) & (teacher_logp < -2.0)
            per_token_loss = div_t * (~suppress_ch_end).astype(jnp.float32)
            adv_abs_t = jnp.abs(teacher_logp - student_logp)
        else:
            student_logp = completion_logprobs(
                s_model,
                mb["s_tokens"],
                mb["s_mask"],
                prompt_len=args.max_prompt_len,
                chunk_size=args.ce_chunk_size,
            )
            old_logp = mb["old_logp"] if use_old_logp else jax.lax.stop_gradient(student_logp)
            adv_t = jax.lax.stop_gradient(teacher_logp - student_logp)
            if args.adv_clip > 0.0:
                adv_t = jnp.clip(adv_t, -args.adv_clip, args.adv_clip)
            ratio = jnp.exp(student_logp - old_logp)
            clipped = jnp.clip(ratio, 1.0 - args.epsilon, 1.0 + args.epsilon)
            per_token_loss = -jnp.minimum(ratio * adv_t, clipped * adv_t)
            adv_abs_t = jnp.abs(adv_t)

        reverse_kl_t = student_logp - teacher_logp
        log_ratio_t = teacher_logp - student_logp
        k3_kl_t = jnp.exp(jnp.clip(log_ratio_t, -20.0, 20.0)) - log_ratio_t - 1.0

        ref_kl_val = jnp.array(0.0, dtype=jnp.float32)
        if args.ref_kl_beta > 0.0:
            ref_diff = mb["ref_logp"] - student_logp
            ref_kl_t = jnp.exp(jnp.clip(ref_diff, -20.0, 20.0)) - ref_diff - 1.0
            per_token_loss = per_token_loss + args.ref_kl_beta * ref_kl_t
            ref_kl_val = (ref_kl_t * loss_mask).sum() / jnp.maximum(loss_mask.sum(), 1.0)

        # Per-sequence token mean over non-masked (completed) sequences only, so
        # truncated/looping rollouts (loss_mask all False) contribute zero gradient.
        seq_counts = loss_mask.sum(axis=-1)
        valid_seq = (seq_counts > 0).astype(jnp.float32)
        valid_denom = jnp.maximum(valid_seq.sum(), 1.0)
        tok_mean = lambda x: (
            ((x * loss_mask).sum(axis=-1) / jnp.maximum(seq_counts, 1.0)) * valid_seq
        ).sum() / valid_denom

        loss = tok_mean(per_token_loss)
        metrics = {
            "loss": loss,
            "reverse_kl": tok_mean(reverse_kl_t),
            "k3_kl": tok_mean(k3_kl_t),
            "teacher_nll": tok_mean(-teacher_logp),
            "student_nll": tok_mean(-student_logp),
            "adv_abs": tok_mean(adv_abs_t),
            "ref_kl": ref_kl_val,
        }
        return loss, metrics

    total_opt_steps = max(args.num_steps * args.num_iterations, args.warmup_steps + 1)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=args.learning_rate,
        warmup_steps=args.warmup_steps,
        decay_steps=total_opt_steps,
        end_value=args.learning_rate * 0.1,
    )
    embed_schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=args.embed_lr,
        warmup_steps=args.warmup_steps,
        decay_steps=total_opt_steps,
        end_value=args.embed_lr * 0.1,
    )
    param_labels = jax.tree_util.tree_map_with_path(
        lambda path, _: "embed"
        if any(getattr(k, "key", None) == "delta" for k in path)
        else "lora",
        lora_params,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(args.max_grad_norm),
        optax.multi_transform(
            {
                "lora": optax.adamw(schedule, b1=0.9, b2=0.99, weight_decay=0.0),
                "embed": optax.adamw(embed_schedule, b1=0.9, b2=0.99, weight_decay=0.0),
            },
            param_labels,
        ),
    )
    opt_state = optimizer.init(lora_params)

    def sft_micro_loss(l_params, b_params, mb):
        s_model = nnx.merge(student_graphdef, l_params, b_params)
        lp = completion_logprobs(
            s_model,
            mb["s_tokens"],
            mb["s_mask"],
            prompt_len=args.max_prompt_len,
            chunk_size=args.ce_chunk_size,
        )
        lmask = mb["loss_mask"].astype(jnp.float32)
        return (-lp * lmask).sum() / jnp.maximum(lmask.sum(), 1.0)

    @jax.jit
    def compute_replay_grads(l_params, b_params, replay_mb):
        """Compute label-free teacher-trace replay gradients in a separate JIT
        executable so XLA does not co-allocate SFT and OPD activation buffers."""
        return jax.value_and_grad(sft_micro_loss)(l_params, b_params, replay_mb)

    @functools.partial(
        jax.jit,
        donate_argnames=("l_params", "o_state"),
        static_argnames=("use_old_logp",),
    )
    def train_step(
        l_params,
        o_state,
        b_params,
        batch,
        step_key,
        use_old_logp: bool,
        replay_grads=None,
    ):
        grad_fn = jax.grad(opd_micro_loss, has_aux=True)

        def _micro_step(acc_grads, mb):
            g, m = grad_fn(l_params, b_params, mb, use_old_logp)
            return jax.tree.map(jnp.add, acc_grads, g), m

        zeros = jax.tree.map(jnp.zeros_like, l_params)
        grads, metrics = jax.lax.scan(_micro_step, zeros, batch)
        num_micro = batch["s_tokens"].shape[0]
        grads = jax.tree.map(lambda g: g / num_micro, grads)
        metrics = jax.tree.map(jnp.mean, metrics)

        if replay_grads is not None and args.sft_replay_weight > 0.0:
            grads = jax.tree.map(
                lambda g, rg: g + args.sft_replay_weight * rg, grads, replay_grads
            )

        updates, o_state = optimizer.update(grads, o_state, l_params)
        l_params = apply_updates_stochastic(l_params, updates, step_key)
        metrics["grad_norm"] = optax.global_norm(grads)
        return l_params, o_state, metrics

    # 6. Evaluation using Tunix inference Sampler (greedy decoding on GSM8K test).
    def evaluate(l_params, step: int):
        student_sampler.transformer_state = l_params
        stats = np.zeros(3, dtype=np.float64)
        n = len(test_data)
        t_ev = time.time()
        for start in range(0, n, args.eval_batch):
            chunk = test_data[start : start + args.eval_batch]
            padded = chunk + [chunk[-1]] * (args.eval_batch - len(chunk))
            prompt_lists = [ex["prompt_ids"] for ex in padded]
            out = student_sampler(
                prompt_token_ids=prompt_lists,
                max_generation_steps=args.max_new_tokens,
                max_prompt_length=args.max_prompt_len,
                temperature=0.0,
                top_k=1,
                eos_tokens=list(eos_ids),
                echo=False,
                pad_output=True,
                seed=0,
            )
            for i, ex in enumerate(chunk):
                c_correct, c_fmt, c_lenient = score_gsm8k_tokens(
                    out.tokens[i], ex["answer"], teacher_tok, pad_id=pad_id, eos_ids=eos_ids
                )
                stats += (c_correct, c_fmt, c_lenient)
        acc, fmt, lenient = stats / n
        print(
            f"[eval step {step:4d}] strict_acc={acc:.2%} | think_fmt={fmt:.2%} | "
            f"lenient_acc={lenient:.2%} | {n} questions in {time.time() - t_ev:.0f}s"
        )
        return {
            "step": step,
            "eval_accuracy": float(acc),
            "eval_format": float(fmt),
            "eval_lenient_accuracy": float(lenient),
        }

    # Optional W&B logging
    use_wandb = args.wandb
    if use_wandb:
        import wandb
        wandb.init(
            project="Gemma-OPD",
            name=f"gemma3-1b-from-{args.teacher}-native-think-r{args.lora_rank}",
            config=vars(args),
        )

    # 7. Training loop
    rng = np.random.default_rng(args.seed)
    key = jax.random.key(args.seed)
    order = rng.permutation(len(train_data))
    cursor = 0

    history = []
    log_path = os.path.join(args.out_dir, "metrics.jsonl")
    log_file = open(log_path, "w")
    ckptr = ocp.StandardCheckpointer()
    best_eval_acc = -1.0
    best_ckpt_dir = os.path.abspath(
        os.path.join(args.out_dir, f"gemma3_1b_opd_{args.teacher}_lora_best")
    )

    def log_record(rec: dict):
        history.append(rec)
        log_file.write(json.dumps(rec) + "\n")
        log_file.flush()
        if use_wandb:
            wandb.log(rec, step=rec["step"])

    if not args.skip_initial_eval:
        ev_base = evaluate(lora_params, 0)
        print(
            f"[baseline pre-SFT] strict_acc={ev_base['eval_accuracy']:.2%} | "
            f"think_fmt={ev_base['eval_format']:.2%} | "
            f"lenient_acc={ev_base['eval_lenient_accuracy']:.2%}"
        )
        if not coldstart_examples:
            log_record(ev_base)
            best_eval_acc = ev_base["eval_accuracy"]

    # 6b. Stage 1: pure Flax NNX cold-start SFT on label-free teacher thinking traces.
    if coldstart_examples:
        assert args.sft_batch % args.micro_batch == 0
        sft_steps_per_epoch = max(len(coldstart_examples) // args.sft_batch, 1)
        sft_total_steps = sft_steps_per_epoch * args.sft_epochs
        sft_warmup = max(sft_total_steps // 6, 1)
        sft_lora_sched = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=args.sft_lr,
            warmup_steps=sft_warmup,
            decay_steps=max(sft_total_steps, sft_warmup + 1),
            end_value=args.sft_lr * 0.1,
        )
        sft_emb_sched = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=args.sft_embed_lr,
            warmup_steps=sft_warmup,
            decay_steps=max(sft_total_steps, sft_warmup + 1),
            end_value=args.sft_embed_lr * 0.1,
        )
        sft_opt = optax.chain(
            optax.clip_by_global_norm(args.max_grad_norm),
            optax.multi_transform(
                {
                    "lora": optax.adamw(sft_lora_sched, b1=0.9, b2=0.99, weight_decay=0.0),
                    "embed": optax.adamw(sft_emb_sched, b1=0.9, b2=0.99, weight_decay=0.0),
                },
                param_labels,
            ),
        )
        sft_opt_state = sft_opt.init(lora_params)

        @functools.partial(jax.jit, donate_argnames=("l_params", "o_state"))
        def sft_train_step(l_params, o_state, b_params, batch, step_key):
            val_grad = jax.value_and_grad(sft_micro_loss)

            def _mb(acc_g, mb):
                loss_v, g = val_grad(l_params, b_params, mb)
                return jax.tree.map(jnp.add, acc_g, g), loss_v

            zeros = jax.tree.map(jnp.zeros_like, l_params)
            grads, losses = jax.lax.scan(_mb, zeros, batch)
            num_mb = batch["s_tokens"].shape[0]
            grads = jax.tree.map(lambda g: g / num_mb, grads)
            updates, o_state = sft_opt.update(grads, o_state, l_params)
            l_params = apply_updates_stochastic(l_params, updates, step_key)
            return l_params, o_state, jnp.mean(losses), optax.global_norm(grads)

        print(
            f"Stage 1 SFT cold-start: {len(coldstart_examples)} traces x {args.sft_epochs} "
            f"epochs = {sft_total_steps} steps (batch={args.sft_batch}, lr={args.sft_lr:.1e}, "
            f"embed_lr={args.sft_embed_lr:.1e})"
        )
        sft_step = 0
        sft_num_micro = args.sft_batch // args.micro_batch
        for ep in range(args.sft_epochs):
            perm = rng.permutation(len(coldstart_examples))
            for start in range(0, sft_steps_per_epoch * args.sft_batch, args.sft_batch):
                sft_step += 1
                sub = [coldstart_examples[i] for i in perm[start : start + args.sft_batch]]
                p_ids, p_mask = left_pad_prompts(
                    [ex["prompt_ids"] for ex in sub], args.max_prompt_len, pad_id
                )
                c_len = args.max_new_tokens
                c_toks = np.full((len(sub), c_len), pad_id, dtype=np.int32)
                c_mask = np.zeros((len(sub), c_len), dtype=np.bool_)
                for i, ex in enumerate(sub):
                    seq = ex["comp_ids"][:c_len]
                    c_toks[i, : len(seq)] = seq
                    c_mask[i, : len(seq)] = True
                f_toks = np.concatenate([p_ids, c_toks], axis=1)
                f_mask = np.concatenate([p_mask, c_mask], axis=1)
                sft_batch = {
                    "s_tokens": jax.device_put(
                        f_toks.reshape(sft_num_micro, args.micro_batch, -1), batch_sharding_3d
                    ),
                    "s_mask": jax.device_put(
                        f_mask.reshape(sft_num_micro, args.micro_batch, -1), batch_sharding_3d
                    ),
                    "loss_mask": jax.device_put(
                        c_mask.reshape(sft_num_micro, args.micro_batch, -1), batch_sharding_3d
                    ),
                }
                key, sft_key = jax.random.split(key)
                lora_params, sft_opt_state, sft_loss, sft_gnorm = sft_train_step(
                    lora_params, sft_opt_state, student_base_params, sft_batch, sft_key
                )
                if sft_step == 1 or sft_step % 6 == 0 or sft_step == sft_total_steps:
                    print(
                        f"  [SFT step {sft_step:3d}/{sft_total_steps}] "
                        f"nll={float(sft_loss):.4f} | gnorm={float(sft_gnorm):.3f}"
                    )
        del sft_opt_state
        # Re-init Stage 2 OPD optimizer and anchor reference to the post-SFT policy.
        opt_state = optimizer.init(lora_params)
        if args.ref_kl_beta > 0.0:
            ref_lora_params = jax.tree.map(lambda x: x.copy(), lora_params)
        if not args.skip_initial_eval:
            ev0 = evaluate(lora_params, 0)
            log_record(ev0)
            best_eval_acc = ev0["eval_accuracy"]
            ckptr.save(best_ckpt_dir, lora_params, force=True)
            ckptr.wait_until_finished()

    for step in range(1, args.num_steps + 1):
        t_step = time.time()
        if cursor + args.batch_prompts > len(order):
            order, cursor = rng.permutation(len(train_data)), 0
        examples = [train_data[i] for i in order[cursor : cursor + args.batch_prompts]]
        cursor += args.batch_prompts

        group = [ex for ex in examples for _ in range(args.num_generations)]
        prompt_lists = [ex["prompt_ids"] for ex in group]

        # (a) On-policy student rollout via Tunix inference Sampler.
        student_sampler.transformer_state = lora_params
        key, sample_key = jax.random.split(key)
        sample_seed = int(jax.random.randint(sample_key, (), 0, 2**30))
        out = student_sampler(
            prompt_token_ids=prompt_lists,
            max_generation_steps=args.max_new_tokens,
            max_prompt_length=args.max_prompt_len,
            temperature=args.temperature,
            top_k=args.top_k if args.top_k > 0 else None,
            eos_tokens=list(eos_ids),
            echo=False,
            pad_output=True,
            seed=sample_seed,
        )
        t_gen = time.time() - t_step

        comp_tokens, comp_mask, comp_loss_mask = extract_completions(
            out.tokens, pad_id=pad_id, eos_ids=eos_ids, eot_id=eot_id
        )
        # Bucket completion length to limit XLA recompilations.
        max_len = max(int(comp_mask.sum(-1).max()), 1)
        c_len = min(round_up(max_len, args.completion_bucket), args.max_new_tokens)
        comp_tokens = comp_tokens[:, :c_len]
        comp_mask = comp_mask[:, :c_len]
        comp_loss_mask = comp_loss_mask[:, :c_len]

        # Student and teacher share identical Gemma 4 native thinking prompt IDs.
        p_ids, p_mask = left_pad_prompts(prompt_lists, args.max_prompt_len, pad_id)
        full_tokens = np.concatenate([p_ids, comp_tokens], axis=1)
        full_mask = np.concatenate([p_mask, comp_mask], axis=1)

        num_micro = rollout_batch // args.micro_batch
        def _shard_micro(arr):
            reshaped = arr.reshape(num_micro, args.micro_batch, *arr.shape[1:])
            sharding = batch_sharding_4d if reshaped.ndim == 4 else batch_sharding_3d
            return jax.device_put(reshaped, sharding)

        tokens_mb = _shard_micro(full_tokens)
        mask_mb = _shard_micro(full_mask)
        loss_mask_mb = _shard_micro(comp_loss_mask)

        # (b) Frozen Gemma 4 teacher scoring on student's exact on-policy tokens.
        t_t0 = time.time()
        teacher_out = score_teacher_batch(teacher_state, tokens_mb, mask_mb)
        jax.block_until_ready(teacher_out)
        t_teacher = time.time() - t_t0

        if use_topk:
            teacher_logp_mb, teacher_topk_ids_mb, teacher_topk_logp_mb = teacher_out
            batch = {
                "s_tokens": tokens_mb,
                "s_mask": mask_mb,
                "loss_mask": loss_mask_mb,
                "teacher_logp": teacher_logp_mb,
                "teacher_topk_ids": teacher_topk_ids_mb,
                "teacher_topk_logp": teacher_topk_logp_mb,
            }
        else:
            batch = {
                "s_tokens": tokens_mb,
                "s_mask": mask_mb,
                "loss_mask": loss_mask_mb,
                "teacher_logp": teacher_out,
            }
        if args.ref_kl_beta > 0.0:
            batch["ref_logp"] = score_student_frozen(
                ref_lora_params, student_base_params, tokens_mb, mask_mb
            )
        use_old_logp = (not use_topk) and (args.num_iterations > 1)
        if use_old_logp:
            batch["old_logp"] = score_student_frozen(
                lora_params, student_base_params, tokens_mb, mask_mb
            )

        # (c) Optional label-free teacher-trace replay microbatch (GKD mixture)
        #     to preserve single-pass `<|channel>thought\n...<channel|>` format.
        replay_mb = None
        if coldstart_examples and args.sft_replay_weight > 0.0:
            r_idx = rng.choice(len(coldstart_examples), size=args.micro_batch, replace=False)
            r_sub = [coldstart_examples[i] for i in r_idx]
            rp_ids, rp_mask = left_pad_prompts(
                [ex["prompt_ids"] for ex in r_sub], args.max_prompt_len, pad_id
            )
            rc_len = args.max_new_tokens
            rc_toks = np.full((args.micro_batch, rc_len), pad_id, dtype=np.int32)
            rc_mask = np.zeros((args.micro_batch, rc_len), dtype=np.bool_)
            for i, ex in enumerate(r_sub):
                seq = ex["comp_ids"][:rc_len]
                rc_toks[i, : len(seq)] = seq
                rc_mask[i, : len(seq)] = True
            replay_mb = {
                "s_tokens": jax.device_put(
                    np.concatenate([rp_ids, rc_toks], axis=1), batch_sharding_2d
                ),
                "s_mask": jax.device_put(
                    np.concatenate([rp_mask, rc_mask], axis=1), batch_sharding_2d
                ),
                "loss_mask": jax.device_put(rc_mask, batch_sharding_2d),
            }

        # (d) Pure Flax NNX OPD update(s) on student Qwix LoRA + thinking token delta.
        t_u0 = time.time()
        replay_nll_val = 0.0
        for _ in range(args.num_iterations):
            replay_grads = None
            if replay_mb is not None and args.sft_replay_weight > 0.0:
                r_loss, replay_grads = compute_replay_grads(
                    lora_params, student_base_params, replay_mb
                )
                replay_nll_val = float(jax.device_get(r_loss))
            key, upd_key = jax.random.split(key)
            lora_params, opt_state, metrics = train_step(
                lora_params,
                opt_state,
                student_base_params,
                batch,
                upd_key,
                use_old_logp,
                replay_grads,
            )
        metrics = {k: float(v) for k, v in jax.device_get(metrics).items()}
        metrics["replay_nll"] = replay_nll_val
        t_upd = time.time() - t_u0
        t_total = time.time() - t_step

        # Passive observability on GSM8K training batch (never used in OPD loss).
        passive_scores = np.array(
            [
                score_gsm8k_tokens(toks, ex["answer"], teacher_tok, pad_id=pad_id, eos_ids=eos_ids)
                for toks, ex in zip(out.tokens, group)
            ],
            dtype=np.float32,
        )
        rec = {
            "step": step,
            "train_accuracy": float(passive_scores[:, 0].mean()),
            "train_format": float(passive_scores[:, 1].mean()),
            "train_lenient": float(passive_scores[:, 2].mean()),
            "completion_len": float(comp_mask.sum(-1).mean()),
            "lr": float(schedule(step * args.num_iterations)),
            "time_gen_s": t_gen,
            "time_teacher_s": t_teacher,
            "time_update_s": t_upd,
            "time_total_s": t_total,
            **metrics,
        }
        log_record(rec)
        print(
            f"step {step:4d}/{args.num_steps} | rev_kl {metrics['reverse_kl']:+.4f} | "
            f"k3_kl {metrics['k3_kl']:.4f} | t_nll {metrics['teacher_nll']:.3f} | "
            f"s_nll {metrics['student_nll']:.3f} | acc {rec['train_accuracy']:.1%} | "
            f"think {rec['train_format']:.1%} | len {rec['completion_len']:.0f} | "
            f"gnorm {metrics['grad_norm']:.3f} | "
            f"gen {t_gen:.1f}s teach {t_teacher:.1f}s upd {t_upd:.1f}s"
        )
        if step % 25 == 0 or step == args.num_steps:
            sample_toks = [int(x) for x in out.tokens[0] if int(x) != pad_id]
            sample_txt = teacher_tok.decode(sample_toks, skip_special_tokens=False)
            print(f"--- sample (answer={group[0]['answer']}) ---\n{sample_txt}\n---")
        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.num_steps):
            ev = evaluate(lora_params, step)
            log_record(ev)
            if ev["eval_accuracy"] > best_eval_acc:
                best_eval_acc = ev["eval_accuracy"]
                ckptr.save(best_ckpt_dir, lora_params, force=True)
                ckptr.wait_until_finished()
                print(
                    f"  -> New best strict_acc={best_eval_acc:.2%} at step {step}; "
                    f"saved {best_ckpt_dir}"
                )

    log_file.close()

    # 8. Save final LoRA adapters with Orbax.
    ckpt_dir = os.path.abspath(
        os.path.join(args.out_dir, f"gemma3_1b_opd_{args.teacher}_lora")
    )
    ckptr.save(ckpt_dir, lora_params, force=True)
    ckptr.wait_until_finished()
    print(f"Saved LoRA checkpoint to {ckpt_dir} and metrics to {log_path}")

    # 9. Plot training curves (reverse KL, NLLs, and GSM8K test accuracy).
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_hist = [r for r in history if "reverse_kl" in r]
    eval_hist = [r for r in history if "eval_accuracy" in r]
    if train_hist:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        steps_x = [r["step"] for r in train_hist]
        axes[0].plot(steps_x, [r["reverse_kl"] for r in train_hist], label="reverse KL (S||T)")
        axes[0].plot(steps_x, [r["k3_kl"] for r in train_hist], alpha=0.7, label="k3 KL")
        axes[0].set(title="Per-token reverse KL", xlabel="Step", ylabel="Nats")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(steps_x, [r["teacher_nll"] for r in train_hist], label=f"teacher ({args.teacher}) NLL")
        axes[1].plot(steps_x, [r["student_nll"] for r in train_hist], label="student (Gemma3-1B) NLL")
        axes[1].set(title="On-policy token NLL", xlabel="Step", ylabel="Nats")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        if eval_hist:
            ev_x = [r["step"] for r in eval_hist]
            for k, lbl in [
                ("eval_accuracy", "strict acc"),
                ("eval_format", "think format"),
                ("eval_lenient_accuracy", "lenient acc"),
            ]:
                axes[2].plot(ev_x, [r[k] for r in eval_hist], marker="o", label=lbl)
            axes[2].set(title="GSM8K test (greedy)", xlabel="Step", ylabel="Score")
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(args.out_dir, "training_curves.png")
        plt.savefig(plot_path, dpi=120)
        print(f"Saved plot to {plot_path}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
