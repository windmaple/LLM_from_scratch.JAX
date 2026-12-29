# On-policy distillation from Gemma 4 31B to Gemma 3 1B (JAX / Flax NNX)

This tutorial distills **Gemma 4 31B-IT** (or **Gemma 4 26B-A4B-IT** as a smaller MoE option) into **Gemma 3 1B-IT** on **GSM8K** math reasoning using **On-Policy Distillation (OPD)**, following [Thinking Machines Lab's On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) and **Gemma 4's unmodified native thinking template** (`enable_thinking=True`, producing `<|channel>thought\n...<channel|>{answer}<turn|>`).

Only model definitions, safetensors loaders, and the rollout `Sampler` come from [Tunix](https://github.com/google/tunix) (`tunix.models.gemma3`, `tunix.models.gemma4`, `tunix.generate.sampler`). **Zero Tunix training code is used.** LoRA adapters are applied via [Qwix](https://github.com/google/qwix) (`qwix.LoraProvider` + `qwix.apply_lora_to_model`) alongside a tiny 3-row trainable embedding delta (`SpecialTokenEmbedder`) for Gemma 4's thinking control tokens (`98=<|think|>`, `100=<|channel>`, `101=<channel|>`). The entire training stack - Stage 1 label-free cold-start SFT, chunked fp32 log-probs and top-K teacher distributions, per-token skewed reverse-KL OPD with label-free GKD teacher-trace replay, microbatch gradient accumulation, stochastic-rounded bfloat16 AdamW updates, checkpointing, and GSM8K evaluation - is implemented in pure JAX + `flax.nnx` + Optax in [`train_opd.py`](./train_opd.py).

Unlike [`08.RLVR`](../08.RLVR) (GRPO), **ground-truth GSM8K answers are never used in either Stage 1 SFT or Stage 2 OPD**. All learning signal comes solely from the frozen Gemma 4 31B teacher.

![training curves](./artifacts/training_curves.png)

## Results

Greedy decoding on the full GSM8K test set (1,319 questions), zero-shot, `max_new_tokens=512`, using Gemma 4's unmodified native thinking template (`enable_thinking=True`) on an 8-chip TPU v5e (`v5litepod-8`, 1D FSDP mesh `fsdp=8, tp=1`):

| Method | Supervision | Strict accuracy | Think format | Lenient accuracy | Accuracy on formatted |
|---|---|---|---|---|---|
| Gemma 3 1B-IT (pre-SFT baseline, native thinking prompt) | None | 0.00% | 0.00% | 26.76% | - |
| **09.OPD** Stage 1 cold-start SFT (256 label-free Gemma 4 31B traces, 48 steps) | Teacher traces only (zero labels) | 37.00% | 95.15% | 37.38% | 38.9% |
| **09.OPD** Stage 2 OPD, best (step 75) | Teacher top-K OPD + replay (zero labels) | **43.67%** | 83.32% | 44.12% | 52.4% |
| **09.OPD** Stage 2 OPD, final (step 200, ~1.7h on v5e-8) | Teacher top-K OPD + replay (zero labels) | 42.30% | 77.71% | 43.29% | 54.4% |
| [`08.RLVR`](../08.RLVR) GRPO (500 steps, ~1h on v6e, `<reasoning>/<answer>`) | Ground-truth answer + format rewards | 53.2% | 93.0% | 53.8% | 57.2% |

Full evaluation trajectory across the 200-step Stage 2 OPD run (`--teacher gemma4-31b --loss_type topk_rkl --fkl_weight 0.25 --distill_topk 64 --sft_samples 256 --sft_epochs 3 --sft_replay_weight 0.2 --ref_kl_beta 0.05 --batch_prompts 16 --num_generations 4 --learning_rate 8e-6`):

| Stage / step | Strict accuracy | Think format | Lenient accuracy | Accuracy on formatted |
|---|---:|---:|---:|---:|
| Pre-SFT baseline | 0.00% | 0.00% | 26.76% | - |
| Step 0 (post-Stage 1 SFT) | 37.00% | 95.15% | 37.38% | 38.9% |
| Step 25 | 37.83% | 83.55% | 38.51% | 45.3% |
| Step 50 | 41.85% | 85.06% | 42.61% | 49.2% |
| Step 75 | **43.67%** | 83.32% | 44.12% | 52.4% |
| Step 100 | 41.62% | 82.64% | 42.53% | 50.4% |
| Step 125 | 42.99% | 77.94% | **44.81%** | 55.2% |
| Step 150 | 42.68% | 78.77% | 44.20% | 54.2% |
| Step 175 | 43.21% | 77.79% | 44.66% | **55.6%** |
| Step 200 | 42.30% | 77.71% | 43.29% | 54.4% |

Key takeaways:

- **Cross-family native thinking transfer with zero labels**: Gemma 3 1B starts with `0.00%` native thinking format (slots `98/100/101` are untrained `<unused92/94/95>` tokens) and `26.76%` lenient accuracy. Stage 1 label-free SFT on 256 Gemma 4 31B traces teaches the native `<|channel>thought\n...<channel|>{answer}<turn|>` format (`95.15%` format, `37.00%` strict), and Stage 2 OPD lifts strict accuracy another **+6.67 percentage points** to **43.67%** (lenient **44.81%**, **+18.05 pp** over baseline) while pushing accuracy on formatted traces from **38.9% -> 55.6%**.
- **Single-pass teacher prompt shaping is critical for 31B -> 1B thinking transfer**: Under a generic prompt, Gemma 4 31B generates 400-900 token thoughts and re-verifies after computing the right answer (`52.8%` prob on `\n\n` to start another bullet check vs `24.2%` on `<channel|>`), which drives a 1B student into infinite bullet-repetition loops. Using a single-pass system prompt flips Gemma 4 31B's stop probability right after solving to **`72.3%` `<channel|>`** vs `5.9%` `\n\n`, yielding concise ~140-token traces (`97.7%` complete under 512 tokens).
- **Why a brief label-free cold-start SFT is needed before OPD**: Skipping Stage 1 SFT and going straight to OPD on Gemma 3 1B hits a cross-family cold-start barrier: slots `98/100/101` (`<unused92/94/95>`) start ~43 logits below active tokens (`-13.0` / `-14.6` vs `+29.75`), and even with an untied `<channel|>` output warm-start (`step 25: 16.45%` strict), Gemma 4 31B's `"Wait, this is not correct. Let's re-evaluate."` self-correction prior pushes the 1B student into 512-token loops before `<channel|>{answer}<turn|>` stabilizes. Just 48 steps of label-free SFT on 256 teacher traces cleanly breaks this barrier.
- **Preventing `<channel|>` erasure and repetition loops during OPD**:
  - **Conditional `<channel|>` protection**: On wrong student rollouts, Gemma 4 31B assigns `~-13` log-prob to `<channel|>` (trying to force multi-pass self-correction). Masking only `(comp_ids == CHANNEL_END_ID) & (teacher_logp < -2.0)` blocks global `<channel|>` erasure while keeping positive `<channel|>` teacher supervision on valid traces.
  - **Skewed reverse KL (`0.75 * RKL + 0.25 * FKL`) + label-free GKD replay (`0.2`)**: Mixing `25%` forward KL into `topk_rkl` and 1 microbatch per step of cached label-free Gemma 4 31B traces (computed in a separate `@jax.jit` call to keep HBM flat) keeps student NLL healthy (`~0.07` vs collapsing to `~0.03` under pure RKL) and holds `think_fmt` at `78%-85%` across all 200 steps.

## How native thinking on-policy distillation works

### Cross-family Gemma 3 <-> Gemma 4 token alignment

Gemma 3 1B and Gemma 4 31B share a 262,144-token vocabulary with identical IDs for all regular text tokens, `<pad>=0`, `<eos>=1`, `<bos>=2`, and `<start_of_turn>/<|turn>=105`, `<end_of_turn>/<turn|>=106`. Gemma 4's native thinking control tokens sit at slots that already exist as unused tokens in Gemma 3:

| Token ID | Gemma 4 token | Gemma 3 slot | Role |
|---:|---|---|---|
| `98` | `<\|think\|>` | `<unused92>` | Enables native thinking mode in the system turn |
| `100` | `<\|channel>` | `<unused94>` | Opens `<\|channel>thought\n` |
| `101` | `<channel\|>` | `<unused95>` | Closes thought channel before the final answer |
| `45518` | `thought` | `thought` | Shared across both tokenizers |
| `106` | `<turn\|>` | `<end_of_turn>` | Shared end-of-turn stop token |

Because Gemma 3's unused rows `97..102` have `0.83-0.89` pairwise cosine similarity, `SpecialTokenEmbedder` wraps `model.embedder` with a sparse `(3, 1152)` trainable `nnx.LoRAParam` delta on rows `[98, 100, 101]` (applied *before* `qwix.apply_lora_to_model`). Both student and teacher receive **identical token IDs** formatted with `teacher_tok.apply_chat_template(..., enable_thinking=True)`.

### Two-stage label-free training pipeline

1. **Stage 1 - Label-free cold-start SFT** (48 steps, ~2 min once cached): Sample 256 native thinking traces from frozen Gemma 4 31B using Tunix's inference `Sampler` (filtered only for syntactic `<|channel>thought\n...<channel|>{answer}` completion - zero ground-truth answer checks), then run 3 epochs of pure `flax.nnx` SFT (`sft_lr=8e-5`, `sft_embed_lr=1e-3`) to separate rows `[98, 100, 101]` and bootstrap the format.
2. **Stage 2 - On-policy distillation** (200 steps):
   - **On-policy student rollout**: Sample `G = 4` completions per question (`16 x 4 = 64` rollouts/step) from Gemma 3 1B + Qwix LoRA at `temperature = 1.0`, `top_k = None` via Tunix's inference `Sampler`. Re-insert `<turn|>` (`106`) on non-truncated completions (since Tunix's `Sampler` strips EOS when `pad_output=True`), and mask out truncated rollouts (`mask_truncated=True`).
   - **Frozen teacher scoring**: Run frozen Gemma 4 31B over `[prompt | student_completion]` in 64-token fp32 chunks (preserving Gemma 4's `final_logit_softcap = 30.0`) and extract its top-64 next-token distribution `q_t` via `jax.lax.approx_max_k` (masking Gemma-4-only slots `>= 256000`).
   - **Pure `flax.nnx` OPD update**: Minimize per-token skewed reverse KL (`0.75 * D_KL(p || q) + 0.25 * D_KL(q || p)` over top-64 + residual tail bucket) with conditional `<channel|>` suppression protection, `ref_kl_beta = 0.05` anchored to the post-SFT policy, frozen special-token embeddings (`embed_lr = 0.0`), and `0.2` GKD replay weight on 1 microbatch of cached label-free teacher traces. Also supports `--loss_type sampled_rkl` (Thinking Machines Lab's single-sample RL-style OPD), `topk_jsd`, and `topk_fkl`.

## Implementation notes

- **Strict Tunix inference-only boundary**: Only `tunix.models.gemma3`, `tunix.models.gemma4`, and `tunix.generate.sampler` are imported. All training logic lives in [`train_opd.py`](./train_opd.py) using `flax.nnx` + Optax + Qwix.
- **Qwix LoRA (rank 64, alpha 64) + `SpecialTokenEmbedder`**: `qwix.LoraProvider` + `qwix.apply_lora_to_model` attaches bfloat16 `nnx.LoRAParam` adapters (~50.3M trainable parameters) to all 6 attention and MLP projections (`q_einsum`, `kv_einsum`, `attn_vec_einsum`, `gate_proj`, `up_proj`, `down_proj`), plus the 3-row `(3, 1152)` special-token delta. After every Optax step, `student_sampler.transformer_state = lora_params` hot-swaps updated weights into Tunix's `Sampler` in-place with zero recompilation.
- **Memory & sharding on TPU v5e-8**: Both models are loaded in `bfloat16` on a 1D FSDP mesh `(fsdp=8, tp=1)` (`tp=1` is required because Gemma 3 1B has `num_kv_heads=1`), with `text_only=True` for Gemma 4 to skip the vision tower. Gemma 4 31B uses **7.68 GB/chip** (out of 15.75 GiB usable HBM/chip); Gemma 4 26B-A4B uses **6.33 GB/chip**.
- **Chunked fp32 LM head & separate replay JIT**: Both student and teacher run `model(..., skip_lm_head=True)` once per microbatch, then project completion hidden states in chunks of 64 tokens via `model.compute_final_logits(h_chunk)` inside `@jax.checkpoint` + `jax.lax.scan`. Label-free GKD replay gradients are computed in a separate `@jax.jit` (`compute_replay_grads`) before `train_step` so XLA does not co-allocate SFT and OPD activation buffers in HBM.
- **Stochastic rounding**: LoRA weights and AdamW updates use stochastic rounding into `bfloat16` (`apply_updates_stochastic`) so small updates at `lr = 8e-6` are preserved.
- **Throughput**: Steady-state step time for 64 rollouts (`max_new_tokens=512`) on TPU v5e-8 is **26.6 s/step** (`4.1s` student rollout + `17.8s` 31B teacher scoring + `4.6s` Flax NNX OPD + replay update).

## Usage

```bash
pip install -r requirements.txt
# Accept the Gemma 3 and Gemma 4 licenses on Hugging Face and log in with `hf auth login`
# (or pass --student_dir / --teacher_dir pointing to local safetensors directories).

# Default: Gemma 4 31B -> Gemma 3 1B native thinking OPD (256 cold-start SFT + 200 OPD steps)
python train_opd.py --teacher gemma4-31b --wandb

# Reuse cached label-free teacher thinking traces across runs
python train_opd.py --teacher gemma4-31b --coldstart_cache ./artifacts/gemma4_31b_coldstart_256.json --wandb

# Alternative MoE teacher (smaller HBM footprint: 6.33 GB/chip vs 7.68 GB/chip)
python train_opd.py --teacher gemma4-26b-a4b --wandb

# Try alternative OPD divergences (topk_rkl | topk_jsd | topk_fkl | sampled_rkl)
python train_opd.py --loss_type sampled_rkl --learning_rate 3e-6

python train_opd.py --help
```

Outputs in `artifacts/` (or `--out_dir`): `metrics.jsonl` (per-step reverse KL, teacher/student NLL, and GSM8K test evals), `training_curves.png`, and Orbax LoRA checkpoints (`gemma3_1b_opd_<teacher>_lora/` and `..._lora_best/`).
