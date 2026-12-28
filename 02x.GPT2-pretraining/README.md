# Pretrain GPT-2 Large (774M) and GPT-2 XL (1.56B) on Cloud TPU using Flax NNX

This folder extends `02.GPT2-pretraining/GPT2_pretrain.ipynb` as a standalone CLI training script (`train_gpt2.py`) with gradient/activation checkpointing, 1D FSDP sharding, scanned Transformer layers, chunked cross-entropy, and on-device gradient accumulation so **GPT-2 Large (774M)** and **GPT-2 XL (1.56B)** train smoothly on a **TPU v5e-8** (`node-13`, 16 GB HBM per chip / 128 GB total) in pure **Flax NNX**.

## Files

- `train_gpt2.py`: standalone CLI training script with periodic sharded Orbax checkpointing, auto-resume, W&B logging, and JSONL/summary metrics

## Memory and scaling tricks applied

1. **1D FSDP (ZeRO-3) over `('fsdp',)`**: shards all parameters, gradients, and AdamW optimizer moments along `d_model`, `d_ff`, `3*d_model`, and padded `vocab_size` (never `num_heads`, so GPT-2 XL's 25 heads shard cleanly across 8 chips). Static per-chip HBM drops from ~25.0 GB to **1.95 GB** for GPT-2 XL (and **0.97 GB** for GPT-2 Large).
2. **Explicit activation sharding constraints**: `jax.lax.with_sharding_constraint(..., P('fsdp', None, None))` keeps hidden states batch-sharded across chips so GSPMD does not all-gather the full batch onto every chip (+2.5x throughput).
3. **Gradient / activation checkpointing (`nnx.remat`)**: supports `nothing` (`nothing_saveable`, lowest HBM), `dots` (`dots_with_no_batch_dims_saveable`, highest throughput on GPT-2 XL), `offload`, and `none`.
4. **Scanned Transformer layers (`nnx.vmap` + `nnx.scan`)**: compiles a single block body instead of unrolling 36-48 blocks (~8-11s XLA compile time, <1s cached).
5. **Fused QKV + causal `dot_product_attention`**: avoids materializing an explicit `(1024, 1024)` causal mask (`xla` is ~47% faster than Pallas `flash_attention` for GPT-2's `head_dim=64` on TPU v5e; `--attention_impl flash` is also supported).
6. **Chunked linear cross-entropy (`lax.scan` + `jax.checkpoint`)**: optional sequence-chunked LM head (`--ce_chunk_size 256`) saves ~1.9 GB/chip when HBM is tight.
7. **On-device gradient accumulation (`jax.lax.scan`)**: reaches the full ~524k tokens/step OpenAI batch size inside `@nnx.jit` with zero host round-trips.
8. **In-place state donation (`donate_argnums=(0, 1)`) + BF16 Adam `mu` + sharded init**: avoids duplicate state buffers during updates and startup.
9. **Training stability and TPU alignment**: vocab padded `50257 -> 50304` (multiple of 128), linear warmup + cosine decay, global grad-norm clipping (`1.0`), weight decay only on `>=2D` parameters, and `0.02 / sqrt(2 * num_layers)` residual projection scaling.

## Verified benchmarks on `node-13` (TPU v5e-8, 15.75 GiB usable HBM/chip)

| Model | Params | Remat policy | Microbatch x Accum | Effective batch | CE chunk | XLA peak HBM / chip | Step time | Throughput | MFU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-2 Large | 774M | `nothing` | 128 x 4 (16/chip) | 512 (524k tok) | 256 | 6.46 GB | 5,971 ms | 87,800 tok/s | 29.0% |
| GPT-2 Large | 774M | `dots` | 64 x 8 (8/chip) | 512 (524k tok) | 1024 | 12.04 GB | 5,963 ms | 87,924 tok/s | 29.1% |
| **GPT-2 Large** | **774M** | **`nothing`** | **256 x 2 (32/chip)** | **512 (524k tok)** | **1024** | **15.04 GB (14.03 GiB)** | **5,953 ms** | **88,073 tok/s** | **29.1%** |
| GPT-2 XL | 1.56B | `nothing` | 128 x 4 (16/chip) | 512 (524k tok) | 256 | 10.56 GB | 12,481 ms | 42,006 tok/s | 27.4% |
| GPT-2 XL | 1.56B | `dots` | 32 x 4 (4/chip) | 128 (131k tok) | 1024 | 11.44 GB | 2,555 ms | 51,300 tok/s | 33.5% |
| **GPT-2 XL** | **1.56B** | **`dots`** | **40 x 13 (5/chip)** | **520 (532k tok)** | **1024** | **13.28 GB (12.37 GiB)** | **10,544 ms** | **50,500 tok/s** | **33.0%** |
| GPT-2 XL | 1.56B | `dots` | 48 x 11 (6/chip) | 528 (541k tok) | 1024 | 14.52 GB | 10,757 ms | 50,261 tok/s | 32.8% |

## Final training results vs `02.GPT2-pretraining` and nanoGPT baselines

All four JAX runs below use the exact same **7.37B-token** budget (`7.2M` sequences x `1024` tokens, ~0.82 epochs of OpenWebText) for an apples-to-apples comparison. The `nanoGPT` column shows OpenAI's pretrained GPT-2 checkpoints evaluated on OpenWebText (`config/eval_gpt2*.py`).

| Model | Params | Tok/Param (at 7.37B tok) | JAX train loss | JAX val loss | nanoGPT baseline (train / val) | Delta vs nanoGPT (val) | Training time & hardware |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gpt2` (`02.GPT2-pretraining`) | 124M | 59.4 | 3.05 | 3.09 | 3.11 / 3.12 | -0.03 | 7.0 hr (TPU v3-8) |
| `gpt2-medium` (`02.GPT2-pretraining`) | 354M | 20.8 | 2.83 | 2.86 | 2.85 / 2.84 | +0.02 | 23.0 hr (TPU v3-8) |
| **`gpt2-large` (`02x`, this folder)** | **774M** | **9.5** | **2.79** (`2.791`) | **2.82** (`2.817`) | **2.66 / 2.67** | **+0.15** | **23.4 hr (TPU v5e-8, 88.1k tok/s)** |
| **`gpt2-xl` (`02x`, this folder)** | **1,558M** | **4.7** | **2.73** (`2.733`) | **2.76** (`2.757`) | **2.56 / 2.54** | **+0.22** | **40.7 hr (TPU v5e-8, 50.5k tok/s)** |

### Key takeaways
- **Clean monotonic scaling across all 4 sizes** on the same 7.37B-token budget: val loss drops `3.09 -> 2.86 -> 2.82 -> 2.76`.
- **Why Large (+0.15) and XL (+0.22) still have headroom vs nanoGPT's OpenAI checkpoints**: at a fixed 7.37B tokens, `gpt2` (59.4 tok/param) and `gpt2-medium` (20.8 tok/param) are at or above Chinchilla-optimal (~20 tok/param), whereas `gpt2-large` (9.5 tok/param) and `gpt2-xl` (4.7 tok/param) are significantly undertrained on tokens. Extending Large to ~15-20B tokens (~2-3x steps) and XL to ~30B tokens (~4x steps) would close the remaining gap to 2.67 / 2.54.
- **W&B runs**:
  - GPT-2 Large: `https://forge.coreweave.com/wandb/windmaple/GPT2-pretraining/runs/idcuw90g`
  - GPT-2 XL: `https://forge.coreweave.com/wandb/windmaple/GPT2-pretraining/runs/rhadvnly`

## Running on `node-13`

OpenWebText (`train.bin` and `val.bin`) is staged in `~/data/openwebtext/` on `node-13`, and `train_gpt2.py` is synced to `~/data/gpt2_pretrain/`.

```bash
# SSH into node-13
gcloud compute tpus tpu-vm ssh node-13 --zone=us-south1-a --ssh-flag="-o ProxyCommand=none"

# Activate the JAX / Flax NNX conda environment
conda activate maxtext-tunix

# Train GPT-2 Large (774M, 7.37B tokens, default preset: mb=256 x accum=2, remat=nothing)
python ~/data/gpt2_pretrain/train_gpt2.py \
  --variant GPT2-large \
  --max_steps 14062 \
  --eval_every 500 \
  --ckpt_every 2000 \
  --save_ckpt --resume --wandb

# Train GPT-2 XL (1.56B, 7.37B tokens, default preset: mb=40 x accum=13, remat=dots)
python ~/data/gpt2_pretrain/train_gpt2.py \
  --variant GPT2-xl \
  --max_steps 13846 \
  --eval_every 500 \
  --ckpt_every 2000 \
  --save_ckpt --resume --wandb
```
