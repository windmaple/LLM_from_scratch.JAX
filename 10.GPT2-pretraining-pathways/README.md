# GPT-2 pretraining with Flax NNX, Grain, and Pathways on Cloud

This project ports [windmaple/LLM_from_scratch.JAX (`02.GPT2-pretraining`)](https://github.com/windmaple/LLM_from_scratch.JAX/tree/main/02.GPT2-pretraining) from a single-host notebook to all four GPT-2 model sizes - **`gpt2` (124M)**, **`gpt2-medium` (355M)**, **`gpt2-large` (774M)**, and **`gpt2-xl` (1.56B)** - orchestrated with **[Pathways on Cloud](https://docs.cloud.google.com/ai-hypercomputer/docs/workloads/pathways-on-cloud/pathways-intro)** across **2x TPU v5e-8 hosts (16 chips total, 256 GB HBM)**.

The codebase prioritizes **simplicity and educational clarity**, staying as close as possible to the original `02.GPT2-pretraining` notebook:

- **Vanilla `flax.nnx` model**: plain `nnx.MultiHeadAttention`, `nnx.LayerNorm`, `nnx.Linear`, `nnx.Embed`, and a readable `for transformer_block in self.transformer_blocks:` loop - no `remat`, no `vmap`/`lax.scan`, and no fused custom attention kernels.
- **Simple FSDP sharding**: standard `nnx.with_partitioning(..., 'fsdp')` on `embed_dim` (which is divisible by 8 and 16 for every GPT-2 size, including GPT-2 XL's 25 attention heads) plus `nnx.get_partition_spec(nnx.state(model))`.
- **Google Grain data loading**: `grain.RandomAccessDataSource` over OpenWebText `train.bin`/`val.bin` with `grain.IndexSampler`, `grain.Batch`, and explicit `worker_count` + `/dev/shm` per Pathways best practices.
- **Single-controller Pathways execution**: `pathwaysutils.initialize()` exposes all 16 TPU chips across both `v5e-8` slices to one Python training loop (`@nnx.jit train_step`), with Orbax direct worker-to-GCS checkpointing (`ENABLE_PATHWAYS_PERSISTENCE=1`) and W&B + Cloud Monitoring TPU telemetry.

## What changed from `02.GPT2-pretraining`

| Area | Original `02.GPT2-pretraining` | This Pathways port (`10.GPT2-pretraining-pathways`) |
|---|---|---|
| Orchestration | Single-host notebook (Colab / Kaggle / single TPU VM) | **Pathways on Cloud** single-controller on GKE (`JobSet` across 2x `v5e-8` slices) |
| Model scale | `gpt2` (124M), `gpt2-medium` (355M) | `gpt2` (124M), `gpt2-medium` (355M), `gpt2-large` (774M), `gpt2-xl` (1.56B) |
| Model code | `nnx.MultiHeadAttention` + plain block loop | **Same** vanilla `nnx.MultiHeadAttention` + plain `nnx.List` block loop (no `remat`/`scan`), with GPT-2 residual init scaling (`0.02 / sqrt(2 * N)`) for 36-48 layer stability |
| Sharding | `('batch', 'model') = (8, 1)` on `num_heads` | `('data', 'fsdp') = (2, 8)` via `nnx.with_partitioning` on `embed_dim` (works for GPT-2 XL's 25 heads without custom sharding logic) |
| Data loader | Manual `np.random.randint` + `np.memmap` | **Google Grain** (`OpenWebTextDataSource` + `IndexSampler` + `Batch` + `DataLoader`) |
| Optimization | Cosine decay AdamW (`5e-4 -> 0`) | Warmup + cosine decay AdamW (`-> 0`), global norm clipping (`1.0`), 2D-only weight decay |
| Checkpointing | Local `orbax.PyTreeCheckpointer` | Orbax `CheckpointManager` with `ENABLE_PATHWAYS_PERSISTENCE=1` for direct worker-to-GCS save/restore |

## Architecture overview

On GKE, each training run deploys a Kubernetes `JobSet` with two replicated jobs:

1. **`pathways-head`** (scheduled on `cpu-np`, `n2-standard-64`):
   - `pathways-rm` (`server:jax-0.12.1`): Pathways Resource Manager (`--instance_type=tpuv5e1t:2x4`, `--instance_count=2`).
   - `pathways-proxy` (`proxy_server:jax-0.12.1`): IFRT gRPC proxy server listening on `:29000`.
   - `user-workload` (`trainer:jax-0.12.1`): single Python controller running `python3 -m gpt2_pathways.train` with `JAX_PLATFORMS=proxy`, `JAX_BACKEND_TARGET=grpc://localhost:29000`, `ENABLE_PATHWAYS_PERSISTENCE=1`, and a 32 GiB memory-backed `/dev/shm` mount for Grain workers.
2. **`pathways-worker`** (2 replicas across `tpu-np-1` and `tpu-np-2`, each `ct5lp-hightpu-8t`, topology `2x4`):
   - `pathways-worker` (`server:jax-0.12.1`) requesting `google.com/tpu: "8"` per slice (16 TPU v5e chips total).

In Python, `pathwaysutils.initialize()` exposes all 16 chips across both slices to the single controller (`jax.process_index() == 0`, `len(jax.devices()) == 16`). `build_device_mesh()` places `fsdp` (8 chips) inside each `v5e-8` slice over fast ICI and `data` (2 slices) across DCN.

## Model configurations

| Variant | Layers | `embed_dim` | Heads | FFN dim | Exact params | Default batch size (no `remat`) | Default steps (7.37B tok) | Default peak LR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpt2` | 12 | 768 | 12 | 3072 | 124,439,808 | 128 | 56,250 | `6.0e-4` |
| `gpt2-medium` | 24 | 1024 | 16 | 4096 | 354,823,168 | 64 | 112,500 | `5.0e-4` |
| `gpt2-large` | 36 | 1280 | 20 | 5120 | 774,030,080 | 32 | 225,000 | `3.0e-4` |
| `gpt2-xl` | 48 | 1600 | 25 | 6400 | 1,557,611,200 | 16 | 450,000 | `2.5e-4` |

## Training results on 2x TPU v5e-8 (OpenWebText, 7.37B tokens)

All four variants were trained end-to-end from scratch on OpenWebText (`7.37B` tokens, matching `02.GPT2-pretraining`'s token budget) with 0 job restarts. For comparison, the table also includes our earlier high-throughput run (`v2`: `remat` + fused attention + `batch=512`), the original `02.GPT2-pretraining` notebook, and nanoGPT's OpenAI pretrained checkpoint baselines (~40B tokens of WebText evaluated on OpenWebText):

| Model | Params | `02.GPT2-pretraining` (7.37B tok) | High-throughput `v2` (`remat` + fused attn, batch 512, 7.37B) | **This simplified code (Grain + vanilla MHA, no `remat`, 7.37B)** | nanoGPT OpenAI baseline (~40B tok WebText) |
|---|---:|---|---|---|---|
| `gpt2` | 124M | `3.05` / `3.09` | `3.054` / `3.082` (`1,042k tok/s`, ~2.0h) | **`3.058` / `3.062`** (`batch=128`, `730k tok/s`, ~2.8h) | `3.11` / `3.12` |
| `gpt2-medium` | 355M | `2.83` / `2.86` | `2.891` / `2.924` (`356k tok/s`, ~5.8h) | **`2.879` / `2.876`** (`batch=64`, `220k tok/s`, ~9.3h) | `2.85` / `2.84` |
| `gpt2-large` | 774M | - | `2.777` / `2.816` (`195k tok/s`, ~10.7h) | **`2.795` / `2.772`** (`batch=32`, `65k tok/s`, ~31.5h) | `2.66` / `2.67` |
| `gpt2-xl` | 1,558M | - | **`2.703` / `2.754`** (`108k tok/s`, ~19.0h) | `2.824` / `2.831` (`batch=16`, `21k tok/s`, ~97h) | `2.56` / `2.54` |

### Key takeaways from comparing losses

1. **Batch size and update count matter at 7.37B tokens (`base`, `medium`, `large`):** Dropping batch size from `512` (`14,062` updates in `v2`) to `128 / 64 / 32` (`56k / 112.5k / 225k` updates) and decaying cosine LR to `0` improved validation loss across all three models (`3.082 -> 3.062`, `2.924 -> 2.876`, `2.816 -> 2.772`), closely matching or beating `02.GPT2-pretraining`.
2. **Why `remat` and fused attention still matter at 1.5B+ scale (`gpt2-xl`):** Without `remat` and with vanilla `nnx.MultiHeadAttention` materializing `O(T^2)` attention matrices for all 48 layers, HBM (15.75 GiB/chip on v5e) caps `gpt2-xl` at `batch=16` (`1 seq/chip`, `10.5 GiB` used). At `batch=16`, each step is bandwidth/collective-bound (`21k tok/s` vs `108k tok/s` in `v2`) and per-step gradient noise hurts final loss (`2.831` vs `2.754`). For high-efficiency 1.5B+ scaling, see [02x.GPT2-pretraining](../02x.GPT2-pretraining/).
3. **Why `large` and `xl` remain above nanoGPT's OpenAI baselines (`2.67` / `2.54`):** The nanoGPT README baselines are OpenAI's official checkpoints trained on ~40B tokens of WebText (and nanoGPT's own `config/train_gpt2.py` trains for ~295B tokens). A `7.37B`-token budget provides `59.4 tok/param` for `gpt2` and `20.8 tok/param` for `gpt2-medium` (enough to match WebText baselines thanks to in-distribution OpenWebText training), but only `9.5 tok/param` for `gpt2-large` and `4.7 tok/param` for `gpt2-xl`.

## Directory layout

```text
10.GPT2-pretraining-pathways/
├── Dockerfile                  # Python 3.12 + jax==0.12.1 + flax (nnx) + grain + pathwaysutils + orbax
├── cloudbuild.yaml             # Builds image, runs pytest, pushes to Artifact Registry
├── requirements.txt            # Pinned dependencies aligned with Pathways jax-0.12.1
├── pyproject.toml
├── gpt2_pathways/
│   ├── config.py               # GPT2Config presets (gpt2..gpt2-xl) and TrainConfig
│   ├── model.py                # Vanilla Flax NNX GPT-2, simple FSDP sharding, generation
│   ├── data.py                 # Google Grain OpenWebTextDataSource + SyntheticTokenDataSource
│   ├── checkpoint.py           # Orbax CheckpointManager with Pathways GCS persistence
│   ├── tpu_metrics.py          # Cloud Monitoring TPU telemetry poller for W&B
│   └── train.py                # Single-controller @nnx.jit training loop, eval, W&B
├── k8s/
│   ├── gpt2-base-jobset.yaml   # Batch Pathways JobSet for GPT-2 Base on 2x v5e-8
│   ├── gpt2-medium-jobset.yaml # Batch Pathways JobSet for GPT-2 Medium on 2x v5e-8
│   ├── gpt2-large-jobset.yaml  # Batch Pathways JobSet for GPT-2 Large on 2x v5e-8
│   ├── gpt2-xl-jobset.yaml     # Batch Pathways JobSet for GPT-2 XL on 2x v5e-8
│   └── interactive-jobset.yaml # Headless Pathways JobSet for interactive port-forwarding
├── scripts/
│   ├── setup_cluster.sh        # Provisions GKE cluster + cpu-np + 2x ct5lp-hightpu-8t + JobSet
│   ├── build_image.sh          # Runs Cloud Build + pytest + pushes trainer image
│   ├── prepare_data.sh         # Stages windmaple/OpenWebText-gpt2 into GCS on cpu-np
│   ├── generate_jobset.py      # Generates custom Pathways JobSet YAML manifests
│   ├── submit_job.sh           # Submits a JobSet and tails user-workload logs
│   ├── run_full_suite.sh       # Server-side GKE orchestrator for all 4 GPT-2 variants
│   ├── tpu_status.py           # Queries live TPU utilization and HBM from Cloud Monitoring
│   └── teardown_cluster.sh     # Deletes the GKE cluster when finished
└── tests/
    └── test_model_and_sharding.py
```

## Quickstart

### 1. Provision the GKE cluster with 2x v5e-8 hosts

```bash
./scripts/setup_cluster.sh
```

### 2. Build, test, and push the trainer image

```bash
./scripts/build_image.sh
```

### 3. Stage the OpenWebText dataset to GCS

```bash
export KAGGLE_USERNAME=<your_kaggle_username>
export KAGGLE_KEY=<your_kaggle_api_key>
./scripts/prepare_data.sh
```

### 4. Run training on Pathways

```bash
# Single variant
./scripts/submit_job.sh gpt2-large

# Full 4-variant suite orchestrated server-side on GKE
./scripts/run_full_suite.sh
```

### 5. Clean up billable resources

```bash
./scripts/teardown_cluster.sh
```
