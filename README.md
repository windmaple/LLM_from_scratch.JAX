This repository hosts LLM tutorials based on JAX and Flax NNX.

| Tutorial | Topic | Description |
| --- | --- | --- |
| [01.miniGPT](./01.miniGPT/) | MiniGPT pretraining | Build a miniGPT model from scratch and pretrain it on TinyStories |
| [02.GPT2-pretraining](./02.GPT2-pretraining/) | GPT-2 pretraining | Pretrain 124M and 354M GPT-2 on OpenWebText (inspired by [nanoGPT](https://github.com/karpathy/nanoGPT)) |
| [02x.GPT2-pretraining](./02x.GPT2-pretraining/) | GPT-2 Large / XL scaling | Scale GPT-2 pretraining to 774M and 1.56B on TPU v5e-8 with FSDP, activation checkpointing, scanned layers, and microbatching |
| [03.GPT2-instruct-tuning](./03.GPT2-instruct-tuning/) | Instruction tuning | Instruction-tune the 124M pretrained GPT-2 from scratch and from Hugging Face |
| [04.GPT2-LoRA](./04.GPT2-LoRA/) | LoRA fine-tuning | Use LoRA to instruction-tune the 124M pretrained GPT-2 |
| [05.GPT2-DPO](./05.GPT2-DPO/GPT2-DPO.ipynb) | Preference alignment | Use [Direct Preference Optimization](https://arxiv.org/abs/2205.11916) to align the 124M pretrained GPT-2 |
| [06.Loading-model-from-HF](./06.Loading-model-from-HF/) | HF weight loading | Load a pretrained Llama 3.2 1B model from Hugging Face and run inference |
| [07.dLLM](./07.dLLM/) | Masked diffusion LM | Turn miniGPT into a masked diffusion language model (MDLM / LLaDA) and train it on TinyStories |
| [08.RLVR](./08.RLVR/) | GRPO math reasoning | Train Gemma 3 1B into a math reasoning model on GSM8K with GRPO |
| [09.OPD](./09.OPD/) | On-policy distillation | Distill Gemma 4 31B's native thinking format into Gemma 3 1B on GSM8K via on-policy distillation |
| [10.GPT2-pretraining-pathways](./10.GPT2-pretraining-pathways/) | GPT-2 on Pathways on Cloud | Pretrain GPT-2 (124M to 1.56B) across 2x TPU v5e-8 hosts with Pathways on Cloud, vanilla Flax NNX, and Google Grain |
