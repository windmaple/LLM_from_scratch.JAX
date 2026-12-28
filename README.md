This repository host LLM tutorials based on JAX.
* [01.miniGPT](./01.miniGPT/): build a miniGPT model from scratch and pretrain it on the TinyStories dataset
* [02.GPT2 pretraning](./02.GPT2-pretraining/): pretrain 124M and 354M GPT2 on the OpenWebText dataset (inspired by [nanoGPT](https://github.com/karpathy/nanoGPT))
* [02x.GPT2-pretraining](./02x.GPT2-pretraining/): scale GPT2 pretraining to GPT2-large (774M) and GPT2-xl (1.56B) on TPU v5e-8 with FSDP, activation checkpointing, scanned layers, and microbatching
* [03.GPT2 instruction tuning](./03.GPT2-instruct-tuning/): instruction tune the 124M pretrained GPT2 from above and from Hugging Face
* [04.GPT2_LoRA](./04.GPT2-LoRA): use LoRA to instruct tune the 124M pretrained GPT2
* [05.GPT2 DPO](./05.GPT2-DPO/GPT2-DPO.ipynb): use [Direct Preference Optimization](https://arxiv.org/abs/2205.11916) to align the 124M pretrained GPT2
* [06.Loading the Llama 3.2 1B model](./04.Loading-model-from-HF/): load an existing model from Hugging Face and run inference
* [07.dLLM](./07.dLLM/): turn the miniGPT into a masked diffusion language model (MDLM / LLaDA) and train it on TinyStories
* [08.Reasoning](./08.Reasoning/): train Gemma3 1B into a math reasoning model with GSM8K
