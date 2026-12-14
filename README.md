# How to Fine-Tune an AI Model with Unsloth (Step-by-Step Guide)

> **DUMMY DATA ONLY - DO NOT PUBLISH REAL DATA HERE**
> This public guide uses 100% dummy example data. No real person, company,
> product, price, policy, email, or dataset from the private project is
> included. Dummy names: Arun Kumar, Green Valley Foods.
> The private dataset (`train_dataset_300.jsonl`) is NEVER committed here.
> See `.gitignore` - it blocks all real dataset files.

## What you will learn

1. Pick the right model for a free GPU
2. Prepare a ShareGPT dataset
3. Fine-tune with Unsloth + LoRA on Google Colab (free Tesla T4)
4. Test the model, save the adapter, export GGUF
5. Host it for free (demo only)

## Tools used (screenshots in `screenshots/`)

| Step | Software | Screenshot |
| --- | --- | --- |
| 1 | Google Colab (free T4 GPU) | `screenshots/01-colab-gpu.png` |
| 2 | Hugging Face - Unsloth models | `screenshots/02-huggingface-model.png` |
| 3 | ChatGPT - planning help | `screenshots/03-chatgpt-plan.png` |
| 4 | Unsloth + Python in Colab | `screenshots/04-unsloth-training.png` |
| 5 | GitHub - publish this guide | `screenshots/05-github-repo.png` |

Screenshots are added at the very end, after training works. No screenshot
may show a real email, real API key, real token, or real private data.

## Step 0 - What you need

- A Google account for Colab (free)
- A Hugging Face account (free, no card) - only if you want to share a model
- Python 3.11+, a browser, and about 1 hour

## Step 1 - Check your GPU (Colab)

1. Open Google Colab, create a new notebook.
2. Runtime > Change runtime type > Hardware accelerator = T4 GPU.
3. Run:
```python
!nvidia-smi
import torch
print(torch.cuda.get_device_name(0))
print(torch.cuda.get_device_properties(0).total_memory / 1e9)
```
Expected on free Colab: `Tesla T4`, about `15.6` GB VRAM.

## Step 2 - Pick the model (verified 2026-11-28)

Do NOT pick a model by parameter count alone. On a 15-16 GB T4:

| GPU VRAM | Model | Why |
| --- | --- | --- |
| 15-16 GB (free T4) | `unsloth/Qwen3-8B-bnb-4bit` | SAFE first choice, 8.2B params, 6.09 GB in 4-bit |
| 15-16 GB (borderline) | `unsloth/Qwen3-14B-bnb-4bit` | May work with batch 1, seq 1024, rank 8 - OOM risk |
| 24 GB | `unsloth/Qwen3-32B-bnb-4bit` | 19.2 GB weights, needs a bigger GPU |
| 40 GB+ | `unsloth/Llama-3.3-70B-Instruct-bnb-4bit` | 39.5 GB weights, needs A100/H100 |

Warning learned the hard way: `unsloth/Qwen3-30B-A3B-Instruct-2507-bnb-4bit`
does NOT exist on Hugging Face (404). The live 30B repo is BF16, 61.1 GB.
A MoE model's "3B active" does NOT mean only 3B weights load - all 30.5B
weights must fit in VRAM. Do not try it on a T4.

## Step 3 - Prepare a dataset (dummy example)

Format: ShareGPT `.jsonl`, one JSON object per line:
```json
{"conversations": [{"from": "human", "value": "What is /shop?"}, {"from": "gpt", "value": "Dummy shop answer."}]}
```

See `dummy-data/dummy_dataset_10.jsonl` - 10 dummy rows only.
Rules:
- All English, ASCII only.
- Human prompts unique.
- Policy answers must be consistent - never invent prices or policies.
- Split: 240 train / 30 validation / 30 test (for a 300-row set).

## Step 4 - Install Unsloth (in Colab)

Use the official Unsloth Colab install only. Do not upgrade TRL,
Transformers, or PyTorch separately - version mismatch breaks training.
Restart the runtime after install, then record versions.

## Step 5 - Train (safe first-run config for T4)

Model: `unsloth/Qwen3-8B-bnb-4bit`
- `max_seq_length=1024` (test 2048 only after success)
- LoRA `r=16`, `lora_alpha=32`, dropout `0.05`
- `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`
- `num_train_epochs=2`, `learning_rate=5e-5`
- `optim="adamw_8bit"`, `fp16=True`, `bf16=False` (T4: avoid bf16)
- `use_gradient_checkpointing="unsloth"`, `packing=False`
- Effective batch = 1 x 8 = 8. About 30 steps per epoch, 60 steps total.

Convert ShareGPT first: `human -> user`, `gpt -> assistant`.
Do not just rename `conversations` to `messages`.

## Step 6 - Test

Ask the trained model the same kinds of questions as the training data,
plus new unseen questions. If it gives a wrong policy answer, add more
examples for that policy and train again. Keep live prices and policies
in a RAG database, not only in the model.

## Step 7 - Save and export

- Save the LoRA adapter + tokenizer to Google Drive.
- Export GGUF `Q4_K_M` for Ollama / vLLM if needed.
- Do NOT merge a full-precision model on the T4.

## Step 8 - Free hosting (demo only)

- Hugging Face Spaces ZeroGPU (free): 5 min/day GPU quota, demo only.
- Spaces CPU Basic (free): too weak for LLM inference.
- Paid Inference Endpoints / GPU Spaces exist, but need payment.
- No card is needed for the free tiers above.

## Privacy checklist before publishing ANY repo

- [ ] No real names, emails, phone numbers, or order IDs
- [ ] No real dataset rows - dummy data only
- [ ] No API keys, tokens, or passwords (use Colab Secrets, never GitHub)
- [ ] No screenshots showing real accounts or private data
- [ ] `.gitignore` blocks `*.jsonl` real datasets, `.env`, `*.gguf` large files
- [ ] Publish ONLY after training works end-to-end

## Files in this public guide

- `README.md` - this guide
- `dummy-data/dummy_dataset_10.jsonl` - 10 dummy ShareGPT rows
- `train_dummy.py` - training script with dummy defaults (same safe config)
- `screenshots/` - software screenshots, added at the end
- `.gitignore` - blocks real data

## Diagrams

![Training flow](assets/training-flow.svg)

![Training loss animation](assets/training-animation.svg)

## Source links

- Unsloth: https://github.com/unslothai/unsloth
- Qwen3 model: https://huggingface.co/Qwen/Qwen3-8B
- Google Colab: https://colab.research.google.com
- Hugging Face: https://huggingface.co
- LoRA paper: https://arxiv.org/abs/2106.09685

## Interview talking points

- Why LoRA: train only small adapter weights, not the full model, so a free T4 GPU is enough.
- Why 4-bit quantization: the 8B model fits in about 6 GB VRAM.
- Fine-tune for style and tone; use RAG / exact lookup for facts.
- Always keep real private data out of public repos; publish dummy data only.
