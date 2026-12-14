# Dummy training script - SAME safe config as the real run, dummy data only.
# Model: unsloth/Qwen3-8B-bnb-4bit
# max_seq_length=1024, LoRA r=16, lora_alpha=32, batch 1, grad accum 8,
# epochs 2, lr 5e-5, optim adamw_8bit, fp16=True, bf16=False
# Dataset: dummy-data/dummy_dataset_10.jsonl (10 dummy rows)
# Real dataset is NEVER used in this public guide.
MODEL_NAME = "unsloth/Qwen3-8B-bnb-4bit"
DATASET_PATH = "dummy-data/dummy_dataset_10.jsonl"
print(f"Dummy run only. Model: {MODEL_NAME}, dataset: {DATASET_PATH}")
print("See README.md for the full step-by-step guide.")
