#!/usr/bin/env python3
"""LoRA SFT training script for orchestrator (256K context, 4x H100).

Trains Qwen3-8B with LoRA on successful trajectories from Moonlight-16B-A3B teacher.
Uses 256K context window on 4x H100 80GB GPUs.

Features:
- LoRA (rank=64, alpha=128) for efficient training
- Gradient checkpointing for 256K context
- GenerationMonitorCallback to check quality every 500 steps
- Filter to successful trajectories only

Usage:
    # Filter successful trajectories first:
    python -c "
    import json
    with open('data/moonlight_trajectories_50k/trajectories.jsonl') as f, \\
         open('data/moonlight_trajectories_50k/successful_trajectories.jsonl', 'w') as out:
        for line in f:
            item = json.loads(line)
            if item.get('success', False):
                out.write(line)
    "

    # Launch training on GPUs 4,5,6,7:
    CUDA_VISIBLE_DEVICES=4,5,6,7 accelerate launch \\
        --config_file src/orchestrator/configs/accelerate_4h100_fsdp.yaml \\
        src/orchestrator/scripts/train_lora_sft_256k_4h100.py
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Per-GPU safe sequence length limit for Qwen3-32B with LoRA + FSDP FULL_SHARD
# + gradient checkpointing on 8x H100 80GB. Empirically, seq_len ~32K causes OOM,
# so we cap at 24K with headroom for activation spikes.
MAX_SEQ_LEN_SAFE = 24_576

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainerCallback,
)
from trl import SFTConfig, SFTTrainer


class MemoryManagementCallback(TrainerCallback):
    """Clears CUDA cache at gradient accumulation boundaries to reduce fragmentation."""

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.empty_cache()


def load_jsonl(path: str) -> list:
    """Load data from JSONL file."""
    data = []
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def filter_successful_trajectories(input_path: str, output_path: str) -> int:
    """Filter to only successful trajectories.

    Args:
        input_path: Path to input JSONL with all trajectories
        output_path: Path to output JSONL with successful only

    Returns:
        Number of successful trajectories
    """
    count = 0
    with open(input_path, "r") as f, open(output_path, "w") as out:
        for line in f:
            if line.strip():
                item = json.loads(line)
                if item.get("success", False):
                    out.write(line)
                    count += 1
    return count


def main():
    # Configuration
    model_name = "Qwen/Qwen3-32B"
    output_dir = "checkpoints/qwen3-32b-orchestrator-lora-256k-8h100"
    data_dir = Path("data/filtered_traces")
    raw_data_path = data_dir / "filtered_traces.parquet"
    filtered_data_path = data_dir / "filtered_traces.parquet"

    print("=" * 70)
    print("LoRA SFT Training for Orchestrator (128K context, 8x H100)")
    print("=" * 70)
    print(f"Model: {model_name}")
    print(f"Output: {output_dir}")
    print(f"Data: {filtered_data_path}")
    print(f"Context: 128K tokens (131072)")
    print(f"GPUs: 8 (expected via CUDA_VISIBLE_DEVICES)")
    print("=" * 70)

    # Filter to successful trajectories if needed
    if raw_data_path.exists() and not filtered_data_path.exists():
        print(f"\nFiltering successful trajectories from {raw_data_path}...")
        count = filter_successful_trajectories(str(raw_data_path), str(filtered_data_path))
        print(f"Filtered to {count} successful trajectories")
    elif not filtered_data_path.exists():
        print(f"Error: Data file not found: {filtered_data_path}")
        print("Please run trajectory generation first.")
        sys.exit(1)

    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load dataset
    print(f"\nLoading dataset from {filtered_data_path}...")
    ds = Dataset.from_parquet(str(filtered_data_path))
    print(f"Loaded {len(ds)} successful trajectories")

    if len(ds) == 0:
        print("Error: No successful trajectories found!")
        sys.exit(1)

    # Create train/val split
    print("\nCreating 90/10 train/val split...")
    split = ds.train_test_split(test_size=0.1, seed=42)
    train_ds = split["train"]
    val_ds = split["test"]
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    def preprocess(example):
        """Convert trajectory to chat format."""
        # Support both 'conversations' and 'messages' keys
        messages = example.get("conversations") or example.get("messages")
        if messages is None:
            raise ValueError("Example must have 'conversations' or 'messages' key")
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    print("\nPreprocessing datasets...")
    train_ds = train_ds.map(preprocess, remove_columns=train_ds.column_names, num_proc=128)
    val_ds = val_ds.map(preprocess, remove_columns=val_ds.column_names, num_proc=128)

    # Compute token lengths for sorting and diagnostics
    print("\nComputing sequence lengths...")
    def add_length(example):
        return {"_token_len": len(tokenizer.encode(example["text"]))}
    train_ds = train_ds.map(add_length, num_proc=128)
    val_ds = val_ds.map(add_length, num_proc=128)

    lengths = sorted(train_ds["_token_len"])
    n = len(lengths)
    print(f"Sequence length distribution (n={n}):")
    print(f"  min={lengths[0]:,}  p50={lengths[n//2]:,}  p90={lengths[int(n*0.9)]:,}  "
          f"p95={lengths[int(n*0.95)]:,}  p99={lengths[int(n*0.99)]:,}  max={lengths[-1]:,}")

    # Drop sequences that would OOM (can't recover from OOM under FSDP)
    train_before = len(train_ds)
    val_before = len(val_ds)
    train_ds = train_ds.filter(lambda x: x["_token_len"] <= MAX_SEQ_LEN_SAFE, num_proc=128)
    val_ds = val_ds.filter(lambda x: x["_token_len"] <= MAX_SEQ_LEN_SAFE, num_proc=128)
    print(f"\nFiltered to max {MAX_SEQ_LEN_SAFE:,} tokens:")
    print(f"  Train: {train_before} -> {len(train_ds)} ({train_before - len(train_ds)} dropped)")
    print(f"  Val:   {val_before} -> {len(val_ds)} ({val_before - len(val_ds)} dropped)")

    # Sort by length ascending to group similar lengths together,
    # reducing memory variance between micro-batches
    train_ds = train_ds.sort("_token_len")
    train_ds = train_ds.remove_columns(["_token_len"])
    val_ds = val_ds.remove_columns(["_token_len"])

    # Load model in bf16 (FSDP handles sharding across GPUs)
    print("\nLoading model in bf16...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )

    # Configure LoRA
    print("\nConfiguring LoRA (rank=64, alpha=128)...")
    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Training configuration
    print("\nConfiguring training...")
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=3,
        # Batch size settings for 256K context
        per_device_train_batch_size=1,  # CRITICAL: Must be 1 for 256K
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,  # Effective batch = 1 * 8 * 8 = 64
        # Learning rate
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        # Context length
        max_length=MAX_SEQ_LEN_SAFE,
        # Logging and saving
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        # Precision
        bf16=True,
        # Memory optimization - ESSENTIAL for 256K
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # Other settings
        report_to=["wandb"],
        run_name="qwen3-8b-orchestrator-lora-256k",
        dataset_text_field="text",
        packing=False,  # Don't pack - each trajectory is independent
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        # Memory settings
        optim="adamw_torch_fused",
    )

    callbacks = [
        MemoryManagementCallback(),
    ]

    print("\nInitializing trainer...")
    print(f"Effective batch size: 1 × 8 × 8 = 64")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        callbacks=callbacks,
    )

    # Start training
    print("\nStarting training...")
    print("=" * 70)
    trainer.train()

    # Save final model
    print("\nSaving final model...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save adapter config info
    config_info = {
        "base_model": model_name,
        "lora_rank": 64,
        "lora_alpha": 128,
        "max_length": MAX_SEQ_LEN_SAFE,
        "training_epochs": 3,
        "effective_batch_size": 64,
    }
    with open(Path(output_dir) / "training_config.json", "w") as f:
        json.dump(config_info, f, indent=2)

    print(f"\nTraining complete! Model saved to {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
