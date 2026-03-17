#!/usr/bin/env python3
"""LoRA SFT training script for orchestrator.

Single run with configurable hyperparameters (no sweep).

Usage:
    python scripts/train_lora_sft.py --dataset-path ./data/sft/successful_trajectories \\
        --output-dir checkpoints/my-run --lora-rank 128 --learning-rate 4e-5 --epochs 3

    CUDA_VISIBLE_DEVICES=0 python scripts/train_lora_sft.py --dataset-path ./data/sft/successful_trajectories
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from datasets import Dataset, load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="LoRA SFT training (single run, no sweep)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Minimal: use defaults for model, LoRA, and training
    python scripts/train_lora_sft.py --dataset-path ./data/sft/successful_trajectories

    # With optimal sweep params
    python scripts/train_lora_sft.py --dataset-path ./data/filtered_traces.parquet \\
        --output-dir checkpoints/best --lora-rank 128 --learning-rate 4e-5 --epochs 3

    # Full precision, no 4-bit
    python scripts/train_lora_sft.py --dataset-path ./data/sft/successful_trajectories --no-4bit
        """,
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        required=True,
        help="Path to dataset: HuggingFace dataset directory (save_to_disk) or .parquet file",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints/qwen3-8b-orchestrator-lora",
        help="Output directory for checkpoints and final adapter (default: checkpoints/qwen3-8b-orchestrator-lora)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-8B",
        help=f"Base model name or path",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=128,
        help="LoRA rank (default: 64)",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=None,
        help="LoRA alpha; if unset, uses lora_alpha_ratio * lora_rank (default: None)",
    )
    parser.add_argument(
        "--lora-alpha-ratio",
        type=float,
        default=2.0,
        help="LoRA alpha = lora_rank * this ratio when --lora-alpha not set (default: 2.0)",
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.05,
        help="LoRA dropout (default: 0.05)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="Number of training epochs (default: 2)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=4e-5,
        help="Peak learning rate (default: 4e-5)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Per-device train batch size (default: 1)",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=8,
        help="Gradient accumulation steps (default: 8)",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.1,
        help="Warmup ratio (default: 0.1)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=16384,
        help=f"Max sequence length (default: 16384)",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit quantization (use full precision)",
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing (faster step, higher memory)",
    )
    parser.add_argument(
        "--save-strategy",
        type=str,
        default="steps",
        choices=["epoch", "steps", "no"],
        help="Save strategy; must match eval frequency when load_best_model_at_end is used (default: steps)",
    )
    parser.add_argument(
        "--logging-steps",
        type=int,
        default=10,
        help="Log every N steps (default: 10)",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Fraction of data to use for validation/eval (default: 0.1)",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=400,
        help="Run evaluation every N steps (default: 50)",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=400,
        help="Save checkpoint every N steps when save-strategy=steps (default: 50)",
    )
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=3,
        help="Max number of checkpoints to keep (default: 3)",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="Gradient clipping max norm (default: 1.0)",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="orchestrator-lora",
        help="W&B project name (default: orchestrator-lora)",
    )
    parser.add_argument(
        "--wandb-run-name",
        type=str,
        default=None,
        help="W&B run name (default: auto-generated from hyperparams)",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable W&B logging",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--multi-gpu",
        type=str,
        default=None,
        help="Comma-separated GPU IDs for multi-GPU DDP training (e.g. --multi-gpu 4,5,6). "
             "Re-launches the script via accelerate automatically.",
    )
    return parser.parse_args()

def main():
    args = parse_args()

    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        print(f"Error: Dataset path not found: {dataset_path}", file=sys.stderr)
        sys.exit(1)

    lora_alpha = args.lora_alpha
    if lora_alpha is None:
        lora_alpha = int(args.lora_rank * args.lora_alpha_ratio)

    run_name = args.wandb_run_name or f"r{args.lora_rank}-lr{args.learning_rate:.0e}-e{args.epochs}"
    use_wandb = not args.no_wandb

    print("=" * 70)
    print("LoRA SFT Training for Orchestrator")
    print("=" * 70)
    print(f"Model:         {args.model}")
    print(f"Output:        {args.output_dir}")
    print(f"Data:          {args.dataset_path}")
    print(f"LoRA rank:     {args.lora_rank}")
    print(f"LoRA alpha:    {lora_alpha}")
    print(f"Epochs:        {args.epochs}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Val split:     {args.val_split:.0%}")
    print(f"4-bit:         {not args.no_4bit}")
    print(f"Grad ckpt:     {not args.no_gradient_checkpointing}")
    print(f"WandB:         {'enabled (' + args.wandb_project + ')' if use_wandb else 'disabled'}")
    print("=" * 70)

    # Save training config early (so it exists even if run crashes)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config["lora_alpha"] = lora_alpha
    config_path = output_path / "training_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Training config will be saved to {config_path}")

    if use_wandb:
        import wandb
        wandb.init(project=args.wandb_project, name=run_name, config={
            "model": args.model,
            "lora_rank": args.lora_rank,
            "lora_alpha": lora_alpha,
            "lora_dropout": args.lora_dropout,
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "warmup_ratio": args.warmup_ratio,
            "max_length": args.max_length,
            "val_split": args.val_split,
            "use_4bit": not args.no_4bit,
            "gradient_checkpointing": not args.no_gradient_checkpointing,
            "seed": args.seed,
        })

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=True,
        model_max_length=args.max_length,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("\nLoading dataset...")
    if dataset_path.is_file() and dataset_path.suffix.lower() == ".parquet":
        ds = Dataset.from_parquet(str(dataset_path))
    elif dataset_path.is_dir():
        ds = load_from_disk(str(dataset_path))
    else:
        print(f"Error: Expected a .parquet file or a HuggingFace dataset directory, got: {dataset_path}", file=sys.stderr)
        sys.exit(1)
    print(f"Loaded {len(ds)} samples")

    def preprocess(example):
        messages = example['conversations']
        try:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        except Exception:
            parts = []
            for msg in messages:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role == "system":
                    parts.append(f"<|im_start|>system\n{content}<|im_end|>")
                elif role == "user":
                    parts.append(f"<|im_start|>user\n{content}<|im_end|>")
                elif role == "assistant":
                    parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")
                elif role == "tool":
                    parts.append(f"<|im_start|>tool\n{content}<|im_end|>")
            text = "\n".join(parts)
        return {"text": text}

    print("\nPreprocessing dataset...")
    ds = ds.map(preprocess, remove_columns=ds.column_names, num_proc=4)
    print(f"Sample text length: {len(ds[0]['text'])} chars")

    print(f"\nSplitting dataset (val={args.val_split:.0%})...")
    split = ds.train_test_split(test_size=args.val_split, seed=args.seed)
    train_dataset = split["train"]
    eval_dataset = split["test"]
    print(f"Train: {len(train_dataset):,}, Val: {len(eval_dataset):,}")

    if use_wandb:
        import wandb
        wandb.log({
            "dataset/train_samples": len(train_dataset),
            "dataset/eval_samples": len(eval_dataset),
        })

    bnb_config = None
    if not args.no_4bit:
        print("\nLoading model with 4-bit quantization...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        print("\nLoading model (full precision)...")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    n_gpus = torch.cuda.device_count()
    if local_rank >= n_gpus:
        print(
            f"Error: LOCAL_RANK={local_rank} but only {n_gpus} GPU(s) visible (CUDA_VISIBLE_DEVICES). "
            "Use --num_processes equal to the number of GPUs, e.g. 2 GPUs → accelerate launch --num_processes=2",
            file=sys.stderr,
        )
        sys.exit(1)
    attn_impl = "flash_attention_2"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=bnb_config,
            device_map={"": local_rank},
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
        )
        print(f"Using attention: {attn_impl}")
    except ImportError:
        attn_impl = "sdpa"
        print(f"Flash Attention 2 not available, falling back to: {attn_impl}")
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=bnb_config,
            device_map={"": local_rank},
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
        )

    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)

    print("\nConfiguring LoRA...")
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=lora_alpha,
        target_modules=TARGET_MODULES,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if use_wandb:
        import wandb
        trainable_params, all_params = model.get_nb_trainable_parameters()
        wandb.log({
            "model/trainable_params": trainable_params,
            "model/total_params": all_params,
            "model/trainable_pct": 100 * trainable_params / all_params,
        })

    # Auto-resume from latest checkpoint if one exists
    output_path = Path(args.output_dir)
    resume_checkpoint = None
    existing_checkpoints = sorted(
        output_path.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if existing_checkpoints:
        resume_checkpoint = str(existing_checkpoints[-1])
        print(f"\nResuming from checkpoint: {resume_checkpoint}")

    print("\nConfiguring training...")
    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        max_length=args.max_length,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=True,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="wandb" if use_wandb else "none",
        run_name=run_name,
        dataset_text_field="text",
        packing=True,
        seed=args.seed,
        dataloader_pin_memory=True,
        dataloader_num_workers=4,
    )

    print("\nStarting training...")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=resume_checkpoint)

    print("\nSaving model...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    # Re-save config so it stays next to final model
    config_path = Path(args.output_dir) / "training_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    if use_wandb:
        import wandb
        wandb.finish()

    print(f"\n✅ Training complete! Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
