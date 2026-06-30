"""
QLoRA fine-tuning of a base instruct model on the text-to-SQL task.

Usage:
    python src/train.py --config configs/qlora_config.yaml
"""

import argparse

import yaml
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer

from model_utils import load_quantized_model, attach_lora


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def formatting_func(example):
    return f"{example['instruction']}{example['output']}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/qlora_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    model, tokenizer = load_quantized_model(cfg["model"]["base_model"], cfg["quantization"])
    model = attach_lora(model, cfg["lora"])

    train_ds = load_dataset("json", data_files="data/processed/train.jsonl", split="train")
    val_ds = load_dataset("json", data_files="data/processed/val.jsonl", split="train")

    train_args = TrainingArguments(
        output_dir=cfg["training"]["output_dir"],
        num_train_epochs=cfg["training"]["num_train_epochs"],
        per_device_train_batch_size=cfg["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        gradient_checkpointing=cfg["training"]["gradient_checkpointing"],
        learning_rate=cfg["training"]["learning_rate"],
        lr_scheduler_type=cfg["training"]["lr_scheduler_type"],
        warmup_ratio=cfg["training"]["warmup_ratio"],
        weight_decay=cfg["training"]["weight_decay"],
        optim=cfg["training"]["optim"],
        logging_steps=cfg["training"]["logging_steps"],
        save_steps=cfg["training"]["save_steps"],
        eval_steps=cfg["training"]["eval_steps"],
        evaluation_strategy="steps",
        save_total_limit=cfg["training"]["save_total_limit"],
        bf16=cfg["training"]["bf16"],
        report_to=cfg["training"]["report_to"],
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        formatting_func=formatting_func,
        max_seq_length=cfg["model"]["max_seq_length"],
        args=train_args,
    )

    trainer.train()

    final_path = f"{cfg['training']['output_dir']}/final_adapter"
    trainer.model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"Saved final LoRA adapter to {final_path}")


if __name__ == "__main__":
    main()
