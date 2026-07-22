from __future__ import annotations

import argparse
from typing import Any, Dict

import yaml
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_dataset(samples: list[dict[str, str]]) -> Dataset:
    return Dataset.from_list(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Supervised fine-tuning entrypoint")
    parser.add_argument("--config", default="configs/sft.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    model_name = config.get("model_name", "meta-llama/Llama-3.1-70B")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto")

    training_args = TrainingArguments(
        output_dir=config.get("output_dir", "artifacts/sft"),
        per_device_train_batch_size=config.get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 8),
        learning_rate=config.get("learning_rate", 2e-5),
        num_train_epochs=config.get("num_train_epochs", 1),
        logging_steps=10,
        save_steps=100,
        report_to="none",
    )

    sample_data = [{"text": "Teisinis atsakymas: ..."}]
    dataset = build_dataset(sample_data)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
    )
    trainer.train()


if __name__ == "__main__":
    main()
