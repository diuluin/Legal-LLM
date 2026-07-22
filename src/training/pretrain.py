"""Tęstinio pretreniravimo (continual pretraining) įėjimo taškas.

Pataisyta versija:
- įkelia realius duomenis iš ``data/cleaned/`` (arba nurodyto katalogo) vietoj
  tuščio sąrašo;
- palaiko LoRA (peft) adapterius;
- palaiko 4-bit kvantavimą (bitsandbytes) – būtina 70B modeliui;
- palaiko gradient checkpointing;
- naudoja tikrą HuggingFace ``Dataset``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import yaml
from datasets import Dataset
from transformers import TrainingArguments

from src.training.model_utils import apply_lora, load_model, load_tokenizer


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_text_dataset(data_dir: str) -> Dataset:
    """Įkelia visus tekstus iš .jsonl / .json failų kataloge į HF Dataset."""
    import json

    data_path = Path(data_dir)
    records: List[Dict[str, str]] = []

    for file_path in sorted(data_path.rglob("*.jsonl")):
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                text = item.get("text", "").strip()
                if text:
                    records.append({"text": text})

    # Papildomai palaikome .json failus (senesnis formatas).
    for file_path in sorted(data_path.rglob("*.json")):
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        items = data if isinstance(data, list) else [data]
        for item in items:
            if isinstance(item, dict):
                text = item.get("text") or " ".join(item.get("chunks", []))
                if text and text.strip():
                    records.append({"text": text.strip()})

    if not records:
        raise ValueError(
            f"Kataloge '{data_dir}' nerasta treniravimo duomenų. "
            "Pirmiausia paleiskite preprocessing pipeline (make preprocess)."
        )

    print(f"[pretrain] Įkelta {len(records)} teksto įrašų iš {data_dir}")
    return Dataset.from_list(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tęstinio pretreniravimo įėjimo taškas")
    parser.add_argument("--config", default="configs/pretrain.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    model_name = config.get("model_name", "meta-llama/Llama-3.1-8B")
    data_dir = config.get("data_dir", "data/cleaned")

    use_lora = bool(config.get("use_lora", True))
    load_in_4bit = bool(config.get("load_in_4bit", False))
    gradient_checkpointing = bool(config.get("gradient_checkpointing", True))
    max_seq_length = int(config.get("max_seq_length", 2048))

    tokenizer = load_tokenizer(model_name)
    dataset = load_text_dataset(data_dir)

    model = load_model(
        model_name,
        load_in_4bit=load_in_4bit,
        gradient_checkpointing=gradient_checkpointing,
        torch_dtype=config.get("torch_dtype", "bfloat16"),
    )

    if use_lora:
        model = apply_lora(
            model,
            lora_config=config.get("lora", {}),
            prepare_for_kbit=load_in_4bit,
        )

    # SFTTrainer čia naudojamas kaip patogus „packing" treneris pretreniravimui.
    from trl import SFTConfig, SFTTrainer

    sft_config = SFTConfig(
        output_dir=config.get("output_dir", "artifacts/pretrain"),
        per_device_train_batch_size=config.get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 8),
        learning_rate=float(config.get("learning_rate", 2e-5)),
        num_train_epochs=config.get("num_train_epochs", 1),
        logging_steps=config.get("logging_steps", 10),
        save_steps=config.get("save_steps", 100),
        save_total_limit=config.get("save_total_limit", 2),
        bf16=config.get("bf16", True),
        gradient_checkpointing=gradient_checkpointing,
        max_seq_length=max_seq_length,
        packing=config.get("packing", True),
        dataset_text_field="text",
        report_to="none",
        warmup_ratio=config.get("warmup_ratio", 0.03),
        lr_scheduler_type=config.get("lr_scheduler_type", "cosine"),
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=sft_config,
    )

    trainer.train()
    trainer.save_model(sft_config.output_dir)
    tokenizer.save_pretrained(sft_config.output_dir)
    print(f"[pretrain] Modelis išsaugotas: {sft_config.output_dir}")


if __name__ == "__main__":
    main()
