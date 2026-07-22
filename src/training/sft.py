"""Prižiūrimo fine-tuning (SFT) įėjimo taškas.

Pataisyta versija:
- įkelia realius duomenis iš ``data/raw/sft_examples.jsonl`` IR visos
  ``data/raw/sft/`` direktorijos (vietoj hardcoded placeholder);
- palaiko LoRA / QLoRA (4-bit) fine-tuning;
- formatuoja duomenis pagal LLaMA 3.1 Instruct chat template;
- prideda evaluation_strategy (train/eval split).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml
from datasets import Dataset
from transformers import TrainingArguments

from src.training.model_utils import build_peft_config, load_model, load_tokenizer

DEFAULT_SYSTEM_PROMPT = (
    "Tu esi lietuvių kalbos teisinis DI asistentas. Atsakyk tiksliai, "
    "aiškiai ir remkis Lietuvos bei ES teisės principais. Jei nesi tikras, "
    "aiškiai tai nurodyk."
)


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _read_jsonl(file_path: Path) -> List[Dict[str, str]]:
    records: List[Dict[str, str]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_sft_examples(sources: List[str]) -> List[Dict[str, str]]:
    """Įkelia SFT pavyzdžius iš failų ir katalogų.

    Kiekvienas pavyzdys turi laukus: ``instruction``, (nebūtinas) ``input``,
    ``output``.
    """
    examples: List[Dict[str, str]] = []
    for source in sources:
        path = Path(source)
        if path.is_dir():
            files = sorted(path.rglob("*.jsonl"))
        elif path.is_file():
            files = [path]
        else:
            print(f"[sft] Įspėjimas: šaltinis nerastas: {source}")
            continue

        for file_path in files:
            for record in _read_jsonl(file_path):
                instruction = (record.get("instruction") or "").strip()
                output = (record.get("output") or "").strip()
                if instruction and output:
                    examples.append(
                        {
                            "instruction": instruction,
                            "input": (record.get("input") or "").strip(),
                            "output": output,
                        }
                    )

    if not examples:
        raise ValueError(
            "Nerasta SFT pavyzdžių. Užpildykite data/raw/sft_examples.jsonl "
            "arba data/raw/sft/ (paleiskite make prepare-sft)."
        )
    print(f"[sft] Įkelta {len(examples)} SFT pavyzdžių")
    return examples


def build_chat_dataset(examples: List[Dict[str, str]], tokenizer) -> Dataset:
    """Suformatuoja pavyzdžius kaip LLaMA 3.1 Instruct chat pokalbius (laukas ``text``)."""
    formatted: List[Dict[str, str]] = []
    for ex in examples:
        user_content = ex["instruction"]
        if ex.get("input"):
            user_content = f"{ex['instruction']}\n\n{ex['input']}"

        messages = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": ex["output"]},
        ]
        try:
            text = tokenizer.apply_chat_template(messages, tokenize=False)
        except Exception:
            # Atsarginis variantas, jei tokenizatorius neturi chat template.
            text = (
                f"<|system|>\n{DEFAULT_SYSTEM_PROMPT}\n"
                f"<|user|>\n{user_content}\n"
                f"<|assistant|>\n{ex['output']}"
            )
        formatted.append({"text": text})

    return Dataset.from_list(formatted)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prižiūrimo fine-tuning įėjimo taškas")
    parser.add_argument("--config", default="configs/sft.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    model_name = config.get("model_name", "meta-llama/Llama-3.1-8B-Instruct")

    use_lora = bool(config.get("use_lora", True))
    load_in_4bit = bool(config.get("load_in_4bit", True))  # QLoRA numatytas SFT
    gradient_checkpointing = bool(config.get("gradient_checkpointing", True))
    max_seq_length = int(config.get("max_seq_length", 2048))
    eval_ratio = float(config.get("eval_ratio", 0.1))

    sft_sources = config.get(
        "data_sources", ["data/raw/sft_examples.jsonl", "data/raw/sft"]
    )

    tokenizer = load_tokenizer(model_name)
    examples = load_sft_examples(sft_sources)
    dataset = build_chat_dataset(examples, tokenizer)

    # Train/eval padalijimas evaluation_strategy palaikymui.
    eval_dataset = None
    if eval_ratio > 0 and len(dataset) >= 10:
        split = dataset.train_test_split(test_size=eval_ratio, seed=42)
        dataset, eval_dataset = split["train"], split["test"]

    model = load_model(
        model_name,
        load_in_4bit=load_in_4bit,
        gradient_checkpointing=gradient_checkpointing,
        torch_dtype=config.get("torch_dtype", "bfloat16"),
    )

    peft_config = build_peft_config(config.get("lora", {})) if use_lora else None

    from trl import SFTConfig, SFTTrainer

    sft_config = SFTConfig(
        output_dir=config.get("output_dir", "artifacts/sft"),
        per_device_train_batch_size=config.get("per_device_train_batch_size", 1),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 8),
        learning_rate=float(config.get("learning_rate", 2e-4)),
        num_train_epochs=config.get("num_train_epochs", 3),
        logging_steps=config.get("logging_steps", 10),
        save_steps=config.get("save_steps", 100),
        save_total_limit=config.get("save_total_limit", 2),
        bf16=config.get("bf16", True),
        gradient_checkpointing=gradient_checkpointing,
        max_seq_length=max_seq_length,
        packing=config.get("packing", False),
        dataset_text_field="text",
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=config.get("eval_steps", 50),
        report_to="none",
        warmup_ratio=config.get("warmup_ratio", 0.03),
        lr_scheduler_type=config.get("lr_scheduler_type", "cosine"),
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        args=sft_config,
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(sft_config.output_dir)
    tokenizer.save_pretrained(sft_config.output_dir)
    print(f"[sft] Modelis išsaugotas: {sft_config.output_dir}")


if __name__ == "__main__":
    main()
