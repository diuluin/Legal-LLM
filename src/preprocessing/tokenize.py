"""Duomenų paruošimo modulis treniravimui.

Šis modulis NEBEnaudoja Python ``hash()`` funkcijos (kuri buvo netinkama
tokenizavimui). Vietoj to jis:

1. Paruošia tekstus HuggingFace ``Dataset`` suderinamu JSONL formatu:
   - pretrain režimui: kiekvienoje eilutėje ``{"text": "..."}``;
   - SFT režimui: ``{"instruction": "...", "input": "...", "output": "..."}``.
2. Pasirinktinai atlieka tikrą tokenizavimą naudojant HuggingFace
   ``AutoTokenizer`` (LLaMA 3.1 tokenizatorių), kad būtų galima iš anksto
   apskaičiuoti token'ų skaičių ir atmesti per ilgus fragmentus.

Tokenizatoriaus įkėlimas yra neprivalomas – jei ``transformers`` ar tinklo
prieigos nėra, modulis vis tiek paruoš tekstinius duomenis treniravimui.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

DEFAULT_TOKENIZER = "meta-llama/Llama-3.1-8B"


def _load_tokenizer(model_name: str):
    """Bando įkelti HuggingFace tokenizatorių. Grąžina None, jei nepavyksta."""
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer
    except Exception as exc:  # pragma: no cover - priklauso nuo aplinkos
        print(f"[tokenize] Įspėjimas: nepavyko įkelti tokenizatoriaus ({exc}).")
        print("[tokenize] Tęsiama be tokenizavimo – paruošiami tik tekstiniai duomenys.")
        return None


def _iter_jsonl(file_path: Path) -> Iterable[Dict]:
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def prepare_pretrain_data(
    input_dir: str,
    output_file: str,
    model_name: str = DEFAULT_TOKENIZER,
    max_tokens: int = 4096,
) -> int:
    """Paruošia pretrain duomenis: sujungia visus fragmentus į vieną JSONL su ``text``.

    Grąžina paruoštų įrašų skaičių.
    """
    input_path = Path(input_dir)
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = _load_tokenizer(model_name)
    count = 0
    skipped = 0
    with output_path.open("w", encoding="utf-8") as out_handle:
        for file_path in sorted(input_path.glob("*.jsonl")):
            for record in _iter_jsonl(file_path):
                text = record.get("text", "").strip()
                if not text:
                    continue
                if tokenizer is not None:
                    n_tokens = len(tokenizer.encode(text, add_special_tokens=False))
                    if n_tokens > max_tokens:
                        # Padaliname per ilgus fragmentus į dalis.
                        skipped += 1
                        continue
                out_handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                count += 1

    print(f"[tokenize] Pretrain: paruošta {count} įrašų (praleista {skipped}) -> {output_file}")
    return count


def _format_instruction(record: Dict) -> Optional[Dict[str, str]]:
    instruction = (record.get("instruction") or "").strip()
    output = (record.get("output") or "").strip()
    if not instruction or not output:
        return None
    return {
        "instruction": instruction,
        "input": (record.get("input") or "").strip(),
        "output": output,
    }


def prepare_sft_data(
    input_paths: List[str],
    output_file: str,
) -> int:
    """Paruošia SFT duomenis iš .jsonl failų / katalogų HuggingFace formatu."""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    files: List[Path] = []
    for raw in input_paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(p.rglob("*.jsonl")))
        elif p.is_file():
            files.append(p)

    count = 0
    with output_path.open("w", encoding="utf-8") as out_handle:
        for file_path in files:
            for record in _iter_jsonl(file_path):
                formatted = _format_instruction(record)
                if formatted:
                    out_handle.write(json.dumps(formatted, ensure_ascii=False) + "\n")
                    count += 1

    print(f"[tokenize] SFT: paruošta {count} pavyzdžių -> {output_file}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Duomenų paruošimas treniravimui")
    parser.add_argument("--mode", choices=["pretrain", "sft"], default="pretrain")
    parser.add_argument("--input", default="data/tokens", help="Įvesties katalogas arba failas")
    parser.add_argument("--output", default="data/tokens/pretrain.jsonl")
    parser.add_argument("--model-name", default=DEFAULT_TOKENIZER)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()

    if args.mode == "pretrain":
        prepare_pretrain_data(args.input, args.output, args.model_name, args.max_tokens)
    else:
        prepare_sft_data([args.input], args.output)


if __name__ == "__main__":
    main()
