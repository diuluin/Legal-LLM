"""SFT duomenų paruošimo skriptas.

Sukuria instruction/output poras SFT treniravimui iš:
1. jau esamų .jsonl failų (validuoja formatą);
2. žalių tekstų katalogo (data/raw/general, data/raw/law), sugeneruodamas
   paprastas klausimo–atsakymo poras iš dokumentų pavadinimų / pirmų pastraipų;
3. sujungia viską į vieną normalizuotą failą.

Rezultatas įrašomas į ``data/raw/sft/prepared.jsonl`` formatu:
    {"instruction": "...", "input": "", "output": "..."}
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List

DEFAULT_OUTPUT = "data/raw/sft/prepared.jsonl"


def _read_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def validate_examples(sources: List[str]) -> List[Dict[str, str]]:
    """Surenka ir validuoja jau egzistuojančius instruction/output pavyzdžius."""
    valid: List[Dict[str, str]] = []
    for source in sources:
        path = Path(source)
        files: List[Path] = []
        if path.is_dir():
            files = sorted(path.rglob("*.jsonl"))
        elif path.is_file():
            files = [path]
        for file_path in files:
            for record in _read_jsonl(file_path):
                instruction = (record.get("instruction") or "").strip()
                output = (record.get("output") or "").strip()
                if instruction and output:
                    valid.append(
                        {
                            "instruction": instruction,
                            "input": (record.get("input") or "").strip(),
                            "output": output,
                        }
                    )
    return valid


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 30]


def generate_from_raw_texts(raw_dirs: List[str], max_per_doc: int = 3) -> List[Dict[str, str]]:
    """Sugeneruoja paprastas Q/A poras iš žalių teisinių tekstų.

    Kiekvienam dokumentui sukuriama santraukos / apibrėžimo tipo užduotis.
    Tai euristinis metodas pradinei SFT duomenų bazei papildyti.
    """
    generated: List[Dict[str, str]] = []
    for raw_dir in raw_dirs:
        base = Path(raw_dir)
        if not base.exists():
            continue
        for file_path in sorted(base.rglob("*.jsonl")):
            for record in _read_jsonl(file_path):
                text = (record.get("text") or "").strip()
                if len(text) < 100:
                    continue
                source = record.get("source", file_path.stem)
                sentences = _split_sentences(text)
                if not sentences:
                    continue
                summary = " ".join(sentences[:3])
                generated.append(
                    {
                        "instruction": f"Trumpai paaiškink, apie ką kalbama šiame teisiniame tekste (šaltinis: {source}).",
                        "input": text[:1500],
                        "output": summary,
                    }
                )
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT duomenų paruošimas")
    parser.add_argument(
        "--existing",
        nargs="*",
        default=["data/raw/sft_examples.jsonl", "data/raw/sft"],
        help="Esami instruction/output .jsonl šaltiniai",
    )
    parser.add_argument(
        "--raw-dirs",
        nargs="*",
        default=[],
        help="Žalių tekstų katalogai Q/A generavimui (pvz. data/raw/law)",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    examples = validate_examples(args.existing)
    print(f"[prepare_sft] Validūs esami pavyzdžiai: {len(examples)}")

    if args.raw_dirs:
        gen = generate_from_raw_texts(args.raw_dirs)
        print(f"[prepare_sft] Sugeneruota iš žalių tekstų: {len(gen)}")
        examples.extend(gen)

    # Pašaliname dublikatus pagal instruction+output.
    seen = set()
    unique: List[Dict[str, str]] = []
    for ex in examples:
        key = (ex["instruction"], ex["output"])
        if key not in seen:
            seen.add(key)
            unique.append(ex)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for ex in unique:
            handle.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"[prepare_sft] Iš viso paruošta {len(unique)} unikalių pavyzdžių -> {args.output}")


if __name__ == "__main__":
    main()
