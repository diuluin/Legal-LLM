"""Dokumentų skaidymo modulis.

Skaido išvalytus tekstus (``data/cleaned/*.jsonl``) į persidengiančius
fragmentus (chunks), tinkamus RAG indeksavimui. Rezultatas – ``.jsonl``
failai, kur kiekvienoje eilutėje yra vienas fragmentas su metaduomenimis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List


def split_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    """Skaido tekstą į fragmentus pagal žodžių skaičių su persidengimu."""
    if overlap >= chunk_size:
        raise ValueError("overlap turi būti mažesnis už chunk_size")

    words = text.split()
    if not words:
        return []

    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


def _iter_records(file_path: Path) -> Iterable[Dict[str, str]]:
    """Skaito .jsonl arba .json įrašus."""
    if file_path.suffix.lower() == ".jsonl":
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)
    else:  # .json
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, list):
            yield from (item for item in data if isinstance(item, dict))
        elif isinstance(data, dict):
            yield data


def process_directory(
    input_dir: str,
    output_dir: str,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> int:
    """Skaido visus tekstus įvesties kataloge. Grąžina fragmentų skaičių."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    total_chunks = 0
    for file_path in sorted(list(input_path.glob("*.jsonl")) + list(input_path.glob("*.json"))):
        if not file_path.is_file():
            continue
        out_file = output_path / (file_path.stem + ".jsonl")
        with out_file.open("w", encoding="utf-8") as out_handle:
            for record in _iter_records(file_path):
                text = record.get("text", "")
                source = record.get("source", file_path.name)
                for idx, chunk in enumerate(split_text(text, chunk_size, overlap)):
                    out_handle.write(
                        json.dumps(
                            {"text": chunk, "source": source, "chunk_id": idx},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    total_chunks += 1

    print(f"[split_docs] Sukurta {total_chunks} fragmentų kataloge {output_dir}")
    return total_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Dokumentų skaidymo įrankis")
    parser.add_argument("--input", default="data/cleaned")
    parser.add_argument("--output", default="data/tokens")
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args()
    process_directory(args.input, args.output, args.chunk_size, args.overlap)


if __name__ == "__main__":
    main()
