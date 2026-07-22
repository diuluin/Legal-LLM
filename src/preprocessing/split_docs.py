from __future__ import annotations

import json
from pathlib import Path
from typing import List


def split_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    words = text.split()
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


def process_directory(input_dir: str, output_dir: str) -> None:
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for file_path in input_path.glob("*.json"):
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        chunks = split_text(data.get("text", ""))
        out_file = output_path / file_path.name
        with out_file.open("w", encoding="utf-8") as handle:
            json.dump({"chunks": chunks}, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    process_directory("data/cleaned", "data/tokens")
