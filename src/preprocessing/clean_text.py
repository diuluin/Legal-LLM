from __future__ import annotations

import json
from pathlib import Path
from typing import List


def clean_text(text: str) -> str:
    """Basic text normalization for Lithuanian legal text."""
    text = text.replace("\r\n", "\n")
    text = " ".join(text.split())
    return text


def process_directory(input_dir: str, output_dir: str) -> None:
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for file_path in input_path.glob("*.json"):
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        text = data.get("text", "")
        cleaned = clean_text(text)
        out_file = output_path / file_path.name
        with out_file.open("w", encoding="utf-8") as handle:
            json.dump({"text": cleaned}, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    process_directory("data/raw", "data/cleaned")
