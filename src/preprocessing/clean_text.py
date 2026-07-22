"""Teksto valymo ir normalizavimo modulis lietuviškiems teisiniams tekstams.

Palaikomi įvesties formatai:
- ``.json``  – ``{"text": "..."}`` struktūra (arba ``{"chunks": [...]}``);
- ``.jsonl`` – kiekvienoje eilutėje JSON objektas su lauku ``text``;
- ``.txt``   – paprastas tekstas.

Rezultatas įrašomas į ``data/cleaned`` kaip ``.jsonl`` failai, kur kiekvienoje
eilutėje yra ``{"text": "...", "source": "<originalus failas>"}``.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List

# Lietuviškos raidės, kurias privalome išsaugoti normalizuodami tekstą.
_LT_CHARS = "ąčęėįšųūžĄČĘĖĮŠŲŪŽ"

# Dažni OCR artefaktai: klaidingai atpažinti simboliai teisiniuose dokumentuose.
_OCR_REPLACEMENTS = {
    "\u00ad": "",   # minkštasis brūkšnelis (soft hyphen)
    "\uf0b7": "-",  # bullet artefaktai
    "\u2013": "-",  # en dash
    "\u2014": "-",  # em dash
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",  # nedalomas tarpas
    "„": '"',
    "“": '"',
    "”": '"',
    "\u2026": "...",
}

# Simboliai, kurie leidžiami tekste (raidės, skaičiai, skyryba, lietuviškos raidės).
_ALLOWED_PATTERN = re.compile(
    rf"[^0-9A-Za-z{_LT_CHARS}\s\.\,\;\:\!\?\(\)\[\]\{{\}}\-\—\"'§\/%№@°+=]"
)

# Puslapių numeriai / kolontitulai, likę po OCR (pvz. eilutė vien iš skaičių).
_PAGE_NUMBER_LINE = re.compile(r"^\s*\d{1,4}\s*$")


def _normalize_unicode(text: str) -> str:
    """Normalizuoja Unicode į NFC formą, kad lietuviškos raidės būtų vientisos."""
    return unicodedata.normalize("NFC", text)


def _replace_ocr_artifacts(text: str) -> str:
    for src, dst in _OCR_REPLACEMENTS.items():
        text = text.replace(src, dst)
    return text


def clean_text(text: str) -> str:
    """Pagrindinis lietuviško teisinio teksto normalizavimas."""
    if not text:
        return ""

    text = _normalize_unicode(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _replace_ocr_artifacts(text)

    # Sujungiame žodžius, perkeltus su brūkšneliu eilutės gale (OCR / PDF).
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Pašaliname neleistinus simbolius (kontrolinius, egzotiškus artefaktus).
    text = _ALLOWED_PATTERN.sub(" ", text)

    cleaned_lines: List[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if _PAGE_NUMBER_LINE.match(stripped):
            # Praleidžiame atskiras eilutes, kuriose vien puslapio numeris.
            continue
        # Suspaudžiame vidinius tarpus.
        stripped = re.sub(r"[ \t]+", " ", stripped)
        # Pašaliname tarpą prieš skyrybos ženklą (dažnas OCR artefaktas).
        stripped = re.sub(r"\s+([.,;:!?])", r"\1", stripped)
        cleaned_lines.append(stripped)

    result = "\n".join(cleaned_lines)
    # Suspaudžiame perteklinius tuščius pastraipų perėjimus.
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def _iter_texts_from_file(file_path: Path) -> Iterable[Dict[str, str]]:
    """Grąžina tekstus iš įvesties failo priklausomai nuo jo tipo."""
    suffix = file_path.suffix.lower()

    if suffix == ".txt":
        yield {"text": file_path.read_text(encoding="utf-8", errors="ignore")}
        return

    if suffix == ".jsonl":
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                text = item.get("text") or " ".join(item.get("chunks", []))
                if text:
                    yield {"text": text}
        return

    if suffix == ".json":
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    text = item.get("text") or " ".join(item.get("chunks", []))
                    if text:
                        yield {"text": text}
        elif isinstance(data, dict):
            text = data.get("text") or " ".join(data.get("chunks", []))
            if text:
                yield {"text": text}
        return


def process_directory(input_dir: str, output_dir: str) -> int:
    """Apdoroja visus palaikomus failus įvesties kataloge (rekursyviai).

    Grąžina išsaugotų teksto įrašų skaičių.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    total_records = 0
    patterns = ("*.txt", "*.json", "*.jsonl")
    for pattern in patterns:
        for file_path in sorted(input_path.rglob(pattern)):
            if not file_path.is_file():
                continue
            out_records: List[Dict[str, str]] = []
            for record in _iter_texts_from_file(file_path):
                cleaned = clean_text(record["text"])
                if cleaned:
                    out_records.append(
                        {"text": cleaned, "source": str(file_path.relative_to(input_path))}
                    )

            if not out_records:
                continue

            # Sukuriame vienintelį .jsonl failą kiekvienam įvesties failui.
            relative = file_path.relative_to(input_path).with_suffix(".jsonl")
            out_file = output_path / relative.name
            with out_file.open("w", encoding="utf-8") as handle:
                for record in out_records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            total_records += len(out_records)

    print(f"[clean_text] Išsaugota {total_records} įrašų kataloge {output_dir}")
    return total_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Teisinio teksto valymo įrankis")
    parser.add_argument("--input", default="data/raw", help="Įvesties katalogas")
    parser.add_argument("--output", default="data/cleaned", help="Išvesties katalogas")
    args = parser.parse_args()
    process_directory(args.input, args.output)


if __name__ == "__main__":
    main()
