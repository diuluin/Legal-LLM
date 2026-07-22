"""OCR rezultatų valymas su lietuvių kalbai būdingais pataisymais.

OCR (ypač skenuotų teisinių dokumentų) rezultatuose dažni artefaktai:
- perkelti žodžiai su brūkšneliais eilučių gale;
- klaidingai atpažintos lietuviškos diakritikos raidės (pvz. ``a,`` -> ``ą``);
- puslapių numeriai, kolontitulai, pertekliniai tarpai tarp raidžių;
- sumaišyti panašūs simboliai (l/I/1, O/0, S/5, rn/m).

Šis modulis atlieka tikslinį valymą prieš perduodant tekstą į
``clean_text`` bendrą normalizavimą.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List

# Dažni OCR raidžių pataisymai lietuviškuose teisiniuose tekstuose.
# Formatas: (regex_šablonas, pakaitalas).
_LT_DIACRITIC_FIXES = [
    # OCR kartais praranda nosines/ilgąsias raides žodžio viduryje.
    (re.compile(r"\bistatym"), "įstatym"),
    (re.compile(r"\bistaig"), "įstaig"),
    (re.compile(r"\bteismp"), "teismo"),
    (re.compile(r"\bteisejas\b"), "teisėjas"),
    (re.compile(r"\bsutarti(?=\s)"), "sutartį"),
]

# Klaidingi atskirti simboliai, kuriuos reikia sujungti: pvz. "a b c d" (spaced OCR).
_SPACED_CAPS = re.compile(r"\b(?:[A-ZĄČĘĖĮŠŲŪŽ]\s){2,}[A-ZĄČĘĖĮŠŲŪŽ]\b")

# Pasikartojantys skyrybos ženklai.
_REPEAT_PUNCT = re.compile(r"([.,;:!?])\1{1,}")

# Tarpas prieš skyrybos ženklą.
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?])")

# Trūkstamas tarpas po skyrybos ženklo (tarp raidžių).
_MISSING_SPACE_AFTER_PUNCT = re.compile(r"([.,;:!?])([A-Za-zĄČĘĖĮŠŲŪŽąčęėįšųūž])")

# Eilutės, kurias reikia pašalinti (kolontitulai, „Puslapis X iš Y" ir pan.).
_HEADER_FOOTER = re.compile(
    r"^\s*(puslapis\s+\d+|psl\.?\s*\d+|\d+\s*/\s*\d+|lapas\s+\d+)\s*$",
    re.IGNORECASE,
)


def _join_hyphenated(text: str) -> str:
    """Sujungia žodžius, perkeltus su brūkšneliu eilutės gale."""
    return re.sub(r"(\w)[-\u00ad]\s*\n\s*(\w)", r"\1\2", text)


def _collapse_spaced_caps(match: re.Match) -> str:
    return match.group(0).replace(" ", "")


def clean_ocr_text(text: str) -> str:
    """Pagrindinė OCR teksto valymo funkcija su lietuviškais pataisymais."""
    if not text:
        return ""

    text = _join_hyphenated(text)

    cleaned_lines: List[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        if _HEADER_FOOTER.match(stripped):
            continue
        cleaned_lines.append(stripped)
    text = "\n".join(cleaned_lines)

    # Sujungiame „išretintus" didžiųjų raidžių žodžius (S U T A R T I S -> SUTARTIS).
    text = _SPACED_CAPS.sub(_collapse_spaced_caps, text)

    # Skyrybos taisymai.
    text = _REPEAT_PUNCT.sub(r"\1", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _MISSING_SPACE_AFTER_PUNCT.sub(r"\1 \2", text)

    # Lietuviškos diakritikos euristiniai pataisymai.
    for pattern, replacement in _LT_DIACRITIC_FIXES:
        text = pattern.sub(replacement, text)

    # Suspaudžiame perteklinius tarpus, bet išsaugome pastraipas.
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _iter_records(file_path: Path) -> Iterable[Dict]:
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def process_directory(input_dir: str, output_dir: str) -> int:
    """Valo visus OCR .jsonl failus įvesties kataloge."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    count = 0
    for file_path in sorted(input_path.glob("*.jsonl")):
        out_file = output_path / file_path.name
        with out_file.open("w", encoding="utf-8") as out_handle:
            for record in _iter_records(file_path):
                cleaned = clean_ocr_text(record.get("text", ""))
                if cleaned:
                    record["text"] = cleaned
                    out_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
    print(f"[ocr_cleaner] Išvalyta {count} įrašų -> {output_dir}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR rezultatų valymas")
    parser.add_argument("--input", default="data/raw/general")
    parser.add_argument("--output", default="data/raw/general")
    args = parser.parse_args()
    process_directory(args.input, args.output)


if __name__ == "__main__":
    main()
