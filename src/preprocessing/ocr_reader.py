"""OCR / teksto ištraukimo modulis PDF ir paveikslėlių failams.

Strategija:
1. PDF failams pirmiausia bandoma ištraukti tekstinį sluoksnį su ``pdfplumber``
   (greita ir tiksli, kai PDF yra tekstinis).
2. Jei tekstinio sluoksnio nėra (skenuotas PDF) arba failas yra paveikslėlis,
   naudojamas ``pytesseract`` OCR su lietuvių kalbos modeliu (``lit``).

Priklausomybės (žr. requirements.txt): ``pdfplumber``, ``pytesseract``,
``Pillow``, ``pdf2image``. Sistemoje turi būti įdiegtas ``tesseract-ocr`` ir
``tesseract-ocr-lit`` bei ``poppler-utils`` (pdf2image priklausomybė).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

# OCR kalbų kodai tesseract'ui (lietuvių + anglų).
DEFAULT_OCR_LANG = "lit+eng"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".gif"}


def _extract_pdf_text_layer(pdf_path: Path) -> str:
    """Ištraukia tekstinį sluoksnį iš PDF su pdfplumber."""
    try:
        import pdfplumber
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Reikalinga biblioteka 'pdfplumber'. Įdiekite: pip install pdfplumber"
        ) from exc

    parts: List[str] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            if text.strip():
                parts.append(text)
    return "\n\n".join(parts)


def _ocr_image(image, lang: str = DEFAULT_OCR_LANG) -> str:
    """Atlieka OCR ant PIL paveikslėlio objekto."""
    try:
        import pytesseract
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Reikalinga biblioteka 'pytesseract'. Įdiekite: pip install pytesseract"
        ) from exc
    return pytesseract.image_to_string(image, lang=lang)


def _ocr_pdf(pdf_path: Path, lang: str = DEFAULT_OCR_LANG, dpi: int = 300) -> str:
    """Konvertuoja PDF puslapius į paveikslėlius ir atlieka OCR."""
    try:
        from pdf2image import convert_from_path
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Reikalinga biblioteka 'pdf2image'. Įdiekite: pip install pdf2image "
            "ir sistemos paketą poppler-utils."
        ) from exc

    images = convert_from_path(str(pdf_path), dpi=dpi)
    return "\n\n".join(_ocr_image(img, lang=lang) for img in images)


def read_pdf(pdf_path: str | Path, lang: str = DEFAULT_OCR_LANG, min_chars: int = 40) -> str:
    """Nuskaito PDF: pirma tekstinį sluoksnį, o jei jo nėra – OCR.

    ``min_chars`` – minimalus simbolių skaičius, kad tekstinis sluoksnis būtų
    laikomas pakankamu (kitaip pereinama prie OCR).
    """
    pdf_path = Path(pdf_path)
    text = ""
    try:
        text = _extract_pdf_text_layer(pdf_path)
    except Exception as exc:
        print(f"[ocr_reader] Nepavyko ištraukti teksto sluoksnio ({exc}); bandomas OCR.")

    if len(text.strip()) >= min_chars:
        return text

    print(f"[ocr_reader] {pdf_path.name}: tekstinis sluoksnis tuščias, naudojamas OCR.")
    return _ocr_pdf(pdf_path, lang=lang)


def read_image(image_path: str | Path, lang: str = DEFAULT_OCR_LANG) -> str:
    """Nuskaito paveikslėlį su OCR."""
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Reikalinga biblioteka 'Pillow'. Įdiekite: pip install Pillow") from exc

    with Image.open(str(image_path)) as img:
        return _ocr_image(img, lang=lang)


def read_docx(docx_path: str | Path) -> str:
    """Nuskaito .docx failą su python-docx."""
    try:
        import docx  # python-docx
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Reikalinga biblioteka 'python-docx'. Įdiekite: pip install python-docx"
        ) from exc

    document = docx.Document(str(docx_path))
    return "\n".join(p.text for p in document.paragraphs if p.text.strip())


def read_file(path: str | Path, lang: str = DEFAULT_OCR_LANG) -> str:
    """Universalus nuskaitymas pagal failo tipą."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path, lang=lang)
    if suffix in IMAGE_SUFFIXES:
        return read_image(path, lang=lang)
    if suffix == ".docx":
        return read_docx(path)
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"Nepalaikomas failo tipas: {suffix}")


def process_directory(
    input_dir: str,
    output_dir: str,
    lang: str = DEFAULT_OCR_LANG,
) -> int:
    """Nuskaito visus palaikomus failus ir įrašo ekstrahuotą tekstą kaip .jsonl."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    supported = {".pdf", ".docx", ".txt", ".md"} | IMAGE_SUFFIXES
    count = 0
    for file_path in sorted(input_path.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in supported:
            continue
        try:
            text = read_file(file_path, lang=lang)
        except Exception as exc:
            print(f"[ocr_reader] Klaida skaitant {file_path}: {exc}")
            continue
        if not text.strip():
            continue
        out_file = output_path / (file_path.stem + ".jsonl")
        with out_file.open("w", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {"text": text, "source": str(file_path.relative_to(input_path))},
                    ensure_ascii=False,
                )
                + "\n"
            )
        count += 1

    print(f"[ocr_reader] Nuskaityta {count} failų -> {output_dir}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF / paveikslėlių OCR nuskaitymas")
    parser.add_argument("--input", required=True, help="Įvesties katalogas arba failas")
    parser.add_argument("--output", default="data/raw/general", help="Išvesties katalogas")
    parser.add_argument("--lang", default=DEFAULT_OCR_LANG, help="OCR kalbos (pvz. lit+eng)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if input_path.is_file():
        print(read_file(input_path, lang=args.lang))
    else:
        process_directory(args.input, args.output, lang=args.lang)


if __name__ == "__main__":
    main()
