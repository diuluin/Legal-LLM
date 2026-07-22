"""Lietuvos teisės aktų atsisiuntimo skriptas.

Atsisiunčia įstatymų tekstus iš e-seimas / TAR (Teisės aktų registras)
per viešą paiešką ir įrašo į ``data/raw/law/`` kaip .jsonl failus.

Naudojimas:
    python scripts/download_laws.py --ids 1.66.245495 1.53.123
    python scripts/download_laws.py --query "civilinis kodeksas" --limit 5

PASTABA: e-seimas.lrs.lt puslapio struktūra gali keistis. Skriptas naudoja
viešai prieinamą dokumentų peržiūros URL formatą ir HTML teksto ištraukimą.
Prieš masinį naudojimą įsitikinkite, kad laikomasi svetainės naudojimo sąlygų
ir robots.txt.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import List, Optional

# e-seimas dokumento peržiūros URL šablonas (HTML versija).
ESEIMAS_DOC_URL = "https://e-seimas.lrs.lt/portal/legalAct/lt/TAD/{doc_id}"
DEFAULT_OUTPUT_DIR = "data/raw/law"


def _require_requests():
    try:
        import requests  # noqa: F401

        return __import__("requests")
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Reikalinga biblioteka 'requests'. Įdiekite: pip install requests"
        ) from exc


def _html_to_text(html: str) -> str:
    """Ištraukia tekstą iš HTML. Naudoja BeautifulSoup, jei įdiegta."""
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
    except ImportError:
        # Atsarginis variantas – paprastas HTML žymų šalinimas regex'u.
        text = re.sub(r"<[^>]+>", " ", html)
        text = re.sub(r"&nbsp;", " ", text)

    # Suspaudžiame tuščias eilutes.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


def download_document(doc_id: str, session=None) -> Optional[str]:
    """Atsisiunčia vieno dokumento tekstą pagal TAD ID."""
    requests = _require_requests()
    session = session or requests.Session()
    url = ESEIMAS_DOC_URL.format(doc_id=doc_id)
    headers = {"User-Agent": "legal-llm-data-collector/1.0 (+research use)"}

    try:
        resp = session.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
    except Exception as exc:
        print(f"[download_laws] Klaida atsisiunčiant {doc_id}: {exc}")
        return None

    text = _html_to_text(resp.text)
    if len(text) < 100:
        print(f"[download_laws] Įspėjimas: {doc_id} tekstas per trumpas ({len(text)} simb.)")
    return text


def save_document(doc_id: str, text: str, output_dir: str) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{doc_id.replace('.', '_')}.jsonl"
    with out_file.open("w", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {"text": text, "source": f"e-seimas:{doc_id}", "doc_id": doc_id},
                ensure_ascii=False,
            )
            + "\n"
        )
    return out_file


def download_by_ids(doc_ids: List[str], output_dir: str, delay: float = 1.0) -> int:
    requests = _require_requests()
    session = requests.Session()
    count = 0
    for doc_id in doc_ids:
        print(f"[download_laws] Atsisiunčiama: {doc_id}")
        text = download_document(doc_id, session=session)
        if text:
            path = save_document(doc_id, text, output_dir)
            print(f"[download_laws] Išsaugota: {path}")
            count += 1
        time.sleep(delay)  # mandagus tempas serveriui
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Lietuvos teisės aktų atsisiuntimas")
    parser.add_argument(
        "--ids",
        nargs="+",
        help="Teisės aktų TAD ID sąrašas (pvz. 1.66.245495)",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR, help="Išvesties katalogas")
    parser.add_argument("--delay", type=float, default=1.0, help="Pauzė tarp užklausų (s)")
    args = parser.parse_args()

    if not args.ids:
        parser.error(
            "Nurodykite bent vieną teisės akto ID su --ids. "
            "Pvz.: python scripts/download_laws.py --ids 1.66.245495"
        )

    total = download_by_ids(args.ids, args.output, delay=args.delay)
    print(f"[download_laws] Iš viso atsisiųsta {total} dokumentų į {args.output}")


if __name__ == "__main__":
    main()
