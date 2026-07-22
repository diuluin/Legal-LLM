"""Lietuvos teisės aktų atsisiuntimo skriptas.

Atsisiunčia įstatymų tekstus iš e-seimas (Teisės aktų registro) ir įrašo į
``data/raw/law/`` kaip .jsonl failus.

SVARBU – naudojamas endpoint'as:
    https://e-seimas.lrs.lt/rs/legalact/TAD/<doc_id>/
Tai „raw" dokumento peržiūra, kuri grąžina ŠVARŲ pilną akto tekstą be portalo
meniu/navigacijos (skirtingai nuo /portal/legalAct/... puslapio, kuris pilną
tekstą krauna per JavaScript ir per requests grąžina tik meniu su turinio medžiu).

Naudojimas:
    python scripts/download_laws.py --ids TAIS.157066 TAIS.171369
    python scripts/download_laws.py --config configs/law_sources.yaml

PASTABA: prieš masinį naudojimą įsitikinkite, kad laikomasi svetainės naudojimo
sąlygų ir robots.txt. Skriptas naudoja mandagų delay tarp užklausų.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import List, Optional

# Švarus „raw source" endpoint'as – grąžina pilną akto tekstą be portalo chrome.
ESEIMAS_RS_URL = "https://e-seimas.lrs.lt/rs/legalact/TAD/{doc_id}/"
# Atsarginis portalinis endpoint'as (naudojamas tik jei /rs/ neveikia).
ESEIMAS_PORTAL_URL = "https://e-seimas.lrs.lt/portal/legalAct/lt/TAD/{doc_id}"
DEFAULT_OUTPUT_DIR = "data/raw/law"

# Portalo navigacijos „triukšmo" žymos – jei tekstas prasideda jomis, nukerpame.
_PORTAL_NOISE_MARKERS = (
    "Pradžia\nPaieška",
    "Pradžia Paieška",
    "Paprasta paieška",
    "Peržiūrėti dokumentai",
)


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

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


def _strip_portal_noise(text: str) -> str:
    """Jei tekstas prasideda portalo navigacija, bando nukirpti iki akto teksto."""
    head = text[:400]
    if not any(m in head for m in _PORTAL_NOISE_MARKERS):
        return text
    # Bandome rasti akto pradžią – dažniausiai "LIETUVOS RESPUBLIKOS ...".
    m = re.search(r"LIETUVOS\s+RESPUBLIKOS", text)
    if m and m.start() > 0:
        return text[m.start():]
    return text


def _fetch(url: str, session) -> Optional[str]:
    headers = {
        "User-Agent": "legal-llm-data-collector/1.0 (+research use)",
        "Accept-Language": "lt",
    }
    try:
        resp = session.get(url, headers=headers, timeout=45)
        resp.raise_for_status()
    except Exception as exc:
        print(f"[download_laws]   klaida {url}: {exc}")
        return None
    return _strip_portal_noise(_html_to_text(resp.text))


def download_document(doc_id: str, session=None) -> Optional[str]:
    """Atsisiunčia vieno dokumento tekstą pagal TAD ID.

    Pirmiausia bando švarų /rs/legalact/ endpoint'ą, o jei jis grąžina per mažai
    teksto – atsarginį portalinį endpoint'ą.
    """
    requests = _require_requests()
    session = session or requests.Session()

    text = _fetch(ESEIMAS_RS_URL.format(doc_id=doc_id), session)
    if not text or len(text) < 500:
        # Atsarginis variantas.
        fallback = _fetch(ESEIMAS_PORTAL_URL.format(doc_id=doc_id), session)
        if fallback and (not text or len(fallback) > len(text)):
            text = fallback

    if not text:
        return None
    if len(text) < 100:
        print(f"[download_laws]   įspėjimas: {doc_id} tekstas per trumpas ({len(text)} simb.)")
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


def _load_ids_from_config(config_path: str) -> List[str]:
    """Nuskaito doc_id sąrašą iš law_sources.yaml."""
    import yaml

    with open(config_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    ids = []
    for law in data.get("laws", []):
        doc_id = law.get("doc_id")
        if doc_id:
            ids.append(doc_id)
    return ids


def download_by_ids(doc_ids: List[str], output_dir: str, delay: float = 1.0) -> int:
    requests = _require_requests()
    session = requests.Session()
    count = 0
    total = len(doc_ids)
    for i, doc_id in enumerate(doc_ids, 1):
        print(f"[download_laws] ({i}/{total}) Atsisiunčiama: {doc_id}")
        text = download_document(doc_id, session=session)
        if text:
            path = save_document(doc_id, text, output_dir)
            print(f"[download_laws]   ✓ Išsaugota: {path} ({len(text)} simb.)")
            count += 1
        else:
            print(f"[download_laws]   ✗ Nepavyko: {doc_id}")
        time.sleep(delay)  # mandagus tempas serveriui
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Lietuvos teisės aktų atsisiuntimas")
    parser.add_argument("--ids", nargs="+", help="Teisės aktų TAD ID sąrašas")
    parser.add_argument(
        "--config",
        help="law_sources.yaml kelias – atsisiunčia visus jame nurodytus aktus",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR, help="Išvesties katalogas")
    parser.add_argument("--delay", type=float, default=1.0, help="Pauzė tarp užklausų (s)")
    args = parser.parse_args()

    ids: List[str] = []
    if args.config:
        ids.extend(_load_ids_from_config(args.config))
    if args.ids:
        ids.extend(args.ids)

    if not ids:
        parser.error(
            "Nurodykite --ids arba --config. "
            "Pvz.: python scripts/download_laws.py --config configs/law_sources.yaml"
        )

    total = download_by_ids(ids, args.output, delay=args.delay)
    print(f"[download_laws] Iš viso atsisiųsta {total}/{len(ids)} dokumentų į {args.output}")


if __name__ == "__main__":
    main()
