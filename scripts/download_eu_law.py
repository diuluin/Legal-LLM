"""ES teisės aktų atsisiuntimo skriptas (lietuvių kalba).

EUR-Lex svetainė (eur-lex.europa.eu) naudoja AWS WAF „challenge" apsaugą, todėl
tiesioginis scraping per requests neveikia. Vietoj to naudojame ES leidinių
biuro (Publications Office) CELLAR turinio derybų (content negotiation) API:

    http://publications.europa.eu/resource/celex/<CELEX>

su antrašte ``Accept: application/xhtml+xml`` ir ``Accept-Language: lt`` – tai
grąžina oficialų akto tekstą lietuvių kalba (kai vertimas prieinamas).

CELEX numeriai (pvz. 32016R0679 = BDAR/GDPR) yra stabilūs ES teisės aktų
identifikatoriai. Sąrašas skaitomas iš configs/eu_sources.yaml.

Naudojimas:
    python scripts/download_eu_law.py --config configs/eu_sources.yaml
    python scripts/download_eu_law.py --celex 32016R0679 32019L0790
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import List, Optional

CELLAR_URL = "http://publications.europa.eu/resource/celex/{celex}"
DEFAULT_OUTPUT_DIR = "data/raw/eu_law"


def _require_requests():
    try:
        return __import__("requests")
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Reikalinga biblioteka 'requests'. Įdiekite: pip install requests") from exc


def _html_to_text(html: str) -> str:
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
    except ImportError:
        text = re.sub(r"<[^>]+>", " ", html)
        text = re.sub(r"&nbsp;", " ", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


def download_celex(celex: str, session=None, lang: str = "lt") -> Optional[str]:
    """Atsisiunčia ES akto tekstą pagal CELEX numerį nurodyta kalba."""
    requests = _require_requests()
    session = session or requests.Session()
    url = CELLAR_URL.format(celex=celex)
    headers = {
        "Accept": "application/xhtml+xml",
        "Accept-Language": lang,
        "User-Agent": "legal-llm-data-collector/1.0 (+research use)",
    }
    try:
        resp = session.get(url, headers=headers, timeout=60, allow_redirects=True)
        resp.raise_for_status()
    except Exception as exc:
        print(f"[download_eu_law]   klaida {celex}: {exc}")
        return None

    text = _html_to_text(resp.text)
    if len(text) < 200:
        print(f"[download_eu_law]   įspėjimas: {celex} tekstas per trumpas ({len(text)} simb.) – gal nėra LT vertimo")
        return None
    return text


def save_document(celex: str, text: str, output_dir: str, name: str = "") -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"CELEX_{celex}.jsonl"
    with out_file.open("w", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "text": text,
                    "source": f"eur-lex:CELEX:{celex}",
                    "doc_id": celex,
                    "name": name,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    return out_file


def _load_config(config_path: str) -> List[dict]:
    import yaml

    with open(config_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data.get("acts", [])


def download_all(acts: List[dict], output_dir: str, delay: float = 1.5) -> int:
    requests = _require_requests()
    session = requests.Session()
    count = 0
    total = len(acts)
    for i, act in enumerate(acts, 1):
        celex = act.get("celex")
        name = act.get("name", "")
        if not celex:
            continue
        print(f"[download_eu_law] ({i}/{total}) {name} (CELEX {celex})")
        text = download_celex(celex, session=session)
        if text:
            path = save_document(celex, text, output_dir, name=name)
            print(f"[download_eu_law]   ✓ Išsaugota: {path} ({len(text)} simb.)")
            count += 1
        else:
            print(f"[download_eu_law]   ✗ Nepavyko: {celex}")
        time.sleep(delay)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="ES teisės aktų atsisiuntimas (LT)")
    parser.add_argument("--celex", nargs="+", help="CELEX numerių sąrašas")
    parser.add_argument("--config", help="eu_sources.yaml kelias")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--delay", type=float, default=1.5)
    args = parser.parse_args()

    acts: List[dict] = []
    if args.config:
        acts.extend(_load_config(args.config))
    if args.celex:
        acts.extend({"celex": c, "name": ""} for c in args.celex)

    if not acts:
        parser.error("Nurodykite --celex arba --config.")

    total = download_all(acts, args.output, delay=args.delay)
    print(f"[download_eu_law] Iš viso atsisiųsta {total}/{len(acts)} ES aktų į {args.output}")


if __name__ == "__main__":
    main()
