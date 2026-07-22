"""Teismų sprendimų surinkimo skriptas (eteismai.lt).

SVARBU – šaltinių apribojimai (2026 m. patikrinta):
  • eteismai.lt   – viešai prieinama: teismas, bylos nr., data, šalys, citavimo
                    grafas (cituoja/cituojama) ir sprendimo santrauka/pradžia.
                    PILNAS tekstas rodomas tik prisijungusiems.
  • liteko.teismai.lt – oficialus PILNŲ tekstų šaltinis, bet ASP.NET WebForms su
                    __VIEWSTATE/__EVENTVALIDATION (reikia stateful formos POST).
                    Rekomenduojama naudoti galingame kompiuteryje su tinkama
                    prieiga arba pagal oficialų duomenų susitarimą su teismais.
  • lat.lt         – blokuoja automatinį scraping (HTTP 403).

Šis skriptas surenka tai, kas VIEŠAI prieinama eteismai.lt: pradeda nuo pateiktų
sąrašo (listing) puslapių, iš jų ištraukia /byla/ nuorodas ir kiekvienai bylai
išsaugo struktūruotą įrašą į data/raw/cases/.

Naudojimas:
    python scripts/download_court_cases.py --limit 50
    python scripts/download_court_cases.py --seeds https://eteismai.lt/ --limit 100
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import List, Optional, Set

BASE = "https://eteismai.lt"
DEFAULT_SEEDS = [
    "https://eteismai.lt/",
    "https://eteismai.lt/byla/siandienos",
]
DEFAULT_OUTPUT_DIR = "data/raw/cases"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"


def _require_requests():
    try:
        return __import__("requests")
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Reikalinga biblioteka 'requests'. Įdiekite: pip install requests") from exc


def _soup(html: str):
    from bs4 import BeautifulSoup

    return BeautifulSoup(html, "html.parser")


def _clean_text(soup) -> str:
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


def discover_case_urls(seeds: List[str], session, limit: int) -> List[str]:
    """Nuo sąrašo puslapių surenka unikalias /byla/... nuorodas."""
    found: Set[str] = set()
    for seed in seeds:
        try:
            r = session.get(seed, headers={"User-Agent": UA}, timeout=30)
            r.raise_for_status()
        except Exception as exc:
            print(f"[court] klaida atveriant seed {seed}: {exc}")
            continue
        for href in re.findall(r'href="(/byla/[^"]+)"', r.text):
            found.add(BASE + href)
            if len(found) >= limit:
                break
        if len(found) >= limit:
            break
    return sorted(found)[:limit]


def parse_case(url: str, session) -> Optional[dict]:
    """Ištraukia struktūruotus bylos duomenis iš eteismai.lt puslapio."""
    try:
        r = session.get(url, headers={"User-Agent": UA}, timeout=30)
        r.raise_for_status()
    except Exception as exc:
        print(f"[court]   klaida {url}: {exc}")
        return None

    soup = _soup(r.text)
    text = _clean_text(soup)

    # Bylos numeris ir metai iš URL: /byla/<id>/<caseNo>/<year>
    m = re.search(r"/byla/\d+/([^/]+)/(\d{4})", url)
    case_no = m.group(1) if m else ""
    year = m.group(2) if m else ""

    # Citavimo grafas – kitų bylų numeriai tekste (pvz. 3K-3-355/2009).
    citations = sorted(set(re.findall(r"\b[0-9A-Za-zĮ]{1,4}-\d+-\d+/\d{4}\b", text)))

    if len(text) < 150:
        return None

    return {
        "text": text,
        "source": f"eteismai:{url}",
        "doc_id": case_no or url.rsplit("/", 3)[1],
        "case_no": case_no,
        "year": year,
        "citations": citations,
        "url": url,
    }


def save_case(case: dict, output_dir: str) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^0-9A-Za-z_-]", "_", case.get("doc_id", "byla"))
    out_file = out_dir / f"{safe}.jsonl"
    with out_file.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(case, ensure_ascii=False) + "\n")
    return out_file


def collect(seeds: List[str], output_dir: str, limit: int, delay: float = 1.0) -> int:
    requests = _require_requests()
    session = requests.Session()
    urls = discover_case_urls(seeds, session, limit)
    print(f"[court] Rasta {len(urls)} bylų nuorodų.")
    count = 0
    for i, url in enumerate(urls, 1):
        print(f"[court] ({i}/{len(urls)}) {url}")
        case = parse_case(url, session)
        if case:
            path = save_case(case, output_dir)
            print(f"[court]   ✓ {path} ({len(case['text'])} simb., {len(case['citations'])} nuorodos)")
            count += 1
        time.sleep(delay)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Teismų sprendimų surinkimas (eteismai.lt)")
    parser.add_argument("--seeds", nargs="+", default=DEFAULT_SEEDS, help="Sąrašo puslapiai")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=50, help="Maks. bylų skaičius")
    parser.add_argument("--delay", type=float, default=1.0)
    args = parser.parse_args()

    total = collect(args.seeds, args.output, args.limit, delay=args.delay)
    print(f"[court] Iš viso surinkta {total} bylų į {args.output}")


if __name__ == "__main__":
    main()
