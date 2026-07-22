"""Automatinis teisės aktų atnaujinimo konvejeris.

Ši sistema užtikrina, kad teisinis DI visada remtųsi NAUJAUSIA teisės aktų
redakcija be brangaus modelio permokymo. Principas:

    Modelis (fine-tuning)  ->  kalba, teisinis mąstymas, dokumentų stilius
                               (keičiasi retai, permokymas)
    RAG bazė (indeksas)    ->  konkretūs įstatymų tekstai, straipsniai, datos
                               (keičiasi kasdien, automatinis re-indeksavimas)

Kai pasikeičia teisės aktas, MODELIO liesti nereikia – užtenka perindeksuoti
RAG bazę, ir modelis iškart cituos naujausią tekstą.

Konvejeris:
    1. Perskaito stebimų aktų sąrašą (configs/law_sources.yaml).
    2. Atsisiunčia kiekvieno akto naujausią tekstą iš e-seimas.
    3. Palygina turinio SHA256 hash su ankstesniu (data/raw/law/_manifest.json).
    4. Jei bent vienas aktas pasikeitė (arba --force): valo -> skaido -> RAG re-index.

Naudojimas:
    python scripts/update_pipeline.py                # patikrina ir, jei reikia, perindeksuoja
    python scripts/update_pipeline.py --check-only    # tik patikrina pakeitimus
    python scripts/update_pipeline.py --force         # perindeksuoja net jei niekas nepakito
    python scripts/update_pipeline.py --config configs/law_sources.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

# Užtikriname, kad projekto šaknis būtų importų kelyje (kad veiktų `src.*`).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LAW_DIR = PROJECT_ROOT / "data" / "raw" / "law"
MANIFEST_PATH = LAW_DIR / "_manifest.json"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "law_sources.yaml"
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
TOKENS_DIR = PROJECT_ROOT / "data" / "tokens"
RAG_INDEX_PATH = PROJECT_ROOT / "artifacts" / "rag" / "index.faiss"


# --------------------------------------------------------------------------- #
# Pagalbinės funkcijos
# --------------------------------------------------------------------------- #
def _log(msg: str) -> None:
    """Spausdina žinutę su laiko žyma (lietuviškai)."""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[atnaujinimas {stamp}] {msg}", flush=True)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _content_hash(text: str) -> str:
    """Skaičiuoja teksto SHA256 hash pokyčių aptikimui."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_config(path: Path) -> List[Dict]:
    """Įkelia stebimų aktų sąrašą iš YAML."""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Reikalinga biblioteka 'pyyaml'. Įdiekite: pip install pyyaml") from exc

    if not path.exists():
        raise FileNotFoundError(f"Konfigūracija nerasta: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    laws = data.get("laws", [])
    if not laws:
        _log("ĮSPĖJIMAS: konfigūracijoje nėra nei vieno teisės akto (raktas 'laws').")
    return laws


def load_manifest() -> Dict[str, Dict]:
    """Įkelia ankstesnės būsenos manifestą (doc_id -> įrašas)."""
    if MANIFEST_PATH.exists():
        try:
            with MANIFEST_PATH.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except (json.JSONDecodeError, OSError):
            _log("ĮSPĖJIMAS: manifestas sugadintas, pradedama iš naujo.")
    return {}


def save_manifest(manifest: Dict[str, Dict]) -> None:
    LAW_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- #
# 1–3 žingsniai: atsisiuntimas ir pokyčių aptikimas
# --------------------------------------------------------------------------- #
def check_and_download(laws: List[Dict], manifest: Dict[str, Dict]) -> Dict:
    """Atsisiunčia aktus, aptinka pakeitimus, atnaujina failus ir manifestą.

    Grąžina santrauką: patikrinta, pakeista, nauji, klaidos, pakeistų sąrašas.
    """
    # Importuojame esamą atsisiuntimo logiką (nekeičiame jos elgesio).
    from scripts.download_laws import download_document, save_document

    try:
        import requests

        session = requests.Session()
    except ImportError:
        session = None

    changed: List[str] = []
    errors: List[str] = []
    checked = 0
    new_count = 0

    for law in laws:
        name = law.get("name", "(be pavadinimo)")
        doc_id = law.get("doc_id")
        if not doc_id:
            errors.append(f"{name}: trūksta 'doc_id'")
            continue

        checked += 1
        _log(f"Tikrinama: {name} (ID: {doc_id})")

        text = download_document(doc_id, session=session)
        if not text:
            errors.append(f"{name} ({doc_id}): nepavyko atsisiųsti")
            _log(f"  ✗ Nepavyko atsisiųsti: {name}")
            continue

        new_hash = _content_hash(text)
        prev = manifest.get(doc_id, {})
        prev_hash = prev.get("hash")

        if prev_hash is None:
            status = "naujas"
            new_count += 1
        elif prev_hash != new_hash:
            status = "pakeista"
        else:
            status = "nepakito"

        if status in ("naujas", "pakeista"):
            save_document(doc_id, text, str(LAW_DIR))
            changed.append(f"{name} ({status})")
            _log(f"  → {status.upper()}: {name} išsaugotas ({len(text)} simb.)")
        else:
            _log(f"  = nepakito: {name}")

        manifest[doc_id] = {
            "name": name,
            "doc_id": doc_id,
            "hash": new_hash,
            "length": len(text),
            "last_checked": _now_iso(),
            "last_changed": _now_iso()
            if status in ("naujas", "pakeista")
            else prev.get("last_changed", _now_iso()),
        }

    return {
        "checked": checked,
        "changed": changed,
        "new": new_count,
        "errors": errors,
    }


# --------------------------------------------------------------------------- #
# 4 žingsnis: valymas -> skaidymas -> RAG re-index
# --------------------------------------------------------------------------- #
def rebuild_rag_index() -> Dict:
    """Paleidžia grandinę clean_text -> split_docs -> RAG re-index."""
    from src.preprocessing.clean_text import process_directory as clean_process
    from src.preprocessing.split_docs import process_directory as split_process
    from src.rag.index import build_index_from_directory

    raw_dir = PROJECT_ROOT / "data" / "raw"

    _log("Valomi tekstai (clean_text)...")
    clean_process(str(raw_dir), str(CLEANED_DIR))

    _log("Skaidoma į fragmentus (split_docs)...")
    split_process(str(CLEANED_DIR), str(TOKENS_DIR))

    _log("Perkuriama RAG bazė (FAISS indeksas)...")
    index = build_index_from_directory(str(TOKENS_DIR))
    index.save(str(RAG_INDEX_PATH))

    return {"vectors": index.index.ntotal, "index_path": str(RAG_INDEX_PATH)}


# --------------------------------------------------------------------------- #
# Santrauka
# --------------------------------------------------------------------------- #
def print_summary(check_result: Dict, index_result: Dict | None, reindexed: bool) -> None:
    _log("=" * 60)
    _log("ATNAUJINIMO SANTRAUKA")
    _log(f"  Patikrinta aktų:     {check_result['checked']}")
    _log(f"  Naujų aktų:          {check_result['new']}")
    _log(f"  Pakeistų aktų:       {len(check_result['changed'])}")
    for item in check_result["changed"]:
        _log(f"    • {item}")
    if check_result["errors"]:
        _log(f"  Klaidų:              {len(check_result['errors'])}")
        for err in check_result["errors"]:
            _log(f"    ✗ {err}")
    if reindexed and index_result:
        _log(f"  RAG perindeksuota:   TAIP ({index_result['vectors']} vektorių)")
        _log(f"  Indekso failas:      {index_result['index_path']}")
    else:
        _log("  RAG perindeksuota:   NE (pakeitimų nerasta)")
    _log("=" * 60)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Automatinis teisės aktų atnaujinimo konvejeris (RAG re-index)."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="Kelias iki stebimų aktų sąrašo (law_sources.yaml)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Tik patikrinti pakeitimus, neperindeksuoti",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Perindeksuoti net jei pakeitimų nerasta",
    )
    args = parser.parse_args()

    _log("Pradedamas teisės aktų atnaujinimas.")

    try:
        laws = load_config(Path(args.config))
    except (FileNotFoundError, ImportError) as exc:
        _log(f"KLAIDA: {exc}")
        return 1

    manifest = load_manifest()
    check_result = check_and_download(laws, manifest)
    save_manifest(manifest)

    has_changes = bool(check_result["changed"])
    index_result = None
    reindexed = False

    if args.check_only:
        _log("Režimas --check-only: perindeksavimas praleistas.")
    elif has_changes or args.force:
        if args.force and not has_changes:
            _log("Režimas --force: perindeksuojama, nors pakeitimų nerasta.")
        try:
            index_result = rebuild_rag_index()
            reindexed = True
        except Exception as exc:  # tęsiame ir pranešame
            _log(f"KLAIDA perindeksuojant: {exc}")
            check_result["errors"].append(f"RAG re-index: {exc}")
    else:
        _log("Pakeitimų nerasta – perindeksavimas nereikalingas.")

    print_summary(check_result, index_result, reindexed)

    # Grąžina 0 net esant dalinėms klaidoms, kad cron nenutrūktų;
    # kritinę klaidą (nepavyko įkelti konfigo) grąžinome anksčiau.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
