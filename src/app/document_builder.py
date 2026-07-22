"""Teisinių dokumentų generatorius iš šablonų.

Generuoja lietuviškus teisinius dokumentus (sutartis, pretenzija, ieškinys)
iš Jinja2 šablonų, esančių ``app/templates/`` kataloge. Palaiko numatytas
reikšmes trūkstamiems laukams ir aiškiai pažymi neužpildytas vietas.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Dict, List

# Šablonų failų atitikmenys dokumentų tipams.
TEMPLATE_FILES = {
    "sutartis": "sutartis_template.txt",
    "pretenzija": "pretenzija_template.txt",
    "ieskinys": "ieskinys_template.txt",
}

DEFAULT_TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "app" / "templates"


class DocumentBuilder:
    def __init__(self, template_dir: str | Path = DEFAULT_TEMPLATE_DIR) -> None:
        self.template_dir = Path(template_dir)
        try:
            from jinja2 import Environment, FileSystemLoader, StrictUndefined

            # ``ChainableUndefined`` nenaudojame – vietoj to užpildome trūkstamus
            # laukus žymekliu prieš atvaizdavimą (žr. build()).
            self.env = Environment(
                loader=FileSystemLoader(str(self.template_dir)),
                undefined=StrictUndefined,
                trim_blocks=True,
                lstrip_blocks=True,
                autoescape=False,
            )
            self._jinja_available = True
        except ImportError:
            self.env = None
            self._jinja_available = False

    def available_types(self) -> List[str]:
        return list(TEMPLATE_FILES.keys())

    def _template_path(self, doc_type: str) -> Path:
        if doc_type not in TEMPLATE_FILES:
            raise ValueError(
                f"Nežinomas dokumento tipas '{doc_type}'. "
                f"Galimi: {', '.join(TEMPLATE_FILES)}"
            )
        path = self.template_dir / TEMPLATE_FILES[doc_type]
        if not path.exists():
            raise FileNotFoundError(f"Šablonas nerastas: {path}")
        return path

    def _placeholder_context(self, template_text: str, fields: Dict) -> Dict:
        """Užpildo trūkstamus laukus aiškiu žymekliu, kad nebūtų klaidų."""
        import re

        context = dict(fields)
        # Įtraukiame automatinę datą, jei nenurodyta.
        context.setdefault("data", _dt.date.today().strftime("%Y-%m-%d"))

        # Randame visus {{ kintamuosius }} šablone.
        variables = set(re.findall(r"{{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*}}", template_text))
        for var in variables:
            if var not in context or context[var] in (None, ""):
                context[var] = f"__________ ({var})"
        return context

    def build(self, doc_type: str, fields: Dict) -> str:
        """Sugeneruoja dokumentą pagal tipą ir pateiktus laukus."""
        template_path = self._template_path(doc_type)
        template_text = template_path.read_text(encoding="utf-8")
        context = self._placeholder_context(template_text, fields or {})

        if self._jinja_available and self.env is not None:
            template = self.env.get_template(TEMPLATE_FILES[doc_type])
            return template.render(**context)

        # Atsarginis variantas be Jinja2 – paprastas .format stiliaus keitimas.
        result = template_text
        for key, value in context.items():
            result = result.replace("{{ " + key + " }}", str(value))
            result = result.replace("{{" + key + "}}", str(value))
        return result

    def build_to_file(self, doc_type: str, fields: Dict, output_path: str) -> str:
        """Sugeneruoja dokumentą ir įrašo į failą."""
        document = self.build(doc_type, fields)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(document, encoding="utf-8")
        return str(out)


if __name__ == "__main__":
    builder = DocumentBuilder()
    print("Galimi dokumentų tipai:", builder.available_types())
    demo = builder.build(
        "pretenzija",
        {
            "siuntejas": "UAB Pavyzdys",
            "gavejas": "UAB Skolininkas",
            "suma": "1500 EUR",
            "pagrindas": "2025-01-10 sutartis Nr. 123",
        },
    )
    print(demo[:400])
