"""Įterpinių (embeddings) modulis RAG sistemai.

Naudojamas daugiakalbis modelis, gerai veikiantis su lietuvių kalba
(numatytas: ``intfloat/multilingual-e5-base``). E5 šeimos modeliams svarbu
naudoti prefiksus ``query:`` ir ``passage:``, todėl modulis juos prideda
automatiškai. Įterpiniai normalizuojami (kosinuso panašumui).
"""

from __future__ import annotations

from typing import List

import numpy as np

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-base"

# Modeliai, kuriems reikia E5 tipo prefiksų.
_E5_PREFIX_MODELS = ("e5", "multilingual-e5")


class Embedder:
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self._use_e5_prefix = any(tag in model_name.lower() for tag in _E5_PREFIX_MODELS)

    @property
    def dimension(self) -> int:
        """Grąžina įterpinių dimensiją."""
        return int(self.model.get_sentence_embedding_dimension())

    def _prefix(self, texts: List[str], kind: str) -> List[str]:
        """Prideda E5 prefiksą (``query:`` arba ``passage:``), jei reikia."""
        if not self._use_e5_prefix:
            return texts
        return [f"{kind}: {t}" for t in texts]

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Įterpiniai dokumentams (passage). Normalizuoti."""
        prepared = self._prefix(texts, "passage")
        vectors = self.model.encode(
            prepared, convert_to_numpy=True, normalize_embeddings=True
        )
        return vectors.astype("float32").tolist()

    def embed_query(self, text: str) -> List[float]:
        """Įterpinys užklausai (query). Normalizuotas."""
        prepared = self._prefix([text], "query")
        vector = self.model.encode(
            prepared, convert_to_numpy=True, normalize_embeddings=True
        )
        return vector[0].astype("float32").tolist()


if __name__ == "__main__":
    embedder = Embedder()
    vecs = embedder.embed(["Lietuvos civilinis kodeksas", "Teisės konsultacija"])
    print(f"Modelis: {embedder.model_name}, dimensija: {embedder.dimension}")
    print(f"Vektorių skaičius: {len(vecs)}")
