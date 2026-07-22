"""FAISS vektorių indekso modulis RAG sistemai.

Naudoja kosinuso panašumą (``IndexFlatIP`` su normalizuotais vektoriais).
Indekso dimensija nustatoma automatiškai pagal įterpinių modelį. Palaiko
indekso išsaugojimą / įkėlimą iš disko kartu su dokumentų metaduomenimis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import faiss
import numpy as np

from src.rag.embed import DEFAULT_EMBEDDING_MODEL, Embedder


class VectorIndex:
    def __init__(
        self,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        embedder: Optional[Embedder] = None,
    ) -> None:
        self.embedder = embedder or Embedder(embedding_model)
        self.dimension = self.embedder.dimension
        # IP (inner product) su normalizuotais vektoriais == kosinuso panašumas.
        self.index = faiss.IndexFlatIP(self.dimension)
        self.documents: List[str] = []
        self.metadatas: List[Dict] = []

    def add_documents(
        self, documents: List[str], metadatas: Optional[List[Dict]] = None
    ) -> None:
        if not documents:
            return
        vectors = np.array(self.embedder.embed(documents), dtype="float32")
        self.index.add(vectors)
        self.documents.extend(documents)
        if metadatas is None:
            metadatas = [{} for _ in documents]
        self.metadatas.extend(metadatas)

    def search(self, query: str, top_k: int = 4) -> List[str]:
        """Grąžina panašiausius dokumentų tekstus."""
        results = self.search_with_scores(query, top_k)
        return [text for text, _score, _meta in results]

    def search_with_scores(self, query: str, top_k: int = 4):
        """Grąžina (tekstas, panašumas, metaduomenys) rezultatus."""
        if self.index.ntotal == 0:
            return []
        vector = np.array([self.embedder.embed_query(query)], dtype="float32")
        scores, indices = self.index.search(vector, min(top_k, self.index.ntotal))
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0:
                results.append(
                    (self.documents[idx], float(score), self.metadatas[idx])
                )
        return results

    def save(self, index_path: str) -> None:
        """Išsaugo FAISS indeksą ir dokumentus."""
        index_file = Path(index_path)
        index_file.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_file))
        meta_file = index_file.with_suffix(".docs.json")
        with meta_file.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "documents": self.documents,
                    "metadatas": self.metadatas,
                    "model_name": self.embedder.model_name,
                    "dimension": self.dimension,
                },
                handle,
                ensure_ascii=False,
            )
        print(f"[index] Indeksas išsaugotas: {index_path} ({self.index.ntotal} vektorių)")

    @classmethod
    def load(cls, index_path: str) -> "VectorIndex":
        """Įkelia FAISS indeksą ir dokumentus iš disko."""
        index_file = Path(index_path)
        meta_file = index_file.with_suffix(".docs.json")
        with meta_file.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        instance = cls(embedding_model=payload.get("model_name", DEFAULT_EMBEDDING_MODEL))
        instance.index = faiss.read_index(str(index_file))
        instance.documents = payload.get("documents", [])
        instance.metadatas = payload.get("metadatas", [{} for _ in instance.documents])
        return instance


def _iter_jsonl_texts(file_path: Path):
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                item = json.loads(line)
                text = item.get("text", "")
                if text:
                    yield text, {k: v for k, v in item.items() if k != "text"}


def build_index_from_directory(
    data_dir: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 64,
) -> VectorIndex:
    """Sukuria indeksą iš visų .jsonl failų kataloge."""
    index = VectorIndex(embedding_model=embedding_model)
    data_path = Path(data_dir)

    batch_docs: List[str] = []
    batch_meta: List[Dict] = []
    for file_path in sorted(data_path.rglob("*.jsonl")):
        for text, meta in _iter_jsonl_texts(file_path):
            batch_docs.append(text)
            batch_meta.append(meta)
            if len(batch_docs) >= batch_size:
                index.add_documents(batch_docs, batch_meta)
                batch_docs, batch_meta = [], []
    if batch_docs:
        index.add_documents(batch_docs, batch_meta)

    print(f"[index] Sukurta iš {data_dir}: {index.index.ntotal} dokumentų")
    return index


def build_index_from_jsonl(path: str, embedding_model: str = DEFAULT_EMBEDDING_MODEL) -> VectorIndex:
    """Sukuria indeksą iš vieno .jsonl failo (suderinamumui)."""
    index = VectorIndex(embedding_model=embedding_model)
    docs: List[str] = []
    metas: List[Dict] = []
    for text, meta in _iter_jsonl_texts(Path(path)):
        docs.append(text)
        metas.append(meta)
    index.add_documents(docs, metas)
    return index


if __name__ == "__main__":
    sample = VectorIndex()
    sample.add_documents(["Pirmasis teisinis dokumentas", "Antrasis teisinis dokumentas"])
    print(sample.search("pirmas dokumentas"))
