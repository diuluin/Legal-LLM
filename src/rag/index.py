from __future__ import annotations

import json
from pathlib import Path
from typing import List

import faiss
import numpy as np

from src.rag.embed import Embedder


class VectorIndex:
    def __init__(self, dimension: int = 384) -> None:
        self.index = faiss.IndexFlatL2(dimension)
        self.documents: List[str] = []
        self.embedder = Embedder()

    def add_documents(self, documents: List[str]) -> None:
        vectors = np.array(self.embedder.embed(documents), dtype="float32")
        self.index.add(vectors)
        self.documents.extend(documents)

    def search(self, query: str, top_k: int = 4) -> List[str]:
        vector = np.array(self.embedder.embed([query]), dtype="float32")
        distances, indices = self.index.search(vector, top_k)
        return [self.documents[idx] for idx in indices[0] if idx >= 0]


def build_index_from_jsonl(path: str) -> VectorIndex:
    index = VectorIndex()
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            text = item.get("text", "")
            if text:
                index.add_documents([text])
    return index


if __name__ == "__main__":
    sample = VectorIndex()
    sample.add_documents(["Pirmasis dokumentas", "Antrasis dokumentas"])
    print(sample.search("pirmas dokumentas"))
