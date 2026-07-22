from __future__ import annotations

from typing import List

from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, convert_to_numpy=True).tolist()


if __name__ == "__main__":
    embedder = Embedder()
    print(embedder.embed(["Lietuvos civilinis kodeksas", "Teisės konsultacija"]))
