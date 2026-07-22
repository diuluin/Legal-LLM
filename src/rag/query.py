"""RAG užklausų modulis.

Suteikia patogias funkcijas dokumentų paieškai indekse ir konteksto
paruošimui LLM generavimui.
"""

from __future__ import annotations

from typing import List, Optional

from src.rag.index import VectorIndex, build_index_from_directory


def retrieve_context(query: str, index: VectorIndex, top_k: int = 4) -> List[str]:
    """Grąžina panašiausių fragmentų sąrašą (RAG kontekstą)."""
    return index.search(query, top_k=top_k)


def answer_query(query: str, index: VectorIndex, top_k: int = 4) -> str:
    """Grąžina rastus fragmentus kaip vientisą tekstą (be LLM)."""
    results = index.search_with_scores(query, top_k=top_k)
    if not results:
        return "Nerasta susijusių dokumentų."
    lines = []
    for i, (text, score, meta) in enumerate(results, start=1):
        source = meta.get("source", "?")
        lines.append(f"[{i}] (panašumas={score:.3f}, šaltinis={source})\n{text}")
    return "\n\n".join(lines)


def load_or_build_index(
    index_path: Optional[str] = None,
    data_dir: str = "data/tokens",
    embedding_model: str = "intfloat/multilingual-e5-base",
) -> VectorIndex:
    """Įkelia indeksą iš disko, o jei jo nėra – sukuria iš duomenų katalogo."""
    import os

    if index_path and os.path.exists(index_path):
        return VectorIndex.load(index_path)
    return build_index_from_directory(data_dir, embedding_model=embedding_model)


if __name__ == "__main__":
    index = VectorIndex()
    index.add_documents(["Teisės aktų paieška Lietuvoje", "Civilinė atsakomybė"])
    print(answer_query("kur ieškoti teisės aktų?", index))
