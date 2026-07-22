from __future__ import annotations

from src.rag.index import VectorIndex


def answer_query(query: str, index: VectorIndex) -> str:
    results = index.search(query)
    if not results:
        return "Nerasta susijusių dokumentų."
    return "\n".join(results)


if __name__ == "__main__":
    index = VectorIndex()
    index.add_documents(["Teisės aktų paieška", "Civilinė atsakomybė"])
    print(answer_query("kur ieškoti teisės aktų?", index))
