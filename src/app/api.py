"""FastAPI aplikacija lietuviškam teisiniam LLM.

Funkcijos:
- ``/chat``     – pokalbis su LLM, integruota RAG paieška (jei indeksas paruoštas);
- ``/index``    – dokumentų indeksavimas (sukuria / atnaujina RAG indeksą);
- ``/search``   – tik RAG paieška be LLM generavimo;
- ``/document`` – teisinio dokumento generavimas iš šablono;
- ``/``         – būsenos patikra (health check).

Modelis ir indeksas kraunami „tingiai" (lazy) – sunkios priklausomybės
neblokuoja aplikacijos paleidimo, o klaidos grąžinamos kaip HTTP atsakymai.
"""

from __future__ import annotations

import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="legal-llm API", version="1.0.0")

# Konfigūracija iš aplinkos kintamųjų.
INDEX_PATH = os.environ.get("RAG_INDEX_PATH", "artifacts/rag/index.faiss")
DATA_DIR = os.environ.get("RAG_DATA_DIR", "data/tokens")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
USE_RAG_DEFAULT = os.environ.get("USE_RAG", "true").lower() == "true"
LOAD_IN_4BIT = os.environ.get("LOAD_IN_4BIT", "false").lower() == "true"

# Globalus būsenos objektas modelio / indekso talpinimui.
_state = {"model": None, "tokenizer": None, "index": None}


# --------------------------------------------------------------------------- #
# Pydantic schemos
# --------------------------------------------------------------------------- #
class ChatRequest(BaseModel):
    prompt: str = Field(..., description="Vartotojo klausimas")
    use_rag: bool = Field(default=USE_RAG_DEFAULT, description="Ar naudoti RAG kontekstą")
    top_k: int = Field(default=4, ge=1, le=20)
    max_new_tokens: int = Field(default=512, ge=16, le=4096)


class ChatResponse(BaseModel):
    reply: str
    context_used: List[str] = []


class IndexRequest(BaseModel):
    data_dir: Optional[str] = Field(default=None, description="Katalogas su .jsonl duomenimis")
    save: bool = Field(default=True, description="Ar išsaugoti indeksą į diską")


class IndexResponse(BaseModel):
    indexed_documents: int
    index_path: Optional[str] = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=4, ge=1, le=20)


class SearchResult(BaseModel):
    text: str
    score: float
    source: Optional[str] = None


class DocumentRequest(BaseModel):
    doc_type: str = Field(..., description="Šablono tipas: sutartis|pretenzija|ieskinys")
    fields: dict = Field(default_factory=dict, description="Šablono laukų reikšmės")


class DocumentResponse(BaseModel):
    document: str


# --------------------------------------------------------------------------- #
# Tingus (lazy) resursų įkėlimas
# --------------------------------------------------------------------------- #
def _get_index(force_rebuild: bool = False, data_dir: Optional[str] = None):
    """Grąžina RAG indeksą, įkeldamas / sukurdamas jį pagal poreikį."""
    from src.rag.index import VectorIndex, build_index_from_directory

    if _state["index"] is not None and not force_rebuild:
        return _state["index"]

    if not force_rebuild and os.path.exists(INDEX_PATH):
        _state["index"] = VectorIndex.load(INDEX_PATH)
    else:
        target_dir = data_dir or DATA_DIR
        if not os.path.isdir(target_dir):
            raise FileNotFoundError(f"Duomenų katalogas nerastas: {target_dir}")
        _state["index"] = build_index_from_directory(target_dir, embedding_model=EMBEDDING_MODEL)
    return _state["index"]


def _get_model():
    """Įkelia LLM modelį ir tokenizatorių (tingiai)."""
    if _state["model"] is None or _state["tokenizer"] is None:
        from src.training.chat_llama import load_model_and_tokenizer

        model, tokenizer = load_model_and_tokenizer(load_in_4bit=LOAD_IN_4BIT)
        _state["model"], _state["tokenizer"] = model, tokenizer
    return _state["model"], _state["tokenizer"]


# --------------------------------------------------------------------------- #
# Endpoint'ai
# --------------------------------------------------------------------------- #
@app.get("/")
def health() -> dict:
    return {
        "status": "ok",
        "rag_index_loaded": _state["index"] is not None,
        "model_loaded": _state["model"] is not None,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Pokalbis su LLM. Jei ``use_rag=True``, ieškoma konteksto RAG indekse."""
    context: List[str] = []
    if request.use_rag:
        try:
            index = _get_index()
            context = index.search(request.prompt, top_k=request.top_k)
        except FileNotFoundError:
            # Nėra indekso – tęsiame be RAG konteksto.
            context = []
        except Exception as exc:  # pragma: no cover
            raise HTTPException(status_code=500, detail=f"RAG paieškos klaida: {exc}") from exc

    try:
        from src.training.chat_llama import chat_once

        model, tokenizer = _get_model()
        reply = chat_once(
            request.prompt,
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=request.max_new_tokens,
            context=context or None,
        )
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Modelio klaida: {exc}") from exc

    return ChatResponse(reply=reply, context_used=context)


@app.post("/index", response_model=IndexResponse)
def index_documents(request: IndexRequest) -> IndexResponse:
    """Sukuria / perkuria RAG indeksą iš duomenų katalogo."""
    try:
        index = _get_index(force_rebuild=True, data_dir=request.data_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Indeksavimo klaida: {exc}") from exc

    saved_path = None
    if request.save:
        try:
            index.save(INDEX_PATH)
            saved_path = INDEX_PATH
        except Exception as exc:  # pragma: no cover
            raise HTTPException(status_code=500, detail=f"Indekso išsaugojimo klaida: {exc}") from exc

    return IndexResponse(indexed_documents=index.index.ntotal, index_path=saved_path)


@app.post("/search", response_model=List[SearchResult])
def search(request: SearchRequest) -> List[SearchResult]:
    """Tik RAG paieška (be LLM)."""
    try:
        index = _get_index()
        results = index.search_with_scores(request.query, top_k=request.top_k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Paieškos klaida: {exc}") from exc

    return [
        SearchResult(text=text, score=score, source=meta.get("source"))
        for text, score, meta in results
    ]


@app.post("/document", response_model=DocumentResponse)
def build_document(request: DocumentRequest) -> DocumentResponse:
    """Sugeneruoja teisinį dokumentą iš šablono."""
    try:
        from src.app.document_builder import DocumentBuilder

        builder = DocumentBuilder()
        document = builder.build(request.doc_type, request.fields)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=f"Trūksta lauko: {exc}") from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Dokumento generavimo klaida: {exc}") from exc

    return DocumentResponse(document=document)
