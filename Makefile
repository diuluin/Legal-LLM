# legal-llm Makefile
# Pagrindinės projekto komandos.

.PHONY: help setup clean preprocess ocr prepare-sft train-sft train-pretrain rag-index api docker-up docker-down test update update-check

PYTHON ?= python
PORT ?= 8000
HOST ?= 0.0.0.0

help:  ## Rodo galimas komandas
        @grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

setup:  ## Sukuria virtualią aplinką ir įdiegia priklausomybes
        $(PYTHON) -m venv .venv
        . .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt
        @echo "Aplinka paruošta. Aktyvuokite: source .venv/bin/activate"

clean:  ## Išvalo laikinus failus ir artefaktus
        find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
        find . -type f -name '*.pyc' -delete
        rm -rf data/cleaned/*.jsonl data/tokens/*.jsonl
        rm -f artifacts/rag/index.faiss artifacts/rag/index.docs.json
        @echo "Išvalyta."

ocr:  ## OCR nuskaitymas iš data/raw (PDF/paveikslėliai) į data/raw/general
        $(PYTHON) -m src.preprocessing.ocr_reader --input data/raw --output data/raw/general
        $(PYTHON) -m src.preprocessing.ocr_cleaner --input data/raw/general --output data/raw/general

preprocess:  ## Valo tekstą, skaido dokumentus ir paruošia treniravimo duomenis
        $(PYTHON) -m src.preprocessing.clean_text --input data/raw --output data/cleaned
        $(PYTHON) -m src.preprocessing.split_docs --input data/cleaned --output data/tokens
        $(PYTHON) -m src.preprocessing.tokenize --mode pretrain --input data/cleaned --output data/tokens/pretrain.jsonl

prepare-sft:  ## Paruošia SFT duomenis iš žalių tekstų ir esamų pavyzdžių
        $(PYTHON) scripts/prepare_sft_data.py --output data/raw/sft/prepared.jsonl

download-laws:  ## Atsisiunčia teisės aktus (nurodykite IDS="1.66.245495 ...")
        $(PYTHON) scripts/download_laws.py --ids $(IDS)

train-pretrain:  ## Paleidžia tęstinį pretreniravimą
        $(PYTHON) -m src.training.pretrain --config configs/pretrain.yaml

train-sft:  ## Paleidžia prižiūrimą fine-tuning (SFT)
        $(PYTHON) -m src.training.sft --config configs/sft.yaml

rag-index:  ## Sukuria RAG FAISS indeksą iš data/tokens
        $(PYTHON) -c "from src.rag.index import build_index_from_directory; idx = build_index_from_directory('data/tokens'); idx.save('artifacts/rag/index.faiss')"

update:  ## Atnaujina teisės aktus ir, jei pasikeitė, perindeksuoja RAG bazę
        $(PYTHON) scripts/update_pipeline.py

update-check:  ## Tik patikrina, ar pasikeitė teisės aktai (neperindeksuoja)
        $(PYTHON) scripts/update_pipeline.py --check-only

api:  ## Paleidžia FastAPI serverį
        uvicorn src.app.api:app --host $(HOST) --port $(PORT) --reload

test:  ## Patikrina, ar visi moduliai kompiliuojasi
        $(PYTHON) -m compileall -q src scripts

docker-up:  ## Paleidžia API per Docker Compose
        docker compose up --build -d

docker-down:  ## Sustabdo Docker Compose
        docker compose down
