# legal-llm

Legal LLM is a prototype project for building a Lithuanian-language legal assistant based on LLaMA 3.1 70B.

## Goals
- Prepare Lithuanian legal and regulatory text data.
- Run continual pretraining and supervised fine-tuning.
- Build a retrieval-augmented generation (RAG) prototype for legal document search.
- Expose a simple chat API.

## Project structure
- data/: raw, cleaned, and tokenized datasets.
- src/preprocessing/: text cleaning, document splitting, tokenization.
- src/training/: pretraining, SFT, and chat inference.
- src/rag/: embedding, indexing, and query workflows.
- src/app/: API and UI entry points.
- configs/: YAML configuration files.
- docs/: architecture, training, data, safety docs.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For Hugging Face access, create a token:

```bash
huggingface-cli login
```

## Run the preprocessing pipeline

```bash
python -m src.preprocessing.clean_text
python -m src.preprocessing.split_docs
python -m src.preprocessing.tokenize
```

## Run training

```bash
python -m src.training.pretrain --config configs/pretrain.yaml
python -m src.training.sft --config configs/sft.yaml
```

## Run the chat API

```bash
uvicorn src.app.api:app --reload --host 0.0.0.0 --port 8000
```

Then open http://localhost:8000/docs.

## Notes
- This repository is a starter implementation and should be adapted with your own legal data.
- Review [docs/safety.md](docs/safety.md) before production use.
