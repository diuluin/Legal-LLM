# Architecture

## Components
- Preprocessing pipeline for cleaning and chunking text.
- Training pipeline for continual pretraining and supervised fine-tuning.
- Retrieval layer using embeddings and FAISS.
- Chat service using Hugging Face Transformers.
- FastAPI endpoint for integration.

## Data flow
1. Raw legal texts are loaded.
2. Text is cleaned and split into chunks.
3. Chunks are embedded and indexed.
4. A prompt is answered either directly or by using retrieved context.
