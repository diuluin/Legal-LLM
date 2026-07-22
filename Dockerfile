# legal-llm API Docker atvaizdas.
FROM python:3.11-slim

# Sistemos priklausomybės: tesseract OCR (su lietuvių kalba) ir poppler PDF konvertavimui.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-lit \
    tesseract-ocr-eng \
    poppler-utils \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Pirmiausia priklausomybės (geresnis sluoksnių kešavimas).
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Projektas.
COPY . .

# Python turi matyti projekto šaknį importams (src.*).
ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "src.app.api:app", "--host", "0.0.0.0", "--port", "8000"]
