# legal-llm

Lietuviškas teisinis LLM – prototipas, skirtas teisiniam DI asistentui, paremtam
**LLaMA 3.1** (8B arba 70B) modeliu. Projektas apima duomenų paruošimą,
tęstinį pretreniravimą, prižiūrimą fine-tuning (SFT) su LoRA/QLoRA, RAG
(retrieval-augmented generation) teisinių dokumentų paieškai, dokumentų
generavimą iš šablonų ir FastAPI pokalbių API.

## Galimybės
- **Duomenų paruošimas**: teksto valymas, OCR (PDF/paveikslėliai), dokumentų
  skaidymas, LLaMA tokenizatoriumi paremtas paruošimas treniravimui.
- **Treniravimas**: tęstinis pretreniravimas ir SFT su **LoRA/QLoRA** (4-bit),
  gradient checkpointing – tinka net 70B modeliui su ribotu VRAM.
- **RAG**: daugiakalbis įterpinių modelis (`intfloat/multilingual-e5-base`),
  FAISS indeksas su kosinuso panašumu.
- **Dokumentų generatorius**: sutartys, pretenzijos, ieškiniai iš Jinja2 šablonų.
- **API**: `/chat` (su RAG), `/index`, `/search`, `/document`.

## Projekto struktūra
- `data/` – žali (`raw/`), išvalyti (`cleaned/`), suskaidyti (`tokens/`) duomenys.
  - `raw/law/`, `raw/cases/`, `raw/eu_law/{treaties,regulations,directives,case_law}/`,
    `raw/general/`, `raw/sft/` – duomenų kategorijos.
- `src/preprocessing/` – `clean_text`, `split_docs`, `tokenize`, `ocr_reader`, `ocr_cleaner`.
- `src/training/` – `pretrain`, `sft`, `chat_llama`, `model_utils` (LoRA/QLoRA).
- `src/rag/` – `embed`, `index`, `query`.
- `src/app/` – `api` (FastAPI), `document_builder`.
- `app/templates/` – teisinių dokumentų šablonai.
- `scripts/` – `download_laws.py`, `prepare_sft_data.py`.
- `configs/` – `pretrain.yaml`, `sft.yaml`, `rag.yaml`, `lora.yaml`.
- `docs/` – architektūros, treniravimo, duomenų, saugumo dokumentai.

## Sąranka

```bash
make setup                 # sukuria .venv ir įdiegia priklausomybes
source .venv/bin/activate
cp .env.example .env       # įrašykite savo HF_TOKEN
huggingface-cli login      # arba nustatykite HF_TOKEN .env faile
```

Sistemos priklausomybės OCR'ui (Debian/Ubuntu):

```bash
sudo apt-get install tesseract-ocr tesseract-ocr-lit poppler-utils
```

## Duomenų paruošimas

```bash
# 1. (Neprivaloma) Atsisiųsti teisės aktus:
make download-laws IDS="1.66.245495"

# 2. (Neprivaloma) OCR PDF/paveikslėliams iš data/raw:
make ocr

# 3. Valymas + skaidymas + paruošimas treniravimui:
make preprocess

# 4. SFT duomenų paruošimas:
make prepare-sft
```

## Treniravimas

```bash
make train-pretrain        # tęstinis pretreniravimas (configs/pretrain.yaml)
make train-sft             # SFT su QLoRA (configs/sft.yaml)
```

70B modeliui nustatykite `load_in_4bit: true` konfigūracijos faile (QLoRA).

## RAG indeksas ir API

```bash
make rag-index             # sukuria FAISS indeksą iš data/tokens
make api                   # paleidžia FastAPI (http://localhost:8000/docs)
```

Arba per Docker:

```bash
make docker-up             # arba: docker compose up --build
```

### API endpoint'ai
- `POST /chat` – pokalbis su LLM; jei `use_rag=true`, įterpiamas RAG kontekstas.
- `POST /index` – sukuria/perkuria RAG indeksą iš duomenų katalogo.
- `POST /search` – tik RAG paieška (be LLM).
- `POST /document` – teisinio dokumento generavimas (`doc_type`: `sutartis|pretenzija|ieskinys`).

## Atnaujinimas (kad sistema visada būtų „up-to-date")

Teisės aktai keičiasi dažnai. Sistema paremta dviejų sluoksnių principu:
**modelis** (kalba, mąstymas — keičiamas retai) ir **RAG bazė** (konkretūs
įstatymų tekstai — atnaujinama kasdien). Pasikeitus aktui, modelio liesti
nereikia — užtenka perindeksuoti RAG bazę.

```bash
make update           # atsisiunčia aktus ir, jei pasikeitė, perindeksuoja RAG
make update-check     # tik patikrina, ar pasikeitė aktai
```

Stebimų aktų sąrašą redaguokite faile `configs/law_sources.yaml` (įrašykite
tikrus e-seimas TAD ID). Automatinį (kasdienį) atnaujinimą galima suplanuoti per
`cron`. Išsamiau: [docs/updating.md](docs/updating.md).

## Pastabos
- Tai pradinė (starter) realizacija – pritaikykite ją su savo teisiniais duomenimis.
- Prieš naudojimą produkcijoje peržiūrėkite [docs/safety.md](docs/safety.md).
- LLaMA 3.1 modeliams reikia priimti licenciją Hugging Face platformoje.
