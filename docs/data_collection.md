# Duomenų surinkimas ir paruošimas treniravimui

Šis dokumentas aprašo, kaip surenkamas, apdorojamas ir supakuojamas
lietuviško teisinio LLM treniravimo korpusas, kad jį būtų galima perkelti į
galingą skaičiavimo mazgą (pvz., NVIDIA DGX) ir ten treniruoti modelį.

> **Svarbu apie architektūrą.** Projektas turi du sluoksnius:
> 1. **Modelio sluoksnis** – fine-tuning / tęstinis pretreniravimas (retai
>    atnaujinamas). Naudoja šį korpusą.
> 2. **RAG sluoksnis** – FAISS indeksas su aktualiais teisės aktais
>    (atnaujinamas dažnai per `scripts/update_pipeline.py`).
>
> Teisės aktų **aktualumą** užtikrina RAG sluoksnis, o ne modelio svoriai.
> Todėl modelio korpusui pakanka bazinių/įsigaliojusių aktų versijų – naujausi
> pakeitimai pasiekiami per RAG.

---

## 1. Ką sudaro korpusas

| Kategorija | Katalogas | Kiekis | Apimtis | Šaltinis |
|------------|-----------|--------|---------|----------|
| LR teisės aktai (kodeksai, įstatymai) | `data/raw/law/` | 21 aktas | ~5,8 mln. simbolių | e-seimas.lrs.lt |
| ES teisė (reglamentai, direktyvos) | `data/raw/eu_law/` | 17 aktų | ~2,9 mln. simbolių | EUR-Lex / CELLAR (LT kalba) |
| Teismų praktika | `data/raw/cases/` | 49 bylos | ~0,1 mln. simbolių | eteismai.lt (santraukos/ištraukos) |
| SFT pavyzdžiai (Q&A) | `data/raw/sft/` | 59 pavyzdžiai | – | rankiniu būdu sudaryti |

**Iš viso pretreniravimui:** ~8,7 mln. simbolių (≈ 2,2 mln. token'ų).

### Apribojimai (sąžiningai)
- **Teismų praktika:** eteismai.lt viešai grąžina tik bylų **santraukas ir
  ištraukas**, ne pilnus tekstus. Pilnų sprendimų tekstų masinis parsisiuntimas
  reikalauja LITEKO prieigos (ASP.NET WebForms portalas, reikia interaktyvaus
  seanso). Todėl `data/raw/cases/` turi metaduomenis, šalis, citavimo grafą ir
  teksto ištraukas – **ne pilnus sprendimus**.
- **2 ES direktyvos** (32003L0088 Darbo laiko, 32000L0031 El. komercijos) šiuo
  metu nepasiekiamos per CELLAR pasirinktu formatu – pažymėta
  `configs/eu_sources.yaml`.
- Tai **kuruotas, reprezentatyvus** korpusas + **pilnas, pakartotinai
  naudojamas** surinkimo konvejeris. Jis nėra visas nacionalinis + ES + teismų
  korpusas (tūkstančiai dokumentų) – tokį galima išplėsti (žr. 5 skyrių).

---

## 2. Surinkimo konvejeris (kaip duomenys buvo gauti)

Visi surinkimo skriptai yra `scripts/` kataloge ir skaito konfigūraciją iš
`configs/`.

### 2.1. LR teisės aktai
```bash
python scripts/download_laws.py --config configs/law_sources.yaml
```
- Naudoja **švarų** e-seimas endpoint'ą: `https://e-seimas.lrs.lt/rs/legalact/TAD/{doc_id}/`
  (grąžina statišką pilną teksto turinį, be JS navigacijos „šiukšlių").
- `configs/law_sources.yaml` – 21 akto TAD ID sąrašas (CK, DK, BK, CPK, BPK,
  ABTĮ, Nemokumo įst., Vartotojų teisių apsaugos įst. ir kt.).
- Rezultatas: `data/raw/law/<id>.jsonl`, po vieną `{"text": "..."}` įrašą.

### 2.2. ES teisė
```bash
python scripts/download_eu_law.py --config configs/eu_sources.yaml
```
- EUR-Lex tiesioginė prieiga blokuojama (AWS WAF), todėl naudojamas **CELLAR
  turinio derybų** (content negotiation) endpoint'as:
  `http://publications.europa.eu/resource/celex/{celex}` su antraštėmis
  `Accept: application/xhtml+xml`, `Accept-Language: lt`.
- Senesnėms keistoms direktyvoms reikia **konsoliduoto** CELEX formato
  (`0`-prefiksas + versijos data, pvz. `01993L0013-20220528`).
- Rezultatas: `data/raw/eu_law/CELEX_<celex>.jsonl`.

### 2.3. Teismų praktika
```bash
python scripts/download_court_cases.py --limit 60
```
- Skaito eteismai.lt `/byla/` puslapius: metaduomenys, šalys, citavimo grafas,
  teksto ištrauka.
- Pilniems tekstams reikia LITEKO (žr. apribojimus).
- Rezultatas: `data/raw/cases/<bylos_nr>.jsonl`.

### 2.4. SFT pavyzdžiai
Rankiniu būdu sudaryti klausimų–atsakymų pavyzdžiai:
`data/raw/sft/*.jsonl` ir `data/raw/sft_examples.jsonl`
(`{"instruction","input","output"}` formatas).

---

## 3. Apdorojimo konvejeris (clean → split → tokenize)

```bash
make preprocess
# arba rankiniu būdu:
python -m src.preprocessing.clean_text  --input data/raw     --output data/cleaned
python -m src.preprocessing.split_docs  --input data/cleaned --output data/tokens
python -m src.preprocessing.tokenize    --mode pretrain --input data/cleaned --output data/tokens/pretrain.jsonl
python -m src.preprocessing.tokenize    --mode sft      --input data/raw/sft  --output data/tokens/sft.jsonl
```

| Žingsnis | Įvestis | Išvestis | Paskirtis |
|----------|---------|----------|-----------|
| `clean_text` | `data/raw/` (87 dok.) | `data/cleaned/` (87 dok.) | Unicode NFC, OCR artefaktų šalinimas, normalizavimas |
| `split_docs` | `data/cleaned/` | `data/tokens/*.jsonl` (1221 fragm.) | Persidengiantys fragmentai RAG indeksui |
| `tokenize --mode pretrain` | `data/cleaned/` | `data/tokens/pretrain.jsonl` (87 įr.) | Pretreniravimo tekstai |
| `tokenize --mode sft` | `data/raw/sft/` | `data/tokens/sft.jsonl` (59 pvz.) | SFT pavyzdžiai |

> Token'ų skaičiavimas naudoja `meta-llama/Llama-3.1-8B` tokenizatorių. Jis yra
> **gated** – be HF prieigos token'o žingsnis švelniai praleidžiamas ir
> paruošiami tik tekstiniai duomenys (tai normalu). DGX mazge, prisijungus prie
> HF (`huggingface-cli login`), tokenizavimas veiks pilnai.

---

## 4. Perkėlimas į DGX ir treniravimas

Duomenų archyvas `legal-llm-training-data.tar.gz` sukurtas repozitorijos
šaknyje ir apima `data/raw`, `data/cleaned`, `data/tokens`, `configs`.

Perkėlus į DGX:
```bash
# 1. Išpakuojame archyvą projekto šaknyje
tar xzf legal-llm-training-data.tar.gz

# 2. (Nebūtina) prisijungiame prie HuggingFace dėl gated Llama modelio
huggingface-cli login

# 3. Pretreniravimas (tęstinis)
make train-pretrain        # arba: python -m src.training.pretrain --config configs/pretrain.yaml

# 4. SFT fine-tuning
make train-sft             # arba: python -m src.training.sft --config configs/sft.yaml

# 5. RAG indeksas (aktualiai teisei)
make rag-index
```

> **Kodas** pasiekiamas per GitHub, **duomenys** – per šį archyvą (dėl dydžio ir
> nuolatinio atsinaujinimo jie nesaugomi GitHub). Repozitorijoje lieka
> `configs/` ir `data/raw/sft/` SFT pavyzdžiai, kad treniravimą būtų galima
> atkartoti.

---

## 5. Kaip išplėsti korpusą

- **Daugiau LR aktų:** įrašykite naujus TAD ID į `configs/law_sources.yaml` ir
  paleiskite `download_laws.py --config`. TAD ID galima rasti e-seimas paieškoje.
- **Daugiau ES aktų:** įrašykite CELEX numerius į `configs/eu_sources.yaml`.
- **Pilni teismų sprendimai:** DGX / darbastalio mazge su LITEKO prieiga –
  praplėskite `download_court_cases.py` LITEKO seanso logika (WebForms
  `__VIEWSTATE`/`__EVENTVALIDATION` tvarkymas), arba naudokite oficialų LITEKO
  atvirų duomenų kanalą, jei suteikta prieiga.
- Po bet kokio praplėtimo pakartokite `make preprocess` ir perpakuokite archyvą.
