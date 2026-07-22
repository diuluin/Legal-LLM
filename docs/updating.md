# Sistemos atnaujinimas ir „up-to-date" palaikymas

Teisės aktai keičiasi beveik kasdien. Kad teisinis DI visada remtųsi naujausia
teise, sistema paremta **dviejų sluoksnių** principu. Tai leidžia atnaujinti
žinias **pigiai ir greitai**, be nuolatinio brangaus modelio permokymo.

## 1. Dviejų sluoksnių koncepcija

| Sluoksnis | Ką „žino" | Kaip dažnai keičiasi | Kaip atnaujinamas |
|---|---|---|---|
| **Modelis** (fine-tuning) | Kalbą, teisinį mąstymą, argumentaciją, dokumentų stilių | Retai (kartą per kelis mėnesius) | Permokymas (SFT / pretrain) |
| **RAG bazė** (FAISS indeksas) | Konkrečius įstatymų tekstus, straipsnius, terminus, datas | Kasdien | Automatinis re-indeksavimas |

**Esmė:** kai pasikeičia, pvz., Darbo kodekso straipsnis, modelio liesti
**nereikia**. Užtenka atnaujinti RAG bazę — modelis atsakyme cituos naujausią
tekstą, nes jį realiu laiku paima iš indekso. Tai ir yra būdas visada būti
„up-to-date".

## 2. Atnaujinimo konvejeris (`scripts/update_pipeline.py`)

Konvejeris atlieka:

1. Perskaito stebimų aktų sąrašą — `configs/law_sources.yaml`.
2. Atsisiunčia kiekvieno akto naujausią redakciją iš e-seimas.
3. Suskaičiuoja turinio **SHA256 hash** ir palygina su ankstesniu
   (`data/raw/law/_manifest.json`).
4. Jei bent vienas aktas pasikeitė → automatiškai paleidžia grandinę:
   `clean_text` → `split_docs` → **RAG re-index**.

Komandos:

```bash
make update           # patikrina ir, jei reikia, perindeksuoja
make update-check     # tik patikrina pakeitimus (neperindeksuoja)

# arba tiesiogiai:
python scripts/update_pipeline.py            # pilnas atnaujinimas
python scripts/update_pipeline.py --check-only
python scripts/update_pipeline.py --force    # perindeksuoja net jei nepakito
```

### Stebimų aktų sąrašas

Redaguokite `configs/law_sources.yaml`. Kiekvienam aktui nurodykite tikrą
e-seimas **TAD ID** (jį rasite akto puslapio URL dalyje `.../TAD/<ID>`).
Numatytieji ID yra tik pavyzdiniai (placeholder) — juos būtina pakeisti tikrais.

## 3. Automatinis (planuojamas) atnaujinimas

Kad viskas vyktų savaime, suplanuokite konvejerį per `cron` (Linux serveryje,
kur veikia sistema). Pavyzdys — kasdien 04:00:

```cron
# crontab -e
0 4 * * * cd /kelias/iki/legal-llm && /kelias/iki/.venv/bin/python scripts/update_pipeline.py >> logs/update.log 2>&1
```

Jei API veikia per Docker, tą patį galima daryti atskiru „cron" konteineriu arba
per hosto `cron`, kuris kviečia `docker compose exec api python scripts/update_pipeline.py`.

> Pastaba: šiame virtualiame demonstraciniame kompiuteryje procesai laikini —
> planuotą atnaujinimą reikia nustatyti ten, kur sistema iš tikrųjų veiks
> (dėstytojo serveryje ar debesyje).

## 4. Kada užtenka RAG, o kada reikia permokyti modelį

**Užtenka RAG re-index (kasdien, automatiškai):**
- Pasikeitė esamo straipsnio tekstas ar formuluotė.
- Įsigaliojo nauja įstatymo redakcija.
- Pridedami nauji teisės aktai, bylos, ES teisės dokumentai.

**Reikia permokyti modelį (retai, rankiniu būdu):**
- Atsiranda iš esmės nauja teisės sritis ar principai, kurių modelis „nesupranta".
- Norite pagerinti atsakymų kalbą, stilių ar argumentacijos kokybę.
- Keičiasi dokumentų rengimo standartai (naujas SFT duomenų rinkinys).

Praktikoje: **RAG paleidžiamas kasdien**, o modelio permokymas — tik periodiškai
(pvz., kartą per ketvirtį), sukaupus pakankamai naujų SFT pavyzdžių.
