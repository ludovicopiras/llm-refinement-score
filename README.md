# Refinement Score — Multi-turn ChatGPT conversation analysis

Given the opening turn of a conversation (first user prompt + first assistant answer), predict whether the answer will lead the user to refine, clarify, or correct in the next message. This is framed as a binary classification task; the predicted probability is used as a "refinement score" — an estimate of how likely a given answer is to need follow-up.

The dataset combines personal ChatGPT exports from multiple team members (merged in `data/raw/`), so it reflects several users' conversational styles rather than a single account.

## Project structure

- `data/raw/` — original export JSON files (61 files, one per batch of ~100 conversations). Not committed.
- `data/processed/` — generated `dataset_full.parquet` and other derived datasets. Not committed.
- `notebooks/` — exploratory notebooks, one per person.
- `src/` — shared, reusable Python modules (`parser.py`, `build_dataset.py`).
- `docs/` — column documentation (`codebook.docx`) and project notes.
- `outputs/figures/` — saved plots and figures. Not committed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the export JSON files in `data/raw/`, then generate the dataset:

```bash
python src/build_dataset.py
```

The raw JSON files are **not** committed to the repository — share them separately with collaborators.

## Dataset

- ~5,982 conversations processed, 5,838 valid rows (144 dropped: openings with an image/PDF and no text question, ≈2.4%).
- One row per conversation = the opening triple U1 → A1 → U2.
- `has_u2 = True`: 66.8% / `has_u2 = False`: 33.2% (single-turn negatives).
- 20 columns, organized by prefix: `feat__*` (model-safe features), `meta__*` (EDA only), plus text and label-source columns. See `docs/codebook.docx`.

## Data privacy

The raw conversation exports contain personal data and are never committed to git. They are excluded via `.gitignore` (`data/`, `outputs/`, `*.json`, `*.csv`, `*.parquet`). Only code, configuration, and documentation are version-controlled.
