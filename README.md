# Refinement Score — Multi-turn ChatGPT conversation analysis

Given the opening turn of a conversation (first user prompt + first assistant answer), predict whether the answer will lead the user to refine, clarify, or correct in the next message. This is framed as a binary classification task; the predicted probability is used as a "refinement score" — an estimate of how likely a given answer is to need follow-up.

## Project structure

- `data/raw/` — original export JSON files (48 files, one per batch of conversations). Not committed.
- `data/processed/` — generated `dataset.parquet` and other derived datasets. Not committed.
- `notebooks/` — exploratory notebooks, one per person.
- `src/` — shared, reusable Python modules (parsing, feature engineering, modeling).
- `outputs/figures/` — saved plots and figures. Not committed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the export JSON files in `data/raw/`. These are **not** committed to the repository — share them separately with collaborators.

## Data privacy

The raw conversation exports contain personal data and are never committed to git. They are excluded via `.gitignore` (`data/`, `outputs/`, `*.json`, `*.csv`, `*.parquet`). Only code, configuration, and documentation are version-controlled.
