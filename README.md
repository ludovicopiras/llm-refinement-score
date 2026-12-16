# Refinement Score — Multi-turn ChatGPT conversation analysis

Given the opening turn of a conversation (first user prompt `U1` + first assistant answer `A1`), predict whether the user will refine, clarify, or correct in the next message (`U2`). This is a binary classification task; the predicted probability is a "refinement score" — an estimate of how likely an answer is to need a follow-up. The framing is inspired by the scorer/cascade idea of FrugalGPT (Chen et al., 2023).

**My contribution:** I built the dataset pipeline (export parser, dataset builder, EDA), the LLM labelling script and the three-annotator gold-set validation (Fleiss' kappa), and maintained the codebook and project documentation.

The dataset merges personal ChatGPT exports from multiple team members, so it reflects several conversational styles rather than a single account.

## Pipeline

1. **Dataset** — parse the raw exports into one opening triple `U1 → A1 → U2` per conversation (`parser.py`, `build_dataset.py`).
2. **Labeling** — there is no ground-truth "refinement" label, so it is generated. Primary labeler: an LLM annotator (`labeling_llm.py`, gpt-4o-mini). Weak-supervision baseline: Snorkel labeling functions (lexical, NLI, SBERT) combined by a label model (`labeling_*_snorkel.py`, `run_label_model_snorkel.py`).
3. **Classification** — models are trained on the **LLM labels**, using only `U1 + A1` and model-safe metadata (anti-leakage via `get_model_view`). The same models are then applied to the Snorkel labels to measure agreement between labeling strategies. Models: logistic regression, XGBoost, naive Bayes, SVM, plus stacking/voting ensembles.

## Project structure

- `data/raw/` — original export JSON files (61 files). Not committed.
- `data/processed/` — generated `dataset_full.parquet` and derived label files. Not committed.
- `src/` — code, grouped by stage:
  - dataset: `parser.py`, `build_dataset.py`, `data_split.py`
  - labeling: `labeling_llm.py`, Snorkel pipeline (`labeling_lexical/nli/sbert_snorkel.py`, `run_label_model_snorkel.py`)
  - classification: `classification_logistic/XGBoost/naive_bayes/svm.py`, `final_XGBoost_config_prediction.py`
  - ensembling: `stacking*.py`, `voting*.py`
  - analysis: `model_interpretability_report.py`, `false_positive_has_u2_stats.py`
- `notebooks/` — `01_eda_exploration`, `02_build_dataset_dev`.
- `docs/` — final report (`SML_Project_Report.pdf`), slides (`SML_Project_slides.pdf`), column codebook (`codebook.docx`).

## Dataset

- 5,982 conversations processed → **5,899 valid rows** (83 dropped: no valid user→assistant opening pair).
- One row per conversation = the opening triple `U1 → A1 → U2`.
- `has_u2 = True`: 66.9% / `has_u2 = False`: 33.1% (single-turn negatives).
- 20 columns, organized by prefix: `feat__*` (model-safe features), `meta__*` (EDA only), plus text and label-source columns. See `docs/codebook.docx`.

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

## Data privacy

The raw conversation exports contain personal data and are never committed to git. They are excluded via `.gitignore` (`data/`, `outputs/`, `*.json`, `*.csv`, `*.parquet`, `.env`). Only code and documentation are version-controlled.
