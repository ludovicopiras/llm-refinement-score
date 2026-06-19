# Phase 2 Guide — How to Proceed

This document helps the team orient in the repository and organize the future
work (Phases 2 and 3). It deliberately leaves the methodological choices OPEN —
it lists options, it does NOT prescribe one. The team decides the actual approach
together. (Read `PHASE1_HANDOFF.md` first to understand what already exists.)

## Where the future work goes

- New experimental work → new notebooks in `notebooks/` (one per person/topic,
  e.g. `03_labeling.ipynb`, `04_baseline_model.ipynb`). Keep one notebook per
  person to avoid git conflicts.
- Reusable logic, once stable → new functions/files in `src/` (e.g.
  `src/labeling.py`).
- The single dataset stays `data/processed/dataset_full.parquet`. Do not create
  parallel dataset files; derive views in memory instead.

## Which columns to use for what

### Phase 2 — building the label (work ON these)

- `u2_text` : the text of the second user message — the raw material from which a
  "refinement" label must be derived.
- `has_u2`  : structural filter. Rows with has_u2=False are single-turn (no
  follow-up at all) and are negatives by definition. Rows with has_u2=True are the
  ones whose `u2_text` needs to be judged.

### Phase 3 — training the model (model input)

- `u1_text`, `a1_text` : the textual input.
- all `feat__*` columns : the model-safe structured features.
- the `label` column (created in Phase 2) : the target y.

### Always DROP before training (leakage / not features)

- `u2_text`, `has_u2`  : label-related, would leak the target.
- all `meta__*`         : EDA-only, contain whole-conversation (future) information.
- `conversation_id`, `title`, `source_file` : identity, not predictive.

→ The helper `get_model_view(df)` already does exactly this. Call it before any
split.

## The open work (options, not decisions)

### Phase 2 — define "refinement" and build the label

The central open question: how to turn `u2_text` into a binary refinement label.
This is the main methodological challenge and is NOT decided yet. Possible
directions to explore and compare (the team chooses):

- keyword / pattern matching on `u2_text` (correction signals)
- time-gap signals between A1 and U2
- semantic similarity between U1 and U2 (topic continuation vs new task)
- zero-shot / model-based labeling
- a small hand-annotated GOLD SET to MEASURE how good any heuristic is
  (inter-annotator agreement) — strongly worth considering, since the label
  quality caps everything downstream.

None of these is mandated. Expect to try several and validate against the gold set.

### Phase 2/3 — baselines before the heavy model

Common progression to consider:

- structured-only baseline (`feat__*` → simple classifier) as a performance floor
- text baseline (TF-IDF on `u1_text` + `a1_text`)
- fine-tuned distilBERT on (`u1_text`, `a1_text`), per the FrugalGPT schema; a
  multilingual base model fits the mixed IT/EN data.

Metric choice matters given the class imbalance — discuss before committing.

## Notes

- Reproducibility: regenerate the dataset only via `python src/build_dataset.py`;
  add `%load_ext autoreload` / `%autoreload 2` at the top of notebooks when
  importing from `src/` during development.
- `hour_of_day` and `day_of_week` are stored as raw integers; for linear models
  consider cyclical encoding (sin/cos), and treat `-1` (missing timestamp) as a
  separate category rather than a numeric value.
