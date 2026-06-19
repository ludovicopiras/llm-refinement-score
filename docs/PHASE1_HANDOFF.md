# Phase 1 Handoff — ChatGPT Refinement Score

Project state and structure after Phase 1. Read this first to understand what
already exists in the repository.

## The project in one paragraph

The dataset is a personal ChatGPT export (one user's conversation history).
Task: given the opening of a conversation — the first user message (U1) and the
first assistant answer (A1) — predict whether the user will send a follow-up that
refines or corrects the answer. Binary classification; the predicted probability
is read as a "refinement score". Architectural inspiration: FrugalGPT (Chen et al.
2023, arXiv:2305.05176), which fine-tunes distilBERT on (query, answer) pairs to
score answer quality — the same input schema as ours.

## Repository structure

```
ProgettoSML/
├── data/
│   ├── raw/                        # 48 JSON files (conversations-000…047.json), NOT in git
│   └── processed/
│       └── dataset_full.parquet    # the Phase-1 deliverable (4698 rows × 20 cols)
├── notebooks/
│   ├── 01_eda_exploration.ipynb    # EDA only
│   └── 02_build_dataset_dev.ipynb  # LOADS and validates the parquet (does NOT build it)
├── src/
│   ├── parser.py                   # parsing logic + get_model_view()
│   └── build_dataset.py            # the ONLY script that generates the parquet
├── docs/codebook.docx              # full column documentation
└── requirements.txt
```

## Raw data format

Each JSON file is a list of conversation objects in OpenAI's export format. A
conversation is a TREE, not a linear list: messages are nodes in a `mapping` dict,
linked by `parent`/`children` pointers. The active branch is reconstructed by
walking from `current_node` up to the root via `parent`, then reversing.

## Parser logic (src/parser.py) — verified against real data

- **is_visible(msg)**: a message counts as a real turn iff it is non-null, its role
  is "user" or "assistant" (drops "system"/"tool"), it is not visually hidden, and
  it has at least one non-empty text part.
- **linearize(conv)**: rebuild the active branch (current_node → root → reverse),
  keep only visible messages.
- **collapse_blocks(msgs)**: merge consecutive same-role messages into one block.
  Needed because ~10% of conversations have split assistant replies or back-to-back
  user messages, so turns must NOT be located by raw position.
- **extract_row(conv)**: scan the collapsed blocks for the first U1 → A1 → U2
  triple. U1 = first user block, A1 = first assistant block after U1, U2 = first
  user block after A1 (may be absent). Returns None (dropped) if no U1→A1 pair
  exists. One row per conversation = the opening triple only.
- **Language detection**: langdetect with a fixed seed (deterministic); only texts
  longer than 20 chars are classified; only "it"/"en" accepted, else "unknown".

## Dataset schema — 20 columns, organized in 4 tiers by a NAMING CONVENTION

The column names encode their role via prefixes. This is a deliberate design
choice — it governs the whole pipeline:

- **Identity** (no prefix): `conversation_id`, `title`, `source_file` — for
  tracing/joins, not used in the model.
- **Text** (no prefix): `u1_text`, `a1_text` — the model's textual input.
- **Label source** (no prefix): `u2_text`, `has_u2` — used ONLY to build the
  Phase-2 label; must never be features.
- **feat__\*** : the ONLY metadata allowed into the model. Every `feat__` column is
  observable at or before A1 is produced (e.g. `u1_len`, `a1_len`, `u1_lang`,
  `hour_of_day`, `model_slug`, `u1_has_attachment`, `a1_has_code`,
  `a1_has_citations`).
- **meta__\*** : EDA / storytelling ONLY, must NEVER enter training. These contain
  information from the WHOLE conversation (e.g. `n_turns_total`, `conv_duration_s`)
  — i.e. they encode the future and would not be available at prediction time.

### Why the feat__ / meta__ naming exists (key design rationale)

The split protects against data leakage in a way that is visible in the column
name itself. A column called `meta__conv_duration_s` cannot be mistaken for a
feature, because the prefix flags it as off-limits. This makes feature selection
trivial and mistake-proof: a single rule (`startswith("feat__")`) picks exactly
the model-safe columns, and no one can accidentally feed a future-leaking variable
into training. It also makes the dataset readable as a contract — anyone opening
the parquet immediately knows which columns are inputs, which are labels, and which
are analysis-only, without consulting external docs.

## Anti-leakage helper: get_model_view(df)

A function in `parser.py` that returns only the model-safe columns: `u1_text`,
`a1_text`, all `feat__\*`, and `label` (if present). It drops `u2_text`, `has_u2`,
every `meta__\*`, and all identity columns. The rule is: ALWAYS call
`get_model_view(df)` before any train/test split.

## Critical distinction: has_u2 is NOT the label

`has_u2` only means "a second user message exists" (structural). The real label —
"is that follow-up a refinement?" — depends on the CONTENT of `u2_text` and will be
built in Phase 2. `has_u2` is a noisy proxy: a U2 can be a refinement ("that's
wrong, redo"), but also a satisfied reply ("thanks!") or a new task ("now write an
email"). However, label=1 implies has_u2=True by construction, so `has_u2`
partially determines the label and is excluded from features for that reason.

## Key numbers

- 4698 rows × 20 columns, no nulls.
- has_u2 = True: 65.2% / has_u2 = False: 34.8% (the single-turn negatives).
- Phase 1 is complete and validated (integrity checks, anti-leakage check all pass).

The dataset is generated only by `python src/build_dataset.py` (raw JSON must be in
`data/raw/`). Notebook 02 only loads and checks the output.
