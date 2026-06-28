# Phase 2 Log — Building the Refinement Label

Working log for Phase 2. It records the current state of the method: what we
built, the choices we made and why, the results that validate them, and what
remains. It is a snapshot of where the work stands, not a full diary; superseded
attempts are mentioned only where they explain a current choice.

---

## 1. Goal

Build a binary **refinement** label (1 = refinement, 0 = no-refinement) for the
3947 rows where a second user message exists (`has_u2 = True`).

- This label is the target `y` that Phase 3 will **predict** using only U1 and A1
  (the second user message U2 is NOT available at prediction time).
- While building the label we may use everything (U1, A1, U2): we are annotating
  the past, not predicting the future, so using A1/U2 here is NOT leakage.
- The task is **weakly supervised**: we inject knowledge (seed phrases, NLI
  hypotheses) instead of training on hand labels; the gold set MEASURES quality,
  it does not train the labeling method.

**Central point:** "refinement" is an intrinsically fuzzy construct. The goal is
not to "solve" the ambiguity but to measure and handle it honestly. The moderate
inter-annotator agreement (section 5) confirms this and caps how high any method
can realistically go.

---

## 2. Data

- Full dataset: 5899 rows, regenerated from 61 raw JSON files via
  `src/build_dataset.py` (raw files on Drive; the parquet is derived locally).
  Stored at `data/processed/dataset_full.parquet`.
- Rows with `has_u2 = True`: **3947** (the working set).
- U2 length: mostly short (median 53 chars) with long outliers (up to ~224k).
- A1 length: usually substantial (median 1759 chars).
- Languages (U2): ~2795 it, ~404 en, ~748 unknown.

Two gold sets, with different roles:
- **Development gold** (200 rows, 5 fine categories: correggi, approfondisci,
  chiudi, nuovo, incerto): used to build and tune the methods. Some 'correggi'
  here were used as axis seeds, so it is "consumed" and cannot be the final judge.
- **Fresh gold** (collaborator annotations, section 5): the unbiased judge for
  final validation. No fresh-gold case was used as a seed.

The 5 fine categories were a deliberate choice: they let us change the binary
definition (broad = correggi+approfondisci, strict = correggi only) without
re-annotating, and let us measure ambiguity via the 'incerto' rate.

---

## 3. Methods built

### Method 1 — SBERT semantic axis (+ context signals)

Technique chain: Transformer (Vaswani 2017) -> Sentence-BERT embeddings
(Reimers & Gurevych 2019) -> SemAxis (An et al. 2018), adapted from words to
sentences. Model: `paraphrase-multilingual-MiniLM-L12-v2` (light, multilingual).

We build a refinement<->non-refinement axis from seed phrases and project each
message onto it. Three signals, kept SEPARATE (ablation, not blind fusion):
- `axis_score`: projection of U2 on the axis ("does U2 sound like a refinement?").
- `u2a1_sim`: U2 vs A1-opening similarity ("does U2 stay on the answer's topic?").
- `u1u2_sim`: U1 vs U2 similarity ("does U2 re-ask the original question?").

Seed choice: we compared three seed sets (our operationalized phrases; the
verbatim English "Challenge" cues from Zhang et al. 2026; those cues + an Italian
operationalization). The operationalized set worked best in development; notably,
cues designed for substring matching made worse SEMANTIC seeds.

Combination: an equal-weight sum was the bottleneck (adding a good third signal
even lowered it), so we fit a logistic regression that learns per-signal weights.
The learned weights down-weight the weak signal `u2a1_sim` relative to the others
— what the equal-weight sum could not do.

Heavy model (`mpnet-base`) tested: differences within noise (~0.01-0.02). Kept
the light model. The bottleneck is the task's contextual nature, not embedding
quality.

### Method 2 — Zero-shot NLI (full context)

A multilingual NLI model judges whether a hypothesis ("the user is correcting /
contesting the previous answer") is entailed by the conversation. Grounding:
entailment-as-classification (Yin, Hay & Roth 2019); cross-lingual NLI
(Conneau et al. 2018, XNLI — note: Italian is not an XNLI language, so Italian
support comes from the base model's multilingual pre-training). Model:
`mDeBERTa-v3-base-xnli-multilingual`.

Design: PREMISE = full context U1 + A1(truncated) + U2, because refinement lives
in the RELATION between the follow-up and the prior answer, not in U2's words
alone. HYPOTHESIS = a single statement (binary: refinement yes/no). NLI is very
sensitive to hypothesis wording (literature reports large F1 swings from the verb
alone), so the script tests several positively-phrased Italian and English
formulations and keeps the best by dev AUC (standard practice).

This method is heavier; it should be run on a machine with more resources than
Nicolo's computer.

### Baseline — keyword matching

A transparent floor: high-precision cues (incl. the Zhang et al. 2026 Challenge
list) matched on U2. High precision, limited recall (their own detector reports
precision 0.91, recall 0.48), which bounds what keywords alone can achieve.

---

## 4. Validation on the fresh gold set (honest results)

Computed by joining the already-saved per-conversation scores to the fresh labels
(`src/validate_on_fresh.py`) — no recomputation, since the gold set evaluates the
scores, it does not change them.

| signal            | AUC-ROC | AUC-PR | prec | rec  | F1   |
|-------------------|---------|--------|------|------|------|
| axis (U2)         | 0.618   | 0.341  | 0.33 | 0.41 | 0.36 |
| U2-A1 similarity   | 0.468   | 0.181  | 0.18 | 1.00 | 0.31 |
| U1-U2 similarity   | 0.503   | 0.221  | 0.18 | 0.98 | 0.31 |
| combined (3)      | 0.566   | 0.204  | 0.22 | 0.84 | 0.35 |

(AUC-PR baseline at random = positive rate 0.176; precision/recall/F1 are at the
F1-optimal threshold, a best-case operating point. The context similarities reach
high recall only by calling almost everything positive — low precision, AUC-PR at
baseline — confirming they do not discriminate on fresh data.)

Reading:
- The semantic axis keeps a real but weak signal (0.618, above chance).
- The two context-similarity signals do NOT generalize: at chance (~0.5) on fresh
  data. Their development signal was largely specific to the original 29
  'correggi' (overfitting to the development set) — the exact risk the two-gold
  design was built to catch.

On the development gold the same signals looked stronger (axis ~0.703, combined
~0.758), but those numbers were optimistic: some 'correggi' served as axis seeds
and also appeared in the development evaluation. This was an EXPECTED, planned
limitation — the fresh gold set was reserved precisely to neutralize it. The
fresh AUCs above are the honest, reportable numbers.

(NLI not yet evaluated on the fresh gold — highest-priority next test.)

---

## 5. Inter-annotator agreement and metrics

Fresh gold built by merging two collaborators' annotations
(`src/merge_gold_fresh.py`): 80 shared-core rows (both annotators) +
~107/106 exclusive each. On the shared core:
- raw agreement 0.613; **Cohen's kappa = 0.434 (moderate)**;
- 31/80 disagreements, resolved to 'incerto'.

This kappa is a result, not a flaw: it quantifies that refinement is intrinsically
fuzzy, and sets a realistic ceiling — no automatic method can be expected to
greatly exceed two humans' agreement on the same construct.

Final fresh gold: 293 unique conversations (approfondisci 139, chiudi_o_nuovo 67,
**correggi 44**, incerto 43); 250 decided rows for AUC.

Metrics: development used AUC-ROC (threshold-free, robust to imbalance vs
accuracy). Final validation reports AUC-ROC plus AUC-PR (more informative under
imbalance; Saito & Rehmsmeier 2015; Davis & Goadrich 2006) and precision/recall/F1
at a chosen threshold. Cohen's kappa for annotator agreement.

---

## 6. What remains

- Evaluate NLI on the fresh gold set (it reads full context; may generalize where
  the embedding-similarity features did not).
- Re-fit the logistic regression with cross-validation on the fresh gold (44 fresh
  'correggi' now allow an honest fit), with calibrated expectations: it combines
  weak signals, so no large jump is expected.
- Phase 3: supervised classifier predicting refinement from U1+A1 only, using the
  Phase-2 label as ground truth (its reliability quantified by the validation here).

---

## 7. Bibliography (to be fully re-verified from source)

> The whole bibliography is pending a verification pass — each entry checked
> against the actual paper (title, authors, venue, year) and annotated with its
> link to this work — before the final report. Verified so far: Yin/Hay/Roth
> 2019, Conneau et al. 2018 (XNLI), Zhang et al. 2026, and the mDeBERTa model.
> The rest are from memory and must be checked.

- Vaswani et al. (2017). Attention Is All You Need. NeurIPS.
- Reimers & Gurevych (2019). Sentence-BERT. EMNLP.
- An, Kwak & Ahn (2018). SemAxis. ACL.
- Yin, Hay & Roth (2019). Benchmarking Zero-shot Text Classification: Entailment
  Approach. EMNLP. [verified]
- Conneau et al. (2018). XNLI: Evaluating Cross-lingual Sentence Representations.
  EMNLP. [verified]
- Zhang et al. (2026). Do Agents Repair When Challenged. arXiv:2604.00518.
  [verified] (Challenge cue list, Appendix A4 Table A3.)
- Saito & Rehmsmeier (2015). The Precision-Recall Plot Is More Informative than
  the ROC Plot on Imbalanced Datasets. PLOS ONE.
- Davis & Goadrich (2006). The Relationship Between Precision-Recall and ROC
  Curves. ICML.
- Hypothesis-template sensitivity in zero-shot NLI: arXiv:2409.13735,
  arXiv:2402.03223. [verify exact authors/venue]

---

## Decision diary — informative dead end

**Data-driven keyword extraction on 29 positives (not usable as-is).** A weighted
log-odds extraction (Monroe, Colaresi & Quinn 2008) comparing 'correggi' (29) vs
the rest gave top terms dominated by domain artifacts (muscolare, pazienti, icu,
myopathy...) and function words, i.e. the TOPICS in the few positives, not
refinement signals. Conclusion: 29 positives are too few for reliable data-driven
keyword extraction. The method is correct; the sample was the limit. Kept as a
documented negative result.

---

## 8. Code structure (src/)

Phase-2 scripts, each with one responsibility (compute vs evaluate are separate):

- `labeling_sbert.py` — COMPUTE. Builds the semantic axis (compares 3 seed sets)
  and the two context similarities; saves `sbert_axis_scores.parquet` and
  `sbert_signals.parquet`. Light model by default (heavy is a commented option).
- `labeling_nli.py` — COMPUTE. Zero-shot NLI over full context; saves
  `nli_scores.parquet`. Run on a machine stronger than Nicolo's computer.
- `validate_on_fresh_gold_set.py` — EVALUATE. Joins any saved score to a gold set
  and reports AUC-ROC, AUC-PR, precision/recall/F1. Runs in a second.
- `labeling_classifier.py` — ANALYSIS. Cross-validated logistic regression on the
  three signals (does not beat the axis alone; kept as analysis, not the labeling
  method — Phase 2 stays weakly supervised).
- `merge_gold_fresh.py` — merges collaborator gold CSVs (kappa + resolution).
- `make_collaborator_sets.py` — builds the hybrid annotation sets.

Data (`data/`) is git-ignored: raw files on Drive, parquet derived locally.
