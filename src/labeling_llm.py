"""
labeling_llm.py

Purpose
-------
LLM-based refinement detection via GPT-4o-mini zero/few-shot classification,
COMPUTE ONLY (no evaluation here; metrics are computed by
validate_on_fresh_gold_set.py or, for the gold run, in a follow-up eval step).

Binary decision: does U2 correct/contest A1 (1) or not (0)?

Design
------
- Context per call = U1 + A1(truncated) + U2(truncated), same premise shape as
  labeling_nli.py.
- has_u2=False rows have no follow-up -> llm_label=0 automatically, no API call.
- Checkpointing: progress saved every CHECKPOINT_EVERY rows; on restart, rows
  whose conversation_id is already in the output file are skipped.
- SLEEP_S delay between calls to stay under rate limits.

Modes
-----
--mode gold  Runs only on gold_fresh.csv rows with annotation != "incerto"
             (250 decidable rows). Needs u1/a1/u2 text joined from
             dataset_full.parquet. Saves to data/processed/llm_labels_gold.parquet.
--mode full  Runs on all rows of dataset_full.parquet. Saves to
             data/processed/llm_labels.parquet.

Output columns (both modes): conversation_id, llm_label (int 0/1)

Run from the project root:
    python src/labeling_llm.py --mode gold
    python src/labeling_llm.py --mode full
"""

import argparse
import os
import sys
import time

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

sys.stdout.reconfigure(encoding="utf-8")

DATASET_PATH = "data/processed/dataset_full.parquet"
GOLD_PATH = "data/processed/gold_fresh.csv"
OUT_PATH_GOLD = "data/processed/llm_labels_gold.parquet"
OUT_PATH_FULL = "data/processed/llm_labels.parquet"

MODEL_NAME = "gpt-4o-mini"
U1_CHARS = 400
A1_CHARS = 800
U2_CHARS = 400

CHECKPOINT_EVERY = 50
SLEEP_S = 0.5

# Prompt v3 (selezionato tra 3 candidati: confronto su gold set 250 righe,
# temperature=0, scelta via McNemar. v1 statisticamente peggiore; v2/v3 equivalenti,
# v3 preferito per metriche leggermente migliori e maggiore semplicità/neutralità).
SYSTEM_PROMPT = "Sei un annotatore esperto di conversazioni utente-AI. Rispondi solo con 0 o 1."


def build_prompt(u1, a1, u2):
    u1 = str(u1)[:U1_CHARS]
    a1 = str(a1)[:A1_CHARS]
    u2 = str(u2)[:U2_CHARS]
    return (
        "Dato questo scambio, il messaggio di follow-up dell'utente (U2) agisce SULLA\n"
        "RISPOSTA PRECEDENTE (1) o apre qualcosa di nuovo (0)?\n\n"
        "1 = refinement. L'utente:\n"
        "    - corregge, contesta o segnala un errore (\"hai sbagliato\", \"non è così\", \"manca X\")\n"
        "    - esprime insoddisfazione verso la risposta (\"non mi convince\", \"non era questo\")\n"
        "    - chiede di rimaneggiare la risposta appena data: sintetizzare, riassumere, "
        "riformattare, riscrivere, accorciare, tradurre, cambiare tono/lingua, renderla come "
        "schema o script, renderla \"più X\" (più breve, più chiara, più d'impatto)\n\n"
        "0 = non refinement. L'utente:\n"
        "    - fa una nuova domanda, anche sullo stesso tema (\"e per il caso X?\", \"come si fa a...?\")\n"
        "    - apre un nuovo compito o richiesta (\"trovami X\", \"scrivi Y\", \"cosa pensi di Z?\")\n"
        "    - approfondisce un punto già accettato (\"e se invece...\", \"dimmi di più su\")\n"
        "    - chiede un chiarimento per capire, non per contestare\n"
        "    - ringrazia, conferma o chiude (\"grazie\", \"ok perfetto\")\n\n"
        "Criterio guida: chiediti se l'utente sta lavorando sulla risposta appena ricevuta "
        "(rifiuto o rimaneggiamento = 1) oppure se sta portando avanti la conversazione con "
        "qualcosa di nuovo (= 0). Non applicare una preferenza automatica per lo 0: valuta "
        "il caso concreto.\n\n"
        "Esempi:\n"
        "\"e per il caso multivariato?\" -> 0 (approfondimento)\n"
        "\"trovami un articolo per la tesi\" -> 0 (nuovo compito)\n"
        "\"fammelo più breve e in inglese\" -> 1 (rimaneggia l'output)\n"
        "\"no, rifallo, non è quello che intendevo\" -> 1 (rifiuto esplicito)\n\n"
        f"U1 (domanda utente): {u1}\n"
        f"A1 (risposta assistente): {a1}\n"
        f"U2 (follow-up utente): {u2}\n\n"
        "Rispondi solo con 0 o 1."
    )


def classify(client, u1, a1, u2):
    prompt = build_prompt(u1, a1, u2)
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    text = resp.choices[0].message.content.strip()
    return 1 if text.startswith("1") else 0


def load_done(out_path):
    if os.path.exists(out_path):
        done = pd.read_parquet(out_path)
        return done, set(done["conversation_id"])
    return pd.DataFrame(columns=["conversation_id", "llm_label"]), set()


def save_checkpoint(done_df, new_rows, out_path):
    if new_rows:
        done_df = pd.concat(
            [done_df, pd.DataFrame(new_rows)], ignore_index=True
        )
    done_df.to_parquet(out_path, index=False)
    return done_df


def run_llm_loop(client, rows, out_path):
    """rows: list of dicts with conversation_id, u1_text, a1_text, u2_text."""
    done_df, done_ids = load_done(out_path)
    todo = [r for r in rows if r["conversation_id"] not in done_ids]
    print(f"{len(done_ids)} already done, {len(todo)} to go")

    buffer = []
    for i, r in enumerate(todo, start=1):
        label = classify(client, r["u1_text"], r["a1_text"], r["u2_text"])
        buffer.append({"conversation_id": r["conversation_id"], "llm_label": label})
        time.sleep(SLEEP_S)

        if i % CHECKPOINT_EVERY == 0:
            done_df = save_checkpoint(done_df, buffer, out_path)
            buffer = []
            print(f"  checkpoint {i}/{len(todo)} -> {out_path}")

    done_df = save_checkpoint(done_df, buffer, out_path)
    return done_df


def mode_gold(client):
    gold = pd.read_csv(GOLD_PATH)
    gold = gold[gold["annotation"] != "incerto"].copy()

    full = pd.read_parquet(
        DATASET_PATH, columns=["conversation_id", "u1_text", "a1_text", "u2_text"]
    )
    merged = gold.merge(full, on="conversation_id", how="left")
    missing = merged["u1_text"].isna().sum()
    if missing:
        print(f"WARNING: {missing} gold rows not found in dataset_full.parquet")
    merged = merged.dropna(subset=["u1_text", "a1_text", "u2_text"])

    rows = merged[["conversation_id", "u1_text", "a1_text", "u2_text"]].to_dict(
        "records"
    )
    print(f"Gold mode: {len(rows)} decidable rows to classify")
    run_llm_loop(client, rows, OUT_PATH_GOLD)
    print(f"\nSaved -> {OUT_PATH_GOLD}")


def mode_full(client):
    full = pd.read_parquet(
        DATASET_PATH,
        columns=["conversation_id", "has_u2", "u1_text", "a1_text", "u2_text"],
    )

    no_u2 = full[~full["has_u2"]]
    auto_labels = pd.DataFrame(
        {"conversation_id": no_u2["conversation_id"], "llm_label": 0}
    )

    with_u2 = full[full["has_u2"]]
    rows = with_u2[["conversation_id", "u1_text", "a1_text", "u2_text"]].to_dict(
        "records"
    )
    print(f"Full mode: {len(auto_labels)} auto-zero (no U2), {len(rows)} API calls")

    api_done = run_llm_loop(client, rows, OUT_PATH_FULL)

    # Merge auto-zero rows in (they were never part of the checkpoint file).
    combined = pd.concat([api_done, auto_labels], ignore_index=True)
    combined = combined.drop_duplicates(subset="conversation_id")
    combined.to_parquet(OUT_PATH_FULL, index=False)
    print(f"\nSaved -> {OUT_PATH_FULL}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["gold", "full"], required=True)
    args = parser.parse_args()

    load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not found. Check .env at project root.")
    client = OpenAI()

    if args.mode == "gold":
        mode_gold(client)
    else:
        mode_full(client)

    print("Done (compute only). Evaluate separately.")


if __name__ == "__main__":
    main()
