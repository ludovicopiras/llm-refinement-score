from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from parser import get_model_view

DATA_PATH = Path("data/processed/dataset_full.parquet")
LABELS_PATH = Path("data/processed/llm_labels.parquet")

RANDOM_STATE = 42
TEST_SIZE = 0.20



def load_merge_and_split(
    data_path=DATA_PATH,
    labels_path=LABELS_PATH,
    label_col="llm_labels",
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
):
    """
    Load dataset_full.parquet and llm_labels.parquet, merge them on
    conversation_id, apply get_model_view() to prevent leakage, then split
    into X_train, X_test, y_train, y_test.
    """

    df = pd.read_parquet(data_path)
    labels = pd.read_parquet(labels_path)

    print(f"Full dataset shape: {df.shape}")
    print(f"Labels dataset shape: {labels.shape}")

    if "conversation_id" not in df.columns:
        raise ValueError("dataset_full.parquet must contain 'conversation_id'.")

    if "conversation_id" not in labels.columns:
        raise ValueError("llm_labels.parquet must contain 'conversation_id'.")
    
    labels = labels[["conversation_id", label_col]].copy()
    labels = labels.rename(columns={label_col: "label"})

    labels = labels.dropna(subset=["label"]).copy()
    labels["label"] = labels["label"].astype(int)

    if not set(labels["label"].unique()).issubset({0, 1}):
        raise ValueError(
            f"Labels must be binary 0/1. Found: {sorted(labels['label'].unique())}"
        )

    merged = df.merge(labels, on="conversation_id", how="inner")

    print(f"Merged dataset shape: {merged.shape}")
    print("\nLabel distribution:")
    print(merged["label"].value_counts())
    print("\nLabel distribution (%):")
    print((merged["label"].value_counts(normalize=True) * 100).round(2))

    if merged.empty:
        raise ValueError("Merge produced zero rows. Check conversation_id alignment.")
    
    # Keep IDs for later prediction files.
    ids = merged["conversation_id"].copy()

    # Anti-leakage step, this function keeps only: u1_text, a1_text, feat__*, label
    model_df = get_model_view(merged)

    if "label" not in model_df.columns:
        raise ValueError("After get_model_view(), 'label' is missing.")
    
    model_df = model_df.dropna(subset=["label"]).copy()
    model_df["label"] = model_df["label"].astype(int)


    # Keep IDs aligned with model_df after possible drops
    ids = ids.loc[model_df.index]

    y = model_df["label"]
    
    # Features allowed by design:
    # - text_input derived only from U1 and A1
    # - feat__* metadata observable before/during A1

    feature_cols = ["u1_text", "a1_text"] + [
        c for c in model_df.columns if c.startswith("feat__")]
    
    X = model_df[feature_cols].copy()

    # Identify feature types
    text_cols = ["u1_text", "a1_text"]

    numeric_cols = [
        c for c in X.columns
        if c.startswith("feat__")
        and pd.api.types.is_numeric_dtype(X[c])
    ]

    categorical_cols = [
        c for c in X.columns
        if c.startswith("feat__")
        and not pd.api.types.is_numeric_dtype(X[c])
    ]

    print("\nFeature columns:")
    print(f"Text:        {text_cols}")
    print(f"Numeric:     {numeric_cols}")
    print(f"Categorical: {categorical_cols}")


    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X,
        y,
        ids,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    print(f"\nX_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")
    print(f"y_train distribution:")
    print(y_train.value_counts(normalize=True).round(3))
    print(f"y_test distribution:")
    print(y_test.value_counts(normalize=True).round(3))

    return X_train, X_test, y_train, y_test, ids_train, ids_test


if __name__ == "__main__":
    load_merge_and_split()