'''
classification_on_provisional.py

Goal:

This file trains a logistic regression classifier on the subset of
dataset_full.parquet for which provisional refinement labels are available.

The task is to predict whether a conversation will require refinement using
only information available at the opening of the conversation: the first user
message (u1_text), the first assistant answer (a1_text), and model-safe
feat__ metadata.

Steps:

-   load_and_merge_data() -> it loads the provisional label obtained in labeling_sbert.py and merges it 
    with the dataset containg the conversation (merging on "conversation_id").

-   build_model_dataset -> it builds the model-safe dataset using get_model_view(), keeping only u1_text,
    a1_text, feat__ columns, and label. It excludes u2_text, has_u2, identity columns, and all meta__ columns
    to avoid leakage.

-   train_logistic_model -> it rains a logistic regression classifier using:
                                
                                - separate TF-IDF representations for u1_text and a1_text;
                                - standardized numeric feat__ variables;
                                - one-hot encoded categorical feat__ variables.

-   creation of a new dataset "logistic_provisional_prediction.csv" which contains the conversation ids 
    together with the true and predicted label and the refinement probability.

Important steps in train_logistic_model: During preprocessing, the textual fields u1_text and a1_text
are vectorized separately using TF-IDF. During grid search, the model selects whether each textual feature
should be represented using unigrams only or both unigrams and bigrams.


'''

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,)
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from train_test_split import load_merge_and_split


DATA_PATH = Path("data/processed/dataset_full.parquet")
LABELS_PATH = Path("data/processed/llm_labels.parquet")

RANDOM_STATE = 42
TEST_SIZE = 0.20

POSITIVE_LABEL = 1
OUT_PREDICTIONS = Path("data/processed/logistic_predictions.csv")



def train_logistic_model(X_train, X_test, y_train, y_test, ids_train, ids_test):


    numeric_cols = [
        c for c in X_train.columns
        if c.startswith("feat__") and pd.api.types.is_numeric_dtype(X_train[c])
    ]

    categorical_cols = [
        c for c in X_train.columns
        if c.startswith("feat__") and not pd.api.types.is_numeric_dtype(X_train[c])
    ]

    print("\nColumns used by the model:")
    print("Text:        ['u1_text', 'a1_text']")
    print(f"Numeric:     {numeric_cols}")
    print(f"Categorical: {categorical_cols}")



    # -----------------------------------------------------------------
    # Preprocessing
    # -----------------------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "u1_tf-idf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    min_df=2,
                    max_df=0.95,
                ),
                "u1_text",
            ),
            (
                "a1_tf-idf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    min_df=2,
                    max_df=0.95,
                ),
                "a1_text",
            ),
            (
                "num",
                StandardScaler(),
                numeric_cols,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(
        max_iter=3000,
        solver="saga",
        class_weight="balanced", # this helps for unbalanced dataset
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    pipe = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", clf),
        ]
    )

    # -----------------------------------------------------------------
    # Grid search
    # -----------------------------------------------------------------

    param_grid = {
    "preprocess__u1_tf-idf__ngram_range": [(1, 1), (1, 2)], # combinations of 1 word or 2 words
    "preprocess__a1_tf-idf__ngram_range": [(1, 1), (1, 2)],

    "preprocess__u1_tf-idf__max_features": [10000], # max number of features to keep
    "preprocess__a1_tf-idf__max_features": [30000],

    "clf__C": [0.1, 1.0, 3.0, 10.0],
    "clf__penalty": ["l2"],}

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=2,
        refit=True,
    )

    print("\nTraining GridSearchCV...")
    grid.fit(X_train, y_train)

    print("\nBest parameters:")
    print(grid.best_params_)

    print(f"\nBest CV F1: {grid.best_score_:.4f}")

    best_model = grid.best_estimator_

    positive_idx = list(best_model.classes_).index(POSITIVE_LABEL)
    y_proba = best_model.predict_proba(X_test)[:, positive_idx]

    threshold = 0.55
    y_pred = (y_proba >= threshold).astype(int)

    print(f"\nClassification threshold: {threshold}")
    print("\nTest classification report:")
    print(classification_report(y_test, y_pred, digits=4))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    print(f"Balanced accuracy: {balanced_accuracy_score(y_test, y_pred):.4f}")

    try:
        print(f"ROC-AUC:           {roc_auc_score(y_test, y_proba):.4f}")
    except ValueError:
        print("ROC-AUC unavailable: only one class present in y_test.")

    try:
        print(f"PR-AUC:            {average_precision_score(y_test, y_proba):.4f}")
    except ValueError:
        print("PR-AUC unavailable.")

    predictions = pd.DataFrame(
        {
            "conversation_id": ids_test.values,
            "true_label": y_test.values,
            "pred_label": y_pred,
            "refinement_probability": y_proba,
        }
    )

    predictions = predictions.sort_values(
        "refinement_probability",
        ascending=False,
    )

    predictions.to_csv(OUT_PREDICTIONS, index=False, encoding="utf-8-sig")

    print(f"\nSaved test predictions to: {OUT_PREDICTIONS}")

    return best_model, predictions


def main():
    X_train, X_test, y_train, y_test, ids_train, ids_test = load_merge_and_split(data_path=DATA_PATH,
                                                                             labels_path=LABELS_PATH,
                                                                             label_col="llm_labels",
                                                                             test_size=TEST_SIZE,
                                                                             random_state=RANDOM_STATE)
    train_logistic_model(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        ids_train=ids_train,
        ids_test=ids_test,
    ) 


if __name__ == "__main__":
    main()