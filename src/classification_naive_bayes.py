from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from data_split import load_merge_and_split


DATA_PATH = Path("data/processed/dataset_full.parquet")
LABELS_PATH = Path("data/processed/llm_labels.parquet")

RANDOM_STATE = 42
TEST_SIZE = 0.20
POSITIVE_LABEL = 1
THRESHOLD = 0.5
OUT_PREDICTIONS = Path("data/processed/naive_bayes_predictions.csv")


def train_naive_bayes_model(X_train, X_test, y_train, y_test, ids_train, ids_test):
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
                MinMaxScaler(),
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

    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", MultinomialNB()),
        ]
    )

    alpha_values = [
        0.01,
        0.05,
        0.1,
        0.5,
        1.0,
        2.0,
        5.0,
        10.0,
    ]

    text_param_grid = {
        "preprocessor__u1_tf-idf__ngram_range": [(1, 1), (1, 2)],
        "preprocessor__a1_tf-idf__ngram_range": [(1, 1), (1, 2)],
        "preprocessor__u1_tf-idf__max_features": [10000],
        "preprocessor__a1_tf-idf__max_features": [30000],
    }

    param_grid = [
        {
            **text_param_grid,
            "classifier": [
                MultinomialNB(),
            ],
            "classifier__alpha": alpha_values,
        },
        {
            **text_param_grid,
            "classifier": [
                ComplementNB(),
            ],
            "classifier__alpha": alpha_values,
            "classifier__norm": [
                False,
                True,
            ],
        },
    ]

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
        n_jobs=1,
        verbose=2,
        refit=True,
    )

    print("\nTraining Naive Bayes with GridSearchCV...")
    grid.fit(X_train, y_train)

    print("\nBest parameters:")
    print(grid.best_params_)

    print(f"\nBest CV F1: {grid.best_score_:.4f}")

    best_model = grid.best_estimator_

    positive_idx = list(best_model.classes_).index(POSITIVE_LABEL)
    y_proba = best_model.predict_proba(X_test)[:, positive_idx]
    y_pred = (y_proba >= THRESHOLD).astype(int)

    print(f"\nClassification threshold: {THRESHOLD}")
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
    X_train, X_test, y_train, y_test, ids_train, ids_test = load_merge_and_split(
        data_path=DATA_PATH,
        labels_path=LABELS_PATH,
        label_col="llm_label",
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_naive_bayes_model(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        ids_train=ids_train,
        ids_test=ids_test,
    )


if __name__ == "__main__":
    main()
