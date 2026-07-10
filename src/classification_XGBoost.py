from pathlib import Path

import pandas as pd

from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from data_split import load_merge_and_split


DATA_PATH = Path("data/processed/dataset_full.parquet")
LABELS_PATH = Path("data/processed/llm_labels.parquet")

RANDOM_STATE = 42
TEST_SIZE = 0.20
POSITIVE_LABEL = 1
THRESHOLD = 0.5
XGBOOST_RANDOM_SEARCH_ITER = 50
XGBOOST_DEVICE = "cuda"
OUT_PREDICTIONS = Path("data/processed/xgboost_predictions.csv")


def train_xgboost_model(X_train, X_test, y_train, y_test, ids_train, ids_test):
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

    pipe = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            (
                "clf",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    device=XGBOOST_DEVICE,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]
    )

    param_distributions = {
        "preprocess__u1_tf-idf__ngram_range": [(1, 1), (1, 2)],
        "preprocess__a1_tf-idf__ngram_range": [(1, 1), (1, 2)],
        "preprocess__u1_tf-idf__max_features": [10000],
        "preprocess__a1_tf-idf__max_features": [30000],
        "clf__n_estimators": randint(150, 900),
        "clf__learning_rate": loguniform(0.01, 0.1),
        "clf__max_depth": randint(2, 7),
        "clf__min_child_weight": randint(1, 12),
        "clf__subsample": uniform(0.4, 0.6),
        "clf__colsample_bytree": uniform(0.25, 0.75),
        "clf__reg_alpha": loguniform(0.1, 2.0),
        "clf__reg_lambda": loguniform(0.1, 20.0),
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=XGBOOST_RANDOM_SEARCH_ITER,
        scoring="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=2,
        refit=True,
    )

    print("\nTraining XGBoost with RandomizedSearchCV...")
    search.fit(X_train, y_train)

    print("\nBest parameters:")
    print(search.best_params_)

    print(f"\nBest CV F1: {search.best_score_:.4f}")

    best_model = search.best_estimator_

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

    train_xgboost_model(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        ids_train=ids_train,
        ids_test=ids_test,
    )


if __name__ == "__main__":
    main()
