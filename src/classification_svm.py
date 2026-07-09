from pathlib import Path

import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
)
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from train_test_split import load_merge_and_split

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

DATA_PATH = Path("data/processed/dataset_full.parquet")
LABELS_PATH = Path("data/processed/llm_labels.parquet")

RANDOM_STATE = 42
TEST_SIZE = 0.20

OUT_PREDICTIONS = Path("data/processed/svm_predictions.csv")


# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Set to the class that means "refinement needed"
POSITIVE_LABEL = 1
threshold = 0.5





def train_svm_model(X_train, X_test, y_train, y_test, ids_train, ids_test):
    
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

    # -----------------------------------------------------------------
    # Linear SVM + probability calibration
    # -----------------------------------------------------------------
    # LinearSVC alone does not provide predict_proba().
    # CalibratedClassifierCV wraps it and learns a probability mapping.
    # method="sigmoid" is Platt scaling.
    # cv=5 means calibration is learned internally with 5-fold CV on training data.
    # -----------------------------------------------------------------

    base_svm = LinearSVC(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        max_iter=10000,
    )

    calibrated_svm = CalibratedClassifierCV(
        estimator=base_svm,
        method="sigmoid",
        cv=5,
    )

    pipe = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", calibrated_svm),
        ]
    )



    # -----------------------------------------------------------------
    # Grid search
    # -----------------------------------------------------------------
    # Because LinearSVC is inside CalibratedClassifierCV, the C parameter is:
    # clf__estimator__C
    # -----------------------------------------------------------------

    param_grid = {
        "preprocess__u1_tf-idf__ngram_range": [(1, 1), (1, 2)],
        "preprocess__a1_tf-idf__ngram_range": [(1, 1), (1, 2)],

        "preprocess__u1_tf-idf__max_features": [10000],
        "preprocess__a1_tf-idf__max_features": [30000],

        "clf__estimator__C": [0.1, 1.0, 3.0, 10.0],
    }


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

    print("\nTraining Linear SVM with GridSearchCV...")
    grid.fit(X_train, y_train)

    print("\nBest parameters:")
    print(grid.best_params_)

    print(f"\nBest CV F1: {grid.best_score_:.4f}")



    best_model = grid.best_estimator_

    positive_idx = list(best_model.classes_).index(POSITIVE_LABEL)
    y_proba = best_model.predict_proba(X_test)[:, positive_idx]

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
    train_svm_model(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        ids_train=ids_train,
        ids_test=ids_test)


if __name__ == "__main__":
    main()
