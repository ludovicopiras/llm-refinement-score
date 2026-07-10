"""
Stacking classifier for the refinement task.

data.py owns the data loading, anti-leakage filtering, and the
train/test split. This module starts from those split outputs:
X_train, X_test, y_train, y_test, ids_train, ids_test.
"""

from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from data_split import load_merge_and_split


# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------

RANDOM_STATE = 42
POSITIVE_LABEL = 1
OUT_PREDICTIONS = Path("data/processed/stacking_predictions.csv")
OUT_METRICS = Path("data/processed/stacking_test_metrics.csv")
OUT_BASE_MODELS = Path("data/processed/stacking_base_models.pkl")
OUT_META_MODEL = Path("data/processed/stacking_meta_model.pkl")
XGBOOST_RANDOM_SEARCH_ITER = 50
XGBOOST_DEVICE = "cuda"


def _feature_columns(X):
    """
    Return the model-safe columns produced by train_test_split.py.
    """

    required = ["u1_text", "a1_text"]
    missing = [c for c in required if c not in X.columns]
    if missing:
        raise ValueError(f"Missing required text columns: {missing}")

    forbidden = [
        c for c in X.columns
        if c.startswith("meta__") or c in ["u2_text", "has_u2", "conversation_id"]
    ]
    if forbidden:
        raise ValueError(f"Leakage columns found in X: {forbidden}")

    return required + [c for c in X.columns if c.startswith("feat__")]


def _split_feature_types(X):
    numeric_cols = [
        c for c in X.columns
        if c.startswith("feat__") and pd.api.types.is_numeric_dtype(X[c])
    ]

    categorical_cols = [
        c for c in X.columns
        if c.startswith("feat__") and not pd.api.types.is_numeric_dtype(X[c])
    ]

    return numeric_cols, categorical_cols


def _build_preprocessor(X):
    numeric_cols, categorical_cols = _split_feature_types(X)

    return ColumnTransformer(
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


def _build_naive_bayes_preprocessor(X):
    numeric_cols, categorical_cols = _split_feature_types(X)

    return ColumnTransformer(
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


def _build_logistic_grid_search(
    X,
    cv,
    scoring="average_precision",
    random_state=RANDOM_STATE,
    verbose=0,
):
    """
    Logistic Regression configuration aligned with classification_logistic_provisional.py.
    """

    pipe = Pipeline(
        steps=[
            ("preprocess", _build_preprocessor(X)),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000,
                    solver="saga",
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    param_grid = {
        "preprocess__u1_tf-idf__ngram_range": [(1, 1), (1, 2)],
        "preprocess__a1_tf-idf__ngram_range": [(1, 1), (1, 2)],
        "preprocess__u1_tf-idf__max_features": [10000],
        "preprocess__a1_tf-idf__max_features": [30000],
        "clf__C": [0.1, 1.0, 3.0, 10.0],
        "clf__l1_ratio":[0] # = penalty = 'l2'
    }

    return GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        verbose=verbose,
        refit=True,
    )


def _build_svm_grid_search(
    X,
    cv,
    scoring="average_precision",
    random_state=RANDOM_STATE,
    verbose=0,
):
    """
    Calibrated Linear SVM configuration aligned with classification_svm_provisional.py.
    """

    base_svm = LinearSVC(
        class_weight="balanced",
        random_state=random_state,
        max_iter=10000,
    )

    calibrated_svm = CalibratedClassifierCV(
        estimator=base_svm,
        method="sigmoid",
        cv=5,
    )

    pipe = Pipeline(
        steps=[
            ("preprocess", _build_preprocessor(X)),
            ("clf", calibrated_svm),
        ]
    )

    param_grid = {
        "preprocess__u1_tf-idf__ngram_range": [(1, 1), (1, 2)],
        "preprocess__a1_tf-idf__ngram_range": [(1, 1), (1, 2)],
        "preprocess__u1_tf-idf__max_features": [10000],
        "preprocess__a1_tf-idf__max_features": [30000],
        "clf__estimator__C": [0.1, 1.0, 3.0, 10.0],
    }

    return GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        verbose=verbose,
        refit=True,
    )


def _build_naive_bayes_grid_search(
    X,
    cv,
    scoring="average_precision",
    random_state=RANDOM_STATE,
    verbose=0,
):
    """
    Naive Bayes configuration searched with GridSearchCV.
    """

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                _build_naive_bayes_preprocessor(X),
            ),
            (
                "classifier",
                MultinomialNB(),
            ),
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

    return GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        verbose=verbose,
        refit=True,
    )


def _build_xgboost_randomized_search(
    X,
    cv,
    scoring="average_precision",
    random_state=RANDOM_STATE,
    verbose=0,
):
    """
    XGBoost configuration searched with RandomizedSearchCV.
    """

    pipe = Pipeline(
        steps=[
            ("preprocess", _build_preprocessor(X)),
            (
                "clf",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    device=XGBOOST_DEVICE,
                    random_state=random_state,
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

    return RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=XGBOOST_RANDOM_SEARCH_ITER,
        scoring=scoring,
        cv=cv,
        random_state=random_state,
        verbose=verbose,
        refit=True,
        n_jobs=1,
    )


def _default_base_models():
    return {
        "logistic": _build_logistic_grid_search,
        "svm": _build_svm_grid_search,
        "naive_bayes": _build_naive_bayes_grid_search,
        "xgboost": _build_xgboost_randomized_search,
    }


def _make_stratified_cv(y, n_splits, random_state, name):
    class_counts = y.value_counts()

    if len(class_counts) < 2:
        raise ValueError(f"{name} needs both classes, found {class_counts.to_dict()}.")

    max_splits = int(class_counts.min())
    if max_splits < n_splits:
        raise ValueError(
            f"{name} requested {n_splits} folds, but the minority class has only "
            f"{max_splits} rows."
        )

    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )


def _positive_proba(model, X, positive_label=POSITIVE_LABEL):
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "best_estimator_"):
        classes = getattr(model.best_estimator_, "classes_", None)

    if classes is None:
        raise ValueError("The fitted model does not expose classes_.")

    classes = list(classes)
    if positive_label not in classes:
        raise ValueError(
            f"Positive label {positive_label!r} not found in model classes {classes}."
        )

    return model.predict_proba(X)[:, classes.index(positive_label)]


def _compute_metrics(y_true, y_proba, threshold):
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "roc_auc": np.nan,
        "pr_auc": np.nan,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "brier_score": brier_score_loss(y_true, y_proba),
        "log_loss": log_loss(y_true, y_proba, labels=[0, 1]),
    }

    try:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    except ValueError:
        pass

    try:
        metrics["pr_auc"] = average_precision_score(y_true, y_proba)
    except ValueError:
        pass

    return metrics, y_pred


def _find_best_f1_threshold(y_true, y_proba):
    thresholds = np.linspace(0.01, 0.99, 199)

    f1_scores = np.array(
        [
            f1_score(
                y_true,
                (y_proba >= threshold).astype(int),
                zero_division=0,
            )
            for threshold in thresholds
        ]
    )

    best_idx = int(np.argmax(f1_scores))

    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def _meta_model_oof_proba(meta_model, X_meta, y, cv, positive_label=POSITIVE_LABEL):
    oof_proba = np.zeros(len(X_meta), dtype=float)

    for fit_idx, holdout_idx in cv.split(X_meta, y):
        fold_meta_model = clone(meta_model)
        fold_meta_model.fit(X_meta.iloc[fit_idx], y.iloc[fit_idx])
        oof_proba[holdout_idx] = _positive_proba(
            fold_meta_model,
            X_meta.iloc[holdout_idx],
            positive_label=positive_label,
        )

    return oof_proba


def _normalize_split(X_train, X_test, y_train, y_test, ids_train=None, ids_test=None):
    X_train = X_train.copy().reset_index(drop=True)
    X_test = X_test.copy().reset_index(drop=True)
    y_train = pd.Series(y_train).astype(int).reset_index(drop=True)
    y_test = pd.Series(y_test).astype(int).reset_index(drop=True)

    if ids_train is None:
        ids_train = pd.Series(X_train.index, name="row_id")
    else:
        ids_train = pd.Series(ids_train).reset_index(drop=True)

    if ids_test is None:
        ids_test = pd.Series(X_test.index, name="row_id")
    else:
        ids_test = pd.Series(ids_test).reset_index(drop=True)

    train_cols = _feature_columns(X_train)
    test_missing = [c for c in train_cols if c not in X_test.columns]
    if test_missing:
        raise ValueError(f"X_test is missing columns present in X_train: {test_missing}")

    X_train = X_train[train_cols].copy()
    X_test = X_test[train_cols].copy()

    return X_train, X_test, y_train, y_test, ids_train, ids_test, train_cols


def train_stacking_model(
    X_train,
    X_test,
    y_train,
    y_test,
    ids_train=None,
    ids_test=None,
    outer_splits=5,
    inner_splits=5,
    random_state=RANDOM_STATE,
    positive_label=POSITIVE_LABEL,
    threshold=None,
    scoring="average_precision",
    base_models=None,
    meta_model=None,
    save_predictions=True,
    save_models=True,
    out_predictions=OUT_PREDICTIONS,
    out_metrics=OUT_METRICS,
    out_base_models=OUT_BASE_MODELS,
    out_meta_model=OUT_META_MODEL,
):
    """
    Train a stacked classifier from the split produced by train_test_split.py.

    The TEST labels are used only after all base models and the meta-model have
    produced final TEST probabilities.
    """

    (
        X_train,
        X_test,
        y_train,
        y_test,
        ids_train,
        ids_test,
        feature_cols,
    ) = _normalize_split(X_train, X_test, y_train, y_test, ids_train, ids_test)

    if base_models is None:
        base_models = _default_base_models()

    if meta_model is None:
        meta_model = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        )

    outer_cv = _make_stratified_cv(
        y_train,
        outer_splits,
        random_state,
        "Outer CV",
    )
    outer_fold_indices = list(outer_cv.split(X_train, y_train))

    oof_predictions = pd.DataFrame(index=X_train.index)
    test_base_predictions = pd.DataFrame(index=X_test.index)
    final_base_models = {}
    fold_details = []

    print(
        f"\nStacking with {len(base_models)} base models, "
        f"{outer_splits} outer folds, {inner_splits} inner folds."
    )

    for model_name, model_builder in base_models.items():
        print(f"\nBase model: {model_name}")
        oof_proba = np.zeros(len(X_train), dtype=float)

        for fold_id, (fit_idx, holdout_idx) in enumerate(outer_fold_indices, start=1):
            X_fit = X_train.iloc[fit_idx]
            y_fit = y_train.iloc[fit_idx]
            X_holdout = X_train.iloc[holdout_idx]

            inner_cv = _make_stratified_cv(
                y_fit,
                inner_splits,
                random_state + fold_id,
                f"Inner CV for {model_name} fold {fold_id}",
            )

            grid = model_builder(
                X_fit,
                cv=inner_cv,
                scoring=scoring,
                random_state=random_state,
                verbose=0,
            )

            print(f"  fold {fold_id}/{outer_splits}: fitting hyperparameter search")
            grid.fit(X_fit, y_fit)
            oof_proba[holdout_idx] = _positive_proba(
                grid,
                X_holdout,
                positive_label=positive_label,
            )

            fold_details.append(
                {
                    "model": model_name,
                    "fold": fold_id,
                    "best_params": grid.best_params_,
                    "best_inner_score": grid.best_score_,
                }
            )

        oof_predictions[model_name] = oof_proba

    print("\nSelecting threshold with out-of-fold meta-model probabilities")
    meta_cv = _make_stratified_cv(
        y_train,
        outer_splits,
        random_state + 10_000,
        "Meta-model CV",
    )
    oof_stacking_proba = _meta_model_oof_proba(
        meta_model,
        oof_predictions,
        y_train,
        meta_cv,
        positive_label=positive_label,
    )
    best_threshold, best_oof_f1 = _find_best_f1_threshold(
        y_train,
        oof_stacking_proba,
    )

    print(f"Best threshold: {best_threshold:.3f}")
    print(f"OOF F1: {best_oof_f1:.4f}")

    if threshold is None:
        threshold = best_threshold

    print("\nTraining final meta-model on out-of-fold TRAIN probabilities")
    meta_model.fit(oof_predictions, y_train)

    for model_name, model_builder in base_models.items():
        full_inner_cv = _make_stratified_cv(
            y_train,
            inner_splits,
            random_state,
            f"Full-train CV for {model_name}",
        )
        final_grid = model_builder(
            X_train,
            cv=full_inner_cv,
            scoring=scoring,
            random_state=random_state,
            verbose=0,
        )

        print(f"  refitting {model_name} on all TRAIN")
        final_grid.fit(X_train, y_train)
        final_base_models[model_name] = final_grid
        test_base_predictions[model_name] = _positive_proba(
            final_grid,
            X_test,
            positive_label=positive_label,
        )

    test_meta_proba = _positive_proba(
        meta_model,
        test_base_predictions,
        positive_label=positive_label,
    )
    metrics, y_pred = _compute_metrics(y_test, test_meta_proba, threshold)
    test_metrics = pd.DataFrame(
        [
            {
                "split": "test",
                **metrics,
            }
        ]
    )

    train_oof_output = pd.DataFrame(
        {
            "conversation_id": ids_train.values,
            "true_label": y_train.values,
            "oof__stacking_probability": oof_stacking_proba,
            "oof__stacking_pred_label": (oof_stacking_proba >= threshold).astype(int),
        }
    )
    train_oof_output = pd.concat(
        [train_oof_output, oof_predictions.add_prefix("oof__")],
        axis=1,
    )

    test_predictions = pd.DataFrame(
        {
            "conversation_id": ids_test.values,
            "true_label": y_test.values,
            "pred_label": y_pred,
            "stacking_probability": test_meta_proba,
        }
    )
    test_predictions = pd.concat(
        [test_predictions, test_base_predictions.add_prefix("base__")],
        axis=1,
    )
    test_predictions = test_predictions.sort_values(
        "stacking_probability",
        ascending=False,
    )

    if save_predictions:
        out_predictions = Path(out_predictions)
        out_predictions.parent.mkdir(parents=True, exist_ok=True)
        test_predictions.to_csv(out_predictions, index=False, encoding="utf-8-sig")
        print(f"\nSaved stacking TEST predictions to: {out_predictions}")

        out_metrics = Path(out_metrics)
        out_metrics.parent.mkdir(parents=True, exist_ok=True)
        test_metrics.to_csv(out_metrics, index=False, encoding="utf-8-sig")
        print(f"Saved stacking TEST metrics to: {out_metrics}")

    if save_models:
        base_model_names = list(test_base_predictions.columns)

        out_base_models = Path(out_base_models)
        out_base_models.parent.mkdir(parents=True, exist_ok=True)
        with out_base_models.open("wb") as f:
            pickle.dump(
                {
                    "base_models": final_base_models,
                    "base_model_names": base_model_names,
                    "feature_cols": feature_cols,
                    "positive_label": positive_label,
                    "xgboost_device": XGBOOST_DEVICE,
                },
                f,
            )
        print(f"Saved final stacking base models to: {out_base_models}")

        out_meta_model = Path(out_meta_model)
        out_meta_model.parent.mkdir(parents=True, exist_ok=True)
        with out_meta_model.open("wb") as f:
            pickle.dump(
                {
                    "meta_model": meta_model,
                    "base_model_names": base_model_names,
                    "threshold": threshold,
                    "best_threshold": best_threshold,
                    "best_oof_f1": best_oof_f1,
                    "positive_label": positive_label,
                },
                f,
            )
        print(f"Saved final stacking meta-model to: {out_meta_model}")

    print("\nFinal TEST metrics:")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")

    return {
        "base_models": final_base_models,
        "meta_model": meta_model,
        "oof_predictions": train_oof_output,
        "test_predictions": test_predictions,
        "test_metrics": test_metrics,
        "metrics": metrics,
        "fold_details": pd.DataFrame(fold_details),
        "feature_cols": feature_cols,
        "threshold": threshold,
        "best_threshold": best_threshold,
        "best_oof_f1": best_oof_f1,
        "out_base_models": Path(out_base_models),
        "out_meta_model": Path(out_meta_model),
    }


def train_stacking_from_split_file(split_kwargs=None, **stacking_kwargs):
    """
    Load X_train, X_test, y_train, y_test, ids_train, ids_test from
    train_test_split.py, then train the stacking model.
    """

    if split_kwargs is None:
        split_kwargs = {}

    X_train, X_test, y_train, y_test, ids_train, ids_test = load_merge_and_split(
        **split_kwargs
    )

    return train_stacking_model(
        X_train,
        X_test,
        y_train,
        y_test,
        ids_train,
        ids_test,
        **stacking_kwargs,
    )


def main():
    train_stacking_from_split_file()


if __name__ == "__main__":
    main()
