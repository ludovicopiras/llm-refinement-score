from pathlib import Path
import itertools
import joblib
import numpy as np
import pandas as pd

from scipy.stats import loguniform, randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from xgboost import XGBClassifier

from data_split import load_merge_and_split


RANDOM_STATE = 42
POSITIVE_LABEL = 1
XGBOOST_RANDOM_SEARCH_ITER = 20

OUT_PREDICTIONS = Path("data/processed/voting_predictions.csv")
OUT_OOF_PREDICTIONS = Path("data/processed/voting_oof_predictions.csv")
OUT_WEIGHTS = Path("data/processed/voting_weights.csv")
OUT_MODEL = Path("data/processed/soft_voting_ensemble.joblib")

# Metric used to choose soft-voting weights and threshold on OOF TRAIN predictions.
# Useful options:
# - "f1"
# - "f1_macro"
# - "balanced_accuracy"
# - "precision"
# - "recall"
OPTIMIZATION_METRIC = "f1_macro"


def _feature_columns(X):
    """
    Return the model-safe columns produced by data_split.py.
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
    """
    Split feat__ columns into numeric and categorical columns.
    """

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
    """
    Build a preprocessing pipeline for:
    - u1_text: TF-IDF
    - a1_text: TF-IDF
    - numeric feat__: StandardScaler
    - categorical feat__: OneHotEncoder
    """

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
    scoring="f1",
    random_state=RANDOM_STATE,
    verbose=0,
):
    """
    Build Logistic Regression GridSearchCV.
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
        "clf__penalty": ["l2"],
    }

    return GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        verbose=verbose,
        refit=True,
        n_jobs=1,
    )



def _build_svm_grid_search(
    X,
    cv,
    scoring="f1",
    random_state=RANDOM_STATE,
    verbose=0,
):
    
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
        n_jobs=1,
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
    """
    Return the default base models used by soft voting.

    To add another model later, define a builder with the same signature:

        def _build_xgboost_grid_search(X, cv, scoring, random_state, verbose):
            ...
            return GridSearchCV(...)

    Then add:
        "xgboost": _build_xgboost_grid_search
    """

    return {
        "logistic": _build_logistic_grid_search,
        "svm": _build_svm_grid_search,
        "naive_bayes": _build_naive_bayes_grid_search,
        "xgboost": _build_xgboost_randomized_search,
    }



def _make_stratified_cv(y, n_splits, random_state, name):
    """
    Create a StratifiedKFold object after checking minority-class size.
    """

    class_counts = pd.Series(y).value_counts() # number of obs for each class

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


def _weighted_average_probabilities(prob_matrix, weights):

    weights = np.asarray(weights, dtype=float)

    if np.any(weights < 0):
        raise ValueError(f"Weights must be non-negative. Found: {weights}")

    if weights.sum() <= 0:
        raise ValueError("At least one weight must be positive.")

    weights = weights / weights.sum()

    return prob_matrix @ weights # it gives a final probability for each obs


def _generate_weight_grid(n_models, step=0.1):

    values = np.arange(0.0, 1.0 + 1e-9, step)
    candidates = []

    for weights in itertools.product(values, repeat=n_models):
        weights = np.asarray(weights, dtype=float)

        if np.isclose(weights.sum(), 1.0):
            candidates.append(weights)

    if not candidates:
        raise ValueError("No weight candidates generated. Check weight step.")

    return candidates


def _score_predictions(y_true, y_pred, metric):

    if metric == "f1":
        return f1_score(y_true, y_pred, zero_division=0)

    if metric == "f1_macro":
        return f1_score(y_true, y_pred, average="macro", zero_division=0)

    if metric == "balanced_accuracy":
        return balanced_accuracy_score(y_true, y_pred)

    if metric == "precision":
        return precision_score(y_true, y_pred, zero_division=0)

    if metric == "recall":
        return recall_score(y_true, y_pred, zero_division=0)

    raise ValueError(f"Unknown optimization metric: {metric}")



def _find_best_weights_and_threshold(
    y_true,
    prob_matrix,
    model_names,
    metric=OPTIMIZATION_METRIC,
    weight_step=0.05,
    threshold_grid=None,
):
    

    if threshold_grid is None:
        threshold_grid = np.arange(0.30, 0.71, 0.01)

    n_models = prob_matrix.shape[1]

    if n_models != len(model_names):
        raise ValueError("prob_matrix columns must match model_names.")
    
    weight_grid = _generate_weight_grid(n_models=n_models, step=weight_step)

    best_score = -np.inf
    best_weights = None
    best_threshold = None

    search_details = []

    for weights in weight_grid:
        voting_proba = _weighted_average_probabilities(prob_matrix, weights)

        for threshold in threshold_grid:
            y_pred = (voting_proba >= threshold).astype(int)

            score = _score_predictions(
                y_true=y_true,
                y_pred=y_pred,
                metric=metric,
            )

            row = {
                "threshold": threshold,
                "score": score,
            }

            for model_name, weight in zip(model_names, weights):
                row[f"weight__{model_name}"] = weight

            search_details.append(row)

            if score > best_score:
                best_score = score
                best_weights = weights
                best_threshold = threshold

    return best_weights, best_threshold, best_score, pd.DataFrame(search_details)


def _compute_metrics(y_true, y_proba, threshold):
    """
    Compute final metrics and hard predictions.
    """

    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "roc_auc": np.nan,
        "pr_auc": np.nan,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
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


def train_voting_model(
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
    scoring="average_precision",
    optimization_metric=OPTIMIZATION_METRIC,
    weight_step=0.05,
    threshold_grid=None,
    base_models=None,
    save_predictions=True,
    save_model=True,
    out_predictions=OUT_PREDICTIONS,
    out_oof_predictions=OUT_OOF_PREDICTIONS,
    out_weights=OUT_WEIGHTS,
    out_model=OUT_MODEL,
):
    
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

    model_names = list(base_models.keys())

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
        f"\nSoft voting with {len(base_models)} base models, "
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

            print(f"  fold {fold_id}/{outer_splits}: fitting grid search")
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
    
    oof_matrix = oof_predictions[model_names].to_numpy()

    best_weights, best_threshold, best_oof_score, weight_search = (
        _find_best_weights_and_threshold(
            y_true=y_train,
            prob_matrix=oof_matrix,
            model_names=model_names,
            metric=optimization_metric,
            weight_step=weight_step,
            threshold_grid=threshold_grid,
        )
    )

    print("\nBest soft-voting configuration on OOF TRAIN predictions:")
    print(f"Optimization metric: {optimization_metric}")
    print(f"Best OOF score: {best_oof_score:.4f}")
    print(f"Best threshold: {best_threshold:.3f}")
    print("Best weights:")

    for model_name, weight in zip(model_names, best_weights):
        print(f"  {model_name}: {weight:.3f}")

    oof_voting_proba = _weighted_average_probabilities(
        prob_matrix=oof_matrix,
        weights=best_weights,
    )

    oof_metrics, oof_pred = _compute_metrics(
        y_true=y_train,
        y_proba=oof_voting_proba,
        threshold=best_threshold,
    )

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

        print(f"\nRefitting {model_name} on all TRAIN")
        final_grid.fit(X_train, y_train)

        print(f"Best full-train params for {model_name}:")
        print(final_grid.best_params_)
        print(f"Best full-train CV score for {model_name}: {final_grid.best_score_:.4f}")

        final_base_models[model_name] = final_grid

        test_base_predictions[model_name] = _positive_proba(
            final_grid,
            X_test,
            positive_label=positive_label,
        )

    test_matrix = test_base_predictions[model_names].to_numpy()

    test_voting_proba = _weighted_average_probabilities(
        prob_matrix=test_matrix,
        weights=best_weights,
    )

    test_metrics, test_pred = _compute_metrics(
        y_true=y_test,
        y_proba=test_voting_proba,
        threshold=best_threshold,
    )

    train_oof_output = pd.DataFrame(
        {
            "conversation_id": ids_train.values,
            "true_label": y_train.values,
            "pred_label": oof_pred,
            "voting_probability": oof_voting_proba,
            "threshold": best_threshold,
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
            "pred_label": test_pred,
            "voting_probability": test_voting_proba,
            "threshold": best_threshold,
        }
    )

    test_predictions = pd.concat(
        [test_predictions, test_base_predictions.add_prefix("base__")],
        axis=1,
    )

    for model_name, weight in zip(model_names, best_weights):
        test_predictions[f"weight__{model_name}"] = weight
        train_oof_output[f"weight__{model_name}"] = weight

    test_predictions = test_predictions.sort_values(
        "voting_probability",
        ascending=False,
    )

    weights_output = pd.DataFrame(
        {
            "model": model_names,
            "weight": best_weights,
            "threshold": best_threshold,
            "optimization_metric": optimization_metric,
            "best_oof_score": best_oof_score,
        }
    )

    model_bundle = {
    "base_models": final_base_models,
    "model_names": model_names,
    "weights": np.asarray(best_weights, dtype=float),
    "threshold": float(best_threshold),
    "positive_label": positive_label,
    "feature_cols": feature_cols,
    "scoring": scoring,
    "optimization_metric": optimization_metric,
    "best_oof_score": float(best_oof_score),
    "oof_metrics": oof_metrics,
    "test_metrics": test_metrics,
    "best_params": {
        model_name: model.best_params_
        for model_name, model in final_base_models.items()
    },}


    if save_predictions:
        out_predictions = Path(out_predictions)
        out_oof_predictions = Path(out_oof_predictions)
        out_weights = Path(out_weights)

        out_predictions.parent.mkdir(parents=True, exist_ok=True)
        out_oof_predictions.parent.mkdir(parents=True, exist_ok=True)
        out_weights.parent.mkdir(parents=True, exist_ok=True)

        test_predictions.to_csv(out_predictions, index=False, encoding="utf-8-sig")
        train_oof_output.to_csv(out_oof_predictions, index=False, encoding="utf-8-sig")
        weights_output.to_csv(out_weights, index=False, encoding="utf-8-sig")

        print(f"\nSaved voting TEST predictions to: {out_predictions}")
        print(f"Saved voting OOF TRAIN predictions to: {out_oof_predictions}")
        print(f"Saved voting weights to: {out_weights}")

    if save_model:
        out_model = Path(out_model)
        out_model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model_bundle, out_model)
        print(f"Saved fitted soft-voting model to: {out_model}")

    print("\nOOF TRAIN metrics:")
    for metric_name, metric_value in oof_metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")

    print("\nFinal TEST metrics:")
    for metric_name, metric_value in test_metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")

    print("\nFinal TEST classification report:")
    print(classification_report(y_test, test_pred, digits=4))

    print("Final TEST confusion matrix:")
    print(confusion_matrix(y_test, test_pred))

    return {

        "base_models": final_base_models,
        "oof_predictions": train_oof_output,
        "test_predictions": test_predictions,
        "weights": weights_output,
        "weight_search": weight_search,
        "oof_metrics": oof_metrics,
        "test_metrics": test_metrics,
        "fold_details": pd.DataFrame(fold_details),
        "feature_cols": feature_cols,
        "threshold": best_threshold,
        "model_bundle": model_bundle,
        "model_path": Path(out_model) if save_model else None,
    }


def load_saved_voting_model(model_path=OUT_MODEL):
    """
    Load a fitted soft-voting ensemble saved with joblib.
    """

    return joblib.load(model_path)


def predict_with_saved_voting_model(model_bundle, X_new, return_base_probabilities=True):
    """
    Predict refinement probabilities and binary labels with a saved soft-voting ensemble.

    X_new must contain the same raw feature columns used during training,
    especially u1_text, a1_text, and the feat__ columns saved in feature_cols.
    """

    feature_cols = model_bundle["feature_cols"]
    missing_cols = [c for c in feature_cols if c not in X_new.columns]

    if missing_cols:
        raise ValueError(f"X_new is missing required columns: {missing_cols}")

    X_new = X_new[feature_cols].copy()

    model_names = model_bundle["model_names"]
    base_models = model_bundle["base_models"]
    weights = model_bundle["weights"]
    threshold = model_bundle["threshold"]
    positive_label = model_bundle.get("positive_label", POSITIVE_LABEL)

    base_probabilities = pd.DataFrame(index=X_new.index)

    for model_name in model_names:
        base_probabilities[model_name] = _positive_proba(
            base_models[model_name],
            X_new,
            positive_label=positive_label,
        )

    voting_probability = _weighted_average_probabilities(
        prob_matrix=base_probabilities[model_names].to_numpy(),
        weights=weights,
    )

    output = pd.DataFrame(
        {
            "voting_probability": voting_probability,
            "pred_label": (voting_probability >= threshold).astype(int),
            "threshold": threshold,
        },
        index=X_new.index,
    )

    if return_base_probabilities:
        output = pd.concat(
            [output, base_probabilities.add_prefix("base__")],
            axis=1,
        )

    return output


def train_voting_from_split_file(split_kwargs=None, **voting_kwargs):
    """
    Load X_train, X_test, y_train, y_test, ids_train, ids_test from
    data_split.py, then train the soft voting model.
    """

    if split_kwargs is None:
        split_kwargs = {}

    X_train, X_test, y_train, y_test, ids_train, ids_test = load_merge_and_split(
        **split_kwargs
    )

    return train_voting_model(
        X_train,
        X_test,
        y_train,
        y_test,
        ids_train,
        ids_test,
        **voting_kwargs,
    )

def main():
    train_voting_from_split_file()


if __name__ == "__main__":
    main()