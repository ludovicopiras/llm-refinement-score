"""
Extract top positive and negative features from the fitted stacking models.

Run from the project root:
    python src/model_interpretability_report.py

The script reads the fitted models saved by src/stacking.py and writes a CSV
with the top features for:
    - meta-model coefficients;
    - Logistic Regression coefficients;
    - calibrated Linear SVM coefficients;
    - XGBoost SHAP contributions;
    - Naive Bayes log-probability ratios.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

DEFAULT_BASE_MODELS_PATH = Path("data/processed/stacking_base_models.pkl")
DEFAULT_META_MODEL_PATH = Path("data/processed/stacking_meta_model.pkl")
DEFAULT_XGBOOST_DATA_PATH = Path("data/processed/dataset_full.parquet")
DEFAULT_OUT_PATH = Path("data/processed/model_interpretability_top_features.csv")
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file format: {path.suffix}")


def load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def best_estimator(model):
    return getattr(model, "best_estimator_", model)


def require_pipeline(model, model_name: str):
    from sklearn.pipeline import Pipeline

    estimator = best_estimator(model)
    if not isinstance(estimator, Pipeline):
        raise TypeError(f"{model_name} best estimator is not a sklearn Pipeline.")
    return estimator


def pipeline_step(pipeline, names: tuple[str, ...]):
    for name in names:
        if name in pipeline.named_steps:
            return pipeline.named_steps[name]
    raise KeyError(
        f"None of the expected steps {names} found. "
        f"Available steps: {list(pipeline.named_steps)}"
    )


def get_preprocessor(pipeline: Pipeline):
    return pipeline_step(pipeline, ("preprocess", "preprocessor"))


def get_classifier(pipeline: Pipeline):
    return pipeline_step(pipeline, ("clf", "classifier"))


def get_feature_names(pipeline) -> np.ndarray:
    preprocessor = get_preprocessor(pipeline)
    return np.asarray(preprocessor.get_feature_names_out(), dtype=str)


def orient_binary_scores(
    scores: np.ndarray,
    classes,
    positive_label=POSITIVE_LABEL,
) -> np.ndarray:
    classes = list(classes)
    if len(classes) != 2:
        raise ValueError(f"Expected binary classes, found {classes}.")
    if classes[1] == positive_label:
        return scores
    if classes[0] == positive_label:
        return -scores
    raise ValueError(f"Positive label {positive_label!r} not found in {classes}.")


def top_signed_rows(
    model: str,
    features: np.ndarray,
    scores: np.ndarray,
    metric: str,
    top_n: int,
) -> list[dict]:
    frame = pd.DataFrame({"feature": features, "score": scores})
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["score"])

    positive = frame[frame["score"] > 0].nlargest(top_n, "score")
    negative = frame[frame["score"] < 0].nsmallest(top_n, "score")

    rows = []
    for direction, subset in [("positive", positive), ("negative", negative)]:
        for rank, (_, row) in enumerate(subset.iterrows(), start=1):
            rows.append(
                {
                    "model": model,
                    "direction": direction,
                    "rank": rank,
                    "feature": row["feature"],
                    "score": float(row["score"]),
                    "metric": metric,
                }
            )
    return rows


def logistic_rows(grid, top_n: int, positive_label=POSITIVE_LABEL) -> list[dict]:
    pipeline = require_pipeline(grid, "logistic")
    features = get_feature_names(pipeline)
    clf = get_classifier(pipeline)
    scores = orient_binary_scores(clf.coef_[0], clf.classes_, positive_label)
    return top_signed_rows(
        "logistic_regression",
        features,
        scores,
        "coefficient",
        top_n,
    )


def calibrated_svm_estimators(calibrated_clf):
    calibrated_classifiers = getattr(calibrated_clf, "calibrated_classifiers_", None)
    if calibrated_classifiers:
        estimators = []
        for calibrated_classifier in calibrated_classifiers:
            estimator = getattr(calibrated_classifier, "estimator", None)
            if estimator is None:
                estimator = getattr(calibrated_classifier, "base_estimator", None)
            if estimator is not None:
                estimators.append(estimator)
        if estimators:
            return estimators

    estimator = getattr(calibrated_clf, "estimator_", None)
    if estimator is not None:
        return [estimator]

    raise ValueError("Could not recover fitted LinearSVC estimators from SVM model.")


def svm_rows(grid, top_n: int, positive_label=POSITIVE_LABEL) -> list[dict]:
    pipeline = require_pipeline(grid, "svm")
    features = get_feature_names(pipeline)
    calibrated_clf = get_classifier(pipeline)
    estimators = calibrated_svm_estimators(calibrated_clf)

    coefs = []
    for estimator in estimators:
        coef = estimator.coef_[0]
        classes = getattr(estimator, "classes_", calibrated_clf.classes_)
        coefs.append(orient_binary_scores(coef, classes, positive_label))

    scores = np.vstack(coefs).mean(axis=0)
    return top_signed_rows(
        "svm",
        features,
        scores,
        "mean_linear_svc_coefficient",
        top_n,
    )


def naive_bayes_rows(grid, top_n: int, positive_label=POSITIVE_LABEL) -> list[dict]:
    pipeline = require_pipeline(grid, "naive_bayes")
    features = get_feature_names(pipeline)
    clf = get_classifier(pipeline)
    classes = list(clf.classes_)
    positive_idx = classes.index(positive_label)
    negative_idx = 1 - positive_idx
    scores = clf.feature_log_prob_[positive_idx] - clf.feature_log_prob_[negative_idx]
    return top_signed_rows(
        "naive_bayes",
        features,
        scores,
        "log_probability_ratio",
        top_n,
    )


def meta_model_rows(
    meta_bundle: dict,
    top_n: int,
    positive_label=POSITIVE_LABEL,
) -> list[dict]:
    meta_model = meta_bundle["meta_model"]
    features = np.asarray(meta_bundle["base_model_names"], dtype=str)
    scores = orient_binary_scores(meta_model.coef_[0], meta_model.classes_, positive_label)
    return top_signed_rows(
        "stacking_meta_model",
        features,
        scores,
        "coefficient",
        top_n,
    )


def prepare_xgboost_data(
    data_path: Path,
    feature_cols: list[str],
    sample_size: int | None,
    random_state: int,
) -> pd.DataFrame:
    data = read_table(data_path)
    missing = [column for column in feature_cols if column not in data.columns]
    if missing:
        raise ValueError(f"Missing XGBoost data columns in {data_path}: {missing}")

    X = data[feature_cols].copy()
    for text_col in ["u1_text", "a1_text"]:
        if text_col in X.columns:
            X[text_col] = X[text_col].fillna("")

    if sample_size is not None and sample_size > 0 and len(X) > sample_size:
        X = X.sample(n=sample_size, random_state=random_state)

    return X


def xgboost_rows(
    grid,
    xgboost_data_path: Path,
    feature_cols: list[str],
    top_n: int,
    sample_size: int | None,
    chunk_size: int,
    random_state: int,
    xgboost_device: str | None,
) -> list[dict]:
    import xgboost as xgb

    pipeline = require_pipeline(grid, "xgboost")
    features = get_feature_names(pipeline)
    preprocessor = get_preprocessor(pipeline)
    clf = get_classifier(pipeline)
    booster = clf.get_booster()

    if xgboost_device:
        booster.set_param({"device": xgboost_device})

    X_raw = prepare_xgboost_data(
        xgboost_data_path,
        feature_cols,
        sample_size,
        random_state,
    )
    X_transformed = preprocessor.transform(X_raw)

    n_features = X_transformed.shape[1]
    positive_sum = np.zeros(n_features, dtype=float)
    positive_count = np.zeros(n_features, dtype=float)
    negative_sum = np.zeros(n_features, dtype=float)
    negative_count = np.zeros(n_features, dtype=float)

    for start in range(0, X_transformed.shape[0], chunk_size):
        stop = min(start + chunk_size, X_transformed.shape[0])
        chunk = X_transformed[start:stop]
        shap_values = booster.predict(xgb.DMatrix(chunk), pred_contribs=True)
        shap_values = shap_values[:, :-1]

        positive_mask = shap_values > 0
        negative_mask = shap_values < 0

        positive_sum += np.where(positive_mask, shap_values, 0.0).sum(axis=0)
        positive_count += positive_mask.sum(axis=0)
        negative_sum += np.where(negative_mask, shap_values, 0.0).sum(axis=0)
        negative_count += negative_mask.sum(axis=0)

    positive_scores = np.divide(
        positive_sum,
        positive_count,
        out=np.full_like(positive_sum, np.nan),
        where=positive_count > 0,
    )
    negative_scores = np.divide(
        negative_sum,
        negative_count,
        out=np.full_like(negative_sum, np.nan),
        where=negative_count > 0,
    )

    rows = []
    rows.extend(
        top_signed_rows(
            "xgboost",
            features,
            positive_scores,
            "mean_positive_shap",
            top_n,
        )
    )
    rows.extend(
        top_signed_rows(
            "xgboost",
            features,
            negative_scores,
            "mean_negative_shap",
            top_n,
        )
    )

    return rows


def print_report(rows: list[dict]) -> None:
    if not rows:
        print("No interpretability rows produced.")
        return

    report = pd.DataFrame(rows)
    for model in report["model"].drop_duplicates():
        print(f"\n{model}")
        model_rows = report[report["model"] == model]
        for direction in ["positive", "negative"]:
            subset = model_rows[model_rows["direction"] == direction]
            if subset.empty:
                continue
            print(f"  {direction}")
            for _, row in subset.sort_values(["direction", "rank"]).iterrows():
                print(f"    {int(row['rank'])}. {row['feature']} ({row['score']:.6g})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an interpretability report for fitted stacking models."
    )
    parser.add_argument("--base-models", type=Path, default=DEFAULT_BASE_MODELS_PATH)
    parser.add_argument("--meta-model", type=Path, default=DEFAULT_META_MODEL_PATH)
    parser.add_argument("--xgboost-data", type=Path, default=DEFAULT_XGBOOST_DATA_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument(
        "--xgboost-sample-size",
        type=int,
        default=0,
        help="Rows to sample for XGBoost SHAP. Use 0 for all rows.",
    )
    parser.add_argument("--xgboost-chunk-size", type=int, default=128)
    parser.add_argument("--xgboost-device", default="cpu")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    base_bundle = load_pickle(args.base_models)
    meta_bundle = load_pickle(args.meta_model)
    base_models = base_bundle["base_models"]
    feature_cols = base_bundle["feature_cols"]
    positive_label = base_bundle.get("positive_label", POSITIVE_LABEL)

    rows = []
    rows.extend(meta_model_rows(meta_bundle, args.top_n, positive_label))
    rows.extend(logistic_rows(base_models["logistic"], args.top_n, positive_label))
    rows.extend(svm_rows(base_models["svm"], args.top_n, positive_label))
    rows.extend(naive_bayes_rows(base_models["naive_bayes"], args.top_n, positive_label))
    rows.extend(
        xgboost_rows(
            base_models["xgboost"],
            args.xgboost_data,
            feature_cols,
            args.top_n,
            sample_size=(
                None if args.xgboost_sample_size == 0 else args.xgboost_sample_size
            ),
            chunk_size=args.xgboost_chunk_size,
            random_state=args.random_state,
            xgboost_device=args.xgboost_device,
        )
    )

    output = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out, index=False, encoding="utf-8-sig")

    print_report(rows)
    print(f"\nSaved report to: {args.out}")


if __name__ == "__main__":
    main()
