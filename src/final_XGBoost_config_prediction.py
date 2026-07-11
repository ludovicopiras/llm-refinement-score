"""
Evaluate the final XGBoost configuration selected during stacking.

The script loads the XGBoost best estimator saved by stacking.py, uses that
fixed configuration to create out-of-fold TRAIN probabilities, selects the
best F1 threshold on those OOF probabilities, refits on the full TRAIN split,
and evaluates once on TEST.
"""

from pathlib import Path
import argparse
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix

from data_split import load_merge_and_split
from stacking import (
    POSITIVE_LABEL,
    RANDOM_STATE,
    _compute_metrics,
    _find_best_f1_threshold,
    _make_stratified_cv,
    _normalize_split,
    _positive_proba,
)
from stacking_on_our_labels import (
    LABEL_COLUMN as OUR_LABEL_COLUMN,
    OUR_LABELS_PATH,
    complete_labels_with_dataset_universe,
)


DATA_PATH = Path("data/processed/dataset_full.parquet")
LABELS_PATH = Path("data/processed/llm_labels.parquet")
STACKING_BASE_MODELS_PATH = Path("data/processed/stacking_base_models.pkl")

OUT_OOF_PREDICTIONS = Path("data/processed/final_xgboost_config_oof_predictions.csv")
OUT_BEST_PARAMS = Path("data/processed/final_xgboost_config_best_params.json")
OUT_STACKING_PREDICTIONS = Path(
    "data/processed/final_xgboost_config_stacking_predictions.csv"
)
OUT_STACKING_METRICS = Path(
    "data/processed/final_xgboost_config_stacking_test_metrics.csv"
)
OUT_OUR_LABELS_PREDICTIONS = Path(
    "data/processed/final_xgboost_config_our_labels_predictions.csv"
)
OUT_OUR_LABELS_METRICS = Path(
    "data/processed/final_xgboost_config_our_labels_test_metrics.csv"
)

TEST_SIZE = 0.20
CV_SPLITS = 5
MODEL_NAME = "xgboost"
TEST_SET_STACKING = "stacking"
TEST_SET_OUR_LABELS = "our_labels"
TEST_SET_BOTH = "both"


def _load_saved_xgboost_search(path=STACKING_BASE_MODELS_PATH):
    """
    Return the fitted hyperparameter search object saved by stacking.py.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Saved stacking base models not found: {path}. "
            "Run src/stacking.py first."
        )

    with path.open("rb") as f:
        saved = pickle.load(f)

    base_models = saved.get("base_models", {})

    if MODEL_NAME not in base_models:
        raise KeyError(
            f"Model {MODEL_NAME!r} not found in {path}. "
            f"Available models: {sorted(base_models)}"
        )

    search = base_models[MODEL_NAME]

    if not hasattr(search, "best_estimator_"):
        raise ValueError(
            f"The saved {MODEL_NAME!r} object does not expose best_estimator_."
        )

    return search


def _save_best_params(search, out_path=OUT_BEST_PARAMS):
    """
    Save the best fixed configuration used by this final evaluation script.
    """

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": MODEL_NAME,
        "best_score": float(search.best_score_),
        "best_params": search.best_params_,
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    return payload


def _oof_probabilities(model, X_train, y_train, cv_splits=CV_SPLITS):
    """
    Fit the fixed XGBoost configuration on each TRAIN fold and return OOF
    positive-class probabilities.
    """

    cv = _make_stratified_cv(
        y_train,
        cv_splits,
        RANDOM_STATE,
        "XGBoost threshold CV",
    )
    oof_probability = np.zeros(len(X_train), dtype=float)

    for fold_id, (fit_idx, holdout_idx) in enumerate(cv.split(X_train, y_train), start=1):
        print(f"Fold {fold_id}/{cv_splits}: fitting fixed XGBoost configuration")

        fold_model = clone(model)
        fold_model.fit(
            X_train.iloc[fit_idx],
            y_train.iloc[fit_idx],
        )

        oof_probability[holdout_idx] = _positive_proba(
            fold_model,
            X_train.iloc[holdout_idx],
            positive_label=POSITIVE_LABEL,
        )

    return oof_probability


def _metrics_table(y_true, y_probability, threshold, split):
    """
    Compute the same metrics as stacking.py and append confusion-matrix counts.
    """

    metrics, y_pred = _compute_metrics(y_true, y_probability, threshold)
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return (
        pd.DataFrame(
            [
                {
                    "split": split,
                    "threshold": threshold,
                    **metrics,
                    "TN": int(tn),
                    "FP": int(fp),
                    "FN": int(fn),
                    "TP": int(tp),
                }
            ]
        ),
        y_pred,
    )


def _validate_stacking_test_ids(ids_test, stacking_predictions_path):
    """
    Check that the local split matches the TEST conversation_ids saved by stacking.py.
    """

    stacking_predictions_path = Path(stacking_predictions_path)

    if not stacking_predictions_path.exists():
        raise FileNotFoundError(
            f"Stacking predictions not found: {stacking_predictions_path}. "
            "Run src/stacking.py first."
        )

    stacking_predictions = pd.read_csv(
        stacking_predictions_path,
        encoding="utf-8-sig",
        usecols=["conversation_id"],
    )

    expected_ids = set(stacking_predictions["conversation_id"])
    actual_ids = set(pd.Series(ids_test))

    missing_ids = sorted(expected_ids - actual_ids)
    extra_ids = sorted(actual_ids - expected_ids)

    if missing_ids or extra_ids:
        raise ValueError(
            "The split produced by load_merge_and_split does not match "
            "stacking_predictions.csv. "
            f"Missing from current split: {len(missing_ids)}. "
            f"Extra in current split: {len(extra_ids)}. "
            f"Missing examples: {missing_ids[:5]}. "
            f"Extra examples: {extra_ids[:5]}."
        )


def _our_labels_for_test_ids(ids_test, labels_path, dataset_path, label_column):
    """
    Return y_test aligned to ids_test using the completed our-labels universe.
    """

    completed_labels = complete_labels_with_dataset_universe(
        labels_path=labels_path,
        dataset_path=dataset_path,
        label_column=label_column,
    )
    labels_by_id = completed_labels.set_index("conversation_id")["true_label"]
    ids_test = pd.Series(ids_test).reset_index(drop=True)
    y_test = ids_test.map(labels_by_id)

    if y_test.isna().any():
        missing_ids = ids_test[y_test.isna()].head(10).tolist()
        raise ValueError(
            "Some TEST conversation_ids are missing after completing our labels. "
            f"Examples: {missing_ids}"
        )

    return y_test.astype(int)


def _selected_test_sets(
    selected_test_set,
    y_test,
    ids_test,
    labels_path,
    dataset_path,
    label_column,
):
    """
    Build labelled TEST variants requested by the CLI.
    """

    selected = (
        [TEST_SET_STACKING, TEST_SET_OUR_LABELS]
        if selected_test_set == TEST_SET_BOTH
        else [selected_test_set]
    )
    test_sets = {}

    if TEST_SET_STACKING in selected:
        test_sets[TEST_SET_STACKING] = {
            "label_source": "stacking",
            "y_true": pd.Series(y_test).astype(int).reset_index(drop=True),
            "predictions_path": OUT_STACKING_PREDICTIONS,
            "metrics_path": OUT_STACKING_METRICS,
        }

    if TEST_SET_OUR_LABELS in selected:
        test_sets[TEST_SET_OUR_LABELS] = {
            "label_source": "our_labels",
            "y_true": _our_labels_for_test_ids(
                ids_test=ids_test,
                labels_path=labels_path,
                dataset_path=dataset_path,
                label_column=label_column,
            ),
            "predictions_path": OUT_OUR_LABELS_PREDICTIONS,
            "metrics_path": OUT_OUR_LABELS_METRICS,
        }

    return test_sets


def _save_test_evaluation(
    test_set_name,
    label_source,
    ids_test,
    y_true,
    test_probability,
    best_threshold,
    best_oof_f1,
    predictions_path,
    metrics_path,
):
    """
    Save predictions and metrics for one TEST label source.
    """

    metrics, y_pred = _metrics_table(
        y_true,
        test_probability,
        best_threshold,
        split=f"test_{test_set_name}",
    )
    metrics["label_source"] = label_source
    metrics["best_oof_f1"] = best_oof_f1

    predictions = pd.DataFrame(
        {
            "conversation_id": pd.Series(ids_test).values,
            "label_source": label_source,
            "true_label": pd.Series(y_true).astype(int).values,
            "pred_label": y_pred,
            "xgboost_probability": test_probability,
            "threshold": best_threshold,
        }
    ).sort_values(
        "xgboost_probability",
        ascending=False,
    )

    predictions_path = Path(predictions_path)
    metrics_path = Path(metrics_path)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig",
    )
    metrics.to_csv(
        metrics_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\nFinal TEST metrics ({test_set_name}):")
    print(metrics.round(4).to_string(index=False))
    print(f"Saved TEST predictions to: {predictions_path}")
    print(f"Saved TEST metrics to: {metrics_path}")

    return predictions, metrics


def evaluate_final_xgboost_config(
    X_train,
    X_test,
    y_train,
    y_test,
    ids_train,
    ids_test,
    cv_splits=CV_SPLITS,
    saved_models_path=STACKING_BASE_MODELS_PATH,
    test_set=TEST_SET_STACKING,
    our_labels_path=OUR_LABELS_PATH,
    our_labels_column=OUR_LABEL_COLUMN,
    dataset_path=DATA_PATH,
    stacking_predictions_path=Path("data/processed/stacking_predictions.csv"),
):
    """
    Select a threshold on TRAIN OOF predictions and evaluate the saved XGBoost
    configuration on TEST.
    """

    (
        X_train,
        X_test,
        y_train,
        y_test,
        ids_train,
        ids_test,
        _feature_cols,
    ) = _normalize_split(X_train, X_test, y_train, y_test, ids_train, ids_test)
    _validate_stacking_test_ids(ids_test, stacking_predictions_path)

    search = _load_saved_xgboost_search(saved_models_path)
    best_params_payload = _save_best_params(search)
    final_model = clone(search.best_estimator_)

    print("\nLoaded XGBoost configuration from stacking:")
    print(json.dumps(best_params_payload["best_params"], indent=2, default=str))
    print(f"Saved best params to: {OUT_BEST_PARAMS}")

    print("\nGenerating TRAIN out-of-fold probabilities")
    oof_probability = _oof_probabilities(
        final_model,
        X_train,
        y_train,
        cv_splits=cv_splits,
    )

    best_threshold, best_oof_f1 = _find_best_f1_threshold(
        y_train,
        oof_probability,
    )

    print(f"\nBest TRAIN OOF threshold: {best_threshold:.3f}")
    print(f"Best TRAIN OOF F1: {best_oof_f1:.4f}")

    print("\nRefitting fixed XGBoost configuration on the full TRAIN split")
    final_model.fit(X_train, y_train)

    test_probability = _positive_proba(
        final_model,
        X_test,
        positive_label=POSITIVE_LABEL,
    )

    train_oof_predictions = pd.DataFrame(
        {
            "conversation_id": ids_train.values,
            "true_label": y_train.values,
            "oof__xgboost_probability": oof_probability,
            "oof__xgboost_pred_label": (oof_probability >= best_threshold).astype(int),
        }
    )

    test_sets = _selected_test_sets(
        selected_test_set=test_set,
        y_test=y_test,
        ids_test=ids_test,
        labels_path=our_labels_path,
        dataset_path=dataset_path,
        label_column=our_labels_column,
    )
    test_outputs = {}

    OUT_OOF_PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    train_oof_predictions.to_csv(
        OUT_OOF_PREDICTIONS,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\nSaved TRAIN OOF predictions to: {OUT_OOF_PREDICTIONS}")

    for test_set_name, config in test_sets.items():
        predictions, metrics = _save_test_evaluation(
            test_set_name=test_set_name,
            label_source=config["label_source"],
            ids_test=ids_test,
            y_true=config["y_true"],
            test_probability=test_probability,
            best_threshold=best_threshold,
            best_oof_f1=best_oof_f1,
            predictions_path=config["predictions_path"],
            metrics_path=config["metrics_path"],
        )
        test_outputs[test_set_name] = {
            "predictions": predictions,
            "metrics": metrics,
        }

    return {
        "model": final_model,
        "best_params": best_params_payload["best_params"],
        "best_threshold": best_threshold,
        "best_oof_f1": best_oof_f1,
        "oof_predictions": train_oof_predictions,
        "test_outputs": test_outputs,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the final XGBoost configuration on either the original "
            "stacking TEST labels, our completed labels, or both."
        )
    )
    parser.add_argument(
        "--test-set",
        choices=[TEST_SET_STACKING, TEST_SET_OUR_LABELS, TEST_SET_BOTH],
        default=TEST_SET_STACKING,
        help="Which TEST labels to use for evaluation.",
    )
    parser.add_argument(
        "--our-labels-path",
        default=OUR_LABELS_PATH,
        type=Path,
        help="Partial labels file used when --test-set is our_labels or both.",
    )
    parser.add_argument(
        "--our-labels-column",
        default=OUR_LABEL_COLUMN,
        help="Label column in the our-labels file.",
    )
    parser.add_argument(
        "--dataset-path",
        default=DATA_PATH,
        type=Path,
        help="Dataset used by stacking.py; used to fill missing our-labels as 0.",
    )
    parser.add_argument(
        "--stacking-predictions-path",
        default=Path("data/processed/stacking_predictions.csv"),
        type=Path,
        help="Predictions saved by src/stacking.py; used to verify TEST IDs.",
    )
    parser.add_argument(
        "--cv-splits",
        default=CV_SPLITS,
        type=int,
        help="Number of CV folds used to select the threshold on TRAIN.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    X_train, X_test, y_train, y_test, ids_train, ids_test = load_merge_and_split(
        data_path=DATA_PATH,
        labels_path=LABELS_PATH,
        label_col="llm_label",
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    evaluate_final_xgboost_config(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        ids_train=ids_train,
        ids_test=ids_test,
        cv_splits=args.cv_splits,
        test_set=args.test_set,
        our_labels_path=args.our_labels_path,
        our_labels_column=args.our_labels_column,
        dataset_path=args.dataset_path,
        stacking_predictions_path=args.stacking_predictions_path,
    )


if __name__ == "__main__":
    main()
