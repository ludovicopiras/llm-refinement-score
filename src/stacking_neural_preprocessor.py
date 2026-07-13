"""
Stacking classifier with frozen multilingual BERT text embeddings.

This mirrors stacking.py, but replaces TF-IDF text features with dense
features produced once by bert-base-multilingual-cased. BERT is used only as a
frozen preprocessor: no fine-tuning happens in this workflow.
"""

from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import torch
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from transformers import AutoModel, AutoTokenizer
from xgboost import XGBClassifier

from data_split import load_merge_and_split
from stacking import (
    POSITIVE_LABEL,
    RANDOM_STATE,
    _compute_metrics,
    _find_best_f1_threshold,
    _make_stratified_cv,
    _meta_model_oof_proba,
    _positive_proba,
)


BERT_MODEL_NAME = "bert-base-multilingual-cased"
BERT_MAX_LENGTH = 512
BERT_BATCH_SIZE = 16
BERT_FEATURE_CACHE = Path("data/processed/bert_mbert_u1_a1_features.npz")

OUT_PREDICTIONS = Path("data/processed/stacking_bert_predictions.csv")
OUT_OOF_PREDICTIONS = Path("data/processed/stacking_bert_oof_predictions.csv")
OUT_METRICS = Path("data/processed/stacking_bert_test_metrics.csv")
OUT_BASE_MODELS = Path("data/processed/stacking_bert_base_models.pkl")
OUT_META_MODEL = Path("data/processed/stacking_bert_meta_model.pkl")

XGBOOST_RANDOM_SEARCH_ITER = 50
XGBOOST_DEVICE = "cuda"


def _feature_columns(X):
    required = ["u1_text", "a1_text"]
    missing = [column for column in required if column not in X.columns]

    if missing:
        raise ValueError(f"Missing required text columns: {missing}")

    forbidden = [
        column
        for column in X.columns
        if column.startswith("meta__")
        or column in ["u2_text", "has_u2", "conversation_id"]
    ]

    if forbidden:
        raise ValueError(f"Leakage columns found in X: {forbidden}")

    return required + [
        column
        for column in X.columns
        if column.startswith("feat__")
    ]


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
    test_missing = [column for column in train_cols if column not in X_test.columns]

    if test_missing:
        raise ValueError(f"X_test is missing columns present in X_train: {test_missing}")

    return (
        X_train[train_cols].copy(),
        X_test[train_cols].copy(),
        y_train,
        y_test,
        ids_train,
        ids_test,
        train_cols,
    )


def _head_tail_token_ids(text, tokenizer, max_length=BERT_MAX_LENGTH):
    token_ids = tokenizer.encode(
        "" if pd.isna(text) else str(text),
        add_special_tokens=False,
        truncation=False,
    )
    cls_token_id = tokenizer.cls_token_id
    sep_token_id = tokenizer.sep_token_id

    if cls_token_id is None:
        cls_token_id = tokenizer.convert_tokens_to_ids("[CLS]")

    if sep_token_id is None:
        sep_token_id = tokenizer.convert_tokens_to_ids("[SEP]")

    if cls_token_id is None or sep_token_id is None:
        raise ValueError("The tokenizer must expose [CLS] and [SEP] token ids.")

    max_content_length = max_length - 2

    if len(token_ids) > max_content_length:
        head_length = max_content_length // 2
        tail_length = max_content_length - head_length
        token_ids = token_ids[:head_length] + token_ids[-tail_length:]

    return [cls_token_id] + token_ids + [sep_token_id]


def _encode_head_tail_batch(texts, tokenizer, device, max_length=BERT_MAX_LENGTH):
    input_ids = [
        _head_tail_token_ids(text, tokenizer, max_length=max_length)
        for text in texts
    ]
    max_batch_length = max(len(ids) for ids in input_ids)
    pad_token_id = tokenizer.pad_token_id

    padded_input_ids = []
    attention_masks = []

    for ids in input_ids:
        pad_length = max_batch_length - len(ids)
        padded_input_ids.append(ids + [pad_token_id] * pad_length)
        attention_masks.append([1] * len(ids) + [0] * pad_length)

    return {
        "input_ids": torch.tensor(padded_input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(
            attention_masks,
            dtype=torch.long,
            device=device,
        ),
    }


def _bert_mean_pool_embeddings(
    texts,
    tokenizer,
    model,
    device,
    batch_size=BERT_BATCH_SIZE,
    max_length=BERT_MAX_LENGTH,
):
    embeddings = []

    model.eval()

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]
        encoded = _encode_head_tail_batch(
            batch_texts,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
        )

        with torch.no_grad():
            outputs = model(**encoded)
            hidden = outputs.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1)

            embedding = (
                (hidden * mask).sum(dim=1)
                / mask.sum(dim=1).clamp(min=1)
            )
            embedding = torch.nn.functional.normalize(
                embedding,
                p=2,
                dim=1,
            )

        embeddings.append(embedding.cpu().numpy().astype(np.float32))
        print(
            f"  embedded {min(start + batch_size, len(texts))}/{len(texts)} texts",
            end="\r",
        )

    print()

    return np.vstack(embeddings)


def _build_bert_features(e_u1, e_a1):
    cosine_similarity = np.sum(
        e_u1 * e_a1,
        axis=1,
        keepdims=True,
    )

    return np.hstack(
        [
            e_u1,
            e_a1,
            np.abs(e_u1 - e_a1),
            e_u1 * e_a1,
            cosine_similarity,
        ]
    ).astype(np.float32)


def _load_feature_cache(cache_path):
    cache_path = Path(cache_path)

    if not cache_path.exists():
        return None

    cache = np.load(cache_path, allow_pickle=True)

    return {
        "conversation_id": cache["conversation_id"].astype(str),
        "bert_features": cache["bert_features"].astype(np.float32),
        "model_name": str(cache["model_name"].item()),
    }


def _save_feature_cache(cache_path, ids, bert_features, model_name):
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        cache_path,
        conversation_id=np.asarray(ids, dtype=str),
        bert_features=bert_features.astype(np.float32),
        model_name=np.asarray(model_name),
    )

    print(f"Saved BERT feature cache to: {cache_path}")


def _get_cached_bert_features(
    X_all,
    ids_all,
    cache_path=BERT_FEATURE_CACHE,
    model_name=BERT_MODEL_NAME,
    batch_size=BERT_BATCH_SIZE,
):
    ids_all = pd.Series(ids_all).astype(str).reset_index(drop=True)
    cache = _load_feature_cache(cache_path)

    if cache is not None and cache["model_name"] == model_name:
        cache_index = {
            conversation_id: position
            for position, conversation_id in enumerate(cache["conversation_id"])
        }
        missing_ids = [
            conversation_id
            for conversation_id in ids_all
            if conversation_id not in cache_index
        ]

        if not missing_ids:
            print(f"Loaded BERT feature cache from: {cache_path}")
            positions = [cache_index[conversation_id] for conversation_id in ids_all]
            return cache["bert_features"][positions]

        print(
            f"BERT cache is missing {len(missing_ids)} requested IDs; "
            "recomputing the requested feature matrix."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Computing frozen BERT embeddings with {model_name} on {device}.")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)

    print("\nEmbedding u1_text")
    e_u1 = _bert_mean_pool_embeddings(
        X_all["u1_text"].tolist(),
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
    )

    print("\nEmbedding a1_text")
    e_a1 = _bert_mean_pool_embeddings(
        X_all["a1_text"].tolist(),
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=batch_size,
    )

    bert_features = _build_bert_features(e_u1, e_a1)
    _save_feature_cache(cache_path, ids_all, bert_features, model_name)

    return bert_features


def _bert_feature_columns(bert_features):
    return [
        f"bert__{idx:04d}"
        for idx in range(bert_features.shape[1])
    ]


def _build_dense_model_frame(X_all, ids_all, cache_path=BERT_FEATURE_CACHE):
    bert_features = _get_cached_bert_features(
        X_all=X_all,
        ids_all=ids_all,
        cache_path=cache_path,
    )
    bert_columns = _bert_feature_columns(bert_features)
    bert_frame = pd.DataFrame(
        bert_features,
        columns=bert_columns,
        index=X_all.index,
    )
    feature_frame = pd.concat(
        [
            bert_frame,
            X_all[
                [
                    column
                    for column in X_all.columns
                    if column.startswith("feat__")
                ]
            ].reset_index(drop=True),
        ],
        axis=1,
    )

    return feature_frame, bert_columns


def _split_feature_types(X):
    numeric_cols = [
        column
        for column in X.columns
        if column.startswith("bert__")
        or (
            column.startswith("feat__")
            and pd.api.types.is_numeric_dtype(X[column])
        )
    ]
    categorical_cols = [
        column
        for column in X.columns
        if column.startswith("feat__")
        and not pd.api.types.is_numeric_dtype(X[column])
    ]

    return numeric_cols, categorical_cols


def _build_dense_preprocessor(X):
    numeric_cols, categorical_cols = _split_feature_types(X)

    return ColumnTransformer(
        transformers=[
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


def _build_logistic_grid_search(
    X,
    cv,
    scoring="average_precision",
    random_state=RANDOM_STATE,
    verbose=0,
):
    pipe = Pipeline(
        steps=[
            ("preprocess", _build_dense_preprocessor(X)),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000,
                    solver="saga",
                    penalty="l2",
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    return GridSearchCV(
        estimator=pipe,
        param_grid={
            "clf__C": [0.1, 1.0, 3.0, 10.0],
        },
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
            ("preprocess", _build_dense_preprocessor(X)),
            ("clf", calibrated_svm),
        ]
    )

    return GridSearchCV(
        estimator=pipe,
        param_grid={
            "clf__estimator__C": [0.1, 1.0, 3.0, 10.0],
        },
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
    pipe = Pipeline(
        steps=[
            ("preprocess", _build_dense_preprocessor(X)),
            (
                "clf",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    device=XGBOOST_DEVICE,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )

    return RandomizedSearchCV(
        estimator=pipe,
        param_distributions={
            "clf__n_estimators": randint(150, 900),
            "clf__learning_rate": loguniform(0.01, 0.1),
            "clf__max_depth": randint(2, 7),
            "clf__min_child_weight": randint(1, 12),
            "clf__subsample": uniform(0.4, 0.6),
            "clf__colsample_bytree": uniform(0.25, 0.75),
            "clf__reg_alpha": loguniform(0.1, 2.0),
            "clf__reg_lambda": loguniform(0.1, 20.0),
        },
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
        "xgboost": _build_xgboost_randomized_search,
    }


def train_stacking_bert_model(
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
    bert_cache_path=BERT_FEATURE_CACHE,
    out_predictions=OUT_PREDICTIONS,
    out_oof_predictions=OUT_OOF_PREDICTIONS,
    out_metrics=OUT_METRICS,
    out_base_models=OUT_BASE_MODELS,
    out_meta_model=OUT_META_MODEL,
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

    X_all_text = pd.concat([X_train, X_test], axis=0).reset_index(drop=True)
    ids_all = pd.concat([ids_train, ids_test], axis=0).reset_index(drop=True)
    X_all_dense, bert_columns = _build_dense_model_frame(
        X_all=X_all_text,
        ids_all=ids_all,
        cache_path=bert_cache_path,
    )

    n_train = len(X_train)
    X_train_dense = X_all_dense.iloc[:n_train].reset_index(drop=True)
    X_test_dense = X_all_dense.iloc[n_train:].reset_index(drop=True)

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
    outer_fold_indices = list(outer_cv.split(X_train_dense, y_train))

    oof_predictions = pd.DataFrame(index=X_train_dense.index)
    test_base_predictions = pd.DataFrame(index=X_test_dense.index)
    final_base_models = {}
    fold_details = []

    print(
        f"\nBERT-stacking with {len(base_models)} base models, "
        f"{outer_splits} outer folds, {inner_splits} inner folds."
    )

    for model_name, model_builder in base_models.items():
        print(f"\nBase model: {model_name}")
        oof_proba = np.zeros(len(X_train_dense), dtype=float)

        for fold_id, (fit_idx, holdout_idx) in enumerate(outer_fold_indices, start=1):
            X_fit = X_train_dense.iloc[fit_idx]
            y_fit = y_train.iloc[fit_idx]
            X_holdout = X_train_dense.iloc[holdout_idx]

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
            X_train_dense,
            cv=full_inner_cv,
            scoring=scoring,
            random_state=random_state,
            verbose=0,
        )

        print(f"  refitting {model_name} on all TRAIN")
        final_grid.fit(X_train_dense, y_train)
        final_base_models[model_name] = final_grid
        test_base_predictions[model_name] = _positive_proba(
            final_grid,
            X_test_dense,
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
        out_oof_predictions = Path(out_oof_predictions)
        out_metrics = Path(out_metrics)
        out_predictions.parent.mkdir(parents=True, exist_ok=True)
        out_oof_predictions.parent.mkdir(parents=True, exist_ok=True)
        out_metrics.parent.mkdir(parents=True, exist_ok=True)

        test_predictions.to_csv(out_predictions, index=False, encoding="utf-8-sig")
        train_oof_output.to_csv(out_oof_predictions, index=False, encoding="utf-8-sig")
        test_metrics.to_csv(out_metrics, index=False, encoding="utf-8-sig")

        print(f"\nSaved BERT-stacking TEST predictions to: {out_predictions}")
        print(f"Saved BERT-stacking OOF TRAIN predictions to: {out_oof_predictions}")
        print(f"Saved BERT-stacking TEST metrics to: {out_metrics}")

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
                    "bert_columns": bert_columns,
                    "bert_model_name": BERT_MODEL_NAME,
                    "bert_feature_cache": Path(bert_cache_path),
                    "positive_label": positive_label,
                    "xgboost_device": XGBOOST_DEVICE,
                },
                f,
            )
        print(f"Saved final BERT-stacking base models to: {out_base_models}")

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
        print(f"Saved final BERT-stacking meta-model to: {out_meta_model}")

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
        "bert_columns": bert_columns,
        "threshold": threshold,
        "best_threshold": best_threshold,
        "best_oof_f1": best_oof_f1,
        "out_base_models": Path(out_base_models),
        "out_meta_model": Path(out_meta_model),
    }


def train_stacking_bert_from_split_file(split_kwargs=None, **stacking_kwargs):
    if split_kwargs is None:
        split_kwargs = {}

    X_train, X_test, y_train, y_test, ids_train, ids_test = load_merge_and_split(
        **split_kwargs
    )

    return train_stacking_bert_model(
        X_train,
        X_test,
        y_train,
        y_test,
        ids_train,
        ids_test,
        **stacking_kwargs,
    )


def main():
    train_stacking_bert_from_split_file()


if __name__ == "__main__":
    main()
