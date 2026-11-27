"""Tier 1 (Raw LightGBM) and Tier 2 (GFP-Lite Rolling Graph-Feature LightGBM) baselines."""

from __future__ import annotations

import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from src.data.temporal_feature_mining import apply_scaler_to_matrix
from src.training.metrics import compute_binary_metrics, find_optimal_f1_threshold


def run_lgbm_tier(
    df: pl.DataFrame,
    scaler: dict[str, dict[str, float]],
    feature_cols: list[str],
    lgb_cfg: dict[str, Any],
    model_name: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Train LightGBM on Train split, tune threshold on Val split, evaluate on Test split."""
    t0 = time.perf_counter()

    train_df = df.filter(pl.col("split") == 0)
    val_df = df.filter(pl.col("split") == 1)
    test_df = df.filter(pl.col("split") == 2)

    X_train = apply_scaler_to_matrix(train_df, feature_cols, scaler)
    y_train = train_df["y"].to_numpy().astype(np.int32)

    X_val = apply_scaler_to_matrix(val_df, feature_cols, scaler)
    y_val = val_df["y"].to_numpy().astype(np.int32)

    X_test = apply_scaler_to_matrix(test_df, feature_cols, scaler)
    y_test = test_df["y"].to_numpy().astype(np.int32)

    n_pos = max(1, int(np.sum(y_train == 1)))
    n_neg = max(1, int(np.sum(y_train == 0)))
    scale_pos_weight = min(50.0, float(n_neg / n_pos))

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=int(lgb_cfg.get("n_estimators", 400)),
        learning_rate=float(lgb_cfg.get("learning_rate", 0.05)),
        num_leaves=int(lgb_cfg.get("num_leaves", 63)),
        subsample=float(lgb_cfg.get("subsample", 0.8)),
        colsample_bytree=float(lgb_cfg.get("colsample_bytree", 0.8)),
        min_child_samples=int(lgb_cfg.get("min_child_samples", 30)),
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )

    val_probs = model.predict_proba(X_val)[:, 1]
    best_th = find_optimal_f1_threshold(y_val, val_probs)
    test_probs = model.predict_proba(X_test)[:, 1]

    val_metrics = compute_binary_metrics(y_val, val_probs, threshold=best_th)
    test_metrics = compute_binary_metrics(y_test, test_probs, threshold=best_th)
    elapsed = time.perf_counter() - t0
    test_metrics["train_time_sec"] = float(elapsed)

    # Gain importance
    gain = model.booster_.feature_importance(importance_type="gain")
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "gain": gain.astype(float),
    }).sort_values("gain", ascending=False)

    return {
        "model_name": model_name,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_probs": test_probs,
        "val_probs": val_probs,
        "feature_importance": imp_df,
        "model": model,
    }

