"""Leakage-free Polars temporal & multi-channel graph feature mining.

Every rolling window, cross-direction pass-through ratio, and channel entropy feature
at timestamp t is strictly computed from transactions at t' < t (never t' >= t),
guaranteeing zero future leakage across both splits and same-timestamp ties.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from src.config import ALL_TABULAR_COLS, CHANNELS, MINED_FEATURE_COLS


def _rolling_causal_node_stats(
    df_sub: pl.DataFrame,
    node_col: str,
    prefix: str,
) -> pl.DataFrame:
    """Compute strictly-past rolling counts and sums (1h, 6h, 24h) aggregated per (node, ts_sec).

    Aggregating to unique (node, ts_sec) buckets before rolling with closed='left'
    guarantees that transactions occurring at t' >= t NEVER influence timestamp t,
    even when multiple transactions occur within the exact same minute/second.
    """
    bucket = (
        df_sub.group_by([node_col, "ts_sec", "ts_dt"])
        .agg([
            pl.len().cast(pl.Float64).alias("_cnt"),
            pl.col("amount_paid_usd").cast(pl.Float64).sum().alias("_amt"),
        ])
        .sort([node_col, "ts_dt"])
    )

    bucket = bucket.with_columns([
        (pl.col("_cnt").cum_sum().over(node_col) - pl.col("_cnt")).alias(f"{prefix}_hist_deg"),
        pl.col("ts_sec").shift(1).over(node_col).alias("_prev_ts"),
    ])
    bucket = bucket.with_columns(
        pl.when(pl.col("_prev_ts").is_not_null())
        .then((pl.col("ts_sec") - pl.col("_prev_ts")).cast(pl.Float64).clip(lower_bound=0.0).log1p())
        .otherwise(12.0)
        .cast(pl.Float32)
        .alias(f"{prefix}_time_since_last")
    )

    # Strictly causal windows [t - window, t) via closed='left'
    roll_1h = (
        bucket.rolling(index_column="ts_dt", period="1h", group_by=node_col, closed="left")
        .agg([
            pl.col("_cnt").sum().fill_null(0.0).alias(f"{prefix}_cnt_1h"),
            pl.col("_amt").sum().fill_null(0.0).alias(f"{prefix}_amt_1h"),
        ])
    )
    roll_6h = (
        bucket.rolling(index_column="ts_dt", period="6h", group_by=node_col, closed="left")
        .agg([
            pl.col("_cnt").sum().fill_null(0.0).alias(f"{prefix}_cnt_6h"),
        ])
    )
    roll_24h = (
        bucket.rolling(index_column="ts_dt", period="24h", group_by=node_col, closed="left")
        .agg([
            pl.col("_cnt").sum().fill_null(0.0).alias(f"{prefix}_cnt_24h"),
            pl.col("_amt").sum().fill_null(0.0).alias(f"{prefix}_amt_24h"),
        ])
    )

    res = (
        bucket.select([node_col, "ts_sec", f"{prefix}_hist_deg", f"{prefix}_time_since_last"])
        .join(roll_1h.select([node_col, "ts_dt", f"{prefix}_cnt_1h", f"{prefix}_amt_1h"]).with_columns(pl.col("ts_dt").dt.epoch("s").alias("ts_sec")).drop("ts_dt"), on=[node_col, "ts_sec"], how="left")
        .join(roll_6h.select([node_col, "ts_dt", f"{prefix}_cnt_6h"]).with_columns(pl.col("ts_dt").dt.epoch("s").alias("ts_sec")).drop("ts_dt"), on=[node_col, "ts_sec"], how="left")
        .join(roll_24h.select([node_col, "ts_dt", f"{prefix}_cnt_24h", f"{prefix}_amt_24h"]).with_columns(pl.col("ts_dt").dt.epoch("s").alias("ts_sec")).drop("ts_dt"), on=[node_col, "ts_sec"], how="left")
    )
    return res


def _causal_channel_entropy(
    df_sub: pl.DataFrame,
    node_col: str,
    out_col: str,
) -> pl.DataFrame:
    """Compute strictly-past Shannon entropy over payment channels per (node, ts_sec)."""
    num_ch = len(CHANNELS) + 1
    ch_aggs = [
        (pl.col("channel_id") == c).cast(pl.Float64).sum().alias(f"_c{c}")
        for c in range(num_ch)
    ]
    bucket = (
        df_sub.group_by([node_col, "ts_sec"])
        .agg(ch_aggs)
        .sort([node_col, "ts_sec"])
    )

    # Strictly prior cumulative channel counts: cum_sum - current_bucket
    prior_cols = [
        (pl.col(f"_c{c}").cum_sum().over(node_col) - pl.col(f"_c{c}")).alias(f"_p{c}")
        for c in range(num_ch)
    ]
    bucket = bucket.with_columns(prior_cols)

    p_mat = bucket.select([f"_p{c}" for c in range(num_ch)]).to_numpy()
    totals = p_mat.sum(axis=1, keepdims=True)
    probs = np.divide(p_mat, np.maximum(totals, 1.0))
    # Shannon entropy: -sum(p * log(p)) where p > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(probs > 1e-12, np.log(np.maximum(probs, 1e-12)), 0.0)
    entropy = -(probs * log_p).sum(axis=1)
    entropy = np.where(totals.squeeze(1) > 0, entropy, 0.0).astype(np.float32)

    return bucket.select([node_col, "ts_sec"]).with_columns(pl.Series(out_col, entropy))


def mine_temporal_features(
    df: pl.DataFrame,
    cache_dir: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
    force_rebuild: bool = False,
) -> tuple[pl.DataFrame, dict[str, dict[str, float]]]:
    """Mine causal rolling, mule pass-through, and multi-channel entropy features.

    Standardization scalers are fit strictly on Train split (split == 0) and saved.
    """
    cache_pq = Path(cache_dir) / "features_mined.parquet" if cache_dir else None
    scaler_path = Path(artifacts_dir) / "scaler.json" if artifacts_dir else None

    if (
        cache_pq is not None
        and cache_pq.exists()
        and scaler_path is not None
        and scaler_path.exists()
        and not force_rebuild
    ):
        with scaler_path.open("r", encoding="utf-8") as f:
            scaler = json.load(f)
        return pl.read_parquet(cache_pq), scaler

    base = df.select(["tx_id", "src_id", "dst_id", "ts_sec", "ts_dt", "amount_paid_usd", "channel_id"])

    # 1. Sender outgoing causal history
    src_stats = _rolling_causal_node_stats(base, "src_id", "src_out")
    # 2. Receiver incoming causal history
    dst_stats = _rolling_causal_node_stats(base, "dst_id", "dst_in")

    # 3. Cross-direction mule signal: how much did src_id RECEIVE in the 24h strictly BEFORE sending?
    # Compute cumulative incoming stats on bucketed (dst_id, ts_sec), then join_asof backward (strict <)
    in_for_sender = (
        dst_stats.select([
            pl.col("dst_id").alias("src_id"),
            pl.col("ts_sec").alias("in_ts_sec"),
            pl.col("dst_in_amt_24h"),
        ])
        .join(
            base.group_by(["dst_id", "ts_sec"])
            .agg(pl.col("amount_paid_usd").cast(pl.Float64).sum().alias("bucket_in_amt"))
            .rename({"dst_id": "src_id", "ts_sec": "in_ts_sec"}),
            on=["src_id", "in_ts_sec"],
            how="left",
        )
        .with_columns(
            (pl.col("dst_in_amt_24h") + pl.col("bucket_in_amt")).alias("in_24h_including_bucket")
        )
        .sort(["src_id", "in_ts_sec"])
    )

    sender_queries = (
        base.select(["src_id", "ts_sec"])
        .unique()
        .sort(["src_id", "ts_sec"])
    )
    asof_in = sender_queries.join_asof(
        in_for_sender,
        left_on="ts_sec",
        right_on="in_ts_sec",
        by="src_id",
        strategy="backward",
        allow_exact_matches=False,
    )
    # Decay/zero out in_24h if the last incoming event was > 24h before ts_sec
    asof_in = asof_in.with_columns([
        pl.when(pl.col("in_ts_sec").is_not_null() & ((pl.col("ts_sec") - pl.col("in_ts_sec")) <= 86400))
        .then(pl.col("in_24h_including_bucket"))
        .otherwise(0.0)
        .alias("src_in_amt_24h_before_out_raw"),
        pl.when(pl.col("in_ts_sec").is_not_null())
        .then((pl.col("ts_sec") - pl.col("in_ts_sec")).cast(pl.Float64).clip(lower_bound=0.0).log1p())
        .otherwise(12.0)
        .cast(pl.Float32)
        .alias("src_time_since_last_in"),
    ]).select(["src_id", "ts_sec", "src_in_amt_24h_before_out_raw", "src_time_since_last_in"])

    # 4. Multi-channel Shannon entropy strictly before t
    src_ent = _causal_channel_entropy(base, "src_id", "src_channel_entropy")
    dst_ent = _causal_channel_entropy(base, "dst_id", "dst_channel_entropy")

    # Join all causal features back to transactions
    enriched = (
        df.join(
            src_stats.select([
                "src_id",
                "ts_sec",
                pl.col("src_out_cnt_1h").log1p().cast(pl.Float32),
                pl.col("src_out_cnt_6h").log1p().cast(pl.Float32),
                pl.col("src_out_cnt_24h").log1p().cast(pl.Float32),
                pl.col("src_out_amt_1h").log1p().cast(pl.Float32),
                pl.col("src_out_amt_24h").log1p().cast(pl.Float32),
                pl.col("src_out_amt_24h").alias("_src_out_amt_24h_raw"),
                pl.col("src_out_hist_deg").log1p().cast(pl.Float32).alias("src_hist_out_deg"),
                pl.col("src_out_time_since_last").alias("src_time_since_last_tx"),
            ]),
            on=["src_id", "ts_sec"],
            how="left",
        )
        .join(
            dst_stats.select([
                "dst_id",
                "ts_sec",
                pl.col("dst_in_cnt_1h").log1p().cast(pl.Float32),
                pl.col("dst_in_cnt_24h").log1p().cast(pl.Float32),
                pl.col("dst_in_amt_24h").log1p().cast(pl.Float32),
                pl.col("dst_in_hist_deg").log1p().cast(pl.Float32).alias("dst_hist_in_deg"),
            ]),
            on=["dst_id", "ts_sec"],
            how="left",
        )
        .join(asof_in, on=["src_id", "ts_sec"], how="left")
        .join(src_ent, on=["src_id", "ts_sec"], how="left")
        .join(dst_ent, on=["dst_id", "ts_sec"], how="left")
        .with_columns([
            pl.col("src_in_amt_24h_before_out_raw").fill_null(0.0).log1p().cast(pl.Float32).alias("src_in_amt_24h_before_out"),
            (
                (pl.col("_src_out_amt_24h_raw").fill_null(0.0) + pl.col("amount_paid_usd").cast(pl.Float64))
                / (pl.col("src_in_amt_24h_before_out_raw").fill_null(0.0) + 1.0)
            )
            .clip(0.0, 50.0)
            .log1p()
            .cast(pl.Float32)
            .alias("src_passthrough_ratio_24h"),
            pl.col("src_time_since_last_in").fill_null(12.0).cast(pl.Float32),
            pl.col("src_channel_entropy").fill_null(0.0).cast(pl.Float32),
            pl.col("dst_channel_entropy").fill_null(0.0).cast(pl.Float32),
        ])
        .drop(["_src_out_amt_24h_raw", "src_in_amt_24h_before_out_raw"])
        .sort("tx_id")
    )

    # Fill any missing mined cols safely
    for col in MINED_FEATURE_COLS:
        enriched = enriched.with_columns(pl.col(col).fill_null(0.0).cast(pl.Float32))

    # Fit scaler STRICTLY on Train split (split == 0)
    train_df = enriched.filter(pl.col("split") == 0)
    if train_df.height == 0:
        train_df = enriched
    scaler: dict[str, dict[str, float]] = {}
    for col in ALL_TABULAR_COLS:
        arr = train_df[col].to_numpy().astype(np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        if std < 1e-6:
            std = 1.0
        scaler[col] = {"mean": mean, "std": std}

    if cache_pq is not None:
        cache_pq.parent.mkdir(parents=True, exist_ok=True)
        enriched.write_parquet(cache_pq)
    if scaler_path is not None:
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        with scaler_path.open("w", encoding="utf-8") as f:
            json.dump(scaler, f, indent=2)

    return enriched, scaler


def apply_scaler_to_matrix(
    df: pl.DataFrame,
    cols: list[str],
    scaler: dict[str, dict[str, float]],
) -> np.ndarray:
    """Extract float32 standardized matrix for specified columns."""
    mat = df.select(cols).to_numpy().astype(np.float32)
    means = np.array([scaler[c]["mean"] for c in cols], dtype=np.float32)
    stds = np.array([scaler[c]["std"] for c in cols], dtype=np.float32)
    return (mat - means) / stds

