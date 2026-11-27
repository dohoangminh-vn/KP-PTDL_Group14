"""Zero Temporal Leakage & Causal Sampler Verification Tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.config import MINED_FEATURE_COLS
from src.data.csr_temporal_graph import VectorizedCSRTemporalSampler, build_csr_temporal_graph
from src.data.download_and_parse import load_and_normalize_transactions
from src.data.synthetic_generator import generate_synthetic_hi_small
from src.data.temporal_feature_mining import mine_temporal_features


def test_strict_temporal_split_and_zero_future_leakage(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cache1 = tmp_path / "cache1"
    art1 = tmp_path / "art1"
    generate_synthetic_hi_small(raw_dir, num_transactions=2500, num_accounts=250, num_entities=100, seed=7)

    df1, _ = load_and_normalize_transactions(raw_dir, cache1, mode="synthetic", seed=7, force_rebuild=True)
    feat1, _ = mine_temporal_features(df1, cache_dir=cache1, artifacts_dir=art1, force_rebuild=True)

    # 1. Verify chronological split boundaries: max(train) < min(val) and max(val) < min(test)
    train_ts = feat1.filter(pl.col("split") == 0)["ts_sec"].to_numpy()
    val_ts = feat1.filter(pl.col("split") == 1)["ts_sec"].to_numpy()
    test_ts = feat1.filter(pl.col("split") == 2)["ts_sec"].to_numpy()
    assert train_ts.max() < val_ts.min(), "Train and Val timestamps overlap!"
    assert val_ts.max() < test_ts.min(), "Val and Test timestamps overlap!"

    # 2. Mutation Leakage Proof:
    # Perturb ALL future transactions (split == 2) massively in amount and channel,
    # and assert EVERY mined feature on Train & Val (ts <= val_ts.max()) is bit-for-bit identical.
    t_cut = int(val_ts.max())
    df_mut = df1.with_columns([
        pl.when(pl.col("ts_sec") > t_cut)
        .then(pl.col("amount_paid_usd") * 999.0 + 1e6)
        .otherwise(pl.col("amount_paid_usd"))
        .alias("amount_paid_usd"),
        pl.when(pl.col("ts_sec") > t_cut)
        .then(pl.lit(5, dtype=pl.Int32))
        .otherwise(pl.col("channel_id"))
        .alias("channel_id"),
    ])

    feat_mut, _ = mine_temporal_features(df_mut, cache_dir=None, artifacts_dir=None, force_rebuild=True)

    past_orig = feat1.filter(pl.col("ts_sec") <= t_cut).sort("tx_id").select(MINED_FEATURE_COLS).to_numpy()
    past_mut = feat_mut.filter(pl.col("ts_sec") <= t_cut).sort("tx_id").select(MINED_FEATURE_COLS).to_numpy()
    np.testing.assert_allclose(past_orig, past_mut, rtol=0.0, atol=0.0)


def test_csr_sampler_strict_causality(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cache_dir = tmp_path / "cache"
    art_dir = tmp_path / "art"
    generate_synthetic_hi_small(raw_dir, num_transactions=3000, num_accounts=250, num_entities=100, seed=11)

    df_norm, _ = load_and_normalize_transactions(raw_dir, cache_dir, mode="synthetic", seed=11, force_rebuild=True)
    df_feat, scaler = mine_temporal_features(df_norm, cache_dir=cache_dir, artifacts_dir=art_dir, force_rebuild=True)
    accts_df = pl.read_parquet(cache_dir / "accounts_map.parquet")
    graph = build_csr_temporal_graph(df_feat, accts_df, scaler, cache_dir=cache_dir, force_rebuild=True)

    sampler = VectorizedCSRTemporalSampler(graph, k1=12, k2=6, k_entity=6)
    probe_eids = torch.arange(500, min(graph.num_edges, 1200), dtype=torch.long)
    batch = sampler.sample_edge_batch(probe_eids)

    q_ts = batch["ts"].unsqueeze(1)  # [B, 1]
    for ctx_key in ("src_ctx", "dst_ctx"):
        ctx = batch[ctx_key]
        for hop1_key in ("out1", "in1"):
            h1 = ctx[hop1_key]
            valid1 = h1["valid"]
            assert torch.all(h1["nbr_ts"][valid1] < q_ts.expand_as(h1["nbr_ts"])[valid1]), (
                f"1-hop {hop1_key} sampled a non-strictly-past edge!"
            )

        # Verify 2-hop neighbors strictly precede their 1-hop parent timestamp
        pairs = [
            ("out1", "out2_from_out1"),
            ("out1", "in2_from_out1"),
            ("in1", "out2_from_in1"),
            ("in1", "in2_from_in1"),
        ]
        for p1_key, p2_key in pairs:
            parent_ts = ctx[p1_key]["nbr_ts"].reshape(-1, 1)
            parent_valid = ctx[p1_key]["valid"].reshape(-1, 1)
            h2 = ctx[p2_key]
            mask2 = h2["valid"] & parent_valid
            assert torch.all(h2["nbr_ts"][mask2] < parent_ts.expand_as(h2["nbr_ts"])[mask2]), (
                f"2-hop {p2_key} violated strict temporal causality!"
            )

