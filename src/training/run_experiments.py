"""Master experiment orchestrator for 4 Benchmark Tiers + 3 Ablations + Forensic Export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from src.config import (
    ALL_TABULAR_COLS,
    PROJECT_ROOT,
    RAW_FEATURE_COLS,
    load_config,
    resolve_mode_paths,
)
from src.data.csr_temporal_graph import VectorizedCSRTemporalSampler, build_csr_temporal_graph
from src.data.download_and_parse import load_and_normalize_transactions
from src.data.temporal_feature_mining import mine_temporal_features
from src.models.baselines_gbdt import run_lgbm_tier
from src.models.homo_gnn import HomoEdgeGAT
from src.models.thgnn import THGNNAML
from src.training.forensic_analytics import (
    compute_cross_channel_transitions,
    compute_typology_recall_table,
    extract_case_studies,
    save_forensics_bundle,
)
from src.training.trainer import train_eval_graph_model


def _summary_row(key: str, label: str, m: dict[str, float]) -> dict[str, Any]:
    return {
        key: label,
        "minority_f1": round(m["minority_f1"], 4),
        "pr_auc": round(m["pr_auc"], 4),
        "roc_auc": round(m["roc_auc"], 4),
        "precision": round(m["precision"], 4),
        "recall": round(m["recall"], 4),
        "recall_at_0_5pct": round(m["recall_at_0_5pct"], 4),
        "recall_at_1pct": round(m["recall_at_1pct"], 4),
        "best_threshold": round(m["best_threshold"], 4),
        "train_time_sec": round(m["train_time_sec"], 2),
    }


def _save_stage_cache(cache_file: Path, res: dict[str, Any]) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_file,
        test_probs=res["test_probs"],
        val_probs=res["val_probs"],
        metrics_json=np.array(json.dumps(res["test_metrics"])),
    )


def _load_stage_cache(cache_file: Path) -> dict[str, Any] | None:
    if not cache_file.exists():
        return None
    data = np.load(cache_file, allow_pickle=False)
    return {
        "test_probs": data["test_probs"],
        "val_probs": data["val_probs"],
        "test_metrics": json.loads(str(data["metrics_json"])),
    }


def run_all_experiments(
    mode: str = "synthetic",
    config_path: str | Path | None = None,
    resume: bool = True,
    force_rebuild_cache: bool = False,
) -> dict[str, Any]:
    """Execute full pipeline: parse -> Polars mining -> CSR -> 4 Tiers + 3 Ablations -> Forensics."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    mode_cfg = resolve_mode_paths(cfg, mode)
    data_dir = Path(mode_cfg["data_dir"])
    cache_dir = Path(mode_cfg["cache_dir"])
    artifacts_dir = Path(mode_cfg["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = artifacts_dir / "models"
    stage_dir = artifacts_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [THGNN-AML] Mode={mode} | Data={data_dir} | Artifacts={artifacts_dir} ===")

    # 1. Ingestion & Temporal Split
    df_norm, meta = load_and_normalize_transactions(
        data_dir=data_dir,
        cache_dir=cache_dir,
        mode=mode,
        train_ratio=float(cfg["data"]["split_ratios"]["train"]),
        val_ratio=float(cfg["data"]["split_ratios"]["val"]),
        seed=seed,
        force_rebuild=force_rebuild_cache,
    )
    print(
        f"Loaded {meta['num_transactions']:,} tx | {meta['num_accounts']:,} accts | "
        f"{meta['num_entities']:,} entities | {meta['num_illicit']:,} illicit"
    )

    # 2. Causal Polars Feature Mining
    df_feat, scaler = mine_temporal_features(
        df_norm,
        cache_dir=cache_dir,
        artifacts_dir=artifacts_dir,
        force_rebuild=force_rebuild_cache,
    )
    accounts_map_df = pl.read_parquet(cache_dir / "accounts_map.parquet")

    # 3. CSR Temporal Graph
    graph = build_csr_temporal_graph(
        df_feat,
        accounts_map_df=accounts_map_df,
        scaler=scaler,
        cache_dir=cache_dir,
        force_rebuild=force_rebuild_cache,
    )
    sampler = VectorizedCSRTemporalSampler(
        graph,
        k1=int(mode_cfg["k1_neighbors"]),
        k2=int(mode_cfg["k2_neighbors"]),
        k_entity=int(mode_cfg["k_entity_siblings"]),
    )

    test_df = df_feat.filter(pl.col("split") == 2)
    test_probs_map: dict[str, np.ndarray] = {}
    test_th_map: dict[str, float] = {}
    benchmark_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []

    with (artifacts_dir / "model_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": mode,
                "hidden_dim": int(mode_cfg["hidden_dim"]),
                "time_dim": int(mode_cfg["time_dim"]),
                "channel_dim": int(mode_cfg["channel_dim"]),
                "dropout": float(mode_cfg["dropout"]),
                "k1_neighbors": int(mode_cfg["k1_neighbors"]),
                "k2_neighbors": int(mode_cfg["k2_neighbors"]),
                "k_entity_siblings": int(mode_cfg["k_entity_siblings"]),
                "meta": meta,
            },
            f,
            indent=2,
        )

    # --- Tier 1: Raw LightGBM ---
    t1_cache = stage_dir / "tier1_raw_lgb.npz"
    t1 = _load_stage_cache(t1_cache) if resume else None
    if t1 is None:
        t1 = run_lgbm_tier(df_feat, scaler, RAW_FEATURE_COLS, cfg["lightgbm"], "Tier 1: Raw LightGBM", seed=seed)
        _save_stage_cache(t1_cache, t1)
    benchmark_rows.append(_summary_row("model", "Tier 1: Raw LightGBM", t1["test_metrics"]))
    test_probs_map["Tier 1: Raw LightGBM"] = t1["test_probs"]
    test_th_map["Tier 1: Raw LightGBM"] = t1["test_metrics"]["best_threshold"]

    # --- Tier 2: GFP-Lite Graph-Feature LightGBM ---
    t2_cache = stage_dir / "tier2_gfp_lgb.npz"
    t2_imp_csv = stage_dir / "tier2_feature_importance.csv"
    t2 = _load_stage_cache(t2_cache) if (resume and t2_imp_csv.exists()) else None
    if t2 is None:
        t2 = run_lgbm_tier(df_feat, scaler, ALL_TABULAR_COLS, cfg["lightgbm"], "Tier 2: GFP-Lite LightGBM", seed=seed)
        _save_stage_cache(t2_cache, t2)
        t2["feature_importance"].to_csv(t2_imp_csv, index=False)
    else:
        t2["feature_importance"] = pd.read_csv(t2_imp_csv)
    benchmark_rows.append(_summary_row("model", "Tier 2: GFP-Lite LightGBM", t2["test_metrics"]))
    test_probs_map["Tier 2: GFP-Lite LightGBM"] = t2["test_probs"]
    test_th_map["Tier 2: GFP-Lite LightGBM"] = t2["test_metrics"]["best_threshold"]

    # --- Tier 3: Homogeneous Directed Edge-GAT ---
    t3_cache = stage_dir / "tier3_homo_gat.npz"
    t3 = _load_stage_cache(t3_cache) if (resume and (ckpt_dir / "homo_gat.pt").exists()) else None
    if t3 is None:
        homo_model = HomoEdgeGAT(
            hidden_dim=int(mode_cfg["hidden_dim"]),
            channel_dim=int(mode_cfg["channel_dim"]),
            dropout=float(mode_cfg["dropout"]),
        )
        t3 = train_eval_graph_model(
            model_name="Tier 3: Homo Edge-GAT",
            model=homo_model,
            graph=graph,
            sampler=sampler,
            mode_cfg=mode_cfg,
            loss_cfg=cfg["loss"],
            ckpt_path=ckpt_dir / "homo_gat.pt",
            epochs=int(mode_cfg["homo_epochs"]),
            seed=seed,
        )
        _save_stage_cache(t3_cache, t3)
    benchmark_rows.append(_summary_row("model", "Tier 3: Homo Edge-GAT", t3["test_metrics"]))
    test_probs_map["Tier 3: Homo Edge-GAT"] = t3["test_probs"]
    test_th_map["Tier 3: Homo Edge-GAT"] = t3["test_metrics"]["best_threshold"]

    # --- Tier 4: Full THGNN-AML (Ours) ---
    t4_cache = stage_dir / "tier4_thgnn_aml.npz"
    t4 = _load_stage_cache(t4_cache) if (resume and (ckpt_dir / "thgnn_aml.pt").exists()) else None
    if t4 is None:
        thgnn_full = THGNNAML(
            hidden_dim=int(mode_cfg["hidden_dim"]),
            time_dim=int(mode_cfg["time_dim"]),
            channel_dim=int(mode_cfg["channel_dim"]),
            dropout=float(mode_cfg["dropout"]),
            use_entity=True,
            use_time2vec=True,
            use_channel_gate=True,
            use_mined_priors=True,
        )
        t4 = train_eval_graph_model(
            model_name="Tier 4: THGNN-AML (Ours)",
            model=thgnn_full,
            graph=graph,
            sampler=sampler,
            mode_cfg=mode_cfg,
            loss_cfg=cfg["loss"],
            ckpt_path=ckpt_dir / "thgnn_aml.pt",
            epochs=int(mode_cfg["epochs"]),
            seed=seed,
        )
        _save_stage_cache(t4_cache, t4)
    benchmark_rows.append(_summary_row("model", "Tier 4: THGNN-AML (Ours)", t4["test_metrics"]))
    ablation_rows.append(_summary_row("variant", "THGNN-AML (Full)", t4["test_metrics"]))
    test_probs_map["Tier 4: THGNN-AML (Ours)"] = t4["test_probs"]
    test_th_map["Tier 4: THGNN-AML (Ours)"] = t4["test_metrics"]["best_threshold"]

    with (artifacts_dir / "model_config.json").open("r+", encoding="utf-8") as f:
        mc = json.load(f)
        mc["best_threshold"] = t4["test_metrics"]["best_threshold"]
        f.seek(0)
        json.dump(mc, f, indent=2)
        f.truncate()

    # --- 3 Ablations ---
    ablations = [
        ("w/o Entity Link", dict(use_entity=False, use_time2vec=True, use_channel_gate=True), "abl_no_entity"),
        ("w/o Continuous Time2Vec", dict(use_entity=True, use_time2vec=False, use_channel_gate=True), "abl_no_time2vec"),
        ("w/o Channel Gate", dict(use_entity=True, use_time2vec=True, use_channel_gate=False), "abl_no_gate"),
    ]
    for label, flags, slug in ablations:
        abl_cache = stage_dir / f"{slug}.npz"
        res = _load_stage_cache(abl_cache) if (resume and (ckpt_dir / f"{slug}.pt").exists()) else None
        if res is None:
            abl_model = THGNNAML(
                hidden_dim=int(mode_cfg["hidden_dim"]),
                time_dim=int(mode_cfg["time_dim"]),
                channel_dim=int(mode_cfg["channel_dim"]),
                dropout=float(mode_cfg["dropout"]),
                use_mined_priors=True,
                **flags,
            )
            res = train_eval_graph_model(
                model_name=label,
                model=abl_model,
                graph=graph,
                sampler=sampler,
                mode_cfg=mode_cfg,
                loss_cfg=cfg["loss"],
                ckpt_path=ckpt_dir / f"{slug}.pt",
                epochs=int(mode_cfg["epochs"]),
                seed=seed,
            )
            _save_stage_cache(abl_cache, res)
        ablation_rows.append(_summary_row("variant", label, res["test_metrics"]))

    # --- Post-Hoc Forensics & Figures ---
    typology_df = compute_typology_recall_table(test_df, test_probs_map, test_th_map)
    trans_matrix = compute_cross_channel_transitions(df_feat)
    case_studies = extract_case_studies(
        test_df=test_df,
        raw_lgb_probs=t1["test_probs"],
        thgnn_probs=t4["test_probs"],
        raw_th=t1["test_metrics"]["best_threshold"],
        thgnn_th=t4["test_metrics"]["best_threshold"],
        max_cases=6,
    )

    figures_dir = (PROJECT_ROOT / "reports" / "figures") if mode == "synthetic" else (artifacts_dir / "figures")
    save_forensics_bundle(
        artifacts_dir=artifacts_dir,
        figures_dir=figures_dir,
        benchmark_rows=benchmark_rows,
        ablation_rows=ablation_rows,
        typology_df=typology_df,
        trans_matrix=trans_matrix,
        feat_imp_df=t2["feature_importance"],
        case_studies=case_studies,
    )

    print("\n=== Benchmark Summary (Test Split) ===")
    for r in benchmark_rows:
        print(
            f"  {r['model']:<28} | F1={r['minority_f1']:.4f} | "
            f"PR-AUC={r['pr_auc']:.4f} | Recall@1%={r['recall_at_1pct']:.4f}"
        )

    return {
        "meta": meta,
        "benchmark": benchmark_rows,
        "ablation": ablation_rows,
        "typology_recall": typology_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run THGNN-AML 4-Tier Benchmark + Ablation Suite")
    parser.add_argument("--mode", choices=["synthetic", "kaggle_full"], default="synthetic")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args()
    run_all_experiments(
        mode=args.mode,
        config_path=args.config,
        resume=not args.no_resume,
        force_rebuild_cache=args.force_rebuild,
    )


if __name__ == "__main__":
    main()
