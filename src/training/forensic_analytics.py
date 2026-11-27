"""Post-hoc forensic analytics: 8-Typology Recall, Cross-Channel Transitions, Case Studies & 300 DPI Plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns

from src.config import CHANNELS, TYPOLOGIES


def compute_typology_recall_table(
    test_df: pl.DataFrame,
    model_probs: dict[str, np.ndarray],
    model_thresholds: dict[str, float],
) -> pd.DataFrame:
    """Compute per-typology recall across all 8 IBM AML laundering patterns on Test split."""
    patterns = test_df["pattern_type"].to_numpy()
    y_true = test_df["y"].to_numpy()

    rows: list[dict[str, Any]] = []
    for typo in TYPOLOGIES:
        mask = (patterns == typo) & (y_true == 1)
        support = int(np.sum(mask))
        row: dict[str, Any] = {"typology": typo, "support": support}
        for m_name, probs in model_probs.items():
            if support == 0:
                row[m_name] = np.nan
            else:
                th = model_thresholds[m_name]
                preds = (probs[mask] >= th).astype(np.int32)
                row[m_name] = float(np.mean(preds))
        rows.append(row)

    # Overall illicit recall
    mask_all = y_true == 1
    overall: dict[str, Any] = {"typology": "ALL_ILLICIT", "support": int(np.sum(mask_all))}
    for m_name, probs in model_probs.items():
        th = model_thresholds[m_name]
        overall[m_name] = float(np.mean(probs[mask_all] >= th)) if np.sum(mask_all) > 0 else 0.0
    rows.append(overall)
    return pd.DataFrame(rows)


def compute_cross_channel_transitions(df: pl.DataFrame) -> pd.DataFrame:
    """Compute empirical P(Next Channel | Incoming Channel) along illicit vs normal flows."""
    illicit = (
        df.filter(pl.col("y") == 1)
        .select(["src_id", "dst_id", "ts_sec", "payment_format"])
        .sort("ts_sec")
    )
    if illicit.height == 0:
        return pd.DataFrame(0.0, index=CHANNELS, columns=CHANNELS)

    # Match incoming transaction to a mule account with its next outgoing transaction within 24h
    recv_events = illicit.select([
        pl.col("dst_id").alias("acct_id"),
        pl.col("ts_sec").alias("t_in"),
        pl.col("payment_format").alias("ch_in"),
    ]).sort(["acct_id", "t_in"])

    send_events = illicit.select([
        pl.col("src_id").alias("acct_id"),
        pl.col("ts_sec").alias("t_out"),
        pl.col("payment_format").alias("ch_out"),
    ]).sort(["acct_id", "t_out"])

    paired = send_events.join_asof(
        recv_events,
        left_on="t_out",
        right_on="t_in",
        by="acct_id",
        strategy="backward",
        allow_exact_matches=False,
    ).filter(pl.col("ch_in").is_not_null() & ((pl.col("t_out") - pl.col("t_in")) <= 86400))

    mat = pd.DataFrame(0.0, index=CHANNELS, columns=CHANNELS)
    for row in paired.iter_rows(named=True):
        c_in = row["ch_in"]
        c_out = row["ch_out"]
        if c_in in mat.index and c_out in mat.columns:
            mat.loc[c_in, c_out] += 1.0

    # Row-normalize to conditional probabilities
    row_sums = mat.sum(axis=1)
    for idx in mat.index:
        if row_sums[idx] > 0:
            mat.loc[idx] = mat.loc[idx] / row_sums[idx]
    return mat


def extract_case_studies(
    test_df: pl.DataFrame,
    raw_lgb_probs: np.ndarray,
    thgnn_probs: np.ndarray,
    raw_th: float,
    thgnn_th: float,
    max_cases: int = 5,
) -> list[dict[str, Any]]:
    """Extract representative multi-channel subgraphs caught by THGNN-AML & missed by Raw LightGBM."""
    pdf = test_df.select([
        "tx_id", "src_id", "dst_id", "src_key", "dst_key",
        "src_entity_id", "dst_entity_id", "ts_sec",
        "amount_paid_usd", "payment_format", "y", "pattern_type",
    ]).to_pandas()
    pdf["raw_prob"] = raw_lgb_probs
    pdf["thgnn_prob"] = thgnn_probs

    # Priority: illicit transactions caught by THGNN but missed by Raw LightGBM
    wins = pdf[(pdf["y"] == 1) & (pdf["thgnn_prob"] >= thgnn_th) & (pdf["raw_prob"] < raw_th)]
    if wins.empty:
        wins = pdf[pdf["y"] == 1]
    wins = wins.sort_values("thgnn_prob", ascending=False)

    seen_patterns: set[str] = set()
    cases: list[dict[str, Any]] = []

    for _, anchor in wins.iterrows():
        pat = str(anchor["pattern_type"])
        if pat in seen_patterns and len(cases) < len(TYPOLOGIES):
            continue
        seen_patterns.add(pat)

        seed_nodes = {int(anchor["src_id"]), int(anchor["dst_id"])}
        t_center = int(anchor["ts_sec"])
        window = pdf[(pdf["ts_sec"] >= t_center - 7200) & (pdf["ts_sec"] <= t_center + 7200)]

        # Expand 2-hop neighborhood around anchor
        hop1 = window[window["src_id"].isin(seed_nodes) | window["dst_id"].isin(seed_nodes)]
        nodes_2 = set(hop1["src_id"]).union(set(hop1["dst_id"]))
        sub = window[window["src_id"].isin(nodes_2) & window["dst_id"].isin(nodes_2)].head(35)

        node_map: dict[int, dict[str, Any]] = {}
        edges_list: list[dict[str, Any]] = []
        for _, r in sub.iterrows():
            s_id, d_id = int(r["src_id"]), int(r["dst_id"])
            node_map[s_id] = {"id": s_id, "label": str(r["src_key"]), "entity_id": int(r["src_entity_id"])}
            node_map[d_id] = {"id": d_id, "label": str(r["dst_key"]), "entity_id": int(r["dst_entity_id"])}
            edges_list.append({
                "tx_id": int(r["tx_id"]),
                "src": str(r["src_key"]),
                "dst": str(r["dst_key"]),
                "src_id": s_id,
                "dst_id": d_id,
                "amount_usd": round(float(r["amount_paid_usd"]), 2),
                "channel": str(r["payment_format"]),
                "ts_sec": int(r["ts_sec"]),
                "y": int(r["y"]),
                "pattern_type": str(r["pattern_type"]),
                "raw_lgb_prob": round(float(r["raw_prob"]), 4),
                "thgnn_prob": round(float(r["thgnn_prob"]), 4),
            })

        cases.append({
            "case_id": len(cases) + 1,
            "typology": pat,
            "anchor_tx_id": int(anchor["tx_id"]),
            "anchor_thgnn_prob": round(float(anchor["thgnn_prob"]), 4),
            "anchor_raw_lgb_prob": round(float(anchor["raw_prob"]), 4),
            "nodes": list(node_map.values()),
            "edges": edges_list,
        })
        if len(cases) >= max_cases:
            break

    return cases


def generate_all_figures(
    benchmark_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    typology_df: pd.DataFrame,
    trans_matrix: pd.DataFrame,
    feat_imp_df: pd.DataFrame,
    case_studies: list[dict[str, Any]],
    figures_dir: Path,
) -> None:
    """Render 6 publication-grade 300 DPI charts for reports, slides, and portfolio."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.05)
    palette = ["#64748B", "#0EA5E9", "#F59E0B", "#10B981"]

    # 1. Benchmark Comparison (4 Tiers)
    bdf = pd.DataFrame(benchmark_rows)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    melted = bdf.melt(
        id_vars="model",
        value_vars=["minority_f1", "pr_auc", "recall_at_1pct"],
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].replace({
        "minority_f1": "Minority F1",
        "pr_auc": "PR-AUC",
        "recall_at_1pct": "Recall@1%",
    })
    sns.barplot(data=melted, x="Metric", y="Score", hue="model", palette=palette[: len(bdf)], ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title("4-Tier Model Progression on Test Set", fontweight="bold")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
    ax.legend(title="Model Tier", loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_benchmark_comparison.png", dpi=300)
    plt.close(fig)

    # 2. Ablation Study
    adf = pd.DataFrame(ablation_rows)
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    x = np.arange(len(adf))
    w = 0.35
    b1 = ax.bar(x - w / 2, adf["minority_f1"], w, label="Minority F1", color="#0F766E")
    b2 = ax.bar(x + w / 2, adf["pr_auc"], w, label="PR-AUC", color="#2563EB")
    ax.set_xticks(x)
    ax.set_xticklabels(adf["variant"], rotation=12, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_title("Ablation Study: Contribution of Each THGNN-AML Component", fontweight="bold")
    ax.bar_label(b1, fmt="%.3f", fontsize=8.5, padding=2)
    ax.bar_label(b2, fmt="%.3f", fontsize=8.5, padding=2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_ablation_study.png", dpi=300)
    plt.close(fig)

    # 3. 8-Typology Recall Heatmap
    t_sub = typology_df[typology_df["typology"] != "ALL_ILLICIT"].set_index("typology")
    model_cols = [c for c in t_sub.columns if c != "support"]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.heatmap(
        t_sub[model_cols].astype(float),
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Detection Recall Across All 8 IBM AML Laundering Typologies", fontweight="bold")
    ax.set_ylabel("Laundering Motif (HI-Small_Patterns)")
    ax.set_xlabel("Model Tier")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig3_typology_recall_heatmap.png", dpi=300)
    plt.close(fig)

    # 4. Cross-Channel Transition Heatmap
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    sns.heatmap(
        trans_matrix.astype(float),
        annot=True,
        fmt=".2f",
        cmap="OrRd",
        vmin=0.0,
        vmax=max(0.5, float(trans_matrix.values.max())),
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Cross-Channel Money Laundering Transition Matrix P(Out | In)", fontweight="bold")
    ax.set_xlabel("Outgoing Payment Format")
    ax.set_ylabel("Incoming Payment Format")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig4_cross_channel_transitions.png", dpi=300)
    plt.close(fig)

    # 5. Feature Importance (Tier 2 GFP-Lite LightGBM)
    top_imp = feat_imp_df.head(14).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.barh(top_imp["feature"], top_imp["gain"], color="#0284C7")
    ax.set_title("Top Causal Graph & Temporal Features (LightGBM Gain)", fontweight="bold")
    ax.set_xlabel("Total Split Gain")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig5_feature_importance.png", dpi=300)
    plt.close(fig)

    # 6. Case Study Subgraph Plot
    fig, ax = plt.subplots(figsize=(9, 5.4))
    if case_studies:
        cs = case_studies[0]
        G = nx.DiGraph()
        for n in cs["nodes"]:
            G.add_node(n["id"], entity=n["entity_id"], label=n["label"][-6:])
        for e in cs["edges"][:25]:
            G.add_edge(e["src_id"], e["dst_id"], y=e["y"], ch=e["channel"], amt=e["amount_usd"])
        pos = nx.spring_layout(G, seed=42, k=1.2)
        node_colors = ["#EF4444" if any(e["y"] == 1 and (e["src_id"] == u or e["dst_id"] == u) for e in cs["edges"]) else "#64748B" for u in G.nodes]
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=420, alpha=0.9, ax=ax)
        nx.draw_networkx_labels(G, pos, labels={u: G.nodes[u]["label"] for u in G.nodes}, font_size=7.5, font_color="white", ax=ax)
        illicit_edges = [(u, v) for u, v, d in G.edges(data=True) if d["y"] == 1]
        normal_edges = [(u, v) for u, v, d in G.edges(data=True) if d["y"] == 0]
        nx.draw_networkx_edges(G, pos, edgelist=normal_edges, edge_color="#CBD5E1", style="dashed", arrows=True, ax=ax)
        nx.draw_networkx_edges(G, pos, edgelist=illicit_edges, edge_color="#DC2626", width=2.2, arrows=True, ax=ax)
        edge_lbls = {(u, v): d["ch"] for u, v, d in G.edges(data=True) if d["y"] == 1}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_lbls, font_size=7, font_color="#991B1B", ax=ax)
        ax.set_title(
            f"Forensic Case Study ({cs['typology']}): THGNN={cs['anchor_thgnn_prob']:.2f} vs Raw-LGBM={cs['anchor_raw_lgb_prob']:.2f}",
            fontweight="bold",
        )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig6_laundering_case_study.png", dpi=300)
    plt.close(fig)


def save_forensics_bundle(
    artifacts_dir: Path,
    figures_dir: Path,
    benchmark_rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    typology_df: pd.DataFrame,
    trans_matrix: pd.DataFrame,
    feat_imp_df: pd.DataFrame,
    case_studies: list[dict[str, Any]],
) -> None:
    """Persist structured JSON/CSV outputs and render all report figures."""
    metrics_dir = artifacts_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    with (metrics_dir / "benchmark_results.json").open("w", encoding="utf-8") as f:
        json.dump(benchmark_rows, f, indent=2)
    with (metrics_dir / "ablation_results.json").open("w", encoding="utf-8") as f:
        json.dump(ablation_rows, f, indent=2)
    with (metrics_dir / "case_studies.json").open("w", encoding="utf-8") as f:
        json.dump(case_studies, f, indent=2)

    typology_df.to_csv(metrics_dir / "typology_recall.csv", index=False)
    trans_matrix.to_csv(metrics_dir / "channel_transitions.csv")
    feat_imp_df.to_csv(metrics_dir / "feature_importance.csv", index=False)

    generate_all_figures(
        benchmark_rows=benchmark_rows,
        ablation_rows=ablation_rows,
        typology_df=typology_df,
        trans_matrix=trans_matrix,
        feat_imp_df=feat_imp_df,
        case_studies=case_studies,
        figures_dir=figures_dir,
    )

