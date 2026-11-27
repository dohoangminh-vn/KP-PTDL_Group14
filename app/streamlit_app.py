"""AML Multi-Channel Forensic Investigator — Streamlit Interactive Dashboard."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import httpx
import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.state_store import DynamicGraphStateStore
from src.config import CHANNELS

st.set_page_config(
    page_title="THGNN-AML | Multi-Channel Forensic Investigator",
    page_icon="🕵️",
    layout="wide",
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
API_URL = os.environ.get("THGNN_API_URL", "http://localhost:8000")

CHANNEL_COLORS = {
    "ACH": "#0EA5E9",
    "Wire": "#EF4444",
    "Cheque": "#F59E0B",
    "Credit Card": "#8B5CF6",
    "Cash": "#10B981",
    "Bitcoin": "#EC4899",
    "Reinvestment": "#64748B",
}


@st.cache_resource
def get_local_store() -> DynamicGraphStateStore:
    return DynamicGraphStateStore(artifacts_dir=ARTIFACTS_DIR)


def _load_json(path: Path, default: list | dict) -> list | dict:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _call_api_or_local(endpoint: str, method: str = "POST", payload: dict | None = None) -> dict:
    try:
        with httpx.Client(timeout=3.0) as client:
            if method == "POST":
                resp = client.post(f"{API_URL}{endpoint}", json=payload or {})
            else:
                resp = client.get(f"{API_URL}{endpoint}")
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        pass

    store = get_local_store()
    if endpoint == "/api/v1/transactions/score":
        return store.score_and_ingest(payload or {})
    if endpoint == "/api/v1/simulations/attack":
        return store.simulate_attack_sequence(scenario=(payload or {}).get("scenario", "cross_channel_scatter_gather"))
    if endpoint == "/api/v1/state/reset":
        store.reset()
        return {"status": "reset", "buffer_size": 0}
    return {}


def _render_subgraph(nodes: list[dict], edges: list[dict], title: str) -> go.Figure:
    G = nx.DiGraph()
    for n in nodes:
        G.add_node(n["id"], label=n["label"], entity=n["entity_id"])
    for e in edges:
        G.add_edge(e["src_id"], e["dst_id"], **e)

    pos = nx.spring_layout(G, seed=42, k=1.4)
    fig = go.Figure()

    # Draw edges colored by payment channel
    for e in edges:
        x0, y0 = pos[e["src_id"]]
        x1, y1 = pos[e["dst_id"]]
        ch = e.get("channel", "ACH")
        is_illicit = e.get("y", 0) == 1
        color = "#DC2626" if is_illicit else CHANNEL_COLORS.get(ch, "#94A3B8")
        width = 3.2 if is_illicit else 1.4
        dash = "solid" if is_illicit else "dot"
        fig.add_trace(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line={"width": width, "color": color, "dash": dash},
                hoverinfo="text",
                text=f"{e['src']} -> {e['dst']} | {ch} | ${e['amount_usd']:,.2f} | THGNN={e.get('thgnn_prob', e.get('risk_score', 0)):.3f}",
                showlegend=False,
            )
        )

    # Group nodes by Entity ID so shared shell-company accounts stand out
    unique_entities = sorted({n["entity_id"] for n in nodes})
    ent_palette = px.colors.qualitative.Set2
    node_x, node_y, node_text, node_color = [], [], [], []
    for n in nodes:
        x, y = pos[n["id"]]
        node_x.append(x)
        node_y.append(y)
        node_text.append(f"Account: {n['label']}<br>Entity ID: {n['entity_id']}")
        node_color.append(ent_palette[unique_entities.index(n["entity_id"]) % len(ent_palette)])

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=[n["label"][-6:] for n in nodes],
            textposition="top center",
            hoverinfo="text",
            hovertext=node_text,
            marker={"size": 16, "color": node_color, "line": {"width": 1.5, "color": "#0F172A"}},
            showlegend=False,
        )
    )
    fig.update_layout(
        title=title,
        height=480,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        plot_bgcolor="#F8FAFC",
    )
    return fig


st.title("THGNN-AML: Multi-Channel Money Laundering & Fraud Investigator")
st.caption(
    "Channel-Gated Continuous-Time Heterogeneous Graph Neural Network | "
    "Entity Co-Ownership + Causal Polars Graph Mining + Live Stateful Scoring"
)

bench_data = _load_json(METRICS_DIR / "benchmark_results.json", [])
abl_data = _load_json(METRICS_DIR / "ablation_results.json", [])
case_studies = _load_json(METRICS_DIR / "case_studies.json", [])

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Executive Benchmark & Ablation",
    "2. 8-Typology & Cross-Channel Forensics",
    "3. Interactive Subgraph Motif Explorer",
    "4. Live Stateful Scoring & Attack Simulator",
])

with tab1:
    if not bench_data:
        st.warning("No metrics found yet. Run `python -m src.training.run_experiments --mode synthetic` first.")
    else:
        bdf = pd.DataFrame(bench_data)
        best_row = bdf.iloc[-1]
        base_row = bdf.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("THGNN-AML Minority F1", f"{best_row['minority_f1']:.4f}", f"{best_row['minority_f1'] - base_row['minority_f1']:+.4f} vs Raw LGBM")
        c2.metric("THGNN-AML PR-AUC", f"{best_row['pr_auc']:.4f}", f"{best_row['pr_auc'] - base_row['pr_auc']:+.4f} vs Raw LGBM")
        c3.metric("Recall @ Top 1%", f"{best_row['recall_at_1pct']:.4f}")
        c4.metric("Optimal Threshold", f"{best_row['best_threshold']:.4f}")

        col_l, col_r = st.columns(2)
        with col_l:
            melted = bdf.melt(id_vars="model", value_vars=["minority_f1", "pr_auc", "recall_at_1pct"], var_name="Metric", value_name="Score")
            fig_b = px.bar(melted, x="Metric", y="Score", color="model", barmode="group", title="4-Tier Model Progression (Test Split)")
            st.plotly_chart(fig_b, use_container_width=True)
        with col_r:
            if abl_data:
                adf = pd.DataFrame(abl_data)
                melted_a = adf.melt(id_vars="variant", value_vars=["minority_f1", "pr_auc"], var_name="Metric", value_name="Score")
                fig_a = px.bar(melted_a, x="variant", y="Score", color="Metric", barmode="group", title="Ablation Study: Component Contribution")
                st.plotly_chart(fig_a, use_container_width=True)

        st.subheader("Detailed Benchmark Table")
        st.dataframe(bdf, use_container_width=True, hide_index=True)

with tab2:
    typo_path = METRICS_DIR / "typology_recall.csv"
    trans_path = METRICS_DIR / "channel_transitions.csv"
    imp_path = METRICS_DIR / "feature_importance.csv"

    col_a, col_b = st.columns(2)
    with col_a:
        if typo_path.exists():
            tdf = pd.read_csv(typo_path)
            t_sub = tdf[tdf["typology"] != "ALL_ILLICIT"].set_index("typology")
            m_cols = [c for c in t_sub.columns if c != "support"]
            fig_t = px.imshow(
                t_sub[m_cols].astype(float),
                text_auto=".2f",
                color_continuous_scale="YlGnBu",
                zmin=0,
                zmax=1,
                title="Recall Breakdown Across All 8 IBM AML Typologies",
            )
            st.plotly_chart(fig_t, use_container_width=True)
    with col_b:
        if trans_path.exists():
            tr_df = pd.read_csv(trans_path, index_col=0)
            fig_tr = px.imshow(
                tr_df.astype(float),
                text_auto=".2f",
                color_continuous_scale="OrRd",
                title="Cross-Channel Laundering Transition P(Out | In)",
            )
            st.plotly_chart(fig_tr, use_container_width=True)

    if imp_path.exists():
        idf = pd.read_csv(imp_path).head(15).iloc[::-1]
        fig_i = px.bar(idf, x="gain", y="feature", orientation="h", title="Top Causal Graph & Temporal Features (GFP-Lite Gain)")
        st.plotly_chart(fig_i, use_container_width=True)

with tab3:
    if not case_studies:
        st.info("No extracted case studies found yet.")
    else:
        labels = [f"Case #{c['case_id']} — {c['typology']} (THGNN={c['anchor_thgnn_prob']:.3f} vs Raw={c['anchor_raw_lgb_prob']:.3f})" for c in case_studies]
        sel_idx = st.selectbox("Select Detected Multi-Channel Laundering Subgraph", range(len(labels)), format_func=lambda i: labels[i])
        cs = case_studies[sel_idx]
        fig_g = _render_subgraph(cs["nodes"], cs["edges"], title=f"Typology: {cs['typology']} (Node color = Entity ID; Red solid = Illicit)")
        st.plotly_chart(fig_g, use_container_width=True)
        st.dataframe(pd.DataFrame(cs["edges"]), use_container_width=True, hide_index=True)

with tab4:
    st.markdown(
        "Submit single transactions or trigger an **End-to-End Multi-Hop Laundering Attack** against the "
        "**Stateful In-Memory Graph Buffer** (`FastAPI` + `THGNNAML` inductive inference)."
    )
    col_sim, col_reset = st.columns([3, 1])
    with col_sim:
        scenario = st.selectbox(
            "Select Multi-Hop Attack Simulation Scenario",
            ["cross_channel_scatter_gather", "shell_entity_cycle"],
        )
    with col_reset:
        st.write("")
        if st.button("Reset Graph State", use_container_width=True):
            _call_api_or_local("/api/v1/state/reset", method="POST")
            st.success("Stateful ring buffer cleared.")

    if st.button("Run Multi-Hop Laundering Simulation", type="primary"):
        sim_res = _call_api_or_local("/api/v1/simulations/attack", method="POST", payload={"scenario": scenario})
        steps_df = pd.DataFrame([
            {
                "Step": s["step"],
                "Source": s["src"],
                "Destination": s["dst"],
                "Channel": s["channel"],
                "Amount (USD)": s["amount_usd"],
                "Risk Score": s["risk_score"],
                "Flagged": s["is_flagged"],
                "Latency (ms)": s["latency_ms"],
                "Same Entity": s["explanation"]["same_entity_flag"],
                "Pass-Through 24h": s["explanation"]["src_passthrough_ratio_24h"],
                "Channel Entropy": s["explanation"]["src_channel_entropy"],
            }
            for s in sim_res.get("steps", [])
        ])
        st.metric("Peak Sequence Risk Score", f"{sim_res.get('peak_risk_score', 0):.4f}")
        fig_seq = px.line(steps_df, x="Step", y="Risk Score", markers=True, hover_data=["Channel", "Source", "Destination"], title="Real-Time Risk Escalation Across Multi-Channel Hops")
        st.plotly_chart(fig_seq, use_container_width=True)
        st.dataframe(steps_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Score Custom Single Transaction")
    with st.form("single_tx_form"):
        c1, c2, c3, c4 = st.columns(4)
        src_acct = c1.text_input("Source Account", "ACCT_A_01")
        dst_acct = c2.text_input("Destination Account", "ACCT_B_09")
        src_ent = c3.text_input("Source Entity ID", "ENT_SHELL_77")
        dst_ent = c4.text_input("Destination Entity ID", "ENT_SHELL_77")
        c5, c6, c7, c8 = st.columns(4)
        amt = c5.number_input("Amount Paid (USD)", min_value=1.0, value=25000.0)
        ch = c6.selectbox("Payment Format", CHANNELS, index=5)
        sb = c7.text_input("From Bank", "101")
        db = c8.text_input("To Bank", "109")
        submitted = st.form_submit_button("Score Transaction")

    if submitted:
        res = _call_api_or_local(
            "/api/v1/transactions/score",
            method="POST",
            payload={
                "src_account": src_acct,
                "dst_account": dst_acct,
                "src_bank": sb,
                "dst_bank": db,
                "src_entity": src_ent,
                "dst_entity": dst_ent,
                "amount_paid": amt,
                "payment_format": ch,
            },
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Risk Score", f"{res['risk_score']:.4f}")
        m2.metric("Alert Status", "FLAGGED" if res["is_flagged"] else "CLEAR")
        m3.metric("Inference Latency", f"{res['latency_ms']:.2f} ms")
        m4.metric("Graph Buffer Edges", res["buffer_size"])
        st.json(res["explanation"])

