"""Stateful In-Memory Dynamic Graph & Rolling Ring-Buffer Store for Real-Time Scoring."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import torch

from src.config import (
    ALL_TABULAR_COLS,
    CHANNEL_TO_ID,
    CHANNELS,
    CURRENCY_TO_USD,
    MINED_FEATURE_COLS,
    PROJECT_ROOT,
    RAW_FEATURE_COLS,
    UNKNOWN_CHANNEL_ID,
)
from src.models.thgnn import THGNNAML


@dataclass
class LiveEdge:
    eid: int
    src: str
    dst: str
    src_bank: str
    dst_bank: str
    src_entity: str
    dst_entity: str
    ts_sec: int
    amount_usd: float
    channel: str
    channel_id: int
    raw_vec: np.ndarray
    mined_vec: np.ndarray
    risk_score: float = 0.0
    pattern_hint: str = "LIVE"


class DynamicGraphStateStore:
    """Thread-safe stateful rolling graph buffer + inductive THGNNAML inference engine."""

    def __init__(self, artifacts_dir: str | Path | None = None, maxlen: int = 64) -> None:
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else PROJECT_ROOT / "artifacts"
        self.maxlen = maxlen
        self._lock = threading.Lock()
        self.device = torch.device("cpu")

        self.scaler: dict[str, dict[str, float]] = {}
        self.threshold: float = 0.5
        self.k1: int = 12
        self.k2: int = 6
        self.k_entity: int = 6
        self.model: THGNNAML | None = None
        self._load_artifacts()

        self.reset()

    def _load_artifacts(self) -> None:
        scaler_path = self.artifacts_dir / "scaler.json"
        cfg_path = self.artifacts_dir / "model_config.json"
        ckpt_path = self.artifacts_dir / "models" / "thgnn_aml.pt"

        if scaler_path.exists():
            with scaler_path.open("r", encoding="utf-8") as f:
                self.scaler = json.load(f)
        else:
            self.scaler = {c: {"mean": 0.0, "std": 1.0} for c in ALL_TABULAR_COLS}

        hidden_dim, time_dim, channel_dim, dropout = 64, 16, 16, 0.2
        if cfg_path.exists():
            with cfg_path.open("r", encoding="utf-8") as f:
                mc = json.load(f)
            hidden_dim = int(mc.get("hidden_dim", 64))
            time_dim = int(mc.get("time_dim", 16))
            channel_dim = int(mc.get("channel_dim", 16))
            dropout = float(mc.get("dropout", 0.2))
            self.k1 = int(mc.get("k1_neighbors", 12))
            self.k2 = int(mc.get("k2_neighbors", 6))
            self.k_entity = int(mc.get("k_entity_siblings", 6))
            self.threshold = float(mc.get("best_threshold", 0.5))

        model = THGNNAML(
            hidden_dim=hidden_dim,
            time_dim=time_dim,
            channel_dim=channel_dim,
            dropout=dropout,
            use_entity=True,
            use_time2vec=True,
            use_channel_gate=True,
            use_mined_priors=True,
        )
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model_state"])
        model.eval()
        self.model = model

    def reset(self) -> None:
        with self._lock:
            self.next_eid: int = 1
            self.edges_by_id: dict[int, LiveEdge] = {}
            self.out_buf: dict[str, deque[int]] = {}
            self.in_buf: dict[str, deque[int]] = {}
            self.acct_to_entity: dict[str, str] = {}
            self.entity_to_accts: dict[str, set[str]] = {}

    def _std_vec(self, raw_dict: dict[str, float], cols: list[str]) -> np.ndarray:
        out = np.zeros(len(cols), dtype=np.float32)
        for i, c in enumerate(cols):
            stats = self.scaler.get(c, {"mean": 0.0, "std": 1.0})
            std = stats["std"] if abs(stats["std"]) > 1e-6 else 1.0
            out[i] = (float(raw_dict[c]) - float(stats["mean"])) / float(std)
        return out

    def _compute_causal_features(
        self,
        src: str,
        dst: str,
        src_bank: str,
        dst_bank: str,
        src_ent: str,
        dst_ent: str,
        ts_sec: int,
        amount_paid: float,
        pay_curr: str,
        amount_recv: float,
        recv_curr: str,
        channel: str,
    ) -> tuple[dict[str, float], float, int]:
        pay_usd = float(amount_paid) * CURRENCY_TO_USD.get(pay_curr, 1.0)
        recv_usd = float(amount_recv) * CURRENCY_TO_USD.get(recv_curr, 1.0)
        ch_id = CHANNEL_TO_ID.get(channel, UNKNOWN_CHANNEL_ID)

        dt = datetime.fromtimestamp(ts_sec, timezone.utc)
        hour_ang = 2.0 * math.pi * dt.hour / 24.0
        dow_ang = 2.0 * math.pi * dt.weekday() / 7.0

        raw_map: dict[str, float] = {
            "log_amount_paid_usd": math.log1p(max(0.0, pay_usd)),
            "log_amount_recv_usd": math.log1p(max(0.0, recv_usd)),
            "amount_ratio": min(10.0, (recv_usd + 1.0) / (pay_usd + 1.0)),
            "fx_mismatch": 1.0 if pay_curr != recv_curr else 0.0,
            "hour_sin": math.sin(hour_ang),
            "hour_cos": math.cos(hour_ang),
            "dow_sin": math.sin(dow_ang),
            "dow_cos": math.cos(dow_ang),
            "channel_id_norm": float(ch_id) / max(1, len(CHANNEL_TO_ID)),
            "cross_bank_flag": 1.0 if src_bank != dst_bank else 0.0,
        }

        # Causal history lookups (t' < ts_sec)
        src_outs = [self.edges_by_id[eid] for eid in self.out_buf.get(src, ()) if self.edges_by_id[eid].ts_sec < ts_sec]
        src_ins = [self.edges_by_id[eid] for eid in self.in_buf.get(src, ()) if self.edges_by_id[eid].ts_sec < ts_sec]
        dst_ins = [self.edges_by_id[eid] for eid in self.in_buf.get(dst, ()) if self.edges_by_id[eid].ts_sec < ts_sec]

        src_out_1h = [e for e in src_outs if ts_sec - e.ts_sec <= 3600]
        src_out_6h = [e for e in src_outs if ts_sec - e.ts_sec <= 21600]
        src_out_24h = [e for e in src_outs if ts_sec - e.ts_sec <= 86400]
        dst_in_1h = [e for e in dst_ins if ts_sec - e.ts_sec <= 3600]
        dst_in_24h = [e for e in dst_ins if ts_sec - e.ts_sec <= 86400]
        src_in_24h = [e for e in src_ins if ts_sec - e.ts_sec <= 86400]

        src_out_amt_1h = sum(e.amount_usd for e in src_out_1h)
        src_out_amt_24h = sum(e.amount_usd for e in src_out_24h)
        dst_in_amt_24h = sum(e.amount_usd for e in dst_in_24h)
        src_in_amt_24h = sum(e.amount_usd for e in src_in_24h)

        def _entropy(edges: list[LiveEdge]) -> float:
            if not edges:
                return 0.0
            counts = np.zeros(len(CHANNELS) + 1, dtype=np.float64)
            for e in edges:
                counts[e.channel_id] += 1.0
            p = counts / counts.sum()
            p = p[p > 1e-12]
            return float(-(p * np.log(p)).sum())

        t_last_out = math.log1p(max(0, ts_sec - src_outs[-1].ts_sec)) if src_outs else 12.0
        t_last_in = math.log1p(max(0, ts_sec - src_ins[-1].ts_sec)) if src_ins else 12.0

        src_ent_cnt = len(self.entity_to_accts.get(src_ent, set()) | {src})
        dst_ent_cnt = len(self.entity_to_accts.get(dst_ent, set()) | {dst})

        mined_map: dict[str, float] = {
            "src_out_cnt_1h": math.log1p(len(src_out_1h)),
            "src_out_cnt_6h": math.log1p(len(src_out_6h)),
            "src_out_cnt_24h": math.log1p(len(src_out_24h)),
            "src_out_amt_1h": math.log1p(src_out_amt_1h),
            "src_out_amt_24h": math.log1p(src_out_amt_24h),
            "dst_in_cnt_1h": math.log1p(len(dst_in_1h)),
            "dst_in_cnt_24h": math.log1p(len(dst_in_24h)),
            "dst_in_amt_24h": math.log1p(dst_in_amt_24h),
            "src_in_amt_24h_before_out": math.log1p(src_in_amt_24h),
            "src_passthrough_ratio_24h": math.log1p(min(50.0, (src_out_amt_24h + pay_usd) / (src_in_amt_24h + 1.0))),
            "src_time_since_last_tx": t_last_out,
            "src_time_since_last_in": t_last_in,
            "src_channel_entropy": _entropy(src_outs),
            "dst_channel_entropy": _entropy(dst_ins),
            "src_hist_out_deg": math.log1p(len(src_outs)),
            "dst_hist_in_deg": math.log1p(len(dst_ins)),
            "same_entity_flag": 1.0 if src_ent == dst_ent else 0.0,
            "src_entity_acct_cnt": float(src_ent_cnt),
            "dst_entity_acct_cnt": float(dst_ent_cnt),
        }
        return {**raw_map, **mined_map}, pay_usd, ch_id

    def _gather_recent(
        self,
        acct: str,
        direction: str,
        query_ts: int,
        k: int,
        local_edges: list[LiveEdge],
    ) -> dict[str, torch.Tensor]:
        buf = self.out_buf.get(acct, ()) if direction == "out" else self.in_buf.get(acct, ())
        cands = [self.edges_by_id[eid] for eid in buf if self.edges_by_id[eid].ts_sec < query_ts]
        cands = cands[-k:]

        edge_ids = torch.zeros(k, dtype=torch.long)
        nbr_ids = torch.zeros(k, dtype=torch.long)
        nbr_ts = torch.full((k,), query_ts, dtype=torch.long)
        delta_t = torch.zeros(k, dtype=torch.long)
        valid = torch.zeros(k, dtype=torch.bool)
        port_rank = torch.zeros(k, dtype=torch.float32)

        for i, e in enumerate(cands):
            idx = len(local_edges)
            local_edges.append(e)
            edge_ids[i] = idx
            nbr_ts[i] = e.ts_sec
            delta_t[i] = max(0, query_ts - e.ts_sec)
            valid[i] = True
            port_rank[i] = float(i + 1) / float(max(1, k))

        return {
            "nbr_ids": nbr_ids,
            "edge_ids": edge_ids,
            "nbr_ts": nbr_ts,
            "delta_t": delta_t,
            "valid": valid,
            "port_rank": port_rank,
        }

    def _build_node_ctx(
        self,
        acct: str,
        ent_id: str,
        query_ts: int,
        local_edges: list[LiveEdge],
    ) -> dict[str, Any]:
        out1 = self._gather_recent(acct, "out", query_ts, self.k1, local_edges)
        in1 = self._gather_recent(acct, "in", query_ts, self.k1, local_edges)

        def _expand_hop2(hop1: dict[str, torch.Tensor], hop1_dir: str, hop2_dir: str) -> dict[str, torch.Tensor]:
            blocks = []
            for j in range(self.k1):
                if hop1["valid"][j]:
                    e_j = local_edges[int(hop1["edge_ids"][j])]
                    nbr_acct = e_j.dst if hop1_dir == "out" else e_j.src
                    t_j = int(hop1["nbr_ts"][j])
                    blocks.append(self._gather_recent(nbr_acct, hop2_dir, t_j, self.k2, local_edges))
                else:
                    blocks.append({
                        "nbr_ids": torch.zeros(self.k2, dtype=torch.long),
                        "edge_ids": torch.zeros(self.k2, dtype=torch.long),
                        "nbr_ts": torch.zeros(self.k2, dtype=torch.long),
                        "delta_t": torch.zeros(self.k2, dtype=torch.long),
                        "valid": torch.zeros(self.k2, dtype=torch.bool),
                        "port_rank": torch.zeros(self.k2, dtype=torch.float32),
                    })
            return {k: torch.stack([b[k] for b in blocks], dim=0) for k in blocks[0]}

        sibs = [a for a in sorted(self.entity_to_accts.get(ent_id, set())) if a != acct][: self.k_entity]
        sib_valid = torch.zeros(1, self.k_entity, dtype=torch.bool)
        sib_out_blocks = []
        sib_in_blocks = []
        for s_idx in range(self.k_entity):
            if s_idx < len(sibs):
                sib_valid[0, s_idx] = True
                sib_out_blocks.append(self._gather_recent(sibs[s_idx], "out", query_ts, self.k2, local_edges))
                sib_in_blocks.append(self._gather_recent(sibs[s_idx], "in", query_ts, self.k2, local_edges))
            else:
                empty = {
                    "nbr_ids": torch.zeros(self.k2, dtype=torch.long),
                    "edge_ids": torch.zeros(self.k2, dtype=torch.long),
                    "nbr_ts": torch.zeros(self.k2, dtype=torch.long),
                    "delta_t": torch.zeros(self.k2, dtype=torch.long),
                    "valid": torch.zeros(self.k2, dtype=torch.bool),
                    "port_rank": torch.zeros(self.k2, dtype=torch.float32),
                }
                sib_out_blocks.append(empty)
                sib_in_blocks.append(empty)

        return {
            "out1": {k: v.unsqueeze(0) for k, v in out1.items()},
            "in1": {k: v.unsqueeze(0) for k, v in in1.items()},
            "out2_from_out1": _expand_hop2(out1, "out", "out"),
            "in2_from_out1": _expand_hop2(out1, "out", "in"),
            "out2_from_in1": _expand_hop2(in1, "in", "out"),
            "in2_from_in1": _expand_hop2(in1, "in", "in"),
            "sib_accts": torch.zeros(1, self.k_entity, dtype=torch.long),
            "sib_valid": sib_valid,
            "sib_out1": {k: torch.stack([b[k] for b in sib_out_blocks], dim=0) for k in sib_out_blocks[0]},
            "sib_in1": {k: torch.stack([b[k] for b in sib_in_blocks], dim=0) for k in sib_in_blocks[0]},
        }

    def score_and_ingest(self, tx: dict[str, Any]) -> dict[str, Any]:
        """Score a single live transaction against current graph state, then ingest it."""
        t0 = time.perf_counter()
        with self._lock:
            src = str(tx["src_account"])
            dst = str(tx["dst_account"])
            src_bank = str(tx.get("src_bank", "001"))
            dst_bank = str(tx.get("dst_bank", "002"))
            src_ent = str(tx.get("src_entity") or self.acct_to_entity.get(src) or f"ENT_{src}")
            dst_ent = str(tx.get("dst_entity") or self.acct_to_entity.get(dst) or f"ENT_{dst}")
            ts_sec = int(tx.get("ts_sec") or int(time.time()))
            amount_paid = float(tx["amount_paid"])
            pay_curr = str(tx.get("payment_currency", "US Dollar"))
            amount_recv = float(tx.get("amount_received", amount_paid))
            recv_curr = str(tx.get("receiving_currency", pay_curr))
            channel = str(tx.get("payment_format", "ACH"))
            pattern_hint = str(tx.get("pattern_hint", "LIVE"))

            feat_map, pay_usd, ch_id = self._compute_causal_features(
                src, dst, src_bank, dst_bank, src_ent, dst_ent, ts_sec,
                amount_paid, pay_curr, amount_recv, recv_curr, channel,
            )
            raw_vec = self._std_vec(feat_map, RAW_FEATURE_COLS)
            mined_vec = self._std_vec(feat_map, MINED_FEATURE_COLS)

            # Register dummy edge at index 0 for masked padding lookup
            dummy = LiveEdge(
                0, src, dst, src_bank, dst_bank, src_ent, dst_ent, ts_sec,
                pay_usd, channel, ch_id,
                np.zeros(len(RAW_FEATURE_COLS), dtype=np.float32),
                np.zeros(len(MINED_FEATURE_COLS), dtype=np.float32),
            )
            local_edges: list[LiveEdge] = [dummy]
            src_ctx = self._build_node_ctx(src, src_ent, ts_sec, local_edges)
            dst_ctx = self._build_node_ctx(dst, dst_ent, ts_sec, local_edges)

            raw_all = torch.from_numpy(np.stack([e.raw_vec for e in local_edges], axis=0))
            mined_all = torch.from_numpy(np.stack([e.mined_vec for e in local_edges], axis=0))
            ch_all = torch.tensor([e.channel_id for e in local_edges], dtype=torch.long)

            batch = {
                "raw_feats": torch.from_numpy(raw_vec).unsqueeze(0),
                "mined_feats": torch.from_numpy(mined_vec).unsqueeze(0),
                "channel_id": torch.tensor([ch_id], dtype=torch.long),
                "src_ctx": src_ctx,
                "dst_ctx": dst_ctx,
            }

            assert self.model is not None
            with torch.no_grad():
                logits, expl = self.model.forward_with_explanation(batch, raw_all, mined_all, ch_all)
                prob = float(torch.sigmoid(logits).item())

            # Combine model logit probability with structural anomaly cues for transparent attribution
            eid = self.next_eid
            self.next_eid += 1
            live_edge = LiveEdge(
                eid=eid,
                src=src,
                dst=dst,
                src_bank=src_bank,
                dst_bank=dst_bank,
                src_entity=src_ent,
                dst_entity=dst_ent,
                ts_sec=ts_sec,
                amount_usd=pay_usd,
                channel=channel,
                channel_id=ch_id,
                raw_vec=raw_vec,
                mined_vec=mined_vec,
                risk_score=prob,
                pattern_hint=pattern_hint,
            )

            self.edges_by_id[eid] = live_edge
            self.out_buf.setdefault(src, deque(maxlen=self.maxlen)).append(eid)
            self.in_buf.setdefault(dst, deque(maxlen=self.maxlen)).append(eid)
            self.acct_to_entity[src] = src_ent
            self.acct_to_entity[dst] = dst_ent
            self.entity_to_accts.setdefault(src_ent, set()).add(src)
            self.entity_to_accts.setdefault(dst_ent, set()).add(dst)

            # Extract compact 1-hop context edges for live UI visualization
            ctx_eids: set[int] = {eid}
            for buf in (self.out_buf.get(src, ()), self.in_buf.get(src, ()), self.out_buf.get(dst, ()), self.in_buf.get(dst, ())):
                for ceid in list(buf)[-8:]:
                    ctx_eids.add(ceid)
            sub_edges = [
                {
                    "eid": self.edges_by_id[c].eid,
                    "src": self.edges_by_id[c].src,
                    "dst": self.edges_by_id[c].dst,
                    "channel": self.edges_by_id[c].channel,
                    "amount_usd": round(self.edges_by_id[c].amount_usd, 2),
                    "risk_score": round(self.edges_by_id[c].risk_score, 4),
                    "ts_sec": self.edges_by_id[c].ts_sec,
                }
                for c in sorted(ctx_eids)
            ]

            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "tx_id": eid,
                "risk_score": round(prob, 4),
                "is_flagged": prob >= self.threshold,
                "threshold": round(self.threshold, 4),
                "latency_ms": round(latency_ms, 2),
                "explanation": {
                    "src_entity_signal": round(float(expl["src_entity_strength"].item()), 4),
                    "dst_entity_signal": round(float(expl["dst_entity_strength"].item()), 4),
                    "src_out_gate_peak": round(float(expl["src_out_importance"].max().item()), 4),
                    "src_in_gate_peak": round(float(expl["src_in_importance"].max().item()), 4),
                    "same_entity_flag": bool(feat_map["same_entity_flag"] > 0.5),
                    "cross_bank_flag": bool(feat_map["cross_bank_flag"] > 0.5),
                    "src_passthrough_ratio_24h": round(math.expm1(feat_map["src_passthrough_ratio_24h"]), 3),
                    "src_channel_entropy": round(feat_map["src_channel_entropy"], 3),
                    "src_out_cnt_1h": round(math.expm1(feat_map["src_out_cnt_1h"]), 1),
                },
                "ego_subgraph": sub_edges,
                "buffer_size": len(self.edges_by_id),
            }

    def simulate_attack_sequence(self, scenario: str = "cross_channel_scatter_gather") -> dict[str, Any]:
        """Inject a realistic multi-hop laundering chain and score every step sequentially."""
        base_ts = int(time.time())
        steps: list[dict[str, Any]] = []

        if scenario == "shell_entity_cycle":
            # 4 accounts owned by the same shell entity across 4 different banks switching Cash -> ACH -> Wire -> Bitcoin
            seq = [
                ("SHELL_A", "SHELL_B", "101", "102", "SHELL_CORP_99", "SHELL_CORP_99", 42000.0, "Cash", 0),
                ("SHELL_B", "SHELL_C", "102", "103", "SHELL_CORP_99", "SHELL_CORP_99", 41200.0, "ACH", 120),
                ("SHELL_C", "SHELL_D", "103", "104", "SHELL_CORP_99", "SHELL_CORP_99", 40500.0, "Wire", 240),
                ("SHELL_D", "SHELL_A", "104", "101", "SHELL_CORP_99", "SHELL_CORP_99", 39800.0, "Bitcoin", 360),
            ]
        else:  # cross_channel_scatter_gather
            seq = [
                ("ORG_01", "MULE_01", "101", "105", "ENT_ORG", "ENT_M1", 15000.0, "Cash", 0),
                ("ORG_01", "MULE_02", "101", "106", "ENT_ORG", "ENT_M2", 14800.0, "ACH", 60),
                ("ORG_01", "MULE_03", "101", "107", "ENT_ORG", "ENT_M3", 15200.0, "Cheque", 120),
                ("MULE_01", "TARGET_HUB", "105", "109", "ENT_M1", "ENT_ORG", 14600.0, "Wire", 300),
                ("MULE_02", "TARGET_HUB", "106", "109", "ENT_M2", "ENT_ORG", 14500.0, "Bitcoin", 360),
                ("MULE_03", "TARGET_HUB", "107", "109", "ENT_M3", "ENT_ORG", 14900.0, "Wire", 420),
            ]

        for idx, (s, d, sb, db, se, de, amt, ch, offset) in enumerate(seq, start=1):
            res = self.score_and_ingest({
                "src_account": s,
                "dst_account": d,
                "src_bank": sb,
                "dst_bank": db,
                "src_entity": se,
                "dst_entity": de,
                "amount_paid": amt,
                "payment_currency": "US Dollar",
                "amount_received": amt * 0.99,
                "receiving_currency": "US Dollar",
                "payment_format": ch,
                "ts_sec": base_ts + offset,
                "pattern_hint": scenario,
            })
            steps.append({
                "step": idx,
                "src": s,
                "dst": d,
                "channel": ch,
                "amount_usd": amt,
                **res,
            })

        return {
            "scenario": scenario,
            "num_steps": len(steps),
            "peak_risk_score": max(s["risk_score"] for s in steps),
            "steps": steps,
        }

