"""Vectorized CSR Temporal Heterogeneous Graph and Causal Neighbor Sampler.

Pure PyTorch implementation (zero C++ wheel dependencies such as pyg-lib or torch-scatter).
Uses a 24-step vectorized binary search to sample strictly past neighbors (t' < t)
across both outgoing and incoming directed multigraph edges plus Entity co-ownership links.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from src.config import MINED_FEATURE_COLS, RAW_FEATURE_COLS
from src.data.temporal_feature_mining import apply_scaler_to_matrix


@dataclass
class CSRTemporalGraph:
    """Compact tensor storage for directed temporal multigraph + entity ownership."""

    num_accounts: int
    num_entities: int
    num_edges: int

    # Edge arrays indexed by tx_id (0..E-1)
    src: torch.Tensor              # int64 [E]
    dst: torch.Tensor              # int64 [E]
    ts: torch.Tensor               # int64 [E]
    channel_id: torch.Tensor       # int64 [E]
    raw_feats: torch.Tensor        # float32 [E, D_raw]
    mined_feats: torch.Tensor      # float32 [E, D_mined]
    y: torch.Tensor                # float32 [E]
    split: torch.Tensor            # int8 [E] (0=train, 1=val, 2=test)
    pattern_id: torch.Tensor       # int32 [E]

    # Outgoing CSR sorted by (src, ts, eid)
    out_indptr: torch.Tensor       # int64 [N+1]
    out_nbrs: torch.Tensor         # int64 [E]
    out_eids: torch.Tensor         # int64 [E]
    out_ts: torch.Tensor           # int64 [E]

    # Incoming CSR sorted by (dst, ts, eid)
    in_indptr: torch.Tensor        # int64 [N+1]
    in_nbrs: torch.Tensor          # int64 [E]
    in_eids: torch.Tensor          # int64 [E]
    in_ts: torch.Tensor            # int64 [E]

    # Entity ownership CSR
    acct_to_entity: torch.Tensor   # int64 [N]
    entity_indptr: torch.Tensor    # int64 [M+1]
    entity_accts: torch.Tensor     # int64 [N]

    def to(self, device: torch.device) -> "CSRTemporalGraph":
        """Move graph tensors to target device for ultra-fast GPU sampling."""
        return CSRTemporalGraph(
            num_accounts=self.num_accounts,
            num_entities=self.num_entities,
            num_edges=self.num_edges,
            src=self.src.to(device),
            dst=self.dst.to(device),
            ts=self.ts.to(device),
            channel_id=self.channel_id.to(device),
            raw_feats=self.raw_feats.to(device),
            mined_feats=self.mined_feats.to(device),
            y=self.y.to(device),
            split=self.split.to(device),
            pattern_id=self.pattern_id.to(device),
            out_indptr=self.out_indptr.to(device),
            out_nbrs=self.out_nbrs.to(device),
            out_eids=self.out_eids.to(device),
            out_ts=self.out_ts.to(device),
            in_indptr=self.in_indptr.to(device),
            in_nbrs=self.in_nbrs.to(device),
            in_eids=self.in_eids.to(device),
            in_ts=self.in_ts.to(device),
            acct_to_entity=self.acct_to_entity.to(device),
            entity_indptr=self.entity_indptr.to(device),
            entity_accts=self.entity_accts.to(device),
        )

    def save(self, path: str | Path) -> None:
        torch.save(self.__dict__, path)

    @classmethod
    def load(cls, path: str | Path, map_location: str = "cpu") -> "CSRTemporalGraph":
        state = torch.load(path, map_location=map_location, weights_only=True)
        return cls(**state)

    def to_pyg_heterodata(self) -> Any:
        """Optional export to torch_geometric.data.HeteroData if PyG is installed."""
        from torch_geometric.data import HeteroData  # type: ignore

        data = HeteroData()
        data["account"].num_nodes = self.num_accounts
        data["entity"].num_nodes = self.num_entities
        acct_ids = torch.arange(self.num_accounts, dtype=torch.long)
        data["account", "belongs_to", "entity"].edge_index = torch.stack([acct_ids, self.acct_to_entity], dim=0)
        data["entity", "owns", "account"].edge_index = torch.stack([self.acct_to_entity, acct_ids], dim=0)
        data["account", "transacts", "account"].edge_index = torch.stack([self.src, self.dst], dim=0)
        data["account", "transacts", "account"].edge_attr = torch.cat([self.raw_feats, self.mined_feats], dim=-1)
        data["account", "transacts", "account"].edge_time = self.ts
        data["account", "transacts", "account"].channel_id = self.channel_id
        data["account", "transacts", "account"].y = self.y
        return data


def _build_directed_csr(
    key_nodes: np.ndarray,
    nbr_nodes: np.ndarray,
    ts: np.ndarray,
    num_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build CSR arrays sorted by (key_node, timestamp, eid)."""
    eids = np.arange(len(key_nodes), dtype=np.int64)
    order = np.lexsort((eids, ts, key_nodes))
    sorted_keys = key_nodes[order]
    counts = np.bincount(sorted_keys, minlength=num_nodes)
    indptr = np.zeros(num_nodes + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return (
        torch.from_numpy(indptr),
        torch.from_numpy(nbr_nodes[order].astype(np.int64)),
        torch.from_numpy(eids[order]),
        torch.from_numpy(ts[order].astype(np.int64)),
    )


def build_csr_temporal_graph(
    df: pl.DataFrame,
    accounts_map_df: pl.DataFrame,
    scaler: dict[str, dict[str, float]],
    cache_dir: str | Path | None = None,
    force_rebuild: bool = False,
) -> CSRTemporalGraph:
    """Construct and optionally cache CSRTemporalGraph from enriched Polars DataFrame."""
    cache_pt = Path(cache_dir) / "csr_temporal_graph.pt" if cache_dir else None
    if cache_pt is not None and cache_pt.exists() and not force_rebuild:
        return CSRTemporalGraph.load(cache_pt)

    df = df.sort("tx_id")
    accounts_sorted = accounts_map_df.sort("acct_id")

    num_accounts = int(accounts_sorted.height)
    acct_to_entity_np = accounts_sorted["entity_id"].to_numpy().astype(np.int64)
    num_entities = int(acct_to_entity_np.max() + 1) if num_accounts > 0 else 0

    # Entity -> accounts CSR
    ent_order = np.argsort(acct_to_entity_np, kind="stable")
    ent_counts = np.bincount(acct_to_entity_np[ent_order], minlength=num_entities)
    entity_indptr = np.zeros(num_entities + 1, dtype=np.int64)
    np.cumsum(ent_counts, out=entity_indptr[1:])

    src_np = df["src_id"].to_numpy().astype(np.int64)
    dst_np = df["dst_id"].to_numpy().astype(np.int64)
    ts_np = df["ts_sec"].to_numpy().astype(np.int64)

    out_indptr, out_nbrs, out_eids, out_ts = _build_directed_csr(src_np, dst_np, ts_np, num_accounts)
    in_indptr, in_nbrs, in_eids, in_ts = _build_directed_csr(dst_np, src_np, ts_np, num_accounts)

    raw_mat = apply_scaler_to_matrix(df, RAW_FEATURE_COLS, scaler)
    mined_mat = apply_scaler_to_matrix(df, MINED_FEATURE_COLS, scaler)

    graph = CSRTemporalGraph(
        num_accounts=num_accounts,
        num_entities=num_entities,
        num_edges=int(df.height),
        src=torch.from_numpy(src_np),
        dst=torch.from_numpy(dst_np),
        ts=torch.from_numpy(ts_np),
        channel_id=torch.from_numpy(df["channel_id"].to_numpy().astype(np.int64)),
        raw_feats=torch.from_numpy(raw_mat),
        mined_feats=torch.from_numpy(mined_mat),
        y=torch.from_numpy(df["y"].to_numpy().astype(np.float32)),
        split=torch.from_numpy(df["split"].to_numpy().astype(np.int8)),
        pattern_id=torch.from_numpy(df["pattern_id"].to_numpy().astype(np.int32)),
        out_indptr=out_indptr,
        out_nbrs=out_nbrs,
        out_eids=out_eids,
        out_ts=out_ts,
        in_indptr=in_indptr,
        in_nbrs=in_nbrs,
        in_eids=in_eids,
        in_ts=in_ts,
        acct_to_entity=torch.from_numpy(acct_to_entity_np),
        entity_indptr=torch.from_numpy(entity_indptr),
        entity_accts=torch.from_numpy(ent_order.astype(np.int64)),
    )

    if cache_pt is not None:
        cache_pt.parent.mkdir(parents=True, exist_ok=True)
        graph.save(cache_pt)
    return graph


class VectorizedCSRTemporalSampler:
    """Strictly causal 2-hop + Entity co-ownership sampler in pure PyTorch."""

    def __init__(
        self,
        graph: CSRTemporalGraph,
        k1: int = 16,
        k2: int = 8,
        k_entity: int = 8,
    ) -> None:
        self.g = graph
        self.k1 = k1
        self.k2 = k2
        self.k_entity = k_entity

    @staticmethod
    def sample_recent_past(
        node_ids: torch.Tensor,
        query_ts: torch.Tensor,
        indptr: torch.Tensor,
        nbrs: torch.Tensor,
        eids: torch.Tensor,
        ts_arr: torch.Tensor,
        k: int,
    ) -> dict[str, torch.Tensor]:
        """Vectorized binary search returning K most recent edges with ts < query_ts.

        Shapes:
            node_ids: [B], query_ts: [B]
            Returns dict with shapes [B, K]:
              nbr_ids, edge_ids, nbr_ts, delta_t, valid_mask, port_rank
        """
        device = node_ids.device
        bsz = node_ids.shape[0]
        start = indptr[node_ids]
        end = indptr[node_ids + 1]

        # 24-step binary search finds first index >= query_ts (strictly causal bound)
        lo = start.clone()
        hi = end.clone()
        max_len = max(1, int(ts_arr.shape[0] - 1))
        for _ in range(24):
            mid = (lo + hi) >> 1
            safe_mid = torch.clamp(mid, 0, max_len)
            active = lo < hi
            cond = active & (ts_arr[safe_mid] < query_ts)
            lo = torch.where(active & cond, mid + 1, lo)
            hi = torch.where(active & (~cond), mid, hi)

        # Valid causal range is [start, lo)
        # Take the K most recent neighbors: [max(start, lo - k), lo)
        offsets = torch.arange(k, device=device, dtype=torch.long).unsqueeze(0)  # [1, K]
        cand_idx = (lo.unsqueeze(1) - k) + offsets  # [B, K]
        valid = (cand_idx >= start.unsqueeze(1)) & (cand_idx < lo.unsqueeze(1))

        safe_idx = torch.clamp(cand_idx, 0, max_len)
        sampled_nbrs = torch.where(valid, nbrs[safe_idx], torch.zeros_like(safe_idx))
        sampled_eids = torch.where(valid, eids[safe_idx], torch.zeros_like(safe_idx))
        sampled_ts = torch.where(valid, ts_arr[safe_idx], query_ts.unsqueeze(1))
        delta_t = torch.where(
            valid,
            torch.clamp(query_ts.unsqueeze(1) - sampled_ts, min=0),
            torch.zeros_like(sampled_ts),
        )
        # Normalized discrete port rank (used in Ablation w/o Time2Vec)
        port_rank = (offsets.expand(bsz, k).float() + 1.0) / float(max(1, k))
        port_rank = torch.where(valid, port_rank, torch.zeros_like(port_rank))

        return {
            "nbr_ids": sampled_nbrs,
            "edge_ids": sampled_eids,
            "nbr_ts": sampled_ts,
            "delta_t": delta_t,
            "valid": valid,
            "port_rank": port_rank,
        }

    def sample_entity_siblings(self, node_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample up to k_entity sibling accounts sharing the same Entity ID."""
        device = node_ids.device
        ent_ids = self.g.acct_to_entity[node_ids]
        start = self.g.entity_indptr[ent_ids]
        end = self.g.entity_indptr[ent_ids + 1]
        offsets = torch.arange(self.k_entity, device=device, dtype=torch.long).unsqueeze(0)
        cand = start.unsqueeze(1) + offsets
        valid = cand < end.unsqueeze(1)
        max_len = max(1, self.g.entity_accts.shape[0] - 1)
        safe_idx = torch.clamp(cand, 0, max_len)
        sib_accts = torch.where(valid, self.g.entity_accts[safe_idx], node_ids.unsqueeze(1))
        # Exclude self-node when counting siblings unless it's the only account
        valid = valid & (sib_accts != node_ids.unsqueeze(1))
        return sib_accts, valid

    def _sample_node_2hop(self, node_ids: torch.Tensor, query_ts: torch.Tensor) -> dict[str, Any]:
        """Sample strictly causal 1-hop (out & in) and 2-hop neighborhoods for a batch of nodes."""
        out1 = self.sample_recent_past(
            node_ids, query_ts, self.g.out_indptr, self.g.out_nbrs, self.g.out_eids, self.g.out_ts, self.k1
        )
        in1 = self.sample_recent_past(
            node_ids, query_ts, self.g.in_indptr, self.g.in_nbrs, self.g.in_eids, self.g.in_ts, self.k1
        )

        # 2-hop outgoing & incoming around valid 1-hop neighbors (strictly t_hop2 < t_hop1)
        bsz = node_ids.shape[0]
        flat_out1_nodes = out1["nbr_ids"].reshape(-1)
        flat_out1_ts = out1["nbr_ts"].reshape(-1)
        out2_from_out1 = self.sample_recent_past(
            flat_out1_nodes, flat_out1_ts, self.g.out_indptr, self.g.out_nbrs, self.g.out_eids, self.g.out_ts, self.k2
        )
        in2_from_out1 = self.sample_recent_past(
            flat_out1_nodes, flat_out1_ts, self.g.in_indptr, self.g.in_nbrs, self.g.in_eids, self.g.in_ts, self.k2
        )

        flat_in1_nodes = in1["nbr_ids"].reshape(-1)
        flat_in1_ts = in1["nbr_ts"].reshape(-1)
        out2_from_in1 = self.sample_recent_past(
            flat_in1_nodes, flat_in1_ts, self.g.out_indptr, self.g.out_nbrs, self.g.out_eids, self.g.out_ts, self.k2
        )
        in2_from_in1 = self.sample_recent_past(
            flat_in1_nodes, flat_in1_ts, self.g.in_indptr, self.g.in_nbrs, self.g.in_eids, self.g.in_ts, self.k2
        )

        sib_accts, sib_valid = self.sample_entity_siblings(node_ids)
        sib_in1 = self.sample_recent_past(
            sib_accts.reshape(-1),
            query_ts.unsqueeze(1).expand(bsz, self.k_entity).reshape(-1),
            self.g.in_indptr,
            self.g.in_nbrs,
            self.g.in_eids,
            self.g.in_ts,
            self.k2,
        )
        sib_out1 = self.sample_recent_past(
            sib_accts.reshape(-1),
            query_ts.unsqueeze(1).expand(bsz, self.k_entity).reshape(-1),
            self.g.out_indptr,
            self.g.out_nbrs,
            self.g.out_eids,
            self.g.out_ts,
            self.k2,
        )

        return {
            "out1": out1,
            "in1": in1,
            "out2_from_out1": out2_from_out1,
            "in2_from_out1": in2_from_out1,
            "out2_from_in1": out2_from_in1,
            "in2_from_in1": in2_from_in1,
            "sib_accts": sib_accts,
            "sib_valid": sib_valid,
            "sib_in1": sib_in1,
            "sib_out1": sib_out1,
        }

    def sample_edge_batch(self, edge_ids: torch.Tensor) -> dict[str, Any]:
        """Sample causal 2-hop heterogeneous neighborhoods for both endpoints of target edges."""
        src = self.g.src[edge_ids]
        dst = self.g.dst[edge_ids]
        ts = self.g.ts[edge_ids]
        return {
            "edge_ids": edge_ids,
            "src": src,
            "dst": dst,
            "ts": ts,
            "channel_id": self.g.channel_id[edge_ids],
            "raw_feats": self.g.raw_feats[edge_ids],
            "mined_feats": self.g.mined_feats[edge_ids],
            "y": self.g.y[edge_ids],
            "src_ctx": self._sample_node_2hop(src, ts),
            "dst_ctx": self._sample_node_2hop(dst, ts),
        }

