"""Tier 3: Homogeneous Directed Edge-GAT Baseline (w/o Entity, Time2Vec, Channel Gate)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CHANNELS, RAW_FEATURE_COLS


class DirectedEdgeGATLayer(nn.Module):
    """Standard directed edge-aware GAT aggregation over outgoing + incoming neighbors."""

    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.msg_out = nn.Linear(hidden_dim + edge_dim, hidden_dim)
        self.msg_in = nn.Linear(hidden_dim + edge_dim, hidden_dim)
        self.attn_out = nn.Linear(hidden_dim + edge_dim, 1)
        self.attn_in = nn.Linear(hidden_dim + edge_dim, 1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_dim * 2, hidden_dim)

    def _agg(
        self,
        nbr_h: torch.Tensor,
        edge_f: torch.Tensor,
        valid: torch.Tensor,
        msg_lin: nn.Linear,
        attn_lin: nn.Linear,
    ) -> torch.Tensor:
        cat = torch.cat([nbr_h, edge_f], dim=-1)
        msgs = F.gelu(msg_lin(cat))
        scores = F.leaky_relu(attn_lin(cat).squeeze(-1), negative_slope=0.2)
        scores = scores.masked_fill(~valid, -1e4)
        attn = torch.softmax(scores, dim=-1)
        attn = attn * valid.float()
        return torch.sum(attn.unsqueeze(-1) * msgs, dim=-2)

    def forward(
        self,
        out_nbr_h: torch.Tensor,
        out_edge_f: torch.Tensor,
        out_valid: torch.Tensor,
        in_nbr_h: torch.Tensor,
        in_edge_f: torch.Tensor,
        in_valid: torch.Tensor,
    ) -> torch.Tensor:
        h_out = self._agg(out_nbr_h, out_edge_f, out_valid, self.msg_out, self.attn_out)
        h_in = self._agg(in_nbr_h, in_edge_f, in_valid, self.msg_in, self.attn_in)
        combined = self.out_proj(torch.cat([h_out, h_in], dim=-1))
        return self.norm(self.dropout(F.gelu(combined)))


class HomoEdgeGAT(nn.Module):
    """Homogeneous 2-hop Directed Edge-GAT baseline using only raw transaction features."""

    def __init__(
        self,
        raw_dim: int = len(RAW_FEATURE_COLS),
        num_channels: int = len(CHANNELS) + 1,
        hidden_dim: int = 64,
        channel_dim: int = 16,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.channel_emb = nn.Embedding(num_channels, channel_dim)
        self.edge_dim = raw_dim + channel_dim

        self.edge_init = nn.Sequential(
            nn.Linear(self.edge_dim, hidden_dim),
            nn.GELU(),
        )
        self.layer2 = DirectedEdgeGATLayer(hidden_dim, self.edge_dim, dropout=dropout)
        self.layer1 = DirectedEdgeGATLayer(hidden_dim, self.edge_dim, dropout=dropout)

        clf_in = hidden_dim * 4 + self.edge_dim
        self.classifier = nn.Sequential(
            nn.Linear(clf_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _edge_features(self, edge_ids: torch.Tensor, raw_feats: torch.Tensor, channel_ids: torch.Tensor) -> torch.Tensor:
        e_raw = raw_feats[edge_ids]
        c_emb = self.channel_emb(channel_ids[edge_ids])
        return torch.cat([e_raw, c_emb], dim=-1)

    def _encode_node(
        self,
        ctx: dict[str, Any],
        raw_feats: torch.Tensor,
        channel_ids: torch.Tensor,
    ) -> torch.Tensor:
        out1 = ctx["out1"]
        in1 = ctx["in1"]
        bsz, k1 = out1["nbr_ids"].shape

        # Hop-2 -> Hop-1 node representations
        o2_o1 = ctx["out2_from_out1"]
        i2_o1 = ctx["in2_from_out1"]
        k2 = o2_o1["nbr_ids"].shape[1]

        e_o2_o1 = self._edge_features(o2_o1["edge_ids"], raw_feats, channel_ids).view(bsz, k1, k2, -1)
        e_i2_o1 = self._edge_features(i2_o1["edge_ids"], raw_feats, channel_ids).view(bsz, k1, k2, -1)
        zeros_o2 = torch.zeros(bsz, k1, k2, self.hidden_dim, device=raw_feats.device, dtype=e_o2_o1.dtype)
        h_out1 = self.layer2(
            zeros_o2,
            e_o2_o1,
            o2_o1["valid"].view(bsz, k1, k2),
            zeros_o2,
            e_i2_o1,
            i2_o1["valid"].view(bsz, k1, k2),
        )

        o2_i1 = ctx["out2_from_in1"]
        i2_i1 = ctx["in2_from_in1"]
        e_o2_i1 = self._edge_features(o2_i1["edge_ids"], raw_feats, channel_ids).view(bsz, k1, k2, -1)
        e_i2_i1 = self._edge_features(i2_i1["edge_ids"], raw_feats, channel_ids).view(bsz, k1, k2, -1)
        h_in1 = self.layer2(
            zeros_o2,
            e_o2_i1,
            o2_i1["valid"].view(bsz, k1, k2),
            zeros_o2,
            e_i2_i1,
            i2_i1["valid"].view(bsz, k1, k2),
        )

        # Hop-1 -> Target node
        e_out1 = self._edge_features(out1["edge_ids"], raw_feats, channel_ids)
        e_in1 = self._edge_features(in1["edge_ids"], raw_feats, channel_ids)
        return self.layer1(h_out1, e_out1, out1["valid"], h_in1, e_in1, in1["valid"])

    def forward(
        self,
        batch: dict[str, Any],
        raw_feats: torch.Tensor,
        channel_ids: torch.Tensor,
    ) -> torch.Tensor:
        h_src = self._encode_node(batch["src_ctx"], raw_feats, channel_ids)
        h_dst = self._encode_node(batch["dst_ctx"], raw_feats, channel_ids)
        c_tgt = self.channel_emb(batch["channel_id"])
        e_tgt = torch.cat([batch["raw_feats"], c_tgt], dim=-1)
        pair = torch.cat([h_src, h_dst, torch.abs(h_src - h_dst), h_src * h_dst, e_tgt], dim=-1)
        return self.classifier(pair).squeeze(-1)

