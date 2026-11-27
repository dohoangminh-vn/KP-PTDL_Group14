"""Tier 4: Channel-Gated Continuous-Time Heterogeneous GNN (THGNN-AML).

Combines all 4 innovations:
  1. Entity-Account-Bank Heterogeneity (co-ownership aggregation across sibling accounts)
  2. Continuous Time2Vec encoding over log-scaled time deltas
  3. Bidirectional Channel-Gated Edge Attention (filters noisy organic hub edges)
  4. Hybrid Polars Rolling Graph Feature Priors fused directly into edge/message representations
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CHANNELS, MINED_FEATURE_COLS, RAW_FEATURE_COLS

# Indices in MINED_FEATURE_COLS tied strictly to Entity heterogeneity
ENTITY_MINED_INDICES: tuple[int, ...] = tuple(
    MINED_FEATURE_COLS.index(c)
    for c in ("same_entity_flag", "src_entity_acct_cnt", "dst_entity_acct_cnt")
)


class ContinuousTimeEncoding(nn.Module):
    """Continuous Time2Vec encoding on log1p(delta_t_seconds) or discrete port rank fallback."""

    def __init__(self, time_dim: int, use_time2vec: bool = True) -> None:
        super().__init__()
        self.use_time2vec = use_time2vec
        half = max(1, time_dim // 2)
        self.out_dim = half * 2
        self.w = nn.Linear(1, half)
        self.port_proj = nn.Linear(1, self.out_dim)

    def forward(self, delta_t: torch.Tensor, port_rank: torch.Tensor) -> torch.Tensor:
        if self.use_time2vec:
            t_log = torch.log1p(torch.clamp(delta_t.float(), min=0.0)).unsqueeze(-1)
            proj = self.w(t_log)
            return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return torch.tanh(self.port_proj(port_rank.unsqueeze(-1)))


class ChannelGatedTemporalLayer(nn.Module):
    """Bidirectional (Out + Reverse-In) message passing with channel-conditioned noise gate."""

    def __init__(
        self,
        hidden_dim: int,
        edge_dim: int,
        channel_dim: int,
        time_dim: int,
        use_channel_gate: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.use_channel_gate = use_channel_gate
        msg_in_dim = hidden_dim + edge_dim + channel_dim + time_dim

        self.msg_out = nn.Linear(msg_in_dim, hidden_dim)
        self.msg_in = nn.Linear(msg_in_dim, hidden_dim)
        self.attn_out = nn.Linear(msg_in_dim, 1)
        self.attn_in = nn.Linear(msg_in_dim, 1)

        # Channel-conditioned edge gate filters out legitimate high-degree hub noise
        self.gate_out = nn.Sequential(nn.Linear(edge_dim + channel_dim + time_dim, hidden_dim), nn.Sigmoid())
        self.gate_in = nn.Sequential(nn.Linear(edge_dim + channel_dim + time_dim, hidden_dim), nn.Sigmoid())

        self.combine = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def _aggregate_direction(
        self,
        nbr_h: torch.Tensor,
        edge_f: torch.Tensor,
        ch_emb: torch.Tensor,
        t_enc: torch.Tensor,
        valid: torch.Tensor,
        msg_lin: nn.Linear,
        attn_lin: nn.Linear,
        gate_net: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate_input = torch.cat([edge_f, ch_emb, t_enc], dim=-1)
        msg_input = torch.cat([nbr_h, gate_input], dim=-1)

        msgs = F.gelu(msg_lin(msg_input))
        if self.use_channel_gate:
            gates = gate_net(gate_input)
            msgs = msgs * gates
            gate_strength = gates.mean(dim=-1)
        else:
            gate_strength = valid.float()

        scores = F.leaky_relu(attn_lin(msg_input).squeeze(-1), negative_slope=0.2)
        scores = scores.masked_fill(~valid, -1e4)
        attn = torch.softmax(scores, dim=-1) * valid.float()
        agg = torch.sum(attn.unsqueeze(-1) * msgs, dim=-2)
        importance = attn * gate_strength
        return agg, importance

    def forward(
        self,
        out_nbr_h: torch.Tensor,
        out_edge_f: torch.Tensor,
        out_ch: torch.Tensor,
        out_t: torch.Tensor,
        out_valid: torch.Tensor,
        in_nbr_h: torch.Tensor,
        in_edge_f: torch.Tensor,
        in_ch: torch.Tensor,
        in_t: torch.Tensor,
        in_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h_out, imp_out = self._aggregate_direction(
            out_nbr_h, out_edge_f, out_ch, out_t, out_valid,
            self.msg_out, self.attn_out, self.gate_out,
        )
        h_in, imp_in = self._aggregate_direction(
            in_nbr_h, in_edge_f, in_ch, in_t, in_valid,
            self.msg_in, self.attn_in, self.gate_in,
        )
        fused = self.combine(torch.cat([h_out, h_in], dim=-1))
        out = self.norm(self.dropout(F.gelu(fused)))
        return out, {"out_importance": imp_out, "in_importance": imp_in}


class THGNNAML(nn.Module):
    """Temporal Heterogeneous GNN with Channel Gating, Continuous Time2Vec, and Entity Fusion."""

    def __init__(
        self,
        raw_dim: int = len(RAW_FEATURE_COLS),
        mined_dim: int = len(MINED_FEATURE_COLS),
        num_channels: int = len(CHANNELS) + 1,
        hidden_dim: int = 64,
        time_dim: int = 16,
        channel_dim: int = 16,
        dropout: float = 0.2,
        use_entity: bool = True,
        use_time2vec: bool = True,
        use_channel_gate: bool = True,
        use_mined_priors: bool = True,
    ) -> None:
        super().__init__()
        self.use_entity = use_entity
        self.use_time2vec = use_time2vec
        self.use_channel_gate = use_channel_gate
        self.use_mined_priors = use_mined_priors
        self.hidden_dim = hidden_dim

        self.edge_dim = raw_dim + (mined_dim if use_mined_priors else 0)
        self.channel_emb = nn.Embedding(num_channels, channel_dim)
        self.time_enc = ContinuousTimeEncoding(time_dim, use_time2vec=use_time2vec)
        actual_time_dim = self.time_enc.out_dim

        self.layer2 = ChannelGatedTemporalLayer(
            hidden_dim=hidden_dim,
            edge_dim=self.edge_dim,
            channel_dim=channel_dim,
            time_dim=actual_time_dim,
            use_channel_gate=use_channel_gate,
            dropout=dropout,
        )
        self.layer1 = ChannelGatedTemporalLayer(
            hidden_dim=hidden_dim,
            edge_dim=self.edge_dim,
            channel_dim=channel_dim,
            time_dim=actual_time_dim,
            use_channel_gate=use_channel_gate,
            dropout=dropout,
        )

        # Entity co-ownership aggregation across sibling accounts
        self.entity_layer = ChannelGatedTemporalLayer(
            hidden_dim=hidden_dim,
            edge_dim=self.edge_dim,
            channel_dim=channel_dim,
            time_dim=actual_time_dim,
            use_channel_gate=use_channel_gate,
            dropout=dropout,
        )
        self.entity_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.entity_proj = nn.Linear(hidden_dim * 2, hidden_dim)

        clf_in = hidden_dim * 4 + self.edge_dim + channel_dim
        self.classifier = nn.Sequential(
            nn.Linear(clf_in, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _build_edge_tensor(
        self,
        raw_tensor: torch.Tensor,
        mined_tensor: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_mined_priors:
            return raw_tensor
        if not self.use_entity:
            mined_masked = mined_tensor.clone()
            mined_masked[..., list(ENTITY_MINED_INDICES)] = 0.0
            return torch.cat([raw_tensor, mined_masked], dim=-1)
        return torch.cat([raw_tensor, mined_tensor], dim=-1)

    def _lookup_edge_bundle(
        self,
        sub: dict[str, torch.Tensor],
        edge_feats_all: torch.Tensor,
        channel_ids_all: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eids = sub["edge_ids"]
        ef = edge_feats_all[eids]
        ch = self.channel_emb(channel_ids_all[eids])
        te = self.time_enc(sub["delta_t"], sub["port_rank"])
        return ef, ch, te

    def _encode_node(
        self,
        ctx: dict[str, Any],
        edge_feats_all: torch.Tensor,
        channel_ids_all: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        out1 = ctx["out1"]
        in1 = ctx["in1"]
        bsz, k1 = out1["nbr_ids"].shape
        device = edge_feats_all.device

        # 2-hop -> 1-hop representation for outgoing 1-hop neighbors
        o2_o1 = ctx["out2_from_out1"]
        i2_o1 = ctx["in2_from_out1"]
        k2 = o2_o1["nbr_ids"].shape[1]

        ef_o2_o1, ch_o2_o1, t_o2_o1 = self._lookup_edge_bundle(o2_o1, edge_feats_all, channel_ids_all)
        ef_i2_o1, ch_i2_o1, t_i2_o1 = self._lookup_edge_bundle(i2_o1, edge_feats_all, channel_ids_all)
        zeros_2 = torch.zeros(bsz, k1, k2, self.hidden_dim, device=device, dtype=ef_o2_o1.dtype)
        h_out1, _ = self.layer2(
            zeros_2,
            ef_o2_o1.view(bsz, k1, k2, -1),
            ch_o2_o1.view(bsz, k1, k2, -1),
            t_o2_o1.view(bsz, k1, k2, -1),
            o2_o1["valid"].view(bsz, k1, k2),
            zeros_2,
            ef_i2_o1.view(bsz, k1, k2, -1),
            ch_i2_o1.view(bsz, k1, k2, -1),
            t_i2_o1.view(bsz, k1, k2, -1),
            i2_o1["valid"].view(bsz, k1, k2),
        )

        # 2-hop -> 1-hop representation for incoming 1-hop neighbors
        o2_i1 = ctx["out2_from_in1"]
        i2_i1 = ctx["in2_from_in1"]
        ef_o2_i1, ch_o2_i1, t_o2_i1 = self._lookup_edge_bundle(o2_i1, edge_feats_all, channel_ids_all)
        ef_i2_i1, ch_i2_i1, t_i2_i1 = self._lookup_edge_bundle(i2_i1, edge_feats_all, channel_ids_all)
        h_in1, _ = self.layer2(
            zeros_2,
            ef_o2_i1.view(bsz, k1, k2, -1),
            ch_o2_i1.view(bsz, k1, k2, -1),
            t_o2_i1.view(bsz, k1, k2, -1),
            o2_i1["valid"].view(bsz, k1, k2),
            zeros_2,
            ef_i2_i1.view(bsz, k1, k2, -1),
            ch_i2_i1.view(bsz, k1, k2, -1),
            t_i2_i1.view(bsz, k1, k2, -1),
            i2_i1["valid"].view(bsz, k1, k2),
        )

        # 1-hop -> target account
        ef_o1, ch_o1, t_o1 = self._lookup_edge_bundle(out1, edge_feats_all, channel_ids_all)
        ef_i1, ch_i1, t_i1 = self._lookup_edge_bundle(in1, edge_feats_all, channel_ids_all)
        h_acct, imp = self.layer1(
            h_out1, ef_o1, ch_o1, t_o1, out1["valid"],
            h_in1, ef_i1, ch_i1, t_i1, in1["valid"],
        )

        entity_strength = torch.zeros(bsz, device=device, dtype=h_acct.dtype)
        if self.use_entity:
            sib_valid = ctx["sib_valid"]  # [B, K_ent]
            k_ent = sib_valid.shape[1]
            sib_out = ctx["sib_out1"]
            sib_in = ctx["sib_in1"]
            k_sib_edges = sib_out["nbr_ids"].shape[1]

            ef_so, ch_so, t_so = self._lookup_edge_bundle(sib_out, edge_feats_all, channel_ids_all)
            ef_si, ch_si, t_si = self._lookup_edge_bundle(sib_in, edge_feats_all, channel_ids_all)
            zeros_sib = torch.zeros(bsz, k_ent, k_sib_edges, self.hidden_dim, device=device, dtype=ef_so.dtype)
            h_sib, _ = self.entity_layer(
                zeros_sib,
                ef_so.view(bsz, k_ent, k_sib_edges, -1),
                ch_so.view(bsz, k_ent, k_sib_edges, -1),
                t_so.view(bsz, k_ent, k_sib_edges, -1),
                sib_out["valid"].view(bsz, k_ent, k_sib_edges),
                zeros_sib,
                ef_si.view(bsz, k_ent, k_sib_edges, -1),
                ch_si.view(bsz, k_ent, k_sib_edges, -1),
                t_si.view(bsz, k_ent, k_sib_edges, -1),
                sib_in["valid"].view(bsz, k_ent, k_sib_edges),
            )
            mask_f = sib_valid.unsqueeze(-1).float()
            denom = torch.clamp(mask_f.sum(dim=1), min=1.0)
            h_ent = (h_sib * mask_f).sum(dim=1) / denom
            has_sibs = (sib_valid.sum(dim=1, keepdim=True) > 0).float()
            h_ent = h_ent * has_sibs

            pair_ent = torch.cat([h_acct, h_ent], dim=-1)
            eg = self.entity_gate(pair_ent) * has_sibs
            entity_strength = eg.mean(dim=-1)
            h_acct = h_acct + eg * torch.tanh(self.entity_proj(pair_ent))

        imp["entity_strength"] = entity_strength
        return h_acct, imp

    def forward_with_explanation(
        self,
        batch: dict[str, Any],
        raw_feats_all: torch.Tensor,
        mined_feats_all: torch.Tensor,
        channel_ids_all: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute risk logits and per-neighbor channel-gate / entity explanations."""
        edge_feats_all = self._build_edge_tensor(raw_feats_all, mined_feats_all)
        h_src, src_imp = self._encode_node(batch["src_ctx"], edge_feats_all, channel_ids_all)
        h_dst, dst_imp = self._encode_node(batch["dst_ctx"], edge_feats_all, channel_ids_all)

        e_tgt = self._build_edge_tensor(batch["raw_feats"], batch["mined_feats"])
        c_tgt = self.channel_emb(batch["channel_id"])
        pair = torch.cat([h_src, h_dst, torch.abs(h_src - h_dst), h_src * h_dst, e_tgt, c_tgt], dim=-1)
        logits = self.classifier(pair).squeeze(-1)

        explanations = {
            "src_out_importance": src_imp["out_importance"],
            "src_in_importance": src_imp["in_importance"],
            "dst_out_importance": dst_imp["out_importance"],
            "dst_in_importance": dst_imp["in_importance"],
            "src_entity_strength": src_imp["entity_strength"],
            "dst_entity_strength": dst_imp["entity_strength"],
        }
        return logits, explanations

    def forward(
        self,
        batch: dict[str, Any],
        raw_feats_all: torch.Tensor,
        mined_feats_all: torch.Tensor,
        channel_ids_all: torch.Tensor,
    ) -> torch.Tensor:
        logits, _ = self.forward_with_explanation(batch, raw_feats_all, mined_feats_all, channel_ids_all)
        return logits

