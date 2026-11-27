"""Imbalance-aware loss functions for AML edge classification."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLoss(nn.Module):
    """Binary Focal Loss operating on raw logits for extreme class imbalance."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets >= 0.5, probs, 1.0 - probs)
        alpha_t = torch.where(targets >= 0.5, self.alpha, 1.0 - self.alpha)
        focal_weight = alpha_t * torch.pow(torch.clamp(1.0 - pt, min=1e-6), self.gamma)
        return (focal_weight * bce).mean()


def build_loss_fn(loss_cfg: dict) -> nn.Module:
    """Instantiate configured imbalance-aware loss."""
    kind = str(loss_cfg.get("type", "focal")).lower()
    if kind == "bce":
        pos_w = float(loss_cfg.get("bce_pos_weight", 20.0))
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w]))
    return BinaryFocalLoss(
        alpha=float(loss_cfg.get("focal_alpha", 0.75)),
        gamma=float(loss_cfg.get("focal_gamma", 2.0)),
    )

