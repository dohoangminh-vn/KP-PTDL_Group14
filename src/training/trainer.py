"""Training and evaluation loop for Graph models (HomoEdgeGAT and THGNNAML)."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.data.csr_temporal_graph import CSRTemporalGraph, VectorizedCSRTemporalSampler
from src.models.homo_gnn import HomoEdgeGAT
from src.models.thgnn import THGNNAML
from src.training.losses import build_loss_fn
from src.training.metrics import compute_binary_metrics, find_optimal_f1_threshold


def _predict_probs(
    model: nn.Module,
    graph: CSRTemporalGraph,
    sampler: VectorizedCSRTemporalSampler,
    edge_indices: torch.Tensor,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    is_thgnn: bool,
) -> np.ndarray:
    """Evaluate predicted probabilities over specified edge indices without gradient tracking."""
    model.eval()
    probs_chunks: list[np.ndarray] = []
    amp_enabled = use_amp and device.type == "cuda"
    with torch.no_grad():
        for start in range(0, edge_indices.shape[0], batch_size):
            batch_eids = edge_indices[start : start + batch_size]
            batch = sampler.sample_edge_batch(batch_eids)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                if is_thgnn:
                    logits = model(batch, graph.raw_feats, graph.mined_feats, graph.channel_id)
                else:
                    logits = model(batch, graph.raw_feats, graph.channel_id)
            probs = torch.sigmoid(logits.float()).cpu().numpy()
            probs_chunks.append(probs)
    return np.concatenate(probs_chunks, axis=0) if probs_chunks else np.empty(0, dtype=np.float32)


def train_eval_graph_model(
    model_name: str,
    model: nn.Module,
    graph: CSRTemporalGraph,
    sampler: VectorizedCSRTemporalSampler,
    mode_cfg: dict[str, Any],
    loss_cfg: dict[str, Any],
    ckpt_path: Path,
    epochs: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a graph model with AMP fp16 support, Val checkpointing, and Test evaluation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_thgnn = isinstance(model, THGNNAML)

    # Move graph to target device when VRAM allows (always safe on CPU & 5M edges ~1.5GB on GPU)
    g_dev = graph.to(device)
    sampler_dev = VectorizedCSRTemporalSampler(
        g_dev,
        k1=sampler.k1,
        k2=sampler.k2,
        k_entity=sampler.k_entity,
    )
    model = model.to(device)
    criterion = build_loss_fn(loss_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(mode_cfg["lr"]),
        weight_decay=float(mode_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    use_amp = bool(mode_cfg.get("use_amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_eids = torch.nonzero(g_dev.split == 0, as_tuple=False).squeeze(-1)
    val_eids = torch.nonzero(g_dev.split == 1, as_tuple=False).squeeze(-1)
    test_eids = torch.nonzero(g_dev.split == 2, as_tuple=False).squeeze(-1)

    batch_size = int(mode_cfg["batch_size"])
    eval_batch_size = int(mode_cfg["eval_batch_size"])
    y_val_np = g_dev.y[val_eids].cpu().numpy()
    y_test_np = g_dev.y[test_eids].cpu().numpy()

    best_val_pr = -1.0
    best_val_probs = None
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(train_eids.shape[0], device=device)
        shuffled = train_eids[perm]
        epoch_loss = 0.0
        n_steps = 0

        for start in range(0, shuffled.shape[0], batch_size):
            batch_eids = shuffled[start : start + batch_size]
            batch = sampler_dev.sample_edge_batch(batch_eids)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                if is_thgnn:
                    logits = model(batch, g_dev.raw_feats, g_dev.mined_feats, g_dev.channel_id)
                else:
                    logits = model(batch, g_dev.raw_feats, g_dev.channel_id)
                loss = criterion(logits, batch["y"])

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += float(loss.item())
            n_steps += 1

        scheduler.step()
        val_probs = _predict_probs(
            model, g_dev, sampler_dev, val_eids, eval_batch_size, device, use_amp, is_thgnn
        )
        val_m = compute_binary_metrics(y_val_np, val_probs)
        avg_loss = epoch_loss / max(1, n_steps)
        print(
            f"[{model_name}] Epoch {epoch:02d}/{epochs:02d} | "
            f"Loss={avg_loss:.4f} | Val PR-AUC={val_m['pr_auc']:.4f} | Val F1={val_m['minority_f1']:.4f}"
        )

        if val_m["pr_auc"] >= best_val_pr:
            best_val_pr = val_m["pr_auc"]
            best_val_probs = val_probs
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_name": model_name,
                    "val_pr_auc": best_val_pr,
                },
                ckpt_path,
            )

    # Load best checkpoint for final threshold tuning & Test evaluation
    best_state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state["model_state"])
    if best_val_probs is None:
        best_val_probs = _predict_probs(
            model, g_dev, sampler_dev, val_eids, eval_batch_size, device, use_amp, is_thgnn
        )

    best_th = find_optimal_f1_threshold(y_val_np, best_val_probs)
    test_probs = _predict_probs(
        model, g_dev, sampler_dev, test_eids, eval_batch_size, device, use_amp, is_thgnn
    )
    val_metrics = compute_binary_metrics(y_val_np, best_val_probs, threshold=best_th)
    test_metrics = compute_binary_metrics(y_test_np, test_probs, threshold=best_th)
    test_metrics["train_time_sec"] = float(time.perf_counter() - t0)

    # Free GPU memory cleanly between experiments
    del g_dev, sampler_dev, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_probs": test_probs,
        "val_probs": best_val_probs,
    }

