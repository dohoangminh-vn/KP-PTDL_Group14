"""Configuration loader and domain constants for THGNN-AML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

CHANNELS: list[str] = [
    "ACH",
    "Wire",
    "Cheque",
    "Credit Card",
    "Cash",
    "Bitcoin",
    "Reinvestment",
]
CHANNEL_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CHANNELS)}
UNKNOWN_CHANNEL_ID: int = len(CHANNELS)  # fallback slot if unseen channel appears

TYPOLOGIES: list[str] = [
    "FAN-OUT",
    "FAN-IN",
    "CYCLE",
    "SCATTER-GATHER",
    "GATHER-SCATTER",
    "BIPARTITE",
    "STACK",
    "RANDOM",
]
PATTERN_LABELS: list[str] = ["NORMAL", *TYPOLOGIES, "OTHER_ILLICIT"]
PATTERN_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(PATTERN_LABELS)}

# Approximate static USD FX rates for standard IBM AML currencies
CURRENCY_TO_USD: dict[str, float] = {
    "US Dollar": 1.0,
    "Euro": 1.08,
    "UK Pound": 1.27,
    "Swiss Franc": 1.12,
    "Canadian Dollar": 0.74,
    "Australian Dollar": 0.66,
    "Yen": 0.0067,
    "Yuan": 0.14,
    "Rupee": 0.012,
    "Ruble": 0.011,
    "Real": 0.20,
    "Mexican Peso": 0.058,
    "Shekel": 0.27,
    "Saudi Riyal": 0.267,
    "Bitcoin": 62000.0,
}

RAW_FEATURE_COLS: list[str] = [
    "log_amount_paid_usd",
    "log_amount_recv_usd",
    "amount_ratio",
    "fx_mismatch",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "channel_id_norm",
    "cross_bank_flag",
]

MINED_FEATURE_COLS: list[str] = [
    "src_out_cnt_1h",
    "src_out_cnt_6h",
    "src_out_cnt_24h",
    "src_out_amt_1h",
    "src_out_amt_24h",
    "dst_in_cnt_1h",
    "dst_in_cnt_24h",
    "dst_in_amt_24h",
    "src_in_amt_24h_before_out",
    "src_passthrough_ratio_24h",
    "src_time_since_last_tx",
    "src_time_since_last_in",
    "src_channel_entropy",
    "dst_channel_entropy",
    "src_hist_out_deg",
    "dst_hist_in_deg",
    "same_entity_flag",
    "src_entity_acct_cnt",
    "dst_entity_acct_cnt",
]

ALL_TABULAR_COLS: list[str] = [*RAW_FEATURE_COLS, *MINED_FEATURE_COLS]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_mode_paths(cfg: dict[str, Any], mode: str) -> dict[str, Any]:
    """Resolve mode-specific directories relative to the project root if relative."""
    mode_cfg = dict(cfg["modes"][mode])
    for key in ("data_dir", "cache_dir", "artifacts_dir"):
        p = Path(mode_cfg[key])
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        mode_cfg[key] = str(p)
    return mode_cfg

