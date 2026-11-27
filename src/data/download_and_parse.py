"""Data discovery, normalization, entity linkage, pattern parsing, and temporal splitting.

Handles the official IBM Transactions for Anti-Money Laundering (HI-Small) schema,
including duplicate 'Account' column headers, multi-currency USD conversion,
HI-Small_Accounts.csv Entity ID resolution, and HI-Small_Patterns.txt typology extraction.
"""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
import re

import numpy as np
import polars as pl

from src.config import (
    CHANNEL_TO_ID,
    CURRENCY_TO_USD,
    PATTERN_TO_ID,
    UNKNOWN_CHANNEL_ID,
)
from src.data.synthetic_generator import generate_synthetic_hi_small

CANONICAL_TRANS_COLS: list[str] = [
    "Timestamp",
    "From Bank",
    "From Account",
    "To Bank",
    "To Account",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
]

TYPOLOGY_HEADER_RE = re.compile(r"^BEGIN LAUNDERING ATTEMPT\s*-\s*([A-Z0-9\-]+)", re.IGNORECASE)


def resolve_dataset_dir(data_dir: str | Path, mode: str, seed: int = 42) -> Path:
    """Find IBM HI-Small files or generate miniature synthetic files in synthetic mode."""
    target = Path(data_dir)
    if (target / "HI-Small_Trans.csv").exists():
        return target

    # Search nested Kaggle input folders if running on Kaggle
    if mode == "kaggle_full":
        kaggle_root = Path("/kaggle/input")
        if kaggle_root.exists():
            matches = list(kaggle_root.rglob("HI-Small_Trans.csv"))
            if matches:
                return matches[0].parent
        raise FileNotFoundError(
            f"Could not find HI-Small_Trans.csv in {target} or under /kaggle/input. "
            "Attach the 'IBM Transactions for Anti Money Laundering (AML)' Kaggle dataset."
        )

    # Local synthetic mode: generate if missing
    return generate_synthetic_hi_small(target, seed=seed)


def _find_optional_file(data_dir: Path, filename: str) -> Path | None:
    direct = data_dir / filename
    if direct.exists():
        return direct
    matches = list(data_dir.glob(f"*{filename.split('_')[-1]}"))
    return matches[0] if matches else None


def parse_patterns_index(patterns_path: Path | None) -> dict[tuple[str, str, str, str, str, str, str], deque[str]]:
    """Stream HI-Small_Patterns.txt into a composite-key lookup of laundering typologies."""
    index: dict[tuple[str, str, str, str, str, str, str], deque[str]] = defaultdict(deque)
    if patterns_path is None or not patterns_path.exists():
        return index

    current_typo: str | None = None
    with patterns_path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            m = TYPOLOGY_HEADER_RE.match(line)
            if m:
                current_typo = m.group(1).upper()
                continue
            if line.startswith("END LAUNDERING ATTEMPT"):
                current_typo = None
                continue
            if current_typo is None:
                continue

            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 10:
                continue
            key = (
                parts[0],  # Timestamp string
                parts[1],  # From Bank
                parts[2],  # From Account
                parts[3],  # To Bank
                parts[4],  # To Account
                parts[7],  # Amount Paid string
                parts[9],  # Payment Format
            )
            index[key].append(current_typo)
    return index


def _parse_timestamp_expr() -> pl.Expr:
    ts_str = pl.col("Timestamp").cast(pl.Utf8).str.strip_chars()
    return pl.coalesce([
        ts_str.str.strptime(pl.Datetime, "%Y/%m/%d %H:%M", strict=False),
        ts_str.str.strptime(pl.Datetime, "%Y/%m/%d %H:%M:%S", strict=False),
        ts_str.str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S", strict=False),
        ts_str.str.strptime(pl.Datetime, "%Y-%m-%d %H:%M", strict=False),
    ])


def load_and_normalize_transactions(
    data_dir: str | Path,
    cache_dir: str | Path,
    mode: str = "synthetic",
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    seed: int = 42,
    force_rebuild: bool = False,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Load HI-Small CSV/TXT files, normalize schema/USD/entities, and apply strict temporal split."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    normalized_pq = cache_path / "normalized_transactions.parquet"
    meta_pq = cache_path / "graph_meta.parquet"

    if normalized_pq.exists() and meta_pq.exists() and not force_rebuild:
        df = pl.read_parquet(normalized_pq)
        meta_df = pl.read_parquet(meta_pq)
        meta = {row["key"]: int(row["val"]) for row in meta_df.to_dicts()}
        return df, meta

    src_dir = resolve_dataset_dir(data_dir, mode=mode, seed=seed)
    trans_path = src_dir / "HI-Small_Trans.csv"
    accounts_path = _find_optional_file(src_dir, "HI-Small_Accounts.csv")
    patterns_path = _find_optional_file(src_dir, "HI-Small_Patterns.txt")

    # Read raw CSV positionally to safely bypass IBM's duplicate 'Account' header
    df = pl.read_csv(
        trans_path,
        has_header=True,
        infer_schema_length=10000,
        schema_overrides={
            "Timestamp": pl.Utf8,
            "From Bank": pl.Utf8,
            "To Bank": pl.Utf8,
            "Receiving Currency": pl.Utf8,
            "Payment Currency": pl.Utf8,
            "Payment Format": pl.Utf8,
        },
        truncate_ragged_lines=True,
    )
    if len(df.columns) < 11:
        raise ValueError(f"Expected 11 columns in {trans_path}, found {df.columns}")

    rename_map = {old: new for old, new in zip(df.columns[:11], CANONICAL_TRANS_COLS)}
    df = df.select(df.columns[:11]).rename(rename_map)

    # Preserve raw string fields needed for exact pattern matching before numeric casting
    df = df.with_columns([
        pl.col("Timestamp").cast(pl.Utf8).str.strip_chars().alias("_ts_raw"),
        pl.col("From Bank").cast(pl.Utf8).str.strip_chars().alias("From Bank"),
        pl.col("From Account").cast(pl.Utf8).str.strip_chars().alias("From Account"),
        pl.col("To Bank").cast(pl.Utf8).str.strip_chars().alias("To Bank"),
        pl.col("To Account").cast(pl.Utf8).str.strip_chars().alias("To Account"),
        pl.col("Amount Paid").cast(pl.Utf8).str.strip_chars().alias("_amt_paid_raw"),
        pl.col("Amount Received").cast(pl.Float64).fill_null(0.0).alias("amount_recv_orig"),
        pl.col("Amount Paid").cast(pl.Float64).fill_null(0.0).alias("amount_paid_orig"),
        pl.col("Receiving Currency").cast(pl.Utf8).str.strip_chars().alias("recv_currency"),
        pl.col("Payment Currency").cast(pl.Utf8).str.strip_chars().alias("pay_currency"),
        pl.col("Payment Format").cast(pl.Utf8).str.strip_chars().alias("payment_format"),
        pl.col("Is Laundering").cast(pl.Int8).fill_null(0).alias("y"),
    ])

    # Parse timestamp & composite account keys
    df = df.with_columns([
        _parse_timestamp_expr().alias("ts_dt"),
        (pl.col("From Bank") + pl.lit("_") + pl.col("From Account")).alias("src_key"),
        (pl.col("To Bank") + pl.lit("_") + pl.col("To Account")).alias("dst_key"),
    ]).filter(pl.col("ts_dt").is_not_null())

    # Currency conversion to USD & base transaction features
    pay_fx = pl.col("pay_currency").replace_strict(CURRENCY_TO_USD, default=1.0).cast(pl.Float64)
    recv_fx = pl.col("recv_currency").replace_strict(CURRENCY_TO_USD, default=1.0).cast(pl.Float64)

    df = df.with_columns([
        (pl.col("ts_dt").dt.epoch("s")).cast(pl.Int64).alias("ts_sec"),
        (pl.col("amount_paid_orig") * pay_fx).cast(pl.Float32).alias("amount_paid_usd"),
        (pl.col("amount_recv_orig") * recv_fx).cast(pl.Float32).alias("amount_recv_usd"),
        (pl.col("pay_currency") != pl.col("recv_currency")).cast(pl.Float32).alias("fx_mismatch"),
        (pl.col("From Bank") != pl.col("To Bank")).cast(pl.Float32).alias("cross_bank_flag"),
        pl.col("payment_format")
        .replace_strict(CHANNEL_TO_ID, default=UNKNOWN_CHANNEL_ID)
        .cast(pl.Int32)
        .alias("channel_id"),
    ])

    df = df.with_columns([
        pl.col("amount_paid_usd").clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log_amount_paid_usd"),
        pl.col("amount_recv_usd").clip(lower_bound=0.0).log1p().cast(pl.Float32).alias("log_amount_recv_usd"),
        ((pl.col("amount_recv_usd") + 1.0) / (pl.col("amount_paid_usd") + 1.0))
        .clip(0.0, 10.0)
        .cast(pl.Float32)
        .alias("amount_ratio"),
        (pl.col("channel_id").cast(pl.Float32) / max(1, len(CHANNEL_TO_ID))).alias("channel_id_norm"),
        ((2.0 * np.pi * pl.col("ts_dt").dt.hour().cast(pl.Float32)) / 24.0).sin().alias("hour_sin"),
        ((2.0 * np.pi * pl.col("ts_dt").dt.hour().cast(pl.Float32)) / 24.0).cos().alias("hour_cos"),
        ((2.0 * np.pi * pl.col("ts_dt").dt.weekday().cast(pl.Float32)) / 7.0).sin().alias("dow_sin"),
        ((2.0 * np.pi * pl.col("ts_dt").dt.weekday().cast(pl.Float32)) / 7.0).cos().alias("dow_cos"),
    ])

    # Sort chronologically first so tx_id is strictly time-ordered
    df = df.with_row_index("_orig_row").sort(["ts_sec", "_orig_row"]).drop("_orig_row")
    df = df.with_row_index("tx_id").with_columns(pl.col("tx_id").cast(pl.Int64))

    # Map accounts & entities (incorporating HI-Small_Accounts.csv!)
    all_accounts = (
        pl.concat([
            df.select(pl.col("src_key").alias("acct_key")),
            df.select(pl.col("dst_key").alias("acct_key")),
        ])
        .unique()
        .sort("acct_key")
        .with_row_index("acct_id")
        .with_columns(pl.col("acct_id").cast(pl.Int32))
    )

    if accounts_path is not None:
        acc_df = pl.read_csv(
            accounts_path,
            has_header=True,
            schema_overrides={"Bank ID": pl.Utf8, "Account Number": pl.Utf8, "Entity ID": pl.Utf8},
        )
        acc_df = acc_df.select([
            (pl.col("Bank ID").str.strip_chars() + pl.lit("_") + pl.col("Account Number").str.strip_chars()).alias("acct_key"),
            pl.col("Entity ID").str.strip_chars().alias("entity_key"),
        ]).unique(subset=["acct_key"])
        all_accounts = all_accounts.join(acc_df, on="acct_key", how="left").with_columns(
            pl.coalesce([pl.col("entity_key"), pl.col("acct_key")]).alias("entity_key")
        )
    else:
        all_accounts = all_accounts.with_columns(pl.col("acct_key").alias("entity_key"))

    entity_map = (
        all_accounts.select("entity_key")
        .unique()
        .sort("entity_key")
        .with_row_index("entity_id")
        .with_columns(pl.col("entity_id").cast(pl.Int32))
    )
    all_accounts = all_accounts.join(entity_map, on="entity_key", how="left")
    entity_counts = all_accounts.group_by("entity_id").agg(pl.len().cast(pl.Int32).alias("entity_acct_cnt"))
    all_accounts = all_accounts.join(entity_counts, on="entity_id", how="left")

    # Join integer account IDs and entity IDs onto transactions
    df = (
        df.join(
            all_accounts.select([
                pl.col("acct_key").alias("src_key"),
                pl.col("acct_id").alias("src_id"),
                pl.col("entity_id").alias("src_entity_id"),
                pl.col("entity_acct_cnt").alias("src_entity_acct_cnt"),
            ]),
            on="src_key",
            how="left",
        )
        .join(
            all_accounts.select([
                pl.col("acct_key").alias("dst_key"),
                pl.col("acct_id").alias("dst_id"),
                pl.col("entity_id").alias("dst_entity_id"),
                pl.col("entity_acct_cnt").alias("dst_entity_acct_cnt"),
            ]),
            on="dst_key",
            how="left",
        )
        .with_columns([
            (pl.col("src_entity_id") == pl.col("dst_entity_id")).cast(pl.Float32).alias("same_entity_flag"),
            pl.col("src_entity_acct_cnt").cast(pl.Float32),
            pl.col("dst_entity_acct_cnt").cast(pl.Float32),
        ])
    )

    # Parse HI-Small_Patterns.txt and attach typology labels only on illicit rows (fast O(illicit))
    pattern_index = parse_patterns_index(patterns_path)
    n_rows = df.height
    pattern_names = ["NORMAL"] * n_rows
    if pattern_index:
        illicit_subset = df.filter(pl.col("y") == 1).select([
            "tx_id",
            "_ts_raw",
            "From Bank",
            "From Account",
            "To Bank",
            "To Account",
            "_amt_paid_raw",
            "payment_format",
        ])
        for row in illicit_subset.iter_rows():
            tid, ts_r, fb, fa, tb, ta, amt_r, pfmt = row
            key = (ts_r, fb, fa, tb, ta, amt_r, pfmt)
            q = pattern_index.get(key)
            if q:
                pattern_names[tid] = q.popleft()
            else:
                pattern_names[tid] = "OTHER_ILLICIT"
    else:
        y_np = df["y"].to_numpy()
        for tid in np.flatnonzero(y_np == 1):
            pattern_names[int(tid)] = "OTHER_ILLICIT"

    pattern_ids = np.array([PATTERN_TO_ID.get(p, PATTERN_TO_ID["OTHER_ILLICIT"]) for p in pattern_names], dtype=np.int32)
    df = df.with_columns([
        pl.Series("pattern_type", pattern_names),
        pl.Series("pattern_id", pattern_ids),
    ])

    # Strict Temporal Split (Train < Val < Test with zero timestamp overlap at cutoffs)
    ts_arr = df["ts_sec"].to_numpy()
    idx_train = min(n_rows - 3, max(1, int(n_rows * train_ratio)))
    idx_val = min(n_rows - 2, max(idx_train + 1, int(n_rows * (train_ratio + val_ratio))))
    t_train_cut = int(ts_arr[idx_train])
    t_val_cut = int(ts_arr[idx_val])
    if t_val_cut <= t_train_cut:
        unique_ts = np.unique(ts_arr)
        pos = int(np.searchsorted(unique_ts, t_train_cut, side="right"))
        t_val_cut = int(unique_ts[min(pos, len(unique_ts) - 1)])

    df = df.with_columns(
        pl.when(pl.col("ts_sec") <= t_train_cut)
        .then(pl.lit(0, dtype=pl.Int8))
        .when(pl.col("ts_sec") <= t_val_cut)
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(2, dtype=pl.Int8))
        .alias("split")
    )

    # Drop temporary raw strings to minimize memory/disk footprint
    df = df.drop(["_ts_raw", "_amt_paid_raw", "From Bank", "From Account", "To Bank", "To Account"])

    # Persist account -> entity lookup alongside transactions
    all_accounts.select(["acct_id", "acct_key", "entity_id", "entity_acct_cnt"]).write_parquet(
        cache_path / "accounts_map.parquet"
    )
    df.write_parquet(normalized_pq)

    meta = {
        "num_transactions": int(df.height),
        "num_accounts": int(all_accounts.height),
        "num_entities": int(entity_map.height),
        "num_illicit": int((df["y"] == 1).sum()),
    }
    pl.DataFrame([{"key": k, "val": v} for k, v in meta.items()]).write_parquet(meta_pq)
    return df, meta

