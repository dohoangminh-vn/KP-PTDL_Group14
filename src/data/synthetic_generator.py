"""Schema-identical miniature IBM HI-Small AML dataset generator.

Generates:
  - HI-Small_Accounts.csv
  - HI-Small_Trans.csv (including duplicate 'Account' column headers matching IBM's dataset)
  - HI-Small_Patterns.txt (with all 8 IBM AML laundering typologies)
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from src.config import CHANNELS, TYPOLOGIES

CURRENCIES: list[tuple[str, float]] = [
    ("US Dollar", 1.0),
    ("Euro", 1.08),
    ("UK Pound", 1.27),
    ("Swiss Franc", 1.12),
    ("Yen", 0.0067),
    ("Bitcoin", 62000.0),
]


def _fmt_ts(ts: datetime) -> str:
    return ts.strftime("%Y/%m/%d %H:%M")


def _fmt_amt(val: float, currency: str) -> str:
    if currency == "Bitcoin":
        return f"{val:.6f}"
    return f"{val:.2f}"


def generate_synthetic_hi_small(
    output_dir: str | Path,
    num_transactions: int = 15000,
    num_accounts: int = 1200,
    num_entities: int = 450,
    num_banks: int = 25,
    seed: int = 42,
) -> Path:
    """Generate a miniature IBM HI-Small dataset with all 8 laundering typologies."""
    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Generate Entities, Banks, and Accounts
    bank_ids = [f"{100 + i:03d}" for i in range(num_banks)]
    bank_names = [f"Bank_{b}" for b in bank_ids]

    accounts: list[dict[str, str]] = []
    entity_to_accounts: dict[str, list[dict[str, str]]] = {}

    for acc_idx in range(num_accounts):
        b_idx = int(rng.integers(0, num_banks))
        ent_num = int(rng.integers(0, num_entities))
        ent_id = f"ENT_{ent_num:05d}"
        ent_name = f"Corp_{ent_num:05d}" if ent_num % 3 == 0 else f"Person_{ent_num:05d}"
        acct_num = f"80{acc_idx:06X}"
        rec = {
            "Bank Name": bank_names[b_idx],
            "Bank ID": bank_ids[b_idx],
            "Account Number": acct_num,
            "Entity ID": ent_id,
            "Entity Name": ent_name,
        }
        accounts.append(rec)
        entity_to_accounts.setdefault(ent_id, []).append(rec)

    # Ensure at least 30 multi-account shell entities across different banks
    shell_entities = [eid for eid, accs in entity_to_accounts.items() if len(accs) >= 3]
    if len(shell_entities) < 20:
        for i in range(20):
            eid = f"ENT_{i:05d}"
            while len(entity_to_accounts.get(eid, [])) < 3:
                acct = accounts[int(rng.integers(0, num_accounts))]
                acct["Entity ID"] = eid
                entity_to_accounts.setdefault(eid, []).append(acct)
        shell_entities = [eid for eid, accs in entity_to_accounts.items() if len(accs) >= 3]

    accounts_file = out_path / "HI-Small_Accounts.csv"
    with accounts_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["Bank Name", "Bank ID", "Account Number", "Entity ID", "Entity Name"],
        )
        writer.writeheader()
        writer.writerows(accounts)

    # 2. Generate illicit laundering motifs across all 8 typologies & across Train/Val/Test span
    # Span: 14 days starting 2022-09-01 00:00
    base_time = datetime(2022, 9, 1, 0, 0)
    total_minutes = 14 * 24 * 60

    illicit_rows: list[tuple[datetime, list[str]]] = []
    pattern_blocks: list[tuple[datetime, str, list[list[str]]]] = []

    # Distribute motif instances uniformly across [2%, 98%] of the timeline
    # so Train (0-60%), Val (60-80%), and Test (80-100%) all contain every typology.
    instances_per_typology = max(4, int(num_transactions * 0.045 / (len(TYPOLOGIES) * 7)))
    time_fractions = np.linspace(0.03, 0.96, instances_per_typology * len(TYPOLOGIES))
    rng.shuffle(time_fractions)
    frac_idx = 0

    def _pick_account(exclude: set[int] | None = None) -> dict[str, str]:
        while True:
            idx = int(rng.integers(0, num_accounts))
            if exclude is None or idx not in exclude:
                return accounts[idx]

    def _make_tx_row(
        ts: datetime,
        src: dict[str, str],
        dst: dict[str, str],
        usd_amt: float,
        channel: str,
        is_laundering: int,
        curr_idx: int = 0,
    ) -> list[str]:
        curr_name, fx = CURRENCIES[curr_idx]
        amt_paid = usd_amt / fx
        # Small conversion spread when cross-currency
        amt_recv = amt_paid * float(rng.uniform(0.985, 1.005))
        return [
            _fmt_ts(ts),
            src["Bank ID"],
            src["Account Number"],
            dst["Bank ID"],
            dst["Account Number"],
            _fmt_amt(amt_recv, curr_name),
            curr_name,
            _fmt_amt(amt_paid, curr_name),
            curr_name,
            channel,
            str(is_laundering),
        ]

    for _rep in range(instances_per_typology):
        for typo in TYPOLOGIES:
            t0 = base_time + timedelta(minutes=int(time_fractions[frac_idx] * total_minutes))
            frac_idx += 1
            block_rows: list[list[str]] = []

            # Pick a shell entity sometimes to create realistic multi-account entity rings
            use_shell = bool(rng.random() < 0.65 and shell_entities)
            shell_accs = (
                entity_to_accounts[shell_entities[int(rng.integers(0, len(shell_entities)))]]
                if use_shell
                else []
            )

            base_usd = float(rng.uniform(4500.0, 48000.0))

            if typo == "FAN-OUT":
                src = shell_accs[0] if len(shell_accs) >= 1 else _pick_account()
                n_out = int(rng.integers(4, 7))
                for h in range(n_out):
                    dst = shell_accs[h % len(shell_accs)] if len(shell_accs) >= 3 and h < 2 else _pick_account()
                    if dst["Account Number"] == src["Account Number"]:
                        dst = _pick_account()
                    ch = ["Cash", "ACH", "Wire", "Bitcoin"][h % 4]
                    row = _make_tx_row(
                        t0 + timedelta(minutes=h * 6),
                        src,
                        dst,
                        base_usd / n_out * float(rng.uniform(0.92, 1.05)),
                        ch,
                        1,
                        curr_idx=5 if ch == "Bitcoin" else 0,
                    )
                    block_rows.append(row)

            elif typo == "FAN-IN":
                dst = shell_accs[0] if len(shell_accs) >= 1 else _pick_account()
                n_in = int(rng.integers(4, 7))
                for h in range(n_in):
                    src = shell_accs[h % len(shell_accs)] if len(shell_accs) >= 3 and h < 2 else _pick_account()
                    if src["Account Number"] == dst["Account Number"]:
                        src = _pick_account()
                    ch = ["Cash", "Credit Card", "Cheque", "ACH"][h % 4]
                    row = _make_tx_row(
                        t0 + timedelta(minutes=h * 8),
                        src,
                        dst,
                        base_usd / n_in * float(rng.uniform(0.92, 1.05)),
                        ch,
                        1,
                    )
                    block_rows.append(row)

            elif typo == "CYCLE":
                ring_len = int(rng.integers(4, 7))
                nodes = [
                    shell_accs[i] if i < len(shell_accs) else _pick_account()
                    for i in range(ring_len)
                ]
                channels_seq = ["Cash", "ACH", "Wire", "Bitcoin", "Wire", "ACH"]
                amt = base_usd
                for h in range(ring_len):
                    src = nodes[h]
                    dst = nodes[(h + 1) % ring_len]
                    if src["Account Number"] == dst["Account Number"]:
                        dst = _pick_account()
                    ch = channels_seq[h % len(channels_seq)]
                    amt *= float(rng.uniform(0.95, 0.99))
                    row = _make_tx_row(
                        t0 + timedelta(minutes=h * 12),
                        src,
                        dst,
                        amt,
                        ch,
                        1,
                        curr_idx=5 if ch == "Bitcoin" else (1 if h % 2 else 0),
                    )
                    block_rows.append(row)

            elif typo == "SCATTER-GATHER":
                origin = shell_accs[0] if len(shell_accs) >= 2 else _pick_account()
                target = shell_accs[1] if len(shell_accs) >= 2 else _pick_account()
                mules = [_pick_account() for _ in range(4)]
                for h, mule in enumerate(mules):
                    split_amt = base_usd / 4.0 * float(rng.uniform(0.95, 1.02))
                    block_rows.append(
                        _make_tx_row(t0 + timedelta(minutes=h * 5), origin, mule, split_amt, "ACH", 1)
                    )
                    block_rows.append(
                        _make_tx_row(
                            t0 + timedelta(minutes=25 + h * 7),
                            mule,
                            target,
                            split_amt * 0.97,
                            "Wire" if h % 2 == 0 else "Bitcoin",
                            1,
                            curr_idx=5 if h % 2 == 1 else 0,
                        )
                    )

            elif typo == "GATHER-SCATTER":
                hub = shell_accs[0] if len(shell_accs) >= 1 else _pick_account()
                sources = [_pick_account() for _ in range(3)]
                sinks = [_pick_account() for _ in range(4)]
                for h, src in enumerate(sources):
                    block_rows.append(
                        _make_tx_row(t0 + timedelta(minutes=h * 6), src, hub, base_usd / 3.0, "Cash", 1)
                    )
                for h, dst in enumerate(sinks):
                    block_rows.append(
                        _make_tx_row(
                            t0 + timedelta(minutes=28 + h * 5),
                            hub,
                            dst,
                            base_usd / 4.0 * 0.96,
                            "Wire" if h < 2 else "Bitcoin",
                            1,
                            curr_idx=5 if h >= 2 else 0,
                        )
                    )

            elif typo == "BIPARTITE":
                left = [shell_accs[i] if i < len(shell_accs) else _pick_account() for i in range(3)]
                right = [_pick_account() for _ in range(3)]
                step = 0
                for s in left:
                    for d in right[:2]:
                        ch = ["Cheque", "ACH", "Wire"][step % 3]
                        block_rows.append(
                            _make_tx_row(
                                t0 + timedelta(minutes=step * 9),
                                s,
                                d,
                                base_usd / 6.0,
                                ch,
                                1,
                            )
                        )
                        step += 1

            elif typo == "STACK":
                layer_a = [_pick_account() for _ in range(2)]
                layer_b = [shell_accs[i] if i < len(shell_accs) else _pick_account() for i in range(2)]
                layer_c = [_pick_account() for _ in range(2)]
                seq = [
                    (layer_a[0], layer_b[0], "Cash"),
                    (layer_a[1], layer_b[1], "Credit Card"),
                    (layer_b[0], layer_b[1], "ACH"),
                    (layer_b[0], layer_c[0], "Wire"),
                    (layer_b[1], layer_c[1], "Bitcoin"),
                ]
                for h, (s, d, ch) in enumerate(seq):
                    block_rows.append(
                        _make_tx_row(
                            t0 + timedelta(minutes=h * 11),
                            s,
                            d,
                            base_usd * (0.97**h),
                            ch,
                            1,
                            curr_idx=5 if ch == "Bitcoin" else 0,
                        )
                    )

            else:  # RANDOM
                chain = [shell_accs[0] if len(shell_accs) >= 1 else _pick_account()]
                for _ in range(5):
                    chain.append(_pick_account())
                for h in range(5):
                    ch = CHANNELS[int(rng.integers(0, len(CHANNELS)))]
                    block_rows.append(
                        _make_tx_row(
                            t0 + timedelta(minutes=h * 15),
                            chain[h],
                            chain[h + 1],
                            base_usd * float(rng.uniform(0.7, 1.1)),
                            ch,
                            1,
                            curr_idx=5 if ch == "Bitcoin" else 0,
                        )
                    )

            pattern_blocks.append((t0, typo, block_rows))
            for r in block_rows:
                ts_parsed = datetime.strptime(r[0], "%Y/%m/%d %H:%M")
                illicit_rows.append((ts_parsed, r))

    # 3. Generate normal organic background transactions
    n_normal = max(1000, num_transactions - len(illicit_rows))
    normal_rows: list[tuple[datetime, list[str]]] = []
    # High-degree hub accounts (payroll / merchants) to test channel-gate noise filtering
    hub_indices = rng.choice(num_accounts, size=min(40, num_accounts), replace=False)

    for _ in range(n_normal):
        minute_offset = int(rng.integers(0, total_minutes))
        ts = base_time + timedelta(minutes=minute_offset)
        if rng.random() < 0.22:
            src_idx = int(rng.choice(hub_indices))
        else:
            src_idx = int(rng.integers(0, num_accounts))
        dst_idx = int(rng.integers(0, num_accounts))
        if dst_idx == src_idx:
            dst_idx = (src_idx + 1) % num_accounts

        src = accounts[src_idx]
        dst = accounts[dst_idx]
        # Legitimate transactions mostly stick to stable channels & log-normal amounts
        ch_probs = [0.32, 0.18, 0.16, 0.20, 0.08, 0.01, 0.05]
        ch = str(rng.choice(CHANNELS, p=ch_probs))
        curr_idx = 5 if ch == "Bitcoin" else int(rng.choice([0, 1, 2, 3, 4], p=[0.65, 0.15, 0.08, 0.07, 0.05]))
        usd_amt = float(np.exp(rng.normal(6.2, 1.35)))
        row = _make_tx_row(ts, src, dst, usd_amt, ch, 0, curr_idx=curr_idx)
        normal_rows.append((ts, row))

    all_rows = illicit_rows + normal_rows
    all_rows.sort(key=lambda item: item[0])

    # 4. Write HI-Small_Trans.csv with exact IBM duplicate 'Account' header
    trans_file = out_path / "HI-Small_Trans.csv"
    with trans_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Timestamp",
            "From Bank",
            "Account",
            "To Bank",
            "Account",
            "Amount Received",
            "Receiving Currency",
            "Amount Paid",
            "Payment Currency",
            "Payment Format",
            "Is Laundering",
        ])
        for _, row in all_rows:
            writer.writerow(row)

    # 5. Write HI-Small_Patterns.txt
    pattern_blocks.sort(key=lambda b: b[0])
    patterns_file = out_path / "HI-Small_Patterns.txt"
    with patterns_file.open("w", encoding="utf-8") as f:
        for _, typo, rows in pattern_blocks:
            f.write(f"BEGIN LAUNDERING ATTEMPT - {typo}:  Synthetic Multi-Channel Motif\n")
            for row in rows:
                f.write(",".join(row) + "\n")
            f.write(f"END LAUNDERING ATTEMPT - {typo}\n\n")

    return out_path

