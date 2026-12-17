"""Backtest of a 'dippy bird' average-price quarterly buy with optional sell hedges.

For each NSW baseload quarterly contract (delivery quarter Q):
  avg_entry    = mean settlement over the 365 days before delivery starts (buy price)
  delivery_avg = mean settlement over the delivery quarter (value of unhedged volume)

Unhedged PnL = delivery_avg - avg_entry.
Selling the same contract at settlement S during the averaging window locks in
S - avg_entry, so a hedged position's PnL = exit_price - avg_entry, where
exit_price is the sale price (or delivery_avg if never sold).
"""

import glob
import os

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_CSV = os.path.join(BASE_DIR, "dippy_bird_results.csv")

QUARTER_START_MONTH = {"H": 1, "M": 4, "U": 7, "Z": 10}
WINDOW_DAYS = 365
EDGE_TOLERANCE = pd.Timedelta(days=7)
MIN_WINDOW_OBS = 200

# (name, rule, window start fraction, threshold pct)
SPECS = [("unhedged", "none", None, None)]
SPECS += [(f"fixed sell @ {f:.0%}", "fixed", f, None) for f in (0.0, 0.25, 0.5, 0.75, 0.9)]
SPECS += [
    (f"threshold from {f:.0%} +{p:.0%}", "threshold", f, p)
    for f in (0.0, 0.5, 0.75)
    for p in (0.0, 0.05, 0.10)
]
SPECS += [(f"oracle max from {f:.0%}", "oracle", f, None) for f in (0.0, 0.75)]


def load_contracts():
    contracts = []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "BN*.csv"))):
        code = os.path.splitext(os.path.basename(path))[0]
        quarter, year = code[2], int(code[3:])
        delivery_start = pd.Timestamp(year, QUARTER_START_MONTH[quarter], 1)
        delivery_end = delivery_start + pd.DateOffset(months=3) - pd.Timedelta(days=1)
        window_start = delivery_start - pd.DateOffset(years=1)
        window_end = delivery_start - pd.Timedelta(days=1)

        raw = pd.read_csv(path, usecols=["Date", "Settle"])
        raw["Date"] = pd.to_datetime(raw["Date"].astype(str), format="%Y%m%d")
        settles = raw[raw["Settle"] > 0].set_index("Date")["Settle"].sort_index()

        window = settles[window_start:window_end]
        has_full_window = (
            settles.index.min() <= window_start + EDGE_TOLERANCE
            and len(window) >= MIN_WINDOW_OBS
        )
        delivered = settles.index.max() >= delivery_end - EDGE_TOLERANCE
        if not (has_full_window and delivered):
            continue

        delivery = settles[delivery_start:delivery_end]
        contracts.append(
            {
                "contract": code,
                "window_start": window_start,
                "window": window,
                "avg_entry": window.mean(),
                "delivery_value": settles[:delivery_end].iloc[-1],
                "delivery_path": delivery,
                "delivery_avg": delivery.mean(),
            }
        )
    return contracts


def sale_price(rule, window, start, pct):
    """Return the settlement at which the full position is sold, or None if never sold."""
    if rule == "none":
        return None
    if rule == "fixed":
        after = window[window.index >= start]
        return after.iloc[0] if len(after) else None
    if rule == "oracle":
        after = window[window.index >= start]
        return after.max() if len(after) else None
    if rule == "threshold":
        running_avg = window.expanding().mean()
        cond = (window.index >= start) & (window > running_avg * (1 + pct)).to_numpy()
        hit = window[cond]
        return hit.iloc[0] if len(hit) else None
    raise ValueError(rule)


def main():
    contracts = load_contracts()
    rows = []
    for c in contracts:
        row = {
            "contract": c["contract"],
            "avg_entry": round(c["avg_entry"], 2),
            "delivery_avg": round(c["delivery_avg"], 2),
        }
        for name, rule, frac, pct in SPECS:
            if frac is None:
                start = c["window_start"]
            else:
                start = c["window_start"] + pd.Timedelta(days=round(frac * WINDOW_DAYS))
            sale = sale_price(rule, c["window"], start, pct)
            exit_price = c["delivery_avg"] if sale is None else sale
            row[name] = exit_price - c["avg_entry"]
            row[f"{name} [sold]"] = sale is not None
        rows.append(row)

    results = pd.DataFrame(rows)
    results.to_csv(OUT_CSV, index=False, float_format="%.2f")

    pnl_cols = [name for name, *_ in SPECS]
    sold_cols = [f"{name} [sold]" for name in pnl_cols]
    summary = pd.DataFrame(
        {
            "mean": results[pnl_cols].mean(),
            "median": results[pnl_cols].median(),
            "std": results[pnl_cols].std(),
            "min": results[pnl_cols].min(),
            "max": results[pnl_cols].max(),
            "pct_positive": (results[pnl_cols] > 0).mean() * 100,
            "pct_sold": results[sold_cols].mean().values * 100,
        }
    )

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(f"Contracts evaluated: {len(results)} ({results['contract'].iloc[0]} to {results['contract'].iloc[-1]})")
    print("\nPnL per MWh by strategy ($/MWh):")
    print(summary.round(2).to_string())
    print(f"\nPer-contract results written to {OUT_CSV}")


if __name__ == "__main__":
    main()
