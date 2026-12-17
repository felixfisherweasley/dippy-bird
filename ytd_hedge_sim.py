"""YTD-average hedge simulation for NSW quarterly baseload contracts.

Hedge window: the final part of each contract's averaging window, starting at `start_frac`
of the 365 days before delivery.
Trigger: first settlement in the hedge window that is at least (1 + threshold) times the
YTD average of the settlements before that day (no look-ahead).
Hedge in window: sell `ratio` of the position at the first window trigger.
Hedge in delivery (optional): sell the remaining (1 - ratio) at the first delivery-period settle above
the buy price A (in the money). A is fixed, so no running average or threshold is used in delivery.
Volume not sold is delivered in spot ratably, valued at V, the mean of the daily settlements over
the delivery quarter.
PnL ($/MWh) = ratio * (W - A) + d * (D - A) + (1 - ratio - d) * (V - A), where A is the full-window
average (buy leg), W and D are the window and delivery sale prices (V if not triggered), and
d = 1 - ratio when extended into delivery, else 0.
"""

import numpy as np
import pandas as pd

from dippy_bird_backtest import QUARTER_START_MONTH, WINDOW_DAYS

QUARTER_NAMES = {"H": "Q1", "M": "Q2", "U": "Q3", "Z": "Q4"}


def simulate_contract(contract, start_frac, threshold, ratio, extend=False):
    code = contract["contract"]
    quarter, year = code[2], int(code[3:])
    delivery_start = pd.Timestamp(year, QUARTER_START_MONTH[quarter], 1)

    window = contract["window"]
    delivery = contract["delivery_path"]
    n = len(window)
    values = np.concatenate([window.to_numpy(dtype=float), delivery.to_numpy(dtype=float)])
    dates = window.index.append(delivery.index)
    avg_entry = contract["avg_entry"]
    delivery_avg = contract["delivery_avg"]

    run_avg = np.cumsum(values[:n]) / np.arange(1, n + 1)  # run_avg[i] = mean of window values[: i + 1]

    start_date = contract["window_start"] + pd.Timedelta(days=round(start_frac * WINDOW_DAYS))
    w_trigger = np.zeros(n, dtype=bool)
    w_trigger[1:] = (dates[1:n] >= start_date) & (values[1:n] >= (1 + threshold) * run_avg[: n - 1])
    w_hits = np.flatnonzero(w_trigger)
    hedged = w_hits.size > 0
    hedge_date = dates[w_hits[0]] if hedged else pd.NaT
    window_px = values[w_hits[0]] if hedged else delivery_avg

    d_vol = 1 - ratio if extend else 0.0
    delivery_hedged = False
    delivery_hedge_date = pd.NaT
    delivery_px = delivery_avg
    if extend:
        d_hits = np.flatnonzero(values[n:] > avg_entry)
        if d_hits.size:
            delivery_hedged = True
            delivery_hedge_date = dates[n + d_hits[0]]
            delivery_px = values[n + d_hits[0]]

    pnl = (
        ratio * (window_px - avg_entry)
        + d_vol * (delivery_px - avg_entry)
        + (1 - ratio - d_vol) * (delivery_avg - avg_entry)
    )
    return {
        "contract": code,
        "quarter": quarter,
        "year": year,
        "delivery_start": delivery_start,
        "avg_entry": avg_entry,
        "delivery_avg": delivery_avg,
        "hedged": hedged,
        "hedge_date": hedge_date,
        "sale_price": window_px,
        "delivery_hedged": delivery_hedged,
        "delivery_hedge_date": delivery_hedge_date,
        "delivery_sale_price": delivery_px,
        "pnl": pnl,
        "unhedged_pnl": delivery_avg - avg_entry,
        "path": {
            "dates": dates,
            "values": values,
            "run_avg": run_avg,
            "n_window": n,
            "start_date": start_date,
        },
    }


def run_all(contracts, start_frac, threshold, ratio, extend=False):
    rows = [simulate_contract(c, start_frac, threshold, ratio, extend) for c in contracts]
    df = pd.DataFrame(rows).drop(columns="path")
    return df.sort_values(["year", "quarter"]).reset_index(drop=True)


def sweep(contracts, start_fracs, thresholds, ratio, extend=False):
    grid = np.empty((len(thresholds), len(start_fracs)))
    for i, k in enumerate(thresholds):
        for j, s in enumerate(start_fracs):
            pnls = [simulate_contract(c, s, k, ratio, extend)["pnl"] for c in contracts]
            grid[i, j] = np.mean(pnls)
    return grid
