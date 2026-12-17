"""Hindsight search over rule-based sell policies for NSW quarterly baseload contracts.

Each rule is applied day by day with only the running window statistics known at each settle,
except the buy price A (the full-window average), which the existing simulator also uses.

Measures at settle S_t (window days, expanding statistics including day t):
  m_t, s_t : running mean and std of window settles
  z_t      : (S_t - m_t) / s_t, how many std devs the settle is from the running mean
  B_t      : implied balance = (S_t - P) / R, where P = proceeds per unit already sold and
             R = unsold fraction. The price the unsold volume must average to keep the
             position at S_t.
  zB_t     : (B_t - m_t) / s_t

Rules:
  Rule 1: nothing sold yet and z_t >= k1 -> sell fraction f1 at S_t.
  Rule 2: partly sold and zB_t >= k2 -> sell all remaining volume at S_t.
  Rule 3 (optional): in delivery, sell remaining volume at the first settle above A, else
                     deliver at V (delivery average).

PnL ($/MWh) = total proceeds per unit volume - A.
"""

import itertools

import numpy as np
import pandas as pd

from dippy_bird_backtest import load_contracts

MIN_STD_OBS = 20
TRAIN_MAX_YEAR = 2021
K1_GRID = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, np.inf]
F1_GRID = [0.25, 0.5, 0.75, 1.0]
K2_GRID = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, np.inf]
DELIVERY_GRID = [False, True]


def prepare(contract):
    window = contract["window"]
    return {
        "code": contract["contract"],
        "year": int(contract["contract"][3:]),
        "t0": contract["window_start"],
        "t_end": contract["delivery_path"].index.max(),
        "A": contract["avg_entry"],
        "V": contract["delivery_avg"],
        "S": window.to_numpy(float).tolist(),
        "m": window.expanding(min_periods=MIN_STD_OBS).mean().to_numpy(float).tolist(),
        "s": window.expanding(min_periods=MIN_STD_OBS).std().to_numpy(float).tolist(),
        "d": contract["delivery_path"].to_numpy(float),
    }


def simulate(p, k1, f1, k2, delivery_on):
    sold, proceeds = 0.0, 0.0
    for S, m, s in zip(p["S"], p["m"], p["s"]):
        if sold >= 1.0:
            break
        if np.isnan(s):
            continue
        if sold == 0.0:
            if (S - m) / s >= k1:
                sold, proceeds = f1, f1 * S
        else:
            remaining = 1 - sold
            implied_balance = (S - proceeds) / remaining
            if (implied_balance - m) / s >= k2:
                sold, proceeds = 1.0, proceeds + remaining * S

    remaining = 1 - sold
    if remaining > 0:
        exit_px = p["V"]
        if delivery_on:
            hits = p["d"][p["d"] > p["A"]]
            if hits.size:
                exit_px = hits[0]
        proceeds += remaining * exit_px
    return proceeds - p["A"]


def simulate_band(p, k, rate, delivery_on):
    """Band policy, evaluated at every settle with the running statistics known that day.

    Implied balance B_t = (S_t - P) / R, with P = proceeds per unit sold and R = unsold fraction.
    d_t = (B_t - m_t) / s_t is how many running std devs the implied balance sits from the buy
    level m_t. When d_t is outside the band (d_t > k), sell min(1, rate * (d_t - k)) of the unsold
    volume at S_t, so the sale grows with the distance outside the band.
    """
    sold, proceeds = 0.0, 0.0
    for S, m, s in zip(p["S"], p["m"], p["s"]):
        remaining = 1 - sold
        if remaining <= 1e-12:
            break
        if np.isnan(s):
            continue
        d = ((S - proceeds) / remaining - m) / s
        if d > k:
            sell = min(1.0, rate * (d - k)) * remaining
            sold += sell
            proceeds += sell * S

    remaining = 1 - sold
    if remaining > 1e-12:
        exit_px = p["V"]
        if delivery_on:
            hits = p["d"][p["d"] > p["A"]]
            if hits.size:
                exit_px = hits[0]
        proceeds += remaining * exit_px
    return proceeds - p["A"]


BAND_K_GRID = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
BAND_RATE_GRID = [0.25, 0.5, 1.0, 2.0]


def band_params():
    return list(itertools.product(BAND_K_GRID, BAND_RATE_GRID, DELIVERY_GRID))


def rule_params():
    """All rule combinations to test, with redundant k1=inf variants removed."""
    params = []
    for k1, f1, k2, dl in itertools.product(K1_GRID, F1_GRID, K2_GRID, DELIVERY_GRID):
        if k1 == np.inf and (f1, k2) != (F1_GRID[0], K2_GRID[0]):
            continue  # without rule 1 nothing is sold in window, so f1 and k2 are irrelevant
        params.append((k1, f1, k2, dl))
    return params


def rule_label(param):
    k1, f1, k2, dl = param
    parts = []
    if k1 < np.inf:
        parts.append(f"sell {f1:.0%} if z>={k1:g}")
        if k2 < np.inf:
            parts.append(f"sell rest if zB>={k2:g}")
    parts.append("delivery ITM sale" if dl else "deliver at V")
    return "; ".join(parts)


def build_pnl_matrix(prepared):
    """PnL per rule (rows, in rule_params order) and per contract (columns, in prepared order)."""
    params = rule_params()
    pnl = np.array([[simulate(p, k1, f1, k2, dl) for p in prepared] for k1, f1, k2, dl in params])
    return params, pnl


def walk_forward(prepared, params, pnl, min_history=8, lookback=0):
    """Choose the best rule on prior contracts only, then apply it to the next contract.

    History for a contract is every contract whose delivery ended before its averaging window
    started, optionally limited to the last `lookback` of them. The rule with the highest mean
    history PnL is applied. Contracts with fewer than `min_history` history contracts are skipped.
    """
    hold = next(i for i, (k1, _, _, dl) in enumerate(params) if k1 == np.inf and not dl)
    chronological = sorted(range(len(prepared)), key=lambda i: prepared[i]["t0"])
    rows = []
    for j in chronological:
        t0 = prepared[j]["t0"]
        hist = [i for i in chronological if prepared[i]["t_end"] < t0]
        if lookback:
            hist = hist[-lookback:]
        if len(hist) < min_history:
            continue
        hist_mean = pnl[:, hist].mean(axis=1)
        best = int(np.argmax(hist_mean))
        rows.append(
            {
                "contract": prepared[j]["code"],
                "rule": rule_label(params[best]),
                "n_history": len(hist),
                "hist_mean": hist_mean[best],
                "oos_pnl": pnl[best, j],
                "hold_pnl": pnl[hold, j],
            }
        )
    return pd.DataFrame(rows)


def main():
    prepared = [prepare(c) for c in load_contracts()]
    train = np.array([p["year"] <= TRAIN_MAX_YEAR for p in prepared])
    n_train, n_test = train.sum(), (~train).sum()

    rows = []
    for k1, f1, k2, dl in rule_params():
        pnl = np.array([simulate(p, k1, f1, k2, dl) for p in prepared])
        rows.append(
            {
                "k1": k1,
                "f1": f1 if k1 < np.inf else np.nan,
                "k2": k2 if k1 < np.inf else np.nan,
                "delivery_itm": dl,
                "mean": pnl.mean(),
                "se": pnl.std(ddof=1) / np.sqrt(len(pnl)),
                "min": pnl.min(),
                "pct_positive": (pnl > 0).mean() * 100,
                "train_mean": pnl[train].mean(),
                "test_mean": pnl[~train].mean(),
            }
        )
    grid = pd.DataFrame(rows)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(f"Contracts: {len(prepared)} (train {n_train} <= {TRAIN_MAX_YEAR}, test {n_test})")
    print(f"Rule combinations tested: {len(grid)}\n")

    cols = ["k1", "f1", "k2", "delivery_itm", "mean", "se", "min", "pct_positive", "train_mean", "test_mean"]
    print("Top 10 by full-sample mean ($/MWh) - hindsight optimum:")
    print(grid.sort_values("mean", ascending=False).head(10)[cols].round(2).to_string(index=False))

    best_train = grid.loc[[grid["train_mean"].idxmax()], cols]
    print("\nBest on train years, reported out of sample:")
    print(best_train.round(2).to_string(index=False))

    hold_mask = (grid["k1"] == np.inf) & (~grid["delivery_itm"])
    baseline = grid.loc[[hold_mask.idxmax()], cols]
    print("\nBaseline, hold to delivery (no sales):")
    print(baseline.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
