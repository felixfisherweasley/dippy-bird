"""Sell-decision optimisation in the implied-balance framework.

At window day t (0-based) with days = t + 1 settles elapsed and left = T - days remaining:
  m_t : running buy average (mean of settles so far), the cost basis at t
  Q_t : implied balance = (T * S_t - days * m_t) / left, the average the remaining days must
        achieve for the full position to average S_t
  x_t : (Q_t - S_t) / sd_left = days * (S_t - m_t) / (left * sd_left)
        required move in SD units, where sd_left is the SD of the forward `left`-day average move

SD is estimated only from contracts whose delivery ended before the contract's window started.

Policy (k, f): on each day with x_t >= k and volume remaining, sell fraction f of the remaining
volume at S_t. Unsold volume exits at the price given by the exit convention (see exit_price).

PnL ($/MWh) = total proceeds per unit volume - A, where A is the full window average.
"""

import itertools

import numpy as np
import pandas as pd

from dippy_bird_backtest import load_contracts
from hindsight_rules import TRAIN_MAX_YEAR, prepare

MIN_HISTORY = 3
MIN_HISTORY_SELECT = 5
MAX_N = 300
K_GRID = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, np.inf]
F_GRID = [0.1, 0.25, 0.5, 1.0]
EXIT_MODES = ["final", "V", "first_above"]
EXIT_TEXT = {
    "final": "final delivery settle",
    "V": "delivery average V",
    "first_above": "first delivery settle above A",
}
DEFAULT_EXIT = "final"
MIN_SELL_PRICE = 110.0
MIN_SELL_WINDOW_FRAC = 0.25


def may_sell(days, n, St, min_price=MIN_SELL_PRICE, window_frac=MIN_SELL_WINDOW_FRAC):
    """Hard limits: no sale in the first window_frac of the window, and no sale below min_price."""
    return days > window_frac * n and St >= min_price


def exit_price(p, mode):
    """Price for volume still unsold at the end of the window."""
    if mode == "final":
        return p["d"][-1]
    if mode == "V":
        return p["V"]
    if mode == "first_above":
        hits = p["d"][p["d"] > p["A"]]
        return hits[0] if hits.size else p["V"]
    raise ValueError(f"unknown exit mode: {mode}")


def params():
    out = []
    for k, f in itertools.product(K_GRID, F_GRID):
        if k == np.inf and f != F_GRID[0]:
            continue  # without any sale the sell fraction is irrelevant
        out.append((k, f))
    return out


def label(param):
    k, f = param
    return "hold" if k == np.inf else f"sell {f:.0%} of unsold when x>={k:g}"


def forward_moves(S):
    """moves[N][t] = mean(S[t+1..t+N]) - S[t], for every start t with t+N inside the window."""
    S = np.asarray(S, float)
    c = np.concatenate([[0.0], np.cumsum(S)])
    n = len(S)
    return {N: (c[np.arange(n - N) + N + 1] - c[np.arange(n - N) + 1]) / N - S[: n - N]
            for N in range(1, n)}


def sd_table(hist_moves):
    """SD of the forward N-day move for each N, pooled over prior contracts. None if too little history."""
    if len(hist_moves) < MIN_HISTORY:
        return None
    sd = {}
    for N in range(1, MAX_N + 1):
        parts = [mv[N] for mv in hist_moves if N in mv]
        if len(parts) >= MIN_HISTORY:
            sd[N] = np.concatenate(parts).std(ddof=1)
    return sd


def simulate_x(p, k, f, exit_mode, sd, min_price=MIN_SELL_PRICE, window_frac=MIN_SELL_WINDOW_FRAC):
    S = p["S"]
    n = len(S)
    sold, proceeds, running = 0.0, 0.0, 0.0
    for t, St in enumerate(S):
        running += St
        remaining = 1.0 - sold
        if remaining <= 1e-12:
            break
        days = t + 1
        left = n - days
        if left < 1 or left not in sd:
            continue
        m = running / days
        x = days * (St - m) / (left * sd[left])
        if x >= k and may_sell(days, n, St, min_price, window_frac):
            sell = f * remaining
            sold += sell
            proceeds += sell * St

    remaining = 1.0 - sold
    if remaining > 1e-12:
        proceeds += remaining * exit_price(p, exit_mode)
    return proceeds - p["A"]


def trace_x(p, k, f, exit_mode, sd, min_price=MIN_SELL_PRICE, window_frac=MIN_SELL_WINDOW_FRAC):
    """Day-by-day trace of one contract under the policy, with the same rules as simulate_x.

    Columns: day, S (settle), m (running buy average), Q (implied balance), sd_left,
    x (required move in SDs), trigger (settle at which x reaches k), sold_cum (fraction sold).
    """
    S = p["S"]
    n = len(S)
    rows, sells = [], []
    sold, proceeds, running = 0.0, 0.0, 0.0
    for t, St in enumerate(S):
        running += St
        days = t + 1
        left = n - days
        m = running / days
        Q = (n * St - days * m) / left if left >= 1 else np.nan
        sd_left = sd.get(left, np.nan) if left >= 1 else np.nan
        x = days * (St - m) / (left * sd_left) if np.isfinite(sd_left) else np.nan
        trigger = m + k * sd_left * left / days if np.isfinite(sd_left) and np.isfinite(k) else np.nan
        remaining = 1.0 - sold
        if remaining > 1e-12 and np.isfinite(x) and x >= k and may_sell(days, n, St, min_price, window_frac):
            sell = f * remaining
            sold += sell
            proceeds += sell * St
            sells.append({"day": days, "price": St, "fraction": sell})
        rows.append(
            {"day": days, "S": St, "m": m, "Q": Q, "sd_left": sd_left,
             "x": x, "trigger": trigger, "sold_cum": sold}
        )

    remaining = 1.0 - sold
    exit_px = exit_price(p, exit_mode)
    proceeds_total = proceeds + (remaining * exit_px if remaining > 1e-12 else 0.0)
    return {
        "pnl": proceeds_total - p["A"],
        "days": pd.DataFrame(rows),
        "sells": pd.DataFrame(sells, columns=["day", "price", "fraction"]),
        "exit_px": exit_px,
    }


def build_state():
    """Prepared contracts (by window start) and the SD table each one could use, from prior contracts only."""
    prepared = sorted((prepare(c) for c in load_contracts()), key=lambda p: p["t0"])
    moves = [forward_moves(p["S"]) for p in prepared]
    sds = [
        sd_table([moves[i] for i in range(len(prepared)) if prepared[i]["t_end"] < p["t0"]])
        for p in prepared
    ]
    return prepared, sds


def grid_table(prepared, sds, exit_mode, min_price, window_frac):
    """Mean, median and % positive PnL of each (k, f) policy over contracts with an SD table, best mean first."""
    elig = [j for j, sd in enumerate(sds) if sd is not None]
    rows = []
    for k, f in params():
        x = np.array([simulate_x(prepared[j], k, f, exit_mode, sds[j], min_price, window_frac) for j in elig])
        rows.append({"k": k, "f": f, "mean": x.mean(), "median": np.median(x), "pct_positive": (x > 0).mean() * 100})
    return pd.DataFrame(rows).sort_values("mean", ascending=False, ignore_index=True)


def summarise(x):
    return {
        "n": len(x),
        "mean": x.mean(),
        "median": np.median(x),
        "std": x.std(ddof=1),
        "min": x.min(),
        "p5": np.percentile(x, 5),
        "p25": np.percentile(x, 25),
        "p75": np.percentile(x, 75),
        "p95": np.percentile(x, 95),
        "max": x.max(),
        "pct_positive": (x > 0).mean() * 100,
    }


def main():
    prepared, sds = build_state()
    elig = [j for j, sd in enumerate(sds) if sd is not None]
    e = np.array(elig)
    years = np.array([p["year"] for p in prepared])
    train_e = years[e] <= TRAIN_MAX_YEAR

    grid_params = params()
    hold_r = next(r for r, (k, f) in enumerate(grid_params) if k == np.inf)

    def run_grid(exit_mode):
        pnl = np.full((len(grid_params), len(prepared)), np.nan)
        for r, (k, f) in enumerate(grid_params):
            for j in elig:
                pnl[r, j] = simulate_x(prepared[j], k, f, exit_mode, sds[j])
        return pnl

    pnl = run_grid(DEFAULT_EXIT)
    rows = []
    for r, (k, f) in enumerate(grid_params):
        x = pnl[r, e]
        rows.append(
            {
                "policy": label((k, f)),
                "mean": x.mean(),
                "median": np.median(x),
                "se": x.std(ddof=1) / np.sqrt(x.size),
                "min": x.min(),
                "pct_positive": (x > 0).mean() * 100,
                "train_mean": x[train_e].mean(),
                "test_mean": x[~train_e].mean(),
            }
        )
    grid = pd.DataFrame(rows).sort_values("mean", ascending=False)
    best_r = int(np.argmax(pnl[:, e].mean(axis=1)))

    print(f"Contracts evaluated: {len(elig)} of {len(prepared)} (first with {MIN_HISTORY} prior contracts)")
    print(f"Train (<= {TRAIN_MAX_YEAR}): {train_e.sum()}  Test: {(~train_e).sum()}")
    print(f"Unsold volume exits at: {EXIT_TEXT[DEFAULT_EXIT]}")
    print(f"Hard limits: no sale below {MIN_SELL_PRICE:g} pre-delivery; no sale in first {MIN_SELL_WINDOW_FRAC:.0%} of window\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print("Top 12 policies by mean PnL (in-sample over evaluated contracts):")
    print(grid.head(12).round(2).to_string(index=False))
    print("\nHold row:")
    print(grid[grid["policy"] == label(grid_params[hold_r])].round(2).to_string(index=False))

    print(f"\nBest in-sample policy: {label(grid_params[best_r])}")
    dist = pd.DataFrame({"best": summarise(pnl[best_r, e]), "hold": summarise(pnl[hold_r, e])})
    print(dist.round(2).to_string())

    print("\nSensitivity to the exit convention (best in-sample policy under each):")
    sens = []
    for mode in EXIT_MODES:
        g = run_grid(mode)
        r = int(np.argmax(g[:, e].mean(axis=1)))
        sens.append(
            {
                "exit": EXIT_TEXT[mode],
                "best": label(grid_params[r]),
                "best_mean": g[r, e].mean(),
                "hold_mean": g[hold_r, e].mean(),
            }
        )
    print(pd.DataFrame(sens).round(2).to_string(index=False))

    wf = []
    for j in elig:
        hist = [i for i in elig if prepared[i]["t_end"] < prepared[j]["t0"]]
        if len(hist) < MIN_HISTORY_SELECT:
            continue
        best = int(np.argmax(pnl[:, hist].mean(axis=1)))
        wf.append(
            {
                "contract": prepared[j]["code"],
                "chosen": label(grid_params[best]),
                "n_history": len(hist),
                "oos_pnl": pnl[best, j],
                "hold_pnl": pnl[hold_r, j],
            }
        )
    wf = pd.DataFrame(wf)
    print(f"\nWalk-forward (policy chosen on prior contracts only): n={len(wf)}")
    print(pd.DataFrame({"walk_forward": summarise(wf["oos_pnl"].to_numpy()),
                        "hold": summarise(wf["hold_pnl"].to_numpy())}).round(2).to_string())
    print("\nMost-chosen policies:")
    print(wf["chosen"].value_counts().head(5).to_string())


if __name__ == "__main__":
    main()
