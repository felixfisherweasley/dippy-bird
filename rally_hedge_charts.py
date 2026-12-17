"""Rally-triggered hedge PnL charts, one chart per delivery quarter.

Start points: every STEP-th trading day in each contract's 365-day averaging window.
For each start point t0 with settlement S0, the hedge is placed at the first later
settlement S(t) > S0 * (1 + RALLY) inside the window. If no such rally occurs before
delivery, the contract is not hedged and is delivered at the delivery-period average.

Hedge PnL = exit price - average entry price (A), in $/MWh.
X-axis: days from delivery start to the start point (negative, 0 = delivery start).
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dippy_bird_backtest import BASE_DIR, QUARTER_START_MONTH, load_contracts

RALLY = 0.05
STEP = 5
QUARTER_NAMES = {"H": "Q1", "M": "Q2", "U": "Q3", "Z": "Q4"}


def hedge_points(contract, delivery_start):
    window = contract["window"]
    values = window.to_numpy()
    dates = window.index
    points = []
    for i in range(0, len(values), STEP):
        threshold = values[i] * (1 + RALLY)
        hits = np.nonzero(values[i + 1 :] > threshold)[0]
        if len(hits):
            exit_price = values[i + 1 + hits[0]]
            hedged = True
        else:
            exit_price = contract["delivery_avg"]
            hedged = False
        points.append(
            {
                "days_from_delivery": (dates[i] - delivery_start).days,
                "pnl": exit_price - contract["avg_entry"],
                "hedged": hedged,
            }
        )
    return points


def main():
    rows = []
    for contract in load_contracts():
        code = contract["contract"]
        quarter, year = code[2], int(code[3:])
        delivery_start = pd.Timestamp(year, QUARTER_START_MONTH[quarter], 1)
        for point in hedge_points(contract, delivery_start):
            rows.append({"quarter": quarter, "year": year, **point})
    df = pd.DataFrame(rows)

    cmap = plt.get_cmap("tab20")
    for quarter, label in QUARTER_NAMES.items():
        sub = df[df["quarter"] == quarter]
        years = sorted(sub["year"].unique())

        fig, ax = plt.subplots(figsize=(13, 7))
        for k, year in enumerate(years):
            s = sub[sub["year"] == year].sort_values("days_from_delivery")
            ax.plot(
                s["days_from_delivery"],
                s["pnl"],
                marker="o",
                markersize=3,
                linewidth=1.2,
                color=cmap(k),
                label=str(year),
            )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(
            f"{label} (BN{quarter}) hedge PnL by start day - sell at first settle >{RALLY:.0%} above start, "
            f"start every {STEP} trading days"
        )
        ax.set_xlabel("Days from delivery start (start day of hedge programme)")
        ax.set_ylabel("Hedge PnL ($/MWh)")
        ax.legend(title="Contract year", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        out_path = os.path.join(BASE_DIR, f"rally_hedge_{label}.png")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

        hedge_rate = sub["hedged"].mean() * 100
        print(
            f"{label} (BN{quarter}): years={len(years)} start points={len(sub)} "
            f"hedged={hedge_rate:.1f}% mean PnL={sub['pnl'].mean():.2f} -> {out_path}"
        )


if __name__ == "__main__":
    main()
