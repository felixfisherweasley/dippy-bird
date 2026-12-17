import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import pyplot as plt

from dippy_bird_backtest import load_contracts
from hindsight_rules import TRAIN_MAX_YEAR, prepare
from sell_framework import forward_moves, label, params, sd_table, simulate_x

st.set_page_config(page_title="Dippy bird sell policy", layout="wide")
st.title("Dippy bird: sell policy on required-move x")


@st.cache_data
def load_state():
    prepared = sorted((prepare(c) for c in load_contracts()), key=lambda p: p["t0"])
    moves = [forward_moves(p["S"]) for p in prepared]
    sds = [
        sd_table([moves[i] for i in range(len(prepared)) if prepared[i]["t_end"] < p["t0"]])
        for p in prepared
    ]
    elig = [j for j, sd in enumerate(sds) if sd is not None]
    return prepared, sds, elig


def pnl_for(state, k, f, dl):
    prepared, sds, elig = state
    return np.array([simulate_x(prepared[j], k, f, dl, sds[j]) for j in elig])


@st.cache_data
def grid_summary():
    state = load_state()
    prepared, _, elig = state
    train = np.array([prepared[j]["year"] <= TRAIN_MAX_YEAR for j in elig])
    rows = []
    for k, f, dl in params():
        x = pnl_for(state, k, f, dl)
        rows.append(
            {
                "k": k,
                "f": f,
                "delivery_itm": dl,
                "policy": label((k, f, dl)),
                "mean": x.mean(),
                "median": np.median(x),
                "std": x.std(ddof=1),
                "p5": np.percentile(x, 5),
                "min": x.min(),
                "pct_positive": (x > 0).mean() * 100,
                "train_mean": x[train].mean(),
                "test_mean": x[~train].mean(),
            }
        )
    return pd.DataFrame(rows)


def summarise(x):
    return {
        "mean": x.mean(),
        "median": np.median(x),
        "std": x.std(ddof=1),
        "min": x.min(),
        "p5": np.percentile(x, 5),
        "p25": np.percentile(x, 25),
        "p75": np.percentile(x, 75),
        "p95": np.percentile(x, 95),
        "max": x.max(),
        "% positive": (x > 0).mean() * 100,
    }


state = load_state()
prepared, _, elig = state
grid = grid_summary()
best = grid.loc[grid["mean"].idxmax()]
sell_grid = grid[np.isfinite(grid["k"])]
best_sell = sell_grid.loc[sell_grid["mean"].idxmax()]

with st.sidebar:
    st.header("Sell policy")
    hold = st.checkbox(
        "Hold to delivery (no early sales)",
        value=bool(np.isinf(best["k"])),
        help="Default is the grid optimum: no early sales, exit at ITM delivery.",
    )
    k = st.slider(
        "Sell when x >= k (SD units)",
        -1.0,
        3.0,
        1.0,
        0.25,
        disabled=hold,
        help="x = required move from the running buy average to the implied balance, in SDs of the forward move.",
    )
    f = st.slider(
        "Fraction of unsold volume sold on trigger",
        0.05,
        1.0,
        1.0,
        0.05,
        disabled=hold,
    )
    dl = st.checkbox(
        "Unsold volume exits at ITM delivery",
        value=bool(best["delivery_itm"]),
        help="If on, unsold volume exits at the first delivery settle above the buy average; otherwise at the delivery average.",
    )

k_sel = np.inf if hold else k
f_sel = f if not hold else 0.1
x_sel = pnl_for(state, k_sel, f_sel, dl)
x_hold = pnl_for(state, np.inf, 0.1, dl)
codes = [prepared[j]["code"] for j in elig]
years = np.array([prepared[j]["year"] for j in elig])
train = years <= TRAIN_MAX_YEAR

st.info(
    f"Grid optimum (in-sample mean over {len(elig)} contracts): **{best['policy']}**, "
    f"mean {best['mean']:+.2f} $/MWh.  "
    f"Best sell rule: **{best_sell['policy']}**, mean {best_sell['mean']:+.2f} $/MWh."
)

sel, hol = summarise(x_sel), summarise(x_hold)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Mean PnL", f"{sel['mean']:+.2f}", f"{sel['mean'] - hol['mean']:+.2f} vs hold")
c2.metric("Median PnL", f"{sel['median']:+.2f}", f"{sel['median'] - hol['median']:+.2f} vs hold")
c3.metric("Std dev", f"{sel['std']:.2f}", f"{sel['std'] - hol['std']:+.2f} vs hold", delta_color="inverse")
c4.metric("% positive", f"{sel['% positive']:.1f}%", f"{sel['% positive'] - hol['% positive']:+.1f} vs hold")

st.subheader("Distribution of PnL ($/MWh)")
st.dataframe(
    pd.DataFrame({"selected": sel, "hold": hol}).round(2),
    use_container_width=True,
)
st.write(
    f"Train (<= {TRAIN_MAX_YEAR}) mean: selected {x_sel[train].mean():+.2f}, hold {x_hold[train].mean():+.2f}.  "
    f"Test mean: selected {x_sel[~train].mean():+.2f}, hold {x_hold[~train].mean():+.2f}."
)

fig, ax = plt.subplots(figsize=(9, 4))
bins = np.linspace(min(x_sel.min(), x_hold.min()), max(x_sel.max(), x_hold.max()), 25)
ax.hist(x_hold, bins=bins, alpha=0.5, label="hold")
ax.hist(x_sel, bins=bins, alpha=0.5, label="selected")
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("PnL ($/MWh)")
ax.set_ylabel("contracts")
ax.legend()
st.pyplot(fig)

st.subheader("Mean vs std across the policy grid")
fig2, ax2 = plt.subplots(figsize=(9, 5))
for flag, colour in [(True, "tab:blue"), (False, "tab:orange")]:
    g = grid[grid["delivery_itm"] == flag]
    ax2.scatter(g["std"], g["mean"], c=colour, alpha=0.6, label="ITM delivery" if flag else "deliver at V")
ax2.scatter([sel["std"]], [sel["mean"]], marker="*", s=250, c="red", label="selected", zorder=5)
ax2.axhline(0, color="k", lw=0.8)
ax2.set_xlabel("std of PnL ($/MWh)")
ax2.set_ylabel("mean PnL ($/MWh)")
ax2.legend()
st.pyplot(fig2)

st.subheader("Per contract")
per = pd.DataFrame({"contract": codes, "selected": x_sel, "hold": x_hold})
per["selected - hold"] = per["selected"] - per["hold"]
st.dataframe(per.round(2), use_container_width=True, hide_index=True)

with st.expander("Full policy grid (in-sample)"):
    st.dataframe(
        grid.drop(columns=["k", "f", "delivery_itm"]).sort_values("mean", ascending=False).round(2),
        use_container_width=True,
        hide_index=True,
    )
st.caption(
    "In-sample grid over all contracts with enough history. The walk-forward test in sell_framework.py "
    "showed no out-of-sample edge over hold."
)
