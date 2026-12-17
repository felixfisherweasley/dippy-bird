import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import pyplot as plt

from dippy_bird_backtest import load_contracts
from hindsight_rules import (
    BAND_K_GRID,
    TRAIN_MAX_YEAR,
    band_params,
    prepare,
    simulate,
    simulate_band,
)

st.set_page_config(page_title="Dippy bird band policy", layout="wide")
st.title("Dippy bird: implied-balance band policy")


@st.cache_data
def load_prepared():
    return [prepare(c) for c in load_contracts()]


@st.cache_data
def band_grid():
    prepared = load_prepared()
    train = np.array([p["year"] <= TRAIN_MAX_YEAR for p in prepared])
    rows = []
    for k, rate, dl in band_params():
        pnl = np.array([simulate_band(p, k, rate, dl) for p in prepared])
        rows.append(
            {
                "k": k,
                "rate": rate,
                "delivery_itm": dl,
                "mean": pnl.mean(),
                "median": np.median(pnl),
                "se": pnl.std(ddof=1) / np.sqrt(len(pnl)),
                "min": pnl.min(),
                "pct_positive": (pnl > 0).mean() * 100,
                "train_mean": pnl[train].mean(),
                "test_mean": pnl[~train].mean(),
            }
        )
    return pd.DataFrame(rows)


def summarise_pnl(x):
    return {
        "mean": x.mean(),
        "std": x.std(),
        "min": x.min(),
        "p5": x.quantile(0.05),
        "p25": x.quantile(0.25),
        "median": x.median(),
        "p75": x.quantile(0.75),
        "p95": x.quantile(0.95),
        "max": x.max(),
        "% positive": (x > 0).mean() * 100,
    }


grid = band_grid()
best = grid.loc[grid["mean"].idxmax()]
best_k = float(best["k"])
best_rate = float(best["rate"])
best_dl = bool(best["delivery_itm"])

with st.sidebar:
    st.header("Band policy")
    k = st.slider(
        "Band k (std devs above buy level)",
        0.5,
        5.0,
        best_k,
        0.25,
        help="Sell is triggered when the implied balance is more than k running std devs above the running buy level.",
    )
    rate = st.slider(
        "Sell rate per std dev beyond band",
        0.05,
        2.0,
        best_rate,
        0.05,
        help="Fraction of unsold volume sold per std dev beyond k, capped at 100%.",
    )
    delivery_on = st.checkbox(
        "Delivery ITM sale",
        value=best_dl,
        help="Unsold volume sells at the first delivery settle above A, else at the delivery average V.",
    )

st.info(
    f"Grid optimum (full-sample mean, {len(grid)} rules): k = {best_k:g}, rate = {best_rate:g}, "
    f"delivery ITM {'on' if best_dl else 'off'}, mean {best['mean']:.2f} $/MWh. "
    "These are the default slider settings."
)
if best_k >= BAND_K_GRID[-1]:
    st.caption(
        f"The optimum is at the top of the k grid ({BAND_K_GRID[-1]:g}). Higher k can be tested on the slider."
    )

prepared = load_prepared()
train = np.array([p["year"] <= TRAIN_MAX_YEAR for p in prepared])
band = np.array([simulate_band(p, k, rate, delivery_on) for p in prepared])
hold = np.array([simulate(p, np.inf, 0.0, np.inf, False) for p in prepared])

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Band mean ($/MWh)", f"{band.mean():.2f}")
m2.metric("Hold mean ($/MWh)", f"{hold.mean():.2f}")
m3.metric("Band median ($/MWh)", f"{np.median(band):.2f}")
m4.metric("Band standard error", f"{band.std(ddof=1) / np.sqrt(len(band)):.2f}")
m5.metric("% contracts positive", f"{(band > 0).mean():.0%}")
m6.metric("Worst contract ($/MWh)", f"{band.min():.2f}")

st.subheader("PnL distribution ($/MWh)")
st.dataframe(
    pd.DataFrame(
        {
            "Band policy": summarise_pnl(pd.Series(band)),
            "Hold to delivery": summarise_pnl(pd.Series(hold)),
        }
    ).round(2)
)

st.subheader("Train and test means ($/MWh)")
st.dataframe(
    pd.DataFrame(
        {"Band policy": [band[train].mean(), band[~train].mean()], "Hold to delivery": [hold[train].mean(), hold[~train].mean()]},
        index=[f"Train (<= {TRAIN_MAX_YEAR})", "Test"],
    ).round(2)
)

fig, ax = plt.subplots(figsize=(11, 4.5))
bins = np.histogram_bin_edges(np.concatenate([band, hold]), bins=20)
ax.hist(hold, bins=bins, alpha=0.5, color="grey", label=f"Hold to delivery (mean {hold.mean():.2f})")
ax.hist(band, bins=bins, alpha=0.6, color="tab:blue", label=f"Band policy (mean {band.mean():.2f})")
ax.axvline(0, color="black", linewidth=0.8)
ax.axvline(band.mean(), color="tab:blue", linestyle="--")
ax.axvline(hold.mean(), color="grey", linestyle="--")
ax.set_xlabel("PnL ($/MWh)")
ax.set_ylabel("Contracts")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("Grid sensitivity: mean PnL by k and sell rate")
st.caption("Grid values only, for the delivery setting selected in the sidebar.")
sens = grid[grid["delivery_itm"] == delivery_on].pivot(index="k", columns="rate", values="mean")
fig, ax = plt.subplots(figsize=(8, 4))
im = ax.imshow(sens.to_numpy(float), cmap="RdYlGn", aspect="auto")
ax.set_xticks(range(sens.shape[1]), [f"{r:g}" for r in sens.columns])
ax.set_yticks(range(sens.shape[0]), [f"{x:g}" for x in sens.index])
for i in range(sens.shape[0]):
    for j in range(sens.shape[1]):
        ax.text(j, i, f"{sens.iat[i, j]:.1f}", ha="center", va="center", fontsize=7)
ax.set_xlabel("Sell rate")
ax.set_ylabel("Band k")
fig.colorbar(im, ax=ax, label="Mean PnL ($/MWh)")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("Per-contract results")
table = pd.DataFrame(
    {
        "contract": [p["code"] for p in prepared],
        "A": [p["A"] for p in prepared],
        "V": [p["V"] for p in prepared],
        "band_pnl": band,
        "hold_pnl": hold,
    }
)
table["band_minus_hold"] = table["band_pnl"] - table["hold_pnl"]
st.dataframe(table.round(2))

with st.expander(f"All {len(grid)} grid rules, sorted by mean"):
    st.dataframe(
        grid.sort_values("mean", ascending=False).round(
            {
                "k": 2,
                "rate": 2,
                "mean": 2,
                "median": 2,
                "se": 2,
                "min": 2,
                "pct_positive": 1,
                "train_mean": 2,
                "test_mean": 2,
            }
        )
    )
