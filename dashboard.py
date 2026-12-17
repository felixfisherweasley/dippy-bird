import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import pyplot as plt

import sell_framework as sf
from dippy_bird_backtest import load_contracts
from ytd_hedge_sim import QUARTER_NAMES

st.set_page_config(page_title="Dippy bird", layout="wide")
st.title("Dippy bird: sell framework")
grid_slot = st.container()


@st.cache_data
def load_all():
    return load_contracts()


st.divider()
st.header("Sell framework: implied balance and sell decisions")
st.caption(
    "Q is the implied balance: the average the remaining settles must reach for the whole position to average "
    "the current settle. x is how far Q sits above the settle, in SDs of the forward move, with SDs taken from "
    "contracts that delivered before this window started. A sale is triggered on each day where x >= k."
)


@st.cache_data
def cached_sell_state():
    return sf.build_state()


@st.cache_data
def cached_grid(exit_mode, min_price, window_frac):
    return sf.grid_table(sell_prepared, sell_sds, exit_mode, min_price, window_frac)


sell_prepared, sell_sds = cached_sell_state()
sell_names = [p["code"] for p in sell_prepared]
sell_years = sorted({c[3:] for c in sell_names})
latest = sell_names[-1]
sc1, sc2, sc3, sc4, sc5 = st.columns(5)
sell_year = sc1.selectbox("Year", sell_years, index=sell_years.index(latest[3:]), key="sell_year")
sell_q = sc2.selectbox(
    "Quarter", list(QUARTER_NAMES), index=list(QUARTER_NAMES).index(latest[2]),
    format_func=QUARTER_NAMES.get, key="sell_quarter",
)
sell_hold = sc3.checkbox("Hold (no sell trigger)", key="sell_hold")
sell_k = sc4.slider("Trigger k (x in SDs)", -1.0, 3.0, 1.5, 0.25, disabled=sell_hold, key="sell_k")
sell_f = sc5.slider("Fraction of unsold sold on trigger", 0.1, 1.0, 1.0, 0.05, disabled=sell_hold, key="sell_f")
sell_matches = [c for c in sell_names if c[2] == sell_q and c[3:] == sell_year]
if not sell_matches:
    st.warning(f"No contract for {QUARTER_NAMES[sell_q]} {sell_year}.")
    st.stop()
sell_code = sell_matches[0]
lc1, lc2, lc3 = st.columns(3)
sell_exit = lc1.selectbox(
    "Unsold volume exits at",
    sf.EXIT_MODES,
    index=sf.EXIT_MODES.index(sf.DEFAULT_EXIT),
    format_func=sf.EXIT_TEXT.get,
    key="sell_exit",
)
sell_min = lc2.number_input(
    "Hard sell limit: no sale below ($/MWh)", min_value=0.0, value=sf.MIN_SELL_PRICE, step=1.0, key="sell_min",
)
sell_window = lc3.slider(
    "No-hedging window: no sale in first share of window", 0.0, 0.5, sf.MIN_SELL_WINDOW_FRAC, 0.05, key="sell_window",
)

with grid_slot:
    st.subheader("Grid search: optimal policy under the current limits and exit")
    grid = cached_grid(sell_exit, sell_min, sell_window)
    best = grid.iloc[0]
    hold_mean = grid.loc[np.isinf(grid["k"]), "mean"].iloc[0]
    g1, g2, g3 = st.columns(3)
    g1.metric("Optimal k", f"{best['k']:g}")
    g2.metric("Optimal fraction sold on trigger", f"{best['f']:.0%}")
    g3.metric("Mean PnL at optimum ($/MWh)", f"{best['mean']:+.2f}", f"{best['mean'] - hold_mean:+.2f} vs hold")
    st.dataframe(
        grid.head(10).rename(
            columns={"k": "k", "f": "fraction sold", "mean": "mean PnL", "median": "median PnL", "pct_positive": "% positive"}
        ).round(2),
        hide_index=True,
    )

st.caption(
    f"Hard limits in use: no sale below {sell_min:g} pre-delivery; "
    f"no sale in the first {sell_window:.0%} of the window."
)

k_used = np.inf if sell_hold else sell_k
series = [
    (p["code"], sf.simulate_x(p, k_used, sell_f, sell_exit, sd, sell_min, sell_window))
    for p, sd in zip(sell_prepared, sell_sds)
    if sd is not None
]
series_pnl = np.array([v for _, v in series])
series_labels = [f"{QUARTER_NAMES[c[2]]} {c[3:]}" for c, _ in series]
st.write("PnL per contract under these parameters, in delivery order")
fig3, ax3 = plt.subplots(figsize=(13, 4.5))
ax3.bar(series_labels, series_pnl, color=np.where(series_pnl >= 0, "tab:green", "tab:red"))
ax3.axhline(0, color="black", linewidth=0.8)
ax3.axhline(series_pnl.mean(), color="tab:blue", linestyle="--", label=f"Mean {series_pnl.mean():.2f}")
ax3.set_ylabel("PnL ($/MWh)")
ax3.tick_params(axis="x", rotation=90, labelsize=7)
ax3.legend(fontsize=8, loc="best")
ax3.grid(alpha=0.3, axis="y")
fig3.tight_layout()
st.pyplot(fig3)
plt.close(fig3)
st.caption(
    f"{len(series_pnl)} contracts; mean {series_pnl.mean():.2f} $/MWh; {(series_pnl > 0).mean():.0%} positive."
)

i_sel = sell_names.index(sell_code)
p_sel, sd_sel = sell_prepared[i_sel], sell_sds[i_sel]
if sd_sel is None:
    st.warning("Not enough prior contracts to estimate the SD for this contract.")
    st.stop()

raw = next(c for c in load_all() if c["contract"] == sell_code)
win_dates = pd.to_datetime(raw["window"].index)
del_dates = pd.to_datetime(raw["delivery_path"].index)
tr = sf.trace_x(p_sel, np.inf if sell_hold else sell_k, sell_f, sell_exit, sd_sel, sell_min, sell_window)
hold_tr = sf.trace_x(p_sel, np.inf, sell_f, sell_exit, sd_sel, sell_min, sell_window)
days_df = tr["days"].assign(date=win_dates)
sells = tr["sells"].copy()
sell_idx = sells["day"].astype(int).to_numpy() - 1
sells["date"] = win_dates[sell_idx]
sells["x"] = days_df["x"].to_numpy()[sell_idx]

k1, k2, k3, k4 = st.columns(4)
k1.metric("PnL ($/MWh)", f"{tr['pnl']:+.2f}", f"{tr['pnl'] - hold_tr['pnl']:+.2f} vs hold")
k2.metric("Hold PnL ($/MWh)", f"{hold_tr['pnl']:+.2f}")
if len(sells):
    first = sells.iloc[0]
    k3.metric("First sale", f"{first['date']:%d %b %Y}", f"{first['fraction']:.0%} at {first['price']:.2f}")
else:
    k3.metric("First sale", "none")
k4.metric("Exit price on unsold volume", f"{tr['exit_px']:.2f}")

lo = min(days_df["S"].min(), days_df["m"].min(), p_sel["A"], p_sel["V"], raw["delivery_path"].min())
hi = max(days_df["S"].max(), days_df["m"].max(), p_sel["A"], p_sel["V"], raw["delivery_path"].max())
pad = 0.05 * (hi - lo)
fig, ax = plt.subplots(figsize=(13, 5.5))
ax.plot(del_dates, raw["delivery_path"].to_numpy(float), color="grey", linewidth=0.8, alpha=0.6, label="ASX daily settlement (delivery period)")
ax.plot(win_dates, days_df["S"], color="black", linewidth=1.2, label="ASX daily settlement")
ax.plot(win_dates, days_df["m"], color="tab:blue", label="Running buy average m")
ax.plot(win_dates, days_df["Q"], color="tab:red", alpha=0.35, linestyle=":", linewidth=1.2, label="Q (implied balance)")
if not sell_hold:
    ax.plot(win_dates, days_df["trigger"], color="tab:red", linestyle="--", label="trigger price")
ax.axhline(p_sel["A"], color="grey", linestyle=":", label=f"Buy average A = {p_sel['A']:.2f}")
ax.axhline(p_sel["V"], color="green", linestyle=":", label=f"Delivery average V = {p_sel['V']:.2f}")
ax.axvline(del_dates[0], color="black", linestyle=":", linewidth=0.8, label="Delivery start")
if len(sells):
    ax.scatter(sells["date"], sells["price"], color="red", s=70, zorder=5, label="Sale")
ax.set_ylim(lo - pad, hi + pad)
ax.set_ylabel("$/MWh")
ax.set_title(f"{sell_code}: PnL {tr['pnl']:+.2f} $/MWh")
ax.legend(fontsize=8, loc="best")
ax.grid(alpha=0.3)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
off_chart = int(
    (days_df["Q"].gt(hi + pad) | days_df["Q"].lt(lo - pad)
     | days_df["trigger"].gt(hi + pad) | days_df["trigger"].lt(lo - pad)).sum()
)
st.caption(
    f"The y-axis is fitted to the price lines. Q or the trigger price falls outside that range on "
    f"{off_chart} of {len(days_df)} window days and is clipped; the table below has every value."
)

fig2, ax2 = plt.subplots(figsize=(13, 3.2))
ax2.plot(win_dates, days_df["x"], color="tab:purple", label="x (required move, SDs)")
if not sell_hold:
    ax2.axhline(sell_k, color="red", linestyle="--", label=f"k = {sell_k:g}")
if len(sells):
    ax2.scatter(sells["date"], sells["x"], color="red", s=70, zorder=5, label="Sale")
ax2.axhline(0, color="black", linewidth=0.8)
ax2.set_ylim(-5, 5)
ax2.set_ylabel("SDs")
ax2.legend(fontsize=8, loc="best")
ax2.grid(alpha=0.3)
fig2.tight_layout()
st.pyplot(fig2)
plt.close(fig2)

if len(sells):
    st.write("Sales")
    st.dataframe(sells[["date", "price", "fraction", "x"]].round({"price": 2, "fraction": 2, "x": 2}), hide_index=True)
else:
    st.write("No sales triggered.")

st.write("Day-by-day")
sell_table = days_df[["date", "day", "S", "m", "Q", "sd_left", "x", "trigger", "sold_cum"]].rename(
    columns={
        "S": "settle S",
        "m": "running avg m",
        "Q": "Q implied balance",
        "sd_left": "SD of remaining avg",
        "x": "x (SDs)",
        "trigger": "trigger price",
        "sold_cum": "sold to date",
    }
)
num = sell_table.select_dtypes("number").columns
sell_table[num] = sell_table[num].round(2)
st.dataframe(sell_table, hide_index=True)
