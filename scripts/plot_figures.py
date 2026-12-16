"""Draw the README figure from out/hedge_pnl.parquet (written by `make hedge`)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pnl = pd.read_parquet(os.path.join(ROOT, "out", "hedge_pnl.parquet"))

methods = [("bs", "Black-Scholes delta"), ("mv", "Minimum-variance delta"), ("heston_plain", "Heston delta")]
std, tail = [], []
for col, _ in methods:
    err = pnl[col] / pnl["S0"] * 100  # hedging error, % of spot at entry
    std.append(err.std())
    tail.append(np.percentile(np.abs(err), 95))

x = np.arange(len(methods))
fig, ax = plt.subplots(figsize=(7.5, 4.2))
b1 = ax.bar(x - 0.18, std, 0.36, label="Standard deviation")
b2 = ax.bar(x + 0.18, tail, 0.36, label="95th percentile of |error|")
ax.bar_label(b1, fmt="%.2f", padding=2)
ax.bar_label(b2, fmt="%.2f", padding=2)
ax.set_xticks(x, [name for _, name in methods])
ax.set_ylabel("Hedging error (% of spot)")
ax.set_title(f"Daily delta hedging of {len(pnl):,} Bitcoin and Ether options (test window)")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "figures", "hedge_error.png"), dpi=150)
print("std", [round(v, 2) for v in std], "p95", [round(v, 2) for v in tail])


# Second figure: fit quality by model, and the exotic price gap between two models fit to the same vanillas.
import json

m3 = json.load(open(os.path.join(ROOT, "out", "m2_m3.json")))["m3"]
m5 = json.load(open(os.path.join(ROOT, "out", "m5_model_risk.json")))

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.15, 1]})
names = [("spline", "Spline (may allow arbitrage)"), ("svi", "SVI"), ("ssvi", "SSVI"), ("heston", "Heston")]
ys = list(range(len(names)))[::-1]
vals = [m3[k]["rmse_vp"] for k, _ in names]
a.barh(ys, vals, color=["#9a9a9a", "#257de0", "#257de0", "#f47230"], height=0.6, edgecolor="white", linewidth=2)
for y, (k, _), v in zip(ys, names, vals):
    a.text(v + 0.1, y, f"{v:.2f}   ({m3[k]['inside_pct']:.0f}% inside bid-ask)", va="center", fontsize=9)
a.set_yticks(ys, [n for _, n in names])
a.set_xlim(0, 11)
a.set_xlabel("Fit error, volatility points (RMSE)")
a.set_title("How well each model fits real quotes", loc="left", fontsize=11)

gaps = [("Down-and-out call", m5["doc"]["gap_pct"]), ("One-touch", m5["one_touch"]["gap_pct"])]
b.barh([1, 0], [g for _, g in gaps], color="#f47230", height=0.5, edgecolor="white", linewidth=2)
for y, (_, g) in zip([1, 0], gaps):
    b.text(g - 0.15, y, f"{g:.1f}%", va="center", ha="right", fontsize=10)
b.set_yticks([1, 0], [n for n, _ in gaps])
b.set_xlim(-7, 0.5)
b.axvline(0, color="#6b6b6b", linewidth=0.8)
b.set_xlabel("Heston price vs local-vol price (%)")
b.set_title("Same vanillas, different exotic prices", loc="left", fontsize=11)

for ax in (a, b):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
fig.tight_layout(w_pad=3)
fig.savefig(os.path.join(ROOT, "figures", "model_fit.png"), dpi=150)
