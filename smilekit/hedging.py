"""Daily delta-hedging back-test on real BTC/ETH paths.

A short option is sold at the surface price on its entry day and delta-hedged once a day
(08:00 UTC) with the perpetual until expiry; it settles against Deribit's official delivery
price. Terminal hedging P&L of a short option:

    PnL = V_0 - payoff(D_T) + sum_i Delta_i (S_{i+1} - S_i)

Deltas compared (all converted from forward to perpetual units with F/S):
  * BS:   Black-76 delta at the option's own implied vol (from that day's SSVI surface);
  * MV:   Hull & White (2017) minimum-variance delta
          Delta_BS + vega / (S sqrt(T)) * (a + b d + c d^2), d = call delta, with (a, b, c)
          regressed on the training days only;
  * Heston: minimum-variance Heston delta dC/dF + (rho sigma / F) dC/dv with that day's
          calibrated parameters (heston_plain: dC/dF alone, for reference).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import _core
from .heston import mv_delta
from .history import load_delivery, load_perp
from .surfaces import SSVI

YEAR = 365 * 86400.0
METHODS = ("bs", "mv", "heston", "heston_plain")


@dataclass
class DayFit:
    ssvi: SSVI
    heston: list


class Market:
    def __init__(self, ccy: str, quotes: pd.DataFrame, fw: pd.DataFrame, fits: dict):
        self.ccy = ccy
        self.fits = fits  # day -> DayFit
        self.days = sorted(fits)
        self.idx08 = quotes.groupby("day")["index08"].first()
        self.perp = load_perp(ccy)
        self.delivery = load_delivery(ccy)
        self.basis = {(d, e): b for d, e, b in zip(fw["day"], fw["expiry"], fw["basis"])}
        self.rate = {}
        for d, g in fw.groupby("day"):
            T = np.maximum(g["T_anchor"].values, 1 / 365)
            self.rate[d] = float(np.median(g["basis"].values / T))

    def fit(self, day) -> DayFit:
        i = np.searchsorted(self.days, day, side="right") - 1
        return self.fits[self.days[max(i, 0)]]

    def T(self, day, expiry) -> float:
        return (expiry - (day + pd.Timedelta(hours=8))).total_seconds() / YEAR

    def F(self, day, expiry) -> float:
        S = self.idx08.get(day, np.nan)
        if not np.isfinite(S):
            S = self.S(day)
        b = self.basis.get((day, expiry))
        if b is None:
            r = self.rate.get(day, 0.0)
            b = r * max(self.T(day, expiry), 0.0)
        return float(S * np.exp(b))

    def S(self, day) -> float:
        return float(self.perp.get(day + pd.Timedelta(hours=8), np.nan))


def bs_quantities(m: Market, day, expiry, K, call):
    T = m.T(day, expiry)
    F = m.F(day, expiry)
    k = np.log(K / F)
    sig = m.fit(day).ssvi.iv(k, T)
    V = _core.b76_price(F, K, T, sig, 1.0, call)
    dF = _core.b76_delta(F, K, T, sig, call)
    dc = _core.b76_delta(F, K, T, sig, np.ones_like(call, bool))
    vega = _core.b76_vega(F, K, T, sig, 1.0)
    return T, F, sig, V, dF, dc, vega


def fit_mv(m: Market, train_days, quotes: pd.DataFrame, tmin=7, tmax=90):
    """OLS for Hull-White (a, b, c) on daily changes of surface marks over training days."""
    X, Y, base = [], [], []
    for d in train_days:
        d1 = d + pd.Timedelta(days=1)
        if d1 not in m.fits:
            continue
        S0, S1 = m.S(d), m.S(d1)
        if not (np.isfinite(S0) and np.isfinite(S1)):
            continue
        g = quotes[(quotes["day"] == d) & (quotes["T"] * 365 >= tmin) & (quotes["T"] * 365 <= tmax)]
        for e, ge in g.groupby("expiry"):
            K, call = ge["K"].values, ge["call"].values
            T0, F0, s0, V0, dF0, dc0, vg0 = bs_quantities(m, d, e, K, call)
            _, _, _, V1, _, _, _ = bs_quantities(m, d1, e, K, call)
            dS = S1 - S0
            dBS = dF0 * F0 / S0
            Y.append(V1 - V0 - dBS * dS)
            f = vg0 / np.sqrt(T0) * dS / S0
            X.append(np.column_stack([f, f * dc0, f * dc0 ** 2]))
            base.append(V1 - V0 - dBS * dS)
    X, Y = np.vstack(X), np.concatenate(Y)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    gain = 1.0 - np.sum((Y - X @ coef) ** 2) / np.sum(Y ** 2)
    return coef, {"n_obs": int(len(Y)), "in_sample_gain": float(gain)}


def run_backtest(m: Market, quotes: pd.DataFrame, coef, test_days, tmin=7, tmax=60,
                 dmin=0.10, dmax=0.50):
    """Terminal hedging P&L per option for BS, MV and Heston deltas (plus unhedged)."""
    last_t = m.perp.index.max()
    a, b, c = coef
    options = []
    for d in test_days:
        g = quotes[(quotes["day"] == d) & (quotes["T"] * 365 >= tmin) & (quotes["T"] * 365 <= tmax)]
        g = g[g["expiry"] <= min(last_t, m.delivery.index.max())]
        for e, ge in g.groupby("expiry"):
            K, call = ge["K"].values, ge["call"].values
            T0, F0, s0, V0, dF0, _, _ = bs_quantities(m, d, e, K, call)
            sel = (np.abs(dF0) >= dmin) & (np.abs(dF0) <= dmax)
            for kk, cc, vv in zip(K[sel], call[sel], V0[sel]):
                options.append((d, e, float(kk), bool(cc), float(vv), m.S(d)))
    opts = pd.DataFrame(options, columns=["entry", "expiry", "K", "call", "V0", "S0"])
    opts["id"] = np.arange(len(opts))

    # Rebalance schedule: (option, day) pairs; computed in (day, expiry) batches.
    rows = []
    for o in opts.itertuples():
        n_days = int(round((o.expiry - (o.entry + pd.Timedelta(hours=8))).total_seconds() / 86400))
        for i in range(n_days):
            rows.append((o.id, o.entry + pd.Timedelta(days=i), o.expiry, o.K, o.call))
    sched = pd.DataFrame(rows, columns=["id", "day", "expiry", "K", "call"])
    out = {k: np.zeros(len(sched)) for k in METHODS}
    dS = np.zeros(len(sched))
    for (day, e), idx in sched.groupby(["day", "expiry"]).indices.items():
        sl = sched.iloc[idx]
        K, call = sl["K"].values, sl["call"].values.astype(bool)
        T, F, sig, V, dF, dc, vega = bs_quantities(m, day, e, K, call)
        S = m.S(day)
        nxt = day + pd.Timedelta(days=1)
        S1 = m.S(nxt)
        fs = F / S
        out["bs"][idx] = dF * fs
        out["mv"][idx] = (dF + vega / (F * np.sqrt(T)) * (a + b * dc + c * dc ** 2)) * fs
        hp = m.fit(day).heston
        hmv, hplain = mv_delta(F, K, T, 1.0, hp, call)
        out["heston"][idx] = hmv * fs
        out["heston_plain"][idx] = hplain * fs
        dS[idx] = S1 - S
    sched["dS"] = dS
    for k in out:
        sched[k] = out[k] * dS
    hedge = sched.groupby("id")[list(METHODS)].sum()
    D = m.delivery.reindex(opts["expiry"]).values
    payoff = np.where(opts["call"], np.maximum(D - opts["K"], 0), np.maximum(opts["K"] - D, 0))
    res = opts.copy()
    res["payoff"] = payoff
    res["unhedged"] = res["V0"] - payoff
    for k in METHODS:
        res[k] = res["unhedged"] + hedge[k].reindex(res["id"]).values
    res["n_rebal"] = sched.groupby("id").size().reindex(res["id"]).values
    res = res[np.isfinite(res[list(METHODS)]).all(axis=1)]
    return res, sched


def daily_gain(m: Market, quotes: pd.DataFrame, coef, days, tmin=7, tmax=60):
    """1 - SSE(method) / SSE(BS) of one-day hedging errors on surface marks."""
    a, b, c = coef
    err = {k: [] for k in METHODS}
    for d in days:
        d1 = d + pd.Timedelta(days=1)
        if d1 not in m.fits:
            continue
        S0, S1 = m.S(d), m.S(d1)
        if not (np.isfinite(S0) and np.isfinite(S1)):
            continue
        g = quotes[(quotes["day"] == d) & (quotes["T"] * 365 >= tmin) & (quotes["T"] * 365 <= tmax)]
        for e, ge in g.groupby("expiry"):
            K, call = ge["K"].values, ge["call"].values
            T0, F0, s0, V0, dF0, dc0, vg0 = bs_quantities(m, d, e, K, call)
            _, _, _, V1, _, _, _ = bs_quantities(m, d1, e, K, call)
            fs = F0 / S0
            dS = S1 - S0
            dbs = dF0 * fs
            dmv = (dF0 + vg0 / (F0 * np.sqrt(T0)) * (a + b * dc0 + c * dc0 ** 2)) * fs
            dh, dhp = mv_delta(F0, K, T0, 1.0, m.fit(d).heston, call)
            for k, dl in (("bs", dbs), ("mv", dmv), ("heston", dh * fs), ("heston_plain", dhp * fs)):
                err[k].append(V1 - V0 - dl * dS)
    sse = {k: float(np.sum(np.concatenate(v) ** 2)) for k, v in err.items()}
    return {k: 1.0 - sse[k] / sse["bs"] for k in METHODS[1:]}, int(len(np.concatenate(err["bs"])))


def summarize(res: pd.DataFrame, scale: str = "pct_spot") -> dict:
    out = {}
    for k in ("unhedged",) + METHODS:
        x = res[k].values
        if scale == "pct_spot":
            x = 100.0 * x / res["S0"].values
        out[k] = {"mean": float(np.mean(x)), "std": float(np.std(x, ddof=1)),
                  "mae": float(np.mean(np.abs(x))), "p95_abs": float(np.percentile(np.abs(x), 95)),
                  "es95_loss": float(-np.mean(np.sort(x)[: max(1, int(0.05 * len(x)))]))}
    for k in METHODS[1:]:
        out[k]["std_reduction_pct"] = 100.0 * (1 - out[k]["std"] / out["bs"]["std"])
        out[k]["p95_reduction_pct"] = 100.0 * (1 - out[k]["p95_abs"] / out["bs"]["p95_abs"])
    return out
