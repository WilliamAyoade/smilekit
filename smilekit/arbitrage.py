"""Static-arbitrage checks on quotes and on fitted surfaces.

For call prices C(K, T) on a forward F with discount factor DF:
  vertical:  C non-increasing in K and dC/dK >= -DF;
  butterfly: C convex in K (strike-slopes non-decreasing);
  calendar:  total implied variance w(k, T) non-decreasing in T at fixed k = ln(K/F).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import call_prices

PRICE_TOL = 1e-9  # relative to F, absorbs floating-point noise only
W_TOL = 1e-12


def slice_violations(K: np.ndarray, C: np.ndarray, F: float, DF: float = 1.0) -> dict:
    o = np.argsort(K)
    K, C = K[o], C[o]
    tol = PRICE_TOL * F
    dK = np.diff(K)
    dC = np.diff(C)
    slope = dC / dK
    vertical = int(np.sum(dC > tol) + np.sum(slope < -DF - tol / dK))
    butterfly = int(np.sum(np.diff(slope) < -tol / dK[1:])) if len(K) > 2 else 0
    return {"vertical": vertical, "butterfly": butterfly}


def executable_slice_violations(K, C_bid, C_ask, DF: float = 1.0) -> dict:
    """Violations that survive crossing the bid-ask spread (tradeable arbitrage)."""
    o = np.argsort(K)
    K, cb, ca = K[o], C_bid[o], C_ask[o]
    vertical = int(np.sum(cb[1:] > ca[:-1]) + np.sum(ca[1:] - cb[:-1] < -DF * np.diff(K)))
    bfly = 0
    for i in range(1, len(K) - 1):
        lam = (K[i + 1] - K[i]) / (K[i + 1] - K[i - 1])
        if lam * ca[i - 1] + (1 - lam) * ca[i + 1] < cb[i]:
            bfly += 1
    return {"vertical": vertical, "butterfly": bfly}


def calendar_violations(slices: list[tuple[float, np.ndarray, np.ndarray]]) -> int:
    """slices: [(T, k sorted, w)], counts points of the later slice whose total variance
    lies below the earlier slice's (linearly interpolated) total variance."""
    n = 0
    slices = sorted(slices, key=lambda s: s[0])
    for (T1, k1, w1), (T2, k2, w2) in zip(slices[:-1], slices[1:]):
        inside = (k2 >= k1[0]) & (k2 <= k1[-1])
        if not inside.any():
            continue
        w1i = np.interp(k2[inside], k1, w1)
        n += int(np.sum(w2[inside] < w1i - W_TOL))
    return n


def quote_violations(q: pd.DataFrame) -> dict:
    """Arbitrage counts on cleaned quotes of one snapshot / currency."""
    out = {"vertical": 0, "butterfly": 0, "calendar": 0, "exec_vertical": 0, "exec_butterfly": 0}
    cal = []
    for _, sl in q.groupby("expiry"):
        sl = sl.sort_values("K")
        K = sl["K"].values
        F, DF = sl["F"].iloc[0], sl["DF"].iloc[0]
        v = slice_violations(K, call_prices(sl), F, DF)
        out["vertical"] += v["vertical"]
        out["butterfly"] += v["butterfly"]
        e = executable_slice_violations(K, call_prices(sl, "bid_usd"), call_prices(sl, "ask_usd"), DF)
        out["exec_vertical"] += e["vertical"]
        out["exec_butterfly"] += e["butterfly"]
        cal.append((sl["T"].iloc[0], sl["k"].values, sl["w"].values))
    out["calendar"] = calendar_violations(cal)
    return out


def durrleman_g(k, w, wk, wkk):
    """Durrleman's condition g(k) >= 0 <=> no butterfly arbitrage in a total-variance slice."""
    return (1.0 - k * wk / (2.0 * w)) ** 2 - wk ** 2 / 4.0 * (1.0 / w + 0.25) + wkk / 2.0


def surface_violations(wfun, expiries: list[tuple[float, float]], k_grid=None, n_strikes=81) -> dict:
    """Check a fitted surface w(k, T): Durrleman g on a k-grid, calendar on the grid,
    and the price-based vertical/butterfly checks on a dense strike chain per slice.

    wfun(k, T) -> (w, w_k, w_kk); expiries: [(T, F)].
    """
    if k_grid is None:
        k_grid = np.linspace(-1.5, 1.5, 301)
    from ._core import b76_price

    out = {"vertical": 0, "butterfly": 0, "calendar": 0, "g_negative": 0, "min_g": np.inf}
    cal = []
    for T, F in sorted(expiries):
        w, wk, wkk = wfun(k_grid, T)
        g = durrleman_g(k_grid, w, wk, wkk)
        out["g_negative"] += int(np.sum(g < -1e-12))
        out["min_g"] = float(min(out["min_g"], g.min()))
        kk = np.linspace(-1.0, 1.0, n_strikes) * max(0.25, 4 * np.sqrt(np.interp(0.0, k_grid, w)))
        ws, _, _ = wfun(kk, T)
        K = F * np.exp(kk)
        C = b76_price(F, K, T, np.sqrt(ws / T), 1.0, True)
        v = slice_violations(K, C, F)
        out["vertical"] += v["vertical"]
        out["butterfly"] += v["butterfly"]
        cal.append((T, k_grid, w))
    out["calendar"] = calendar_violations(cal)
    return out
