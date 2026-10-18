"""Dupire local volatility from an implied total-variance surface w(k, T):

    sigma_loc^2(k, T) = (dw/dT) / g(k),
    g(k) = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2,

i.e. the numerator is the calendar condition and the denominator is Durrleman's
butterfly condition, so an arbitrage-free SSVI surface gives a positive, finite local vol.
"""
from __future__ import annotations

import numpy as np

from .arbitrage import durrleman_g
from .surfaces import SSVI


def local_variance(surface: SSVI, k, T):
    w, wk, wkk, wT = surface.derivs(k, T)
    g = durrleman_g(np.asarray(k, float), w, wk, wkk)
    return wT / g, wT, g


def local_vol_grid(surface: SSVI, T_max: float, nt: int = 120, k_lim: float = 1.2, nk: int = 241):
    """Local variance on a (t, k) grid; t starts slightly above 0 (theta(0) = 0)."""
    t = np.linspace(T_max / nt, T_max, nt)
    k = np.linspace(-k_lim, k_lim, nk)
    lv = np.empty((nt, nk))
    num = np.empty((nt, nk))
    den = np.empty((nt, nk))
    for i, ti in enumerate(t):
        lv[i], num[i], den[i] = local_variance(surface, k, ti)
    t = np.concatenate([[0.0], t])
    lv = np.vstack([lv[0], lv])
    stats = {
        "finite": bool(np.all(np.isfinite(lv))),
        "positive_share": float(np.mean(lv > 0)),
        "nonneg_share": float(np.mean(lv >= 0)),
        "min_lvol": float(np.sqrt(max(lv.min(), 0.0))),
        "max_lvol": float(np.sqrt(lv.max())),
        "min_g": float(den.min()),
        "min_dwdT": float(num.min()),
    }
    return t, k, lv, stats
