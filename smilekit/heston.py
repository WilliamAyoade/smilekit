"""Heston calibration wrappers (native LM with analytic gradients) and a pure-Python
reference implementation (NumPy COS + SciPy Levenberg-Marquardt with finite differences)
used only to benchmark the native engine."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from . import _core

NAMES = ("kappa", "theta", "sigma", "rho", "v0")


def quotes_arrays(q: pd.DataFrame, price_col: str = "mid_usd"):
    vega = np.maximum(q["vega"].values, 1e-8 * q["F"].values)
    return dict(T=q["T"].values, K=q["K"].values, F=q["F"].values, DF=q["DF"].values,
                call=q["call"].values, price=q[price_col].values, w=1.0 / vega)


def initial_guesses(q: pd.DataFrame):
    short = q[q["T"] == q["T"].min()]
    long = q[q["T"] == q["T"].max()]
    v_s = float(np.interp(0.0, short["k"], short["iv_mid"]) ** 2)
    v_l = float(np.interp(0.0, long["k"], long["iv_mid"]) ** 2)
    return [[2.0, v_l, 1.0, r, v_s] for r in (-0.4, 0.0, 0.3)] + [[5.0, v_l, 2.0, 0.0, v_s]]


def calibrate(q: pd.DataFrame, x0=None, price_col: str = "mid_usd", max_iter: int = 200,
              extra_starts=()):
    """Calibrate to OTM quotes; residuals are price errors / vega ~ implied-vol errors."""
    a = quotes_arrays(q, price_col)
    starts = [x0] if x0 is not None else initial_guesses(q)
    starts = list(starts) + [list(s) for s in extra_starts]
    best = None
    for s in starts:
        r = _core.heston_calibrate(a["T"], a["K"], a["F"], a["DF"], a["call"], a["price"], a["w"],
                                   list(s), max_iter)
        if best is None or r["rmse"] < best["rmse"]:
            best = r
    best["feller"] = feller(best["params"])
    return best


def feller(p) -> bool:
    kappa, theta, sigma, _, _ = p
    return bool(2.0 * kappa * theta > sigma ** 2)


def model_prices(q: pd.DataFrame, params) -> np.ndarray:
    out = np.empty(len(q))
    for (T, F), idx in q.groupby(["T", "F"]).indices.items():
        sl = q.iloc[idx]
        out[idx] = _core.heston_cos(F, sl["K"].values, T, sl["DF"].iloc[0], list(params),
                                    sl["call"].values)
    return out


def model_ivs(q: pd.DataFrame, params) -> np.ndarray:
    p = model_prices(q, params)
    return _core.implied_vol(p, q["F"].values, q["K"].values, q["T"].values, q["DF"].values,
                             q["call"].values)


def mv_delta(F, K, T, DF, params, call, rel_bump: float = 1e-4):
    """Heston minimum-variance delta dC/dF + (rho sigma / F) dC/dv0, per unit of forward."""
    K = np.asarray(K, float)
    call = np.asarray(call, bool)
    up = _core.heston_cos(F * (1 + rel_bump), K, T, DF, list(params), call)
    dn = _core.heston_cos(F * (1 - rel_bump), K, T, DF, list(params), call)
    dCdF = (up - dn) / (2 * F * rel_bump)
    _, g = _core.heston_cos_grad(F, K, T, DF, list(params), call)
    rho, sigma = params[3], params[2]
    return dCdF / DF + rho * sigma / F * g[:, 4] / DF, dCdF / DF


# ------------------------------------------------------------------ pure-Python reference
def cf_numpy(u, T, p):
    kappa, theta, sigma, rho, v0 = p
    iu = 1j * u
    beta = kappa - rho * sigma * iu
    d = np.sqrt(beta ** 2 + sigma ** 2 * (iu + u ** 2))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * T)
    C = kappa * theta / sigma ** 2 * ((beta - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    D = (beta - d) / sigma ** 2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)


def cos_numpy(F, K, T, DF, p, call, N=192, L=12.0):
    h = 1e-3
    lp, lm = np.log(cf_numpy(np.array([h, -h]), T, p))
    c1 = (lp - lm).imag / (2 * h)
    c2 = -(lp + lm).real / h ** 2
    E = lambda hh: -(np.log(cf_numpy(np.array([hh]), T, p)) + np.log(cf_numpy(np.array([-hh]), T, p))).real[0]
    c4 = 12 * (E(0.05) / 0.05 ** 2 - E(0.1) / 0.1 ** 2) / (0.1 ** 2 - 0.05 ** 2)
    half = L * np.sqrt(c2 + np.sqrt(abs(c4)))
    aX, bX = c1 - half, c1 + half
    w = bX - aX
    kk = np.arange(N)
    u = kk * np.pi / w
    R = (cf_numpy(u, T, p) * np.exp(-1j * u * aX)).real
    R[0] *= 0.5
    K = np.asarray(K, float)
    x = np.log(F / K)[:, None]
    a, b = x + aX, x + bX
    d = np.minimum(0.0, b)
    uu = u[None, :]
    c, s = np.cos(uu * (d - a)), np.sin(uu * (d - a))
    chi = (c * np.exp(d) - np.exp(a) + uu * s * np.exp(d)) / (1 + uu ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(kk[None, :] == 0, d - a, s / np.where(uu == 0, 1, uu))
    V = np.where(a < d, 2.0 / w * (psi - chi), 0.0)
    put = DF * K * (V @ R)
    return np.where(call, put + DF * (F - K), put)


def calibrate_python(q: pd.DataFrame, x0, price_col: str = "mid_usd"):
    """SciPy LM on the same residuals with finite-difference Jacobians (benchmark only)."""
    a = quotes_arrays(q, price_col)
    groups = list(q.groupby(["T", "F"]).indices.items())

    def to_p(z):
        return [np.exp(z[0]), np.exp(z[1]), np.exp(z[2]), np.tanh(z[3]), np.exp(z[4])]

    def resid(z):
        p = to_p(z)
        out = np.empty(len(q))
        for (T, F), idx in groups:
            out[idx] = cos_numpy(F, a["K"][idx], T, a["DF"][idx][0], p, a["call"][idx])
        return a["w"] * (out - a["price"])

    k, th, s, r, v = x0
    z0 = np.array([np.log(k), np.log(th), np.log(s), np.arctanh(np.clip(r, -0.99, 0.99)), np.log(v)])
    res = least_squares(resid, z0, method="lm", xtol=1e-10, ftol=1e-10, max_nfev=2000)
    return {"params": to_p(res.x), "rmse": float(np.sqrt(np.mean(res.fun ** 2))), "nfev": res.nfev}
