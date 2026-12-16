"""Implied-volatility surface fits: raw SVI per slice, SSVI across slices
(Gatheral & Jacquier 2014), and a plain smoothing-spline baseline.

All fits minimise vega-free implied-vol errors with weights 1 / (half bid-ask in vol),
floored, so wide quotes count less.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator, UnivariateSpline
from scipy.optimize import least_squares, minimize

from .arbitrage import durrleman_g

K_GRID = np.linspace(-1.5, 1.5, 301)  # constraint grid = the arb checker grid, so g >= 0 holds where it is checked


def vol_weights(sl: pd.DataFrame) -> np.ndarray:
    half = 0.5 * (np.minimum(sl["iv_ask"].values, sl["iv_mid"].values * 3) - sl["iv_bid"].values)
    return 1.0 / np.clip(half, 0.0025, 0.5)


# ----------------------------------------------------------------------------- raw SVI
def svi_w(k, a, b, rho, m, s):
    d = k - m
    r = np.sqrt(d * d + s * s)
    return a + b * (rho * d + r)


def svi_derivs(k, a, b, rho, m, s):
    d = k - m
    r = np.sqrt(d * d + s * s)
    w = a + b * (rho * d + r)
    wk = b * (rho + d / r)
    wkk = b * s * s / r ** 3
    return w, wk, wkk


@dataclass
class SVISlice:
    T: float
    F: float
    params: np.ndarray

    def w(self, k):
        return svi_w(k, *self.params)

    def derivs(self, k):
        return svi_derivs(k, *self.params)


SVI_BOUNDS = ([-1.0, 1e-6, -0.999, -1.0, 1e-4], [2.0, 5.0, 0.999, 1.0, 2.0])


def fit_svi_slice(k, iv, T, wts, prev: SVISlice | None = None, grid=K_GRID) -> np.ndarray:
    """Raw SVI with Durrleman g(k) >= 0 and (if prev) w(k) >= w_prev(k) on `grid`.

    Stage 1: bounded least squares without the no-arbitrage constraints, from several starts.
    Stage 2: SLSQP with the constraints, started from the stage-1 optimum and from the
    previous slice; the best feasible point wins. Shifting the previous slice up to this
    slice's ATM level is always feasible and is the last resort.
    """
    w_mkt = iv ** 2 * T
    grid = np.unique(np.concatenate([grid, k]))
    w_prev = prev.w(grid) if prev is not None else None
    lo, hi = np.array(SVI_BOUNDS[0]), np.array(SVI_BOUNDS[1])

    def res(p):
        return wts * (np.sqrt(np.maximum(svi_w(k, *p), 1e-12) / T) - iv)

    def obj(p):
        return float(np.sum(res(p) ** 2))

    def g_con(p):
        return durrleman_g(grid, *svi_derivs(grid, *p))

    def feasible(p, tol=0.0):
        if np.any(svi_w(grid, *p) <= 0) or np.any(g_con(p) < tol):
            return False
        return w_prev is None or bool(np.all(svi_w(grid, *p) - w_prev >= tol))

    atm = float(np.interp(0.0, k, w_mkt))
    starts = []
    for rho0 in (-0.4, 0.2):
        for s0 in (0.03, 0.2):
            starts.append(np.clip([0.5 * atm, 0.5 * max(atm, 1e-5) / s0, rho0, 0.0, s0], lo, hi))
    stage1 = sorted((least_squares(res, x0, bounds=(lo, hi), method="trf", x_scale="jac",
                                   max_nfev=2000) for x0 in starts), key=lambda r: r.cost)
    cands = [r.x for r in stage1 if feasible(r.x, 1e-10)]
    shifted = None
    if prev is not None:
        shifted = prev.params.copy()
        shifted[0] += max(atm - prev.w(np.array([0.0]))[0], 0.0)
    cons = [{"type": "ineq", "fun": lambda p: g_con(p) - 1e-9},
            {"type": "ineq", "fun": lambda p: svi_w(grid, *p) - 1e-10}]
    if w_prev is not None:
        cons.append({"type": "ineq", "fun": lambda p: svi_w(grid, *p) - w_prev - 1e-10})
    seeds = [r.x for r in stage1[:2]] + ([shifted] if shifted is not None else [])
    if prev is None:
        flat = np.clip([atm, 1e-3, 0.0, 0.0, 0.1], lo, hi)
        seeds.append(flat)
        if feasible(flat):
            cands.append(flat)
    scale = 1.0 / max(stage1[0].cost * 2, 1e-12)  # objective ~1 at the unconstrained optimum
    for x0 in seeds:
        r = minimize(lambda p: obj(p) * scale, x0, method="SLSQP", bounds=list(zip(lo, hi)), constraints=cons,
                     options={"maxiter": 500, "ftol": 1e-10})
        if feasible(r.x):
            cands.append(r.x)
    if shifted is not None and feasible(shifted):
        cands.append(shifted)
    if not cands:
        return np.clip([max(atm, 1e-6), 1e-3, 0.0, 0.0, 0.1], lo, hi)
    return min(cands, key=obj)


def fit_svi(q: pd.DataFrame) -> list[SVISlice]:
    out: list[SVISlice] = []
    for _, sl in q.groupby("T"):
        T, F = sl["T"].iloc[0], sl["F"].iloc[0]
        p = fit_svi_slice(sl["k"].values, sl["iv_mid"].values, T, vol_weights(sl),
                          out[-1] if out else None)
        out.append(SVISlice(T, F, p))
    return out


# ----------------------------------------------------------------------------- SSVI
def ssvi_phi(theta, eta, gamma):
    return eta / (theta ** gamma * (1.0 + theta) ** (1.0 - gamma))


def ssvi_w(k, theta, rho, eta, gamma):
    ph = ssvi_phi(theta, eta, gamma)
    z = ph * k
    return 0.5 * theta * (1.0 + rho * z + np.sqrt((z + rho) ** 2 + 1.0 - rho ** 2))


@dataclass
class SSVI:
    """SSVI surface w(k, theta(T)) with power-law phi. theta(T) is a monotone PCHIP
    interpolation of the fitted ATM total variances (linear from 0 before the first)."""
    Ts: np.ndarray
    thetas: np.ndarray
    rho: float
    eta: float
    gamma: float
    Fs: np.ndarray | None = None

    def __post_init__(self):
        t = np.concatenate([[0.0], self.Ts])
        th = np.concatenate([[0.0], self.thetas])
        self._theta = PchipInterpolator(t, th, extrapolate=False)
        self._dtheta = self._theta.derivative()

    def theta(self, T):
        T = np.asarray(T, float)
        last_slope = (self.thetas[-1] - self.thetas[-2]) / (self.Ts[-1] - self.Ts[-2]) \
            if len(self.Ts) > 1 else self.thetas[-1] / self.Ts[-1]
        return np.where(T <= self.Ts[-1], self._theta(np.minimum(T, self.Ts[-1])),
                        self.thetas[-1] + max(last_slope, 0.0) * (T - self.Ts[-1]))

    def dtheta(self, T):
        T = np.asarray(T, float)
        last_slope = (self.thetas[-1] - self.thetas[-2]) / (self.Ts[-1] - self.Ts[-2]) \
            if len(self.Ts) > 1 else self.thetas[-1] / self.Ts[-1]
        return np.where(T <= self.Ts[-1], self._dtheta(np.minimum(T, self.Ts[-1])),
                        max(last_slope, 0.0))

    def w(self, k, T):
        return ssvi_w(np.asarray(k, float), self.theta(T), self.rho, self.eta, self.gamma)

    def iv(self, k, T):
        return np.sqrt(self.w(k, T) / T)

    def derivs(self, k, T):
        """(w, w_k, w_kk, w_T) analytically."""
        k = np.asarray(k, float)
        th, dth = self.theta(T), self.dtheta(T)
        rho, eta, gm = self.rho, self.eta, self.gamma
        ph = ssvi_phi(th, eta, gm)
        z = ph * k
        R = np.sqrt((z + rho) ** 2 + 1.0 - rho ** 2)
        f = 1.0 + rho * z + R
        fz = rho + (z + rho) / R
        fzz = (1.0 - rho ** 2) / R ** 3
        w = 0.5 * th * f
        wk = 0.5 * th * ph * fz
        wkk = 0.5 * th * ph ** 2 * fzz
        dph = ph * (-gm / th + (gm - 1.0) / (1.0 + th))
        w_theta = 0.5 * f + 0.5 * th * fz * k * dph
        return w, wk, wkk, w_theta * dth

    def wfun(self, k, T):
        w, wk, wkk, _ = self.derivs(k, T)
        return w, wk, wkk


def _ssvi_unpack(x, n):
    thetas = np.cumsum(np.exp(np.clip(x[:n], -20.0, 20.0)))
    rho = np.tanh(x[n])
    gamma = 0.5 / (1.0 + np.exp(-x[n + 1]))
    eta = 2.0 / (1.0 + abs(rho)) / (1.0 + np.exp(-x[n + 2]))  # eta (1 + |rho|) < 2
    return thetas, rho, eta, gamma


def fit_ssvi(q: pd.DataFrame) -> SSVI:
    """SSVI with the Gatheral-Jacquier sufficient conditions built into the parametrisation:
    theta non-decreasing, 0 < gamma <= 1/2 and eta (1 + |rho|) <= 2 => free of static arbitrage."""
    groups = [sl for _, sl in q.groupby("T")]
    Ts = np.array([g["T"].iloc[0] for g in groups])
    Fs = np.array([g["F"].iloc[0] for g in groups])
    n = len(groups)
    k = [g["k"].values for g in groups]
    iv = [g["iv_mid"].values for g in groups]
    wt = [vol_weights(g) for g in groups]
    atm = np.array([np.interp(0.0, kk, v ** 2 * T) for kk, v, T in zip(k, iv, Ts)])
    atm = np.maximum.accumulate(np.maximum(atm, 1e-6))
    inc = np.diff(np.concatenate([[0.0], atm]))
    inc = np.maximum(inc, 1e-3 * atm[-1] / n)

    def resid(x):
        th, rho, eta, gm = _ssvi_unpack(x, n)
        out = []
        for i in range(n):
            w = ssvi_w(k[i], th[i], rho, eta, gm)
            out.append(wt[i] * (np.sqrt(w / Ts[i]) - iv[i]))
        return np.concatenate(out)

    best = None
    for rho0 in (-0.3, 0.0, 0.3):
        for s0 in (-1.0, 1.0):
            x0 = np.concatenate([np.log(inc), [np.arctanh(rho0), 0.0, s0]])
            r = least_squares(resid, x0, method="trf", max_nfev=3000, x_scale="jac")
            if best is None or r.cost < best.cost:
                best = r
    th, rho, eta, gm = _ssvi_unpack(best.x, n)
    return SSVI(Ts, th, rho, eta, gm, Fs)


# ----------------------------------------------------------------------------- spline
@dataclass
class SplineSlice:
    T: float
    F: float
    spl: object

    def iv(self, k):
        return self.spl(k)

    def w(self, k):
        return np.maximum(self.spl(k), 1e-4) ** 2 * self.T

    def derivs(self, k):
        s = np.maximum(self.spl(k), 1e-4)
        s1, s2 = self.spl.derivative(1)(k), self.spl.derivative(2)(k)
        w = s * s * self.T
        return w, 2 * s * s1 * self.T, 2 * (s1 * s1 + s * s2) * self.T


def fit_spline(q: pd.DataFrame) -> list[SplineSlice]:
    """Per-slice cubic smoothing spline of IV in k (weights 1/half-spread, s = n points)."""
    out = []
    for _, sl in q.groupby("T"):
        k, iv, wt = sl["k"].values, sl["iv_mid"].values, vol_weights(sl)
        kk, idx = np.unique(k, return_index=True)
        deg = min(3, len(kk) - 1)
        spl = UnivariateSpline(kk, iv[idx], w=wt[idx], k=deg, s=len(kk))
        out.append(SplineSlice(sl["T"].iloc[0], sl["F"].iloc[0], spl))
    return out


def slices_wfun(slices):
    """Turn per-slice fits into wfun(k, T) for arbitrage checks (exact slice lookup)."""
    by_T = {s.T: s for s in slices}

    def wfun(k, T):
        return by_T[T].derivs(k)

    return wfun
