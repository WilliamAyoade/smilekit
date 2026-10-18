import numpy as np
import pandas as pd
import pytest

from smilekit import _core
from smilekit import arbitrage as arb
from smilekit import localvol as lvm
from smilekit import surfaces as sf

HESTON = [4.0, 0.30, 1.8, -0.35, 0.25]


def heston_quotes(params=HESTON, expiries=(5, 12, 30, 60, 120, 240), n=21, F=100.0, noise=0.0, seed=0):
    """Synthetic OTM quote set from a Heston surface (arbitrage-free by construction)."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in expiries:
        T = d / 365
        k = np.linspace(-2.5, 2.0, n) * 0.55 * np.sqrt(T)
        K = F * np.exp(k)
        call = K >= F
        p = _core.heston_cos(F, K, T, 1.0, params, call)
        iv = _core.implied_vol(p, F, K, T, 1.0, call) + noise * rng.standard_normal(n)
        for kk, KK, c, v in zip(k, K, call, iv):
            rows.append(dict(expiry=pd.Timestamp("2026-01-01") + pd.Timedelta(days=d), T=T, K=KK, F=F, DF=1.0,
                             call=c, k=kk, iv_mid=v, iv_bid=v - 0.005, iv_ask=v + 0.005))
    q = pd.DataFrame(rows)
    q["w"] = q["iv_mid"] ** 2 * q["T"]
    q["mid_usd"] = _core.b76_price(q["F"].values, q["K"].values, q["T"].values, q["iv_mid"].values, 1.0, q["call"].values)
    q["bid_usd"] = _core.b76_price(q["F"].values, q["K"].values, q["T"].values, q["iv_bid"].values, 1.0, q["call"].values)
    q["ask_usd"] = _core.b76_price(q["F"].values, q["K"].values, q["T"].values, q["iv_ask"].values, 1.0, q["call"].values)
    q["vega"] = _core.b76_vega(q["F"].values, q["K"].values, q["T"].values, q["iv_mid"].values, 1.0)
    return q


@pytest.fixture(scope="module")
def quotes():
    return heston_quotes()


@pytest.fixture(scope="module")
def noisy():
    return heston_quotes(noise=0.01, seed=1)


def test_raw_checks_detect_injected_arbitrage(quotes):
    assert arb.quote_violations(quotes) == {"vertical": 0, "butterfly": 0, "calendar": 0,
                                            "exec_vertical": 0, "exec_butterfly": 0}
    bad = quotes.copy()
    # butterfly: lift one interior call price well above its neighbours' chord
    i = bad.index[(bad["T"] == bad["T"].unique()[2]) & bad["call"]][3]
    bad.loc[i, "mid_usd"] *= 1.5
    # calendar: push one later-expiry ATM total variance below the earlier slice
    T4 = bad["T"].unique()[4]
    j = bad.index[bad["T"] == T4][10]
    bad.loc[j, "w"] = 0.1 * bad.loc[j, "w"]
    v = arb.quote_violations(bad)
    assert v["butterfly"] >= 1 and v["calendar"] >= 1


def test_vertical_spread_check():
    K = np.array([90.0, 100.0, 110.0])
    assert arb.slice_violations(K, np.array([12.0, 13.0, 3.0]), 100.0)["vertical"] == 1  # increasing
    assert arb.slice_violations(K, np.array([30.0, 15.0, 3.0]), 100.0)["vertical"] >= 1  # slope < -1


def test_executable_arbitrage_needs_crossing_the_spread():
    K = np.array([90.0, 100.0, 110.0])
    mid = np.array([12.0, 6.6, 1.0])  # convexity violated at mid
    assert arb.slice_violations(K, mid, 100.0)["butterfly"] == 1
    e = arb.executable_slice_violations(K, mid - 0.5, mid + 0.5)
    assert e["butterfly"] == 0


def test_svi_fit_is_arbitrage_free_and_accurate(noisy):
    svi = sf.fit_svi(noisy)
    v = arb.surface_violations(sf.slices_wfun(svi), [(s.T, s.F) for s in svi])
    assert v["vertical"] == v["butterfly"] == v["calendar"] == v["g_negative"] == 0
    by = {s.T: s for s in svi}
    iv = np.array([np.sqrt(by[T].w(np.array([k]))[0] / T) for T, k in zip(noisy["T"], noisy["k"])])
    assert np.sqrt(np.mean((iv - noisy["iv_mid"]) ** 2)) < 0.015  # ~ injected 1 vol-pt noise


def test_ssvi_fit_is_arbitrage_free(noisy):
    ss = sf.fit_ssvi(noisy)
    assert 0 < ss.gamma <= 0.5 and ss.eta * (1 + abs(ss.rho)) <= 2 + 1e-12
    assert np.all(np.diff(ss.thetas) >= 0)
    v = arb.surface_violations(ss.wfun, list(zip(ss.Ts, ss.Fs)))
    assert v["vertical"] == v["butterfly"] == v["calendar"] == v["g_negative"] == 0
    assert v["min_g"] > 0


def test_ssvi_analytic_derivatives(quotes):
    ss = sf.fit_ssvi(quotes)
    k = np.linspace(-1, 1, 41)
    T = 0.2
    w, wk, wkk, wT = ss.derivs(k, T)
    h = 1e-5
    np.testing.assert_allclose(wk, (ss.w(k + h, T) - ss.w(k - h, T)) / (2 * h), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(wkk, (ss.w(k + h, T) - 2 * w + ss.w(k - h, T)) / h ** 2, rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(wT, (ss.w(k, T + h) - ss.w(k, T - h)) / (2 * h), rtol=1e-5, atol=1e-8)


def test_durrleman_flags_bad_svi():
    k = np.linspace(-1.5, 1.5, 301)
    good = sf.svi_derivs(k, 0.04, 0.1, -0.3, 0.0, 0.2)
    assert arb.durrleman_g(k, *good).min() > 0
    bad = sf.svi_derivs(k, -0.05, 2.0, 0.95, 0.0, 0.03)  # steep wing, tiny curvature radius
    assert arb.durrleman_g(k, *bad).min() < 0


def test_local_vol_positive_finite_and_flat_case(quotes):
    ss = sf.fit_ssvi(quotes)
    t, k, lv, st = lvm.local_vol_grid(ss, float(ss.Ts[-1]))
    assert st["finite"] and st["positive_share"] == 1.0
    # A flat implied surface has local vol equal to implied vol.
    flat = sf.SSVI(np.array([0.1, 0.5, 1.0]), 0.36 * np.array([0.1, 0.5, 1.0]), 0.0, 1e-8, 0.5)
    lv2, _, _ = lvm.local_variance(flat, np.linspace(-0.5, 0.5, 11), 0.3)
    np.testing.assert_allclose(np.sqrt(lv2), 0.6, rtol=1e-6)


def test_spline_baseline_fits_but_is_not_constrained(noisy):
    spl = sf.fit_spline(noisy)
    by = {s.T: s for s in spl}
    iv = np.array([float(by[T].iv(k)) for T, k in zip(noisy["T"], noisy["k"])])
    assert np.sqrt(np.mean((iv - noisy["iv_mid"]) ** 2)) < 0.02
