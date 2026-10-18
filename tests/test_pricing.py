import itertools
import os
import subprocess

import numpy as np
import pytest
from scipy.stats import norm

from smilekit import _core
from smilekit import heston as hs

FO = [1.5768, 0.0398, 0.5751, -0.5711, 0.0175]
FO_REF = 5.785155450  # Fang & Oosterlee (2008), S = K = 100, T = 1, r = 0
CRYPTO = [8.0, 0.25, 3.0, -0.3, 0.12]  # parameters typical of the daily BTC calibrations
ROOT = os.path.join(os.path.dirname(__file__), "..")


# ------------------------------------------------------------------ Black-76 / implied vol
@pytest.mark.parametrize("call", [True, False])
def test_iv_round_trip_1e10(call):
    worst = 0.0
    for K, T, s in itertools.product([40, 70, 90, 100, 110, 140, 250], [2 / 365, 0.05, 0.5, 2.0],
                                     [0.05, 0.3, 0.8, 1.5, 3.0]):
        p = _core.b76_price(100.0, K, T, s, 0.97, call)[0]
        intrinsic = 0.97 * max((100.0 - K) if call else (K - 100.0), 0.0)
        if p - intrinsic < 1e-12:
            continue
        iv = _core.implied_vol(p, 100.0, K, T, 0.97, call)[0]
        worst = max(worst, abs(_core.b76_price(100.0, K, T, iv, 0.97, call)[0] - p))
    assert worst < 1e-10


def test_iv_rejects_arbitrage_prices():
    assert np.isnan(_core.implied_vol(101.0, 100.0, 100.0, 1.0, 1.0, True)[0])  # above F
    assert np.isnan(_core.implied_vol(4.0, 100.0, 95.0, 1.0, 1.0, True)[0])  # below intrinsic


def test_b76_put_call_parity():
    K = np.linspace(50, 200, 31)
    c = _core.b76_price(100.0, K, 0.7, 0.6, 0.95, True)
    p = _core.b76_price(100.0, K, 0.7, 0.6, 0.95, False)
    assert np.max(np.abs(c - p - 0.95 * (100.0 - K))) < 1e-12


# ------------------------------------------------------------------ Heston engines
def test_heston_cf_basic_properties():
    assert abs(_core.heston_cf(np.array([0j]), 1.0, FO)[0] - 1.0) < 1e-14
    # martingale: E[F_T / F_0] = phi(-i) = 1
    assert abs(_core.heston_cf(np.array([-1j]), 1.0, FO)[0] - 1.0) < 1e-12


def test_cos_literature_reference():
    p = _core.heston_cos(100.0, np.array([100.0]), 1.0, 1.0, FO, np.array([True]), 512, 12.0)[0]
    assert abs(p - FO_REF) < 5e-8


def test_fft_literature_reference():
    p = _core.heston_fft(100.0, np.array([100.0]), 1.0, 1.0, FO, np.array([True]))[0]
    assert abs(p - FO_REF) < 1e-5


@pytest.mark.parametrize("params", [FO, CRYPTO])
def test_cos_put_call_parity(params):
    K = np.linspace(70, 140, 15)
    c = _core.heston_cos(100.0, K, 0.3, 0.98, params, np.ones(15, bool))
    p = _core.heston_cos(100.0, K, 0.3, 0.98, params, np.zeros(15, bool))
    assert np.max(np.abs(c - p - 0.98 * (100.0 - K))) < 1e-10


@pytest.mark.parametrize("params,T", [(FO, 1.0), (CRYPTO, 30 / 365), (CRYPTO, 120 / 365)])
def test_cos_fft_mc_agree_within_mc_ci(params, T):
    K = 100.0 * np.exp(np.linspace(-0.25, 0.25, 9) * np.sqrt(max(T, 0.1)))
    call = K >= 100.0
    cos = _core.heston_cos(100.0, K, T, 1.0, params, call)
    fft = _core.heston_fft(100.0, K, T, 1.0, params, call)
    mc = _core.heston_mc(100.0, K, T, 1.0, params, call, 400000, max(50, int(T * 365 * 4)), 3, True, True)
    tol = 3.0 * mc["stderr"]  # 3 s.e. per strike (9 strikes, family-wise ~2.4%)
    assert np.all(np.abs(cos - mc["price"]) <= tol)
    assert np.all(np.abs(fft - mc["price"]) <= tol + 1e-4)
    assert np.max(np.abs(cos - fft)) < 5e-3


def test_mc_variance_reduction_and_martingale():
    r_plain = _core.heston_mc(100.0, np.array([100.0]), 1.0, 1.0, FO, np.array([True]), 100000, 50, 5, False, False)
    r_vr = _core.heston_mc(100.0, np.array([100.0]), 1.0, 1.0, FO, np.array([True]), 100000, 50, 5, True, True)
    assert r_vr["stderr"][0] < 0.8 * r_plain["stderr"][0]
    # deep ITM call with K -> 0 prices the forward: QE martingale correction keeps E[F_T] = F
    f = _core.heston_mc(100.0, np.array([1e-9]), 2.0, 1.0, CRYPTO, np.array([True]), 200000, 100, 9, True, False)
    assert abs(f["price"][0] - 100.0) < 3 * f["stderr"][0] + 1e-6


def test_mc_deterministic_given_seed():
    a = _core.heston_mc(100.0, np.array([100.0]), 0.5, 1.0, FO, np.array([True]), 20000, 20, 123, True, True)
    b = _core.heston_mc(100.0, np.array([100.0]), 0.5, 1.0, FO, np.array([True]), 20000, 20, 123, True, True)
    assert a["price"][0] == b["price"][0]


def test_analytic_gradient_matches_finite_difference():
    K = np.array([80.0, 100.0, 125.0])
    call = np.array([False, True, True])
    _, g = _core.heston_cos_grad(100.0, K, 0.4, 1.0, CRYPTO, call)
    for i in range(5):
        h = 1e-6 * max(1.0, abs(CRYPTO[i]))
        up, dn = list(CRYPTO), list(CRYPTO)
        up[i] += h
        dn[i] -= h
        fd = (_core.heston_cos(100.0, K, 0.4, 1.0, up, call) - _core.heston_cos(100.0, K, 0.4, 1.0, dn, call)) / (2 * h)
        np.testing.assert_allclose(g[:, i], fd, rtol=1e-4, atol=1e-6)


def test_native_cos_matches_numpy_reference():
    K = np.linspace(60, 150, 19)
    call = K >= 100
    a = _core.heston_cos(100.0, K, 0.25, 1.0, CRYPTO, call, 192, 12.0)
    b = hs.cos_numpy(100.0, K, 0.25, 1.0, CRYPTO, call, 192, 12.0)
    assert np.max(np.abs(a - b)) < 1e-10


def test_calibration_recovers_synthetic_parameters():
    import pandas as pd
    true = [3.0, 0.30, 1.5, -0.4, 0.20]
    rows = []
    for T in (7 / 365, 30 / 365, 90 / 365, 180 / 365):
        K = 100.0 * np.exp(np.linspace(-0.4, 0.4, 15) * np.sqrt(T / 0.25))
        call = K >= 100.0
        p = _core.heston_cos(100.0, K, T, 1.0, true, call)
        iv = _core.implied_vol(p, 100.0, K, T, 1.0, call)
        for k_, c_, p_, iv_ in zip(K, call, p, iv):
            rows.append(dict(T=T, K=k_, F=100.0, DF=1.0, call=c_, mid_usd=p_, iv_mid=iv_, k=np.log(k_ / 100)))
    q = pd.DataFrame(rows)
    q["vega"] = _core.b76_vega(q["F"].values, q["K"].values, q["T"].values, q["iv_mid"].values, 1.0)
    r = hs.calibrate(q)
    np.testing.assert_allclose(r["params"], true, rtol=2e-3)
    assert r["rmse"] < 1e-7


def test_feller_flag():
    assert hs.feller([2.0, 0.04, 0.3, 0, 0.04])
    assert not hs.feller([1.0, 0.04, 0.5, 0, 0.04])


# ------------------------------------------------------------------ exotics vs closed forms
def _bs_call(F, K, T, s):
    return _core.b76_price(F, K, T, s, 1.0, True)[0]


def _flat_lv(s, T):
    t = np.array([0.0, T * 2])
    k = np.array([-3.0, 3.0])
    return t, k, np.full(4, s * s)


def test_lv_barrier_and_one_touch_match_black_scholes_closed_forms():
    F, K, T, s, Hd, Hu = 100.0, 100.0, 0.25, 0.6, 85.0, 120.0
    t, k, lv = _flat_lv(s, T)
    r = _core.lv_exotics(F, T, 1.0, t, k, lv, K, Hd, Hu, 400000, 100, 1, 0.0)
    doc = _bs_call(F, K, T, s) - (F / Hd) * _bs_call(Hd * Hd / F, K, T, s)
    b = np.log(Hu / F)
    sd = s * np.sqrt(T)
    ot = norm.cdf((-b - 0.5 * s * s * T) / sd) + (F / Hu) * norm.cdf((-b + 0.5 * s * s * T) / sd)
    assert abs(r["doc"] - doc) < 4 * r["doc_se"] + 0.01
    assert abs(r["ot"] - ot) < 4 * r["ot_se"] + 2e-3


def test_brownian_bridge_removes_discrete_monitoring_bias():
    """With only 10 steps the bridge-corrected one-touch still matches continuous monitoring."""
    F, T, s, Hu = 100.0, 0.25, 0.6, 120.0
    t, k, lv = _flat_lv(s, T)
    r = _core.lv_exotics(F, T, 1.0, t, k, lv, 100.0, 1.0, Hu, 200000, 10, 2, 0.0)
    b = np.log(Hu / F)
    sd = s * np.sqrt(T)
    ot = norm.cdf((-b - 0.5 * s * s * T) / sd) + (F / Hu) * norm.cdf((-b + 0.5 * s * s * T) / sd)
    assert abs(r["ot"] - ot) < 4 * r["ot_se"] + 3e-3


def test_heston_exotics_reduce_to_black_scholes_when_vol_of_vol_vanishes():
    F, K, T, s, Hd, Hu = 100.0, 100.0, 0.25, 0.5, 85.0, 120.0
    p = [5.0, s * s, 1e-3, 0.0, s * s]
    r = _core.heston_exotics(F, T, 1.0, p, K, Hd, Hu, 200000, 100, 4, 0.0)
    doc = _bs_call(F, K, T, s) - (F / Hd) * _bs_call(Hd * Hd / F, K, T, s)
    assert abs(r["doc"] - doc) < 4 * r["doc_se"] + 0.02


def test_native_ctest_binary():
    exe = os.path.join(ROOT, "build", "test_core")
    if not os.path.exists(exe):
        pytest.skip("native test binary not built")
    out = subprocess.run([exe], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout
