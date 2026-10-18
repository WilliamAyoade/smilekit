#!/usr/bin/env python3
"""M2-M5: arbitrage counts, surface fits, Heston engine benchmarks and calibration,
daily trade-surface fits, local vol and exotic model risk.

Outputs: out/snapshot_fits.json, out/daily_fits_<CCY>.json, out/m2_m3.json,
out/m4_engine.json, out/m5_model_risk.json
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from smilekit import _core  # noqa: E402
from smilekit import arbitrage as arb  # noqa: E402
from smilekit import heston as hs  # noqa: E402
from smilekit import localvol as lvm  # noqa: E402
from smilekit import surfaces as sf  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "out")
FO = [1.5768, 0.0398, 0.5751, -0.5711, 0.0175]  # Fang & Oosterlee (2008) Heston test case
FO_REF = 5.785155450


def _map_tasks(fn, tasks, workers):
    """Process pool when allowed; sequential if the sandbox blocks semaphores."""
    if workers <= 1 or len(tasks) <= 1:
        return [fn(t) for t in tasks]
    try:
        with ProcessPoolExecutor(workers) as ex:
            return list(ex.map(fn, tasks, chunksize=1))
    except PermissionError:
        return [fn(t) for t in tasks]


def err_stats(q: pd.DataFrame, iv_fit: np.ndarray) -> dict:
    ok = np.isfinite(iv_fit)
    e = iv_fit[ok] - q["iv_mid"].values[ok]
    spread = (q["iv_ask"].values - q["iv_bid"].values)[ok]
    fin = np.isfinite(spread) & (spread > 0)
    inside = (iv_fit[ok] >= q["iv_bid"].values[ok]) & (iv_fit[ok] <= q["iv_ask"].values[ok])
    return {"n": int(len(q)), "n_ok": int(ok.sum()), "sse": float(np.sum(e ** 2)),
            "sse_ba": float(np.sum((e[fin] / spread[fin]) ** 2)), "n_ba": int(fin.sum()),
            "inside": int(inside.sum())}


def fit_one(args):
    key, q = args
    q = q.sort_values(["T", "K"]).reset_index(drop=True)
    if q["T"].nunique() < 2 or len(q) < 8:
        return None
    out = {"snapshot": key[0], "ccy": key[1], "n_quotes": len(q), "expiries": int(q["expiry"].nunique())}
    out["raw"] = arb.quote_violations(q)
    t = time.perf_counter()
    svi = sf.fit_svi(q)
    out["t_svi"] = time.perf_counter() - t
    by = {s.T: s for s in svi}
    iv_svi = np.array([np.sqrt(by[T].w(np.array([k]))[0] / T) for T, k in zip(q["T"], q["k"])])
    t = time.perf_counter()
    ss = sf.fit_ssvi(q)
    out["t_ssvi"] = time.perf_counter() - t
    iv_ssvi = ss.iv(q["k"].values, q["T"].values)
    spl = sf.fit_spline(q)
    bys = {s.T: s for s in spl}
    iv_spl = np.array([float(bys[T].iv(k)) for T, k in zip(q["T"], q["k"])])
    t = time.perf_counter()
    h = hs.calibrate(q)
    out["t_heston"] = time.perf_counter() - t
    iv_h = hs.model_ivs(q, h["params"])
    out["fit"] = {"svi": err_stats(q, iv_svi), "ssvi": err_stats(q, iv_ssvi),
                  "spline": err_stats(q, iv_spl), "heston": err_stats(q, iv_h)}
    exp = [(s.T, s.F) for s in svi]
    out["fitted"] = {"ssvi": arb.surface_violations(ss.wfun, list(zip(ss.Ts, ss.Fs))),
                     "svi": arb.surface_violations(sf.slices_wfun(svi), exp),
                     "spline": arb.surface_violations(sf.slices_wfun(spl), exp)}
    _, _, _, lvs = lvm.local_vol_grid(ss, float(ss.Ts[-1]))
    out["localvol"] = lvs
    out["ssvi"] = {"rho": ss.rho, "eta": ss.eta, "gamma": ss.gamma,
                   "Ts": ss.Ts.tolist(), "thetas": ss.thetas.tolist()}
    out["heston"] = {"params": h["params"], "rmse": h["rmse"], "iters": h["iters"],
                     "nfev": h["nfev"], "converged": h["converged"], "feller": h["feller"]}
    return out


def fit_day(args):
    ccy, day, g, prev = args
    ss = sf.fit_ssvi(g)
    h = hs.calibrate(g, extra_starts=[prev] if prev is not None else ())
    iv_h = hs.model_ivs(g, h["params"])
    return {"day": str(day.date()), "n": len(g), "expiries": int(g["expiry"].nunique()),
            "ssvi": {"rho": ss.rho, "eta": ss.eta, "gamma": ss.gamma, "Ts": ss.Ts.tolist(),
                     "thetas": ss.thetas.tolist()},
            "ssvi_rmse_vp": float(100 * np.sqrt(np.mean((ss.iv(g["k"].values, g["T"].values) - g["iv_mid"].values) ** 2))),
            "heston": h["params"], "heston_rmse_vp": float(100 * np.sqrt(np.nanmean((iv_h - g["iv_mid"].values) ** 2))),
            "feller": h["feller"], "converged": h["converged"]}


def daily_fits(ccy: str) -> list:
    q = pd.read_parquet(os.path.join(PROC, f"daily_quotes_{ccy}.parquet"))
    res, prev = [], None
    for day, g in q.groupby("day"):
        if g["expiry"].nunique() < 2:
            continue
        r = fit_day((ccy, day, g.reset_index(drop=True), prev))
        prev = r["heston"]
        res.append(r)
    with open(os.path.join(OUT, f"daily_fits_{ccy}.json"), "w") as f:
        json.dump(res, f)
    return res


def stability(fits: list) -> dict:
    P = np.array([f["heston"] for f in fits])
    out = {}
    for i, n in enumerate(hs.NAMES):
        x = P[:, i]
        d = np.abs(np.diff(np.log(x))) if n != "rho" else np.abs(np.diff(x))
        out[n] = {"median": float(np.median(x)), "p10": float(np.percentile(x, 10)),
                  "p90": float(np.percentile(x, 90)),
                  ("median_abs_daily_change" if n == "rho" else "median_abs_daily_log_change"): float(np.median(d))}
    out["feller_share"] = float(np.mean([f["feller"] for f in fits]))
    out["days"] = len(fits)
    out["heston_rmse_vp_median"] = float(np.median([f["heston_rmse_vp"] for f in fits]))
    out["ssvi_rmse_vp_median"] = float(np.median([f["ssvi_rmse_vp"] for f in fits]))
    return out


def timeit(fn, reps):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        r = fn()
        ts.append(time.perf_counter() - t)
    return r, float(np.median(ts))


def engine_bench(q_latest: pd.DataFrame, h_latest: dict) -> dict:
    out = {}
    # (a) Literature reference: Fang-Oosterlee ATM call; strike chain of 41 for timing.
    Kc = np.linspace(80, 120, 41)
    calls = np.ones_like(Kc, bool)
    cos, t_cos = timeit(lambda: _core.heston_cos(100.0, Kc, 1.0, 1.0, FO, calls), 200)
    fft, t_fft = timeit(lambda: _core.heston_fft(100.0, Kc, 1.0, 1.0, FO, calls), 50)
    i = 20
    mc, t_mc = timeit(lambda: _core.heston_mc(100.0, np.array([100.0]), 1.0, 1.0, FO, np.array([True]),
                                              200000, 100, 42, True, True), 3)
    mc_plain = _core.heston_mc(100.0, np.array([100.0]), 1.0, 1.0, FO, np.array([True]), 200000, 100, 42,
                               False, False)
    mc_anti = _core.heston_mc(100.0, np.array([100.0]), 1.0, 1.0, FO, np.array([True]), 200000, 100, 42,
                              True, False)
    out["reference"] = {
        "params": FO, "ref_price": FO_REF,
        "cos": {"price": float(cos[i]), "err": float(cos[i] - FO_REF), "us_per_price": 1e6 * t_cos / len(Kc),
                "us_per_chain": 1e6 * t_cos, "N": 256},
        "fft": {"price": float(fft[i]), "err": float(fft[i] - FO_REF), "us_per_price": 1e6 * t_fft / len(Kc),
                "us_per_chain": 1e6 * t_fft, "N": 4096},
        "mc": {"price": float(mc["price"][0]), "err": float(mc["price"][0] - FO_REF),
               "stderr": float(mc["stderr"][0]), "ci95": 1.96 * float(mc["stderr"][0]),
               "ms": 1e3 * t_mc, "paths": 200000, "steps": 100,
               "stderr_plain": float(mc_plain["stderr"][0]),
               "stderr_antithetic": float(mc_anti["stderr"][0]),
               "variance_reduction_factor": float((mc_plain["stderr"][0] / mc["stderr"][0]) ** 2)},
    }
    # (b) Crypto parameters (latest BTC calibration): agreement across engines per expiry.
    p = h_latest["params"]
    agree = []
    for (T, F), g in q_latest.groupby(["T", "F"]):
        K, c = g["K"].values, g["call"].values
        ref = _core.heston_cos(F, K, T, 1.0, p, c, 8192, 16.0)
        cosp = _core.heston_cos(F, K, T, 1.0, p, c)
        try:
            fftp = _core.heston_fft(F, K, T, 1.0, p, c)
        except Exception:
            fftp = np.full_like(ref, np.nan)
        m = _core.heston_mc(F, K, T, 1.0, p, c, 200000, max(20, int(T * 365 * 4)), 11, True, True)
        z = np.abs(cosp - m["price"]) / np.maximum(m["stderr"], 1e-12)
        agree.append({"T_days": T * 365, "n": len(K),
                      "cos_max_abs_err_usd": float(np.max(np.abs(cosp - ref))),
                      "fft_max_abs_err_usd": float(np.nanmax(np.abs(fftp - ref))),
                      "mc_max_abs_err_usd": float(np.max(np.abs(m["price"] - ref))),
                      "mc_share_within_ci95": float(np.mean(z <= 1.96)),
                      "fft_share_within_mc_ci95": float(np.mean(np.abs(fftp - m["price"]) <= 1.96 * m["stderr"]))})
    out["crypto_agreement"] = agree
    # (c) Calibration time: native LM (analytic gradient) vs pure Python (SciPy LM, FD Jacobian).
    x0 = hs.initial_guesses(q_latest)[0]
    a = hs.quotes_arrays(q_latest)
    nat, t_nat = timeit(lambda: _core.heston_calibrate(a["T"], a["K"], a["F"], a["DF"], a["call"],
                                                       a["price"], a["w"], x0, 200), 5)
    py, t_py = timeit(lambda: hs.calibrate_python(q_latest, x0), 1)
    out["calibration"] = {"n_quotes": len(q_latest), "expiries": int(q_latest["expiry"].nunique()),
                          "native_ms": 1e3 * t_nat, "native_rmse": nat["rmse"], "native_iters": nat["iters"],
                          "native_nfev": nat["nfev"], "native_params": nat["params"],
                          "python_s": t_py, "python_rmse": py["rmse"], "python_nfev": int(py["nfev"]),
                          "python_params": [float(x) for x in py["params"]],
                          "speedup": t_py / t_nat}
    return out


def pick_book(frame: pd.DataFrame) -> pd.DataFrame:
    """Prefer a Tardis BTC book (full chain) over a thin trade hour."""
    btc = frame[frame["ccy"] == "BTC"]
    if "source" in btc.columns and (btc["source"] == "tardis").any():
        btc = btc[btc["source"] == "tardis"]
    eight = btc[btc["snapshot"].astype(str).str.contains("T08")]
    use = eight if len(eight) else btc
    key = use.groupby("snapshot").size().idxmax()
    return use[use["snapshot"] == key].reset_index(drop=True)


def model_risk(q: pd.DataFrame, target_days: float = 60.0) -> dict:
    ss = sf.fit_ssvi(q)
    h = hs.calibrate(q)
    p = h["params"]
    Ts = np.array(sorted(q["T"].unique()))
    T = float(Ts[np.argmin(np.abs(Ts * 365 - target_days))])
    F = float(q[q["T"] == T]["F"].iloc[0])
    t, k, lv, stats = lvm.local_vol_grid(ss, T * 1.02, nt=200, k_lim=1.5, nk=301)
    K, Hd, Hu = F, 0.85 * F, 1.15 * F
    steps = int(round(T * 365 * 8))
    n_paths = 400000
    call_lv = float(_core.b76_price(F, K, T, ss.iv(0.0, T), 1.0, True)[0])
    call_h = float(_core.heston_cos(F, np.array([K]), T, 1.0, p, np.array([True]))[0])
    tm = time.perf_counter()
    r_lv = _core.lv_exotics(F, T, 1.0, t, k, lv.ravel(), K, Hd, Hu, n_paths, steps, 7, call_lv)
    r_h = _core.heston_exotics(F, T, 1.0, p, K, Hd, Hu, n_paths, steps, 7, call_h)
    t_mc = time.perf_counter() - tm
    # Both models must reprice the same vanillas: check on a strike strip.
    Ks = F * np.exp(np.linspace(-0.3, 0.3, 13))
    mkt = _core.b76_price(F, Ks, T, ss.iv(np.log(Ks / F), T), 1.0, True)
    lvp = _core.lv_mc_vanilla(F, T, 1.0, t, k, lv.ravel(), Ks, n_paths, steps, 9)
    hp = _core.heston_cos(F, Ks, T, 1.0, p, np.ones_like(Ks, bool))
    ivm = ss.iv(np.log(Ks / F), T)
    iv_lv = _core.implied_vol(lvp, F, Ks, T, 1.0, True)
    iv_h = _core.implied_vol(hp, F, Ks, T, 1.0, True)
    return {
        "snapshot": q["snapshot"].iloc[0], "ccy": q["ccy"].iloc[0], "T_days": T * 365, "F": F, "K": K,
        "H_down": Hd, "H_up": Hu, "paths": n_paths, "steps": steps, "mc_seconds": t_mc,
        "heston_params": p, "heston_feller": h["feller"],
        "doc": {"lv": r_lv["doc"], "lv_se": r_lv["doc_se"], "heston": r_h["doc"], "heston_se": r_h["doc_se"],
                "gap_pct": 100 * (r_h["doc"] - r_lv["doc"]) / r_lv["doc"]},
        "one_touch": {"lv": r_lv["ot"], "lv_se": r_lv["ot_se"], "heston": r_h["ot"], "heston_se": r_h["ot_se"],
                      "gap_pct": 100 * (r_h["ot"] - r_lv["ot"]) / r_lv["ot"]},
        "vanilla_call_atm": {"market": call_lv, "lv_mc": r_lv["call"], "heston_cos": call_h},
        "vanilla_strip_iv_rmse_vp": {"lv_vs_market": float(100 * np.sqrt(np.nanmean((iv_lv - ivm) ** 2))),
                                     "heston_vs_market": float(100 * np.sqrt(np.nanmean((iv_h - ivm) ** 2)))},
        "localvol_grid": stats,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-snapshots", type=int, default=400,
                    help="evenly subsample surfaces beyond this many")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    quotes = pd.read_parquet(os.path.join(PROC, "quotes.parquet"))
    # Fit every Tardis hour plus trade surfaces at 08:00 UTC (Deribit expiry clock).
    if "source" in quotes.columns:
        keep = (quotes["source"] == "tardis") | quotes["snapshot"].astype(str).str.contains("T08")
        quotes_fit = quotes[keep]
        if quotes_fit["snapshot"].nunique() < 10:
            quotes_fit = quotes
    else:
        quotes_fit = quotes
    snaps = sorted(quotes_fit["snapshot"].unique())
    if len(snaps) > a.max_snapshots:
        snaps = [snaps[i] for i in np.linspace(0, len(snaps) - 1, a.max_snapshots).round().astype(int)]
    tasks = [((s, c), g) for (s, c), g in quotes_fit[quotes_fit["snapshot"].isin(snaps)].groupby(["snapshot", "ccy"])]
    t0 = time.time()
    fits = [f for f in _map_tasks(fit_one, tasks, a.workers) if f]
    print(f"snapshot fits: {len(fits)} in {time.time() - t0:.0f}s")
    with open(os.path.join(OUT, "snapshot_fits.json"), "w") as f:
        json.dump(fits, f)

    # M2 / M3 aggregation
    m2 = {}
    for kind in ("vertical", "butterfly", "calendar", "exec_vertical", "exec_butterfly"):
        m2[kind] = float(np.mean([f["raw"][kind] > 0 for f in fits]))
    m2["any"] = float(np.mean([(f["raw"]["vertical"] + f["raw"]["butterfly"] + f["raw"]["calendar"]) > 0 for f in fits]))
    m2["mean_violations_per_surface"] = {k: float(np.mean([f["raw"][k] for f in fits]))
                                         for k in ("vertical", "butterfly", "calendar")}
    m2["mean_violations_per_snapshot"] = m2["mean_violations_per_surface"]
    for model in ("ssvi", "svi", "spline"):
        m2[f"after_{model}"] = float(np.mean([(f["fitted"][model]["vertical"] + f["fitted"][model]["butterfly"]
                                               + f["fitted"][model]["calendar"] + f["fitted"][model]["g_negative"]) > 0
                                              for f in fits]))
    m2["ssvi_min_g"] = float(min(f["fitted"]["ssvi"]["min_g"] for f in fits))
    m2["n"] = len(fits)
    m3 = {}
    for model in ("svi", "ssvi", "spline", "heston"):
        s = {k: sum(f["fit"][model][k] for f in fits) for k in ("n", "n_ok", "sse", "sse_ba", "n_ba", "inside")}
        m3[model] = {"rmse_vp": 100 * np.sqrt(s["sse"] / s["n_ok"]), "rmse_ba": np.sqrt(s["sse_ba"] / s["n_ba"]),
                     "inside_pct": 100 * s["inside"] / s["n"], "n": s["n"]}
    m3["times_s"] = {k: float(np.median([f[k] for f in fits])) for k in ("t_svi", "t_ssvi", "t_heston")}
    lv = [f["localvol"] for f in fits]
    m3["localvol"] = {"all_finite": all(x["finite"] for x in lv),
                      "min_positive_share": min(x["positive_share"] for x in lv),
                      "min_lvol": min(x["min_lvol"] for x in lv), "max_lvol": max(x["max_lvol"] for x in lv)}
    snap_h = [f for f in fits]
    m3["snapshot_heston_feller_share"] = float(np.mean([f["heston"]["feller"] for f in snap_h]))
    with open(os.path.join(OUT, "m2_m3.json"), "w") as f:
        json.dump({"m2": m2, "m3": m3}, f, indent=2)
    print(json.dumps({"m2": m2, "m3": m3}, indent=1))

    # Daily trade-surface fits (feed M4 stability and the M6 back-test)
    daily = {}
    for ccy in ("BTC", "ETH"):
        t0 = time.time()
        daily[ccy] = daily_fits(ccy)
        print(f"{ccy} daily fits: {len(daily[ccy])} days in {time.time() - t0:.0f}s")

    q_latest = pick_book(quotes)
    latest = q_latest["snapshot"].iloc[0]
    h_latest = next(f["heston"] for f in fits if f["snapshot"] == latest and f["ccy"] == "BTC") \
        if any(f["snapshot"] == latest and f["ccy"] == "BTC" for f in fits) else hs.calibrate(q_latest)
    m4 = engine_bench(q_latest, h_latest)
    m4["stability"] = {c: stability(daily[c]) for c in daily}
    m4["snapshot_snapshot_stability"] = {}
    for c in ("BTC", "ETH"):
        P = np.array([f["heston"]["params"] for f in fits if f["ccy"] == c])
        if len(P) > 1:
            m4["snapshot_snapshot_stability"][c] = {
                n: float(np.median(np.abs(np.diff(P[:, i] if n == "rho" else np.log(P[:, i])))))
                for i, n in enumerate(hs.NAMES)}
    with open(os.path.join(OUT, "m4_engine.json"), "w") as f:
        json.dump(m4, f, indent=2)
    print(json.dumps({k: m4[k] for k in ("reference", "calibration")}, indent=1))

    # M5 model risk on the latest BTC snapshot
    m5 = model_risk(q_latest)
    with open(os.path.join(OUT, "m5_model_risk.json"), "w") as f:
        json.dump(m5, f, indent=2)
    print(json.dumps(m5, indent=1))


if __name__ == "__main__":
    main()
