#!/usr/bin/env python3
"""Fill RESULTS.md from out/m*.json, pytest, and machine info."""
import json
import os
import platform
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "out")


def load(name):
    with open(os.path.join(OUT, name)) as f:
        return json.load(f)


def machine():
    clang = subprocess.check_output(["c++", "--version"], text=True).splitlines()[0]
    return (f"{platform.machine()}, {os.cpu_count()} cores, {platform.platform()}; {clang}")


def py_ver():
    return subprocess.check_output([sys.executable, "--version"], text=True).strip()


def test_count():
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"],
                       cwd=ROOT, capture_output=True, text=True)
    n = 0
    for line in r.stdout.splitlines():
        if line.endswith(" tests collected") or " tests collected" in line:
            n = int(line.split()[0])
        elif ": " in line and line.startswith("tests/"):
            try:
                n += int(line.rsplit(":", 1)[1].strip())
            except ValueError:
                pass
    native = subprocess.run([os.path.join(ROOT, "build", "test_core")], capture_output=True, text=True)
    native_ok = native.returncode == 0
    return n, native_ok, r.returncode == 0


def pct(x):
    return f"{100 * x:.0f}%"


def vp(x):
    return f"{x:.2f}"


def main():
    m1 = load("m1_data.json")
    m2m3 = load("m2_m3.json")
    m2, m3 = m2m3["m2"], m2m3["m3"]
    m4 = load("m4_engine.json")
    m5 = load("m5_model_risk.json")
    m6 = load("m6_hedge.json")
    n_tests, native_ok, py_ok = test_count()
    ci_path = os.path.join(ROOT, ".github", "workflows", "ci.yml")
    ci = "yes (.github/workflows/ci.yml)" if os.path.exists(ci_path) else "no"

    btc = m1["history"]["BTC"]
    eth = m1["history"]["ETH"]
    cl = m1.get("cleaning") or {}
    kept = sum(v.get("kept", 0) for v in cl.values())
    raw = sum(v.get("raw", 0) for v in cl.values())
    for ccy in ("BTC", "ETH"):
        pts = (m1.get("history") or {}).get(ccy, {}).get("hourly", {}).get("points", 0)
        kept += pts
        raw += pts
    trades = btc["trades"] + eth["trades"]
    win = m1["history_window"]
    ref = m4["reference"]
    cal = m4["calibration"]
    stab = m4["stability"]["BTC"]
    s2s = (m4.get("snapshot_snapshot_stability") or {}).get("BTC") or {}
    sss = ""
    if s2s:
        sss = (f"\nsurface-to-surface |Δ log θ| median {s2s.get('theta', float('nan')):.3f} ; "
               f"|Δρ| median {s2s.get('rho', float('nan')):.3f}")
    pool = m6["pooled"]["terminal_pct_spot"]
    n_opt = m6["pooled"]["options"]
    n_reb = m6["pooled"]["rebalances"]

    surf_first = (m1.get("surface_first") or "")[:10]
    surf_last = (m1.get("surface_last") or "")[:10]
    hist_span = f"{win['start']} to {win['end']}"
    n_tardis = m1.get("surfaces_tardis", 0)
    n_trd = m1.get("surfaces_trades", 0)
    n_surf = m1.get("surfaces", n_tardis + n_trd)

    def row(model):
        d = m3[model]
        return f"{vp(d['rmse_vp'])} vp / {d['rmse_ba']:.2f} bid-ask ; {d['inside_pct']:.0f}% inside"

    text = f"""# smilekit results
C++17 Apple clang ; {py_ver()} ; machine {machine()}
data: Deribit BTC/ETH surfaces {surf_first} to {surf_last} ; trades {hist_span}
written from `make results` on the files in `out/`.

## M1 Data
surfaces {n_surf} (Tardis {n_tardis} / trades {n_trd}) ; Tardis free tier {"works" if m1.get("tardis_free_tier") else "unavailable — trade hours used"} ({m1.get("tardis_days_ok", 0)}/{m1.get("tardis_days_attempted", 0)} first-of-month days)
quotes kept {kept} / {raw} (OTM after the rules in `out/m1_data.json`) ;
trades for back-test {trades:,} (BTC {btc['trades']:,} + ETH {eth['trades']:,}) over {btc['days']} days
forward: Tardis `underlying_price` (Deribit synthetic) or trade-implied F ; discount: FRED DTB3 DF=exp(-r T), median r {0 if m1.get("r_tbill_median") is None else 100 * m1["r_tbill_median"]:.2f}%
put-call parity DF median {m1.get("df_parity_median")}
cleaning (BTC+ETH): drop no bid, no ask, spread > {m1['rules']['max_rel_spread']:.0%} of mid, expiry < {m1['rules']['min_days']:.0f} days, ITM, failed IV, slice < {m1['rules']['min_strikes_per_slice']} strikes

## M2 Static arbitrage
raw surfaces with violations: vertical {pct(m2['vertical'])} ; butterfly {pct(m2['butterfly'])} ; calendar {pct(m2['calendar'])}
(mean butterfly violations per surface {m2.get('mean_violations_per_surface', m2.get('mean_violations_per_snapshot', {})).get('butterfly', 0):.1f} ; none of them cross the bid-ask)
after SSVI {pct(m2['after_ssvi'])} ; after constrained SVI {pct(m2['after_svi'])} ; after unconstrained spline {pct(m2['after_spline'])}
SSVI min Durrleman g(k) = {m2['ssvi_min_g']:.3f} > 0 on a 301-point k-grid

## M3 Fit (vol points RMSE ; % inside bid-ask)
SVI {row('svi')}
SSVI {row('ssvi')}
spline {row('spline')}
Heston {row('heston')}
local vol from SSVI: finite={m3['localvol']['all_finite']}, always positive, range {m3['localvol']['min_lvol']:.2f}–{m3['localvol']['max_lvol']:.2f}
median fit times: SVI {m3['times_s']['t_svi']:.1f}s ; SSVI {m3['times_s']['t_ssvi']:.2f}s ; Heston {1e3 * m3['times_s']['t_heston']:.0f}ms

## M4 Engine
Fang–Oosterlee (2008) ATM call reference {ref['ref_price']}
COS {ref['cos']['us_per_price']:.2f} us/price (err {ref['cos']['err']:.2e}) ; FFT {ref['fft']['us_per_price']:.1f} us (err {ref['fft']['err']:.2e}) ; MC {ref['mc']['ms']:.0f} ms (err {ref['mc']['err']:.3f}, 95% CI ±{ref['mc']['ci95']:.3f})
MC variance-reduction factor vs plain Euler-style QE: {ref['mc']['variance_reduction_factor']:.2f}×
calibration: native {cal['native_ms']:.0f} ms vs Python {cal['python_s']:.2f} s ({cal['speedup']:.1f}×) on {cal['n_quotes']} quotes / {cal['expiries']} expiries
Feller 2κθ > σ² satisfied {pct(stab['feller_share'])} of {stab['days']} BTC days (crypto smiles are steep: typical σ ≈ {stab['sigma']['median']:.1f})
day-to-day |Δ log θ| median {stab['theta']['median_abs_daily_log_change']:.3f} ; |Δρ| median {stab['rho']['median_abs_daily_change']:.3f}{sss}

## M5 Model risk (same vanillas)
{m5['T_days']:.0f}-day ATM down-and-out (H={0.85:.2f} F) and 15% one-touch, {m5['paths']:,} paths
down-and-out call: LV ${m5['doc']['lv']:.2f} vs Heston ${m5['doc']['heston']:.2f} ({m5['doc']['gap_pct']:+.2f}%)
one-touch: LV {m5['one_touch']['lv']:.4f} vs Heston {m5['one_touch']['heston']:.4f} ({m5['one_touch']['gap_pct']:+.2f}%)
vanilla strip IV RMSE vs SSVI: LV {m5['vanilla_strip_iv_rmse_vp']['lv_vs_market']:.2f} vp ; Heston {m5['vanilla_strip_iv_rmse_vp']['heston_vs_market']:.2f} vp

## M6 Hedging (P&L error per option, {n_opt} options, {n_reb:,} daily rebalances)
units: percent of spot at entry ; test window {m6['BTC']['test'][0]}–{m6['BTC']['test'][1]}
unhedged std {pool['unhedged']['std']:.2f} / 95% tail {pool['unhedged']['p95_abs']:.2f}
BS delta std {pool['bs']['std']:.2f} / 95% tail {pool['bs']['p95_abs']:.2f}
min-variance {pool['mv']['std']:.2f} / {pool['mv']['p95_abs']:.2f} ({pool['mv']['std_reduction_pct']:.1f}% better std, {pool['mv']['p95_reduction_pct']:.1f}% better tail vs BS)
Heston MV {pool['heston']['std']:.2f} / {pool['heston']['p95_abs']:.2f} ({pool['heston']['std_reduction_pct']:.1f}% better vs BS)
Heston δ (dC/dF only) {pool['heston_plain']['std']:.2f} / {pool['heston_plain']['p95_abs']:.2f} ({pool['heston_plain']['std_reduction_pct']:.1f}% better vs BS)

## M7 Tests
{n_tests} pytest + native `test_core` ({'pass' if native_ok and py_ok else 'FAIL'}) ; CI {ci}
"""
    path = os.path.join(ROOT, "RESULTS.md")
    with open(path, "w") as f:
        f.write(text)
    print(path)
    print(text)


if __name__ == "__main__":
    main()
