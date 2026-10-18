# smilekit results
C++17 Apple clang ; Python 3.13.7 ; machine arm64, 11 cores, macOS-26.5-arm64-arm-64bit-Mach-O; Apple clang version 15.0.0 (clang-1500.3.9.4)
data: Deribit BTC/ETH surfaces 2024-10-31 to 2026-10-17 ; trades 2026-07-01 to 2026-10-17
written from `make results` on the files in `out/`.
2026-10-18 update: the SVI no-arbitrage constraint grid now matches the 301-point checker grid (was 81 points). Fits, model risk and hedging were re-run (Linux x86_64, 2 cores); timings (M3 fit times, M4) are from the original Mac run. Constrained-SVI surfaces with a violation fell from 88% to 2%.

## M1 Data
surfaces 762 (Tardis 49 / trades 713) ; Tardis free tier works (1/24 first-of-month days)
quotes kept 35259 / 58885 (OTM after the rules in `out/m1_data.json`) ;
trades for back-test 162,773 (BTC 109,938 + ETH 52,835) over 109 days
forward: Tardis `underlying_price` (Deribit synthetic) or trade-implied F ; discount: FRED DTB3 DF=exp(-r T), median r 4.41%
put-call parity DF median 1.0022993523227777
cleaning (BTC+ETH): drop no bid, no ask, spread > 50% of mid, expiry < 2 days, ITM, failed IV, slice < 5 strikes

## M2 Static arbitrage
raw surfaces with violations: vertical 18% ; butterfly 98% ; calendar 0%
(mean butterfly violations per surface 12.3 ; none of them cross the bid-ask)
after SSVI 0% ; after constrained SVI 2% ; after unconstrained spline 100%
SSVI min Durrleman g(k) = 0.259 > 0 on a 301-point k-grid

## M3 Fit (vol points RMSE ; % inside bid-ask)
SVI 1.68 vp / 0.68 bid-ask ; 82% inside
SSVI 2.64 vp / 1.19 bid-ask ; 40% inside
spline 0.81 vp / 0.36 bid-ask ; 85% inside
Heston 6.92 vp / 4.43 bid-ask ; 11% inside
local vol from SSVI: finite=True, always positive, range 0.34–4.70
median fit times: SVI 6.6s ; SSVI 0.06s ; Heston 1376ms

## M4 Engine
Fang–Oosterlee (2008) ATM call reference 5.78515545
COS 2.47 us/price (err 4.47e-08) ; FFT 19.0 us (err -2.33e-07) ; MC 115 ms (err 0.003, 95% CI ±0.022)
MC variance-reduction factor vs plain Euler-style QE: 2.60×
calibration: native 427 ms vs Python 1.76 s (4.1×) on 335 quotes / 11 expiries
Feller 2κθ > σ² satisfied 0% of 109 BTC days (crypto smiles are steep: typical σ ≈ 4.4)
day-to-day |Δ log θ| median 0.072 ; |Δρ| median 0.031
surface-to-surface |Δ log θ| median 0.013 ; |Δρ| median 0.010

## M5 Model risk (same vanillas)
56-day ATM down-and-out (H=0.85 F) and 15% one-touch, 400,000 paths
down-and-out call: LV $5463.56 vs Heston $5329.62 (-2.45%)
one-touch: LV 0.4645 vs Heston 0.4411 (-5.04%)
vanilla strip IV RMSE vs SSVI: LV 0.29 vp ; Heston 1.64 vp

## M6 Hedging (P&L error per option, 2113 options, 36,163 daily rebalances)
units: percent of spot at entry ; test window 2026-08-13–2026-10-17
unhedged std 6.28 / 95% tail 20.32
BS delta std 1.58 / 95% tail 3.35
min-variance 1.51 / 2.91 (4.0% better std, 13.0% better tail vs BS)
Heston MV 1.70 / 3.44 (-7.7% better vs BS)
Heston δ (dC/dF only) 1.50 / 2.64 (4.8% better vs BS)

## M7 Tests
39 pytest + native `test_core` (pass) ; CI yes (.github/workflows/ci.yml)
