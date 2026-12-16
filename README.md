# smilekit

An options pricing and risk library tested on real Bitcoin and Ether options from Deribit.

**C++17 · Python · pybind11 · NumPy · SciPy · pandas**

- **2.5 µs per Heston price, 4e-8 error** vs published benchmark prices
- **Arbitrage removed from 48 of 49** raw volatility surfaces
- **Up to 5% price gap on exotics** between two models fit to the same vanilla options
- **13% smaller tail hedging error** with a minimum-variance delta vs Black-Scholes

![Hedging error by delta method](figures/hedge_error.png)

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
make core     # build the C++ core and Python bindings
make test     # 39 Python tests + C++ tests, no data needed
```

Full pipeline: `make data`, `make fit`, `make hedge`, `make results`. Data is public, downloaded by script, and not stored here.

---

## What it does

| Step | Method |
|---|---|
| Implied volatility | Black-76, Newton with Brent fallback |
| Arbitrage checks | Call spreads, butterflies, calendar spreads |
| Arbitrage-free surfaces | SVI per expiry, SSVI across expiries (Gatheral and Jacquier 2014) |
| Local volatility | Dupire, from the SSVI surface |
| Heston pricing | COS method, Carr-Madan FFT, Andersen QE Monte Carlo |
| Heston calibration | Levenberg-Marquardt with exact gradients, in C++ (4.1x faster than Python) |
| Model risk | One-touch and down-and-out call under local vol vs Heston |
| Hedging back-test | Daily delta hedge with perpetual futures over 2,113 options |

## Results

| | |
|---|---|
| Data | 762 hourly surfaces, Jul–Oct 2026; 162,773 trades |
| Fit error (vol points) | SVI 1.68, SSVI 2.64, spline 0.81, Heston 6.92 |
| Pricing speed | COS 2.5 µs, FFT 19 µs, Monte Carlo 115 ms |
| Model gap, local vol vs Heston | One-touch 5.0%, down-and-out call 2.5% |
| 95th-percentile hedging error (% of spot) | Black-Scholes 3.35, minimum-variance 2.91, Heston 2.64, unhedged 20.32 |

![Fit error by model, and the exotic price gap](figures/model_fit.png)

Everything else: [RESULTS.md](RESULTS.md).

## Limitations

- **Heston fits crypto smiles poorly:** 6.92 vol points, and only 11% of fits inside the bid-ask spread. That is why the exotic prices differ so much.
- **Most surfaces come from trades:** the free data tier has full quote snapshots only on the first of each month (49 of 762 surfaces).
- **Short hedge test:** about two months, no transaction costs.

## Data

`make data` downloads with no API key: Deribit option chains from [Tardis.dev](https://tardis.dev) free files, Deribit public trades, and the 3-month Treasury bill rate from FRED.

## Layout

```
cpp/        pricing engines, calibrator, bindings, C++ tests
smilekit/   cleaning, arbitrage checks, surfaces, local vol, Heston, hedging
scripts/    download, fit, hedge, results, figures (plot_figures.py)
tests/      pytest
out/        result files behind RESULTS.md
```

<details>
<summary>References</summary>

- Gatheral and Jacquier, *Arbitrage-free SVI volatility surfaces*, Quantitative Finance (2014)
- Fang and Oosterlee, *A novel pricing method for European options based on Fourier-cosine series expansions*, SIAM J. Sci. Comput. (2008)
- Carr and Madan, *Option valuation using the fast Fourier transform*, J. Computational Finance (1999)
- Andersen, *Simple and efficient simulation of the Heston stochastic volatility model*, J. Computational Finance (2008)
- Hull and White, *Optimal delta hedging for options*, J. Banking and Finance (2017)
- Dupire, *Pricing with a smile*, Risk (1994)
- Cont, *Model uncertainty and its impact on the pricing of derivative instruments*, Mathematical Finance (2006)

</details>

MIT License.
