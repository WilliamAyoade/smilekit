#!/usr/bin/env python3
"""M6: daily delta-hedging back-test (BS vs minimum-variance vs Heston) -> out/m6_hedge.json."""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from smilekit import hedging as hd  # noqa: E402
from smilekit.surfaces import SSVI  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "out")
TRAIN_SHARE = 0.4


def load_fits(ccy):
    with open(os.path.join(OUT, f"daily_fits_{ccy}.json")) as f:
        raw = json.load(f)
    fits = {}
    for r in raw:
        s = r["ssvi"]
        day = pd.Timestamp(r["day"], tz="UTC")
        fits[day] = hd.DayFit(SSVI(np.array(s["Ts"]), np.array(s["thetas"]), s["rho"], s["eta"], s["gamma"]),
                              r["heston"])
    return fits


def main():
    out = {"train_share": TRAIN_SHARE, "rebalance": "daily 08:00 UTC", "hedge_instrument": "perpetual",
           "universe": "OTM options traded on the entry day, 7-60 days to expiry, |BS delta| in [0.10, 0.50]"}
    pooled = []
    for ccy in ("BTC", "ETH"):
        t0 = time.time()
        q = pd.read_parquet(os.path.join(PROC, f"daily_quotes_{ccy}.parquet"))
        fw = pd.read_parquet(os.path.join(PROC, f"daily_fwd_{ccy}.parquet"))
        fits = load_fits(ccy)
        m = hd.Market(ccy, q, fw, fits)
        days = m.days
        n_train = int(TRAIN_SHARE * len(days))
        train, test = days[:n_train], days[n_train:]
        coef, info = hd.fit_mv(m, train, q)
        res, sched = hd.run_backtest(m, q, coef, test)
        gain, n_obs = hd.daily_gain(m, q, coef, test)
        res["ccy"] = ccy
        pooled.append(res)
        out[ccy] = {
            "train": [str(train[0].date()), str(train[-1].date())],
            "test": [str(test[0].date()), str(test[-1].date())],
            "mv_coef": {"a": coef[0], "b": coef[1], "c": coef[2], **info},
            "options": int(len(res)), "rebalances": int(res["n_rebal"].sum()),
            "terminal_usd": hd.summarize(res, scale="usd"),
            "terminal_pct_spot": hd.summarize(res, scale="pct_spot"),
            "daily_gain_test": gain, "daily_obs_test": n_obs,
            "seconds": time.time() - t0,
        }
        print(ccy, json.dumps({k: out[ccy][k] for k in ("options", "rebalances", "mv_coef", "daily_gain_test")}, default=float))
        print(json.dumps(out[ccy]["terminal_pct_spot"], indent=1))
    allres = pd.concat(pooled, ignore_index=True)
    allres.to_parquet(os.path.join(OUT, "hedge_pnl.parquet"), index=False)
    out["pooled"] = {"options": int(len(allres)), "rebalances": int(allres["n_rebal"].sum()),
                     "terminal_pct_spot": hd.summarize(allres, scale="pct_spot")}
    with open(os.path.join(OUT, "m6_hedge.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(json.dumps(out["pooled"], indent=1))


if __name__ == "__main__":
    main()
