#!/usr/bin/env python3
"""Build hourly surfaces from Tardis (primary) and trades (extra / fallback)."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from smilekit import data, history  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "out")
TARDIS = os.path.join(ROOT, "data", "tardis")


def tardis_surfaces(rates):
    reports = {c: data.CleanReport() for c in ("BTC", "ETH")}
    frames, meta = [], []
    files = sorted(glob.glob(os.path.join(TARDIS, "????-??-??.parquet")))
    tardis_ok = os.path.exists(os.path.join(TARDIS, "index.json"))
    idx = {}
    if tardis_ok:
        with open(os.path.join(TARDIS, "index.json")) as f:
            idx = json.load(f)
    for path in files:
        day_df = pd.read_parquet(path)
        if day_df.empty:
            continue
        for hour in sorted(day_df["hour"].unique()):
            for ccy in ("BTC", "ETH"):
                o = data.tardis_hour_frame(day_df, int(hour), ccy)
                if o.empty:
                    continue
                q = data.clean_options(o, reports[ccy], rates=rates)
                if q.empty:
                    continue
                stamp = pd.Timestamp(int(hour), unit="s", tz="UTC").strftime("%Y%m%dT%H")
                q["snapshot"] = f"tardis_{stamp}"
                q["source"] = "tardis"
                frames.append(q)
                meta.append({"snapshot": q["snapshot"].iloc[0], "ts": int(hour) * 1000,
                             "ccy": ccy, "source": "tardis", "raw": len(o), "kept": len(q),
                             "expiries": int(q["expiry"].nunique()),
                             "df_parity_median": float(np.nanmedian(q["DF_parity"])),
                             "r_tbill": float(np.nanmedian(q["r_tbill"]))})
    return frames, meta, reports, idx


def main():
    os.makedirs(PROC, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    rates = data.load_dtb3()
    frames, meta, reports, tardis_idx = tardis_surfaces(rates)

    trade_hourly = {}
    for ccy in ("BTC", "ETH"):
        hq, hrep = history.build_hourly(ccy, rates)
        trade_hourly[ccy] = hrep
        if len(hq):
            frames.append(hq)
            for snap, g in hq.groupby("snapshot"):
                meta.append({"snapshot": snap, "ts": int(g["ts"].iloc[0]), "ccy": ccy,
                             "source": "trades", "raw": len(g), "kept": len(g),
                             "expiries": int(g["expiry"].nunique()),
                             "df_parity_median": np.nan, "r_tbill": np.nan})

    if not frames:
        raise SystemExit("no surfaces: Tardis download failed and trade window is empty")
    quotes = pd.concat(frames, ignore_index=True, sort=False)
    keep_cols = [c for c in (
        "snapshot", "source", "ts", "ccy", "instrument_name", "expiry", "T", "K", "call", "F",
        "F_source", "F_parity", "DF_parity", "DF", "r_tbill", "bid_usd", "ask_usd", "mid_usd",
        "iv_bid", "iv_mid", "iv_ask", "k", "w", "vega", "open_interest", "index", "day"
    ) if c in quotes.columns]
    quotes[keep_cols].to_parquet(os.path.join(PROC, "quotes.parquet"), index=False)
    meta = pd.DataFrame(meta)
    meta.to_parquet(os.path.join(PROC, "surfaces_meta.parquet"), index=False)

    hist = {}
    for ccy in ("BTC", "ETH"):
        q, fw, rep = history.build_daily(ccy)
        q = history.apply_tbill(q, rates)
        q.to_parquet(os.path.join(PROC, f"daily_quotes_{ccy}.parquet"), index=False)
        fw.to_parquet(os.path.join(PROC, f"daily_fwd_{ccy}.parquet"), index=False)
        rep["first_day"] = str(q["day"].min().date())
        rep["last_day"] = str(q["day"].max().date())
        hist[ccy] = {**rep, "hourly": trade_hourly[ccy]}
        print(ccy, hist[ccy])
    with open(os.path.join(ROOT, "data", "history", "window.json")) as f:
        window = json.load(f)

    n_tardis = int(((meta["source"] == "tardis").sum())) if len(meta) else 0
    n_trades = int(((meta["source"] == "trades").sum())) if len(meta) else 0
    # meta is one row per (surface, ccy)
    n_surf = int(meta.groupby(["snapshot", "ccy"]).ngroups) if len(meta) else 0
    ts = pd.to_datetime(meta["ts"], unit="ms", utc=True)
    m1 = {
        "surfaces": n_surf,
        "surfaces_tardis": n_tardis,
        "surfaces_trades": n_trades,
        "tardis_free_tier": bool(tardis_idx.get("free_tier_works")),
        "tardis_days_ok": tardis_idx.get("days_ok", 0),
        "tardis_days_attempted": tardis_idx.get("days_attempted", 0),
        "surface_first": str(ts.min()) if len(ts) else None,
        "surface_last": str(ts.max()) if len(ts) else None,
        "cleaning": {c: r.counts for c, r in reports.items()},
        "rules": {"max_rel_spread": data.MAX_REL_SPREAD, "min_days": data.MIN_DAYS,
                  "min_strikes_per_slice": data.MIN_STRIKES, "otm_only": True},
        "df_parity_median": float(np.nanmedian(meta["df_parity_median"])) if len(meta) else None,
        "r_tbill_median": float(np.nanmedian(meta["r_tbill"])) if len(meta) else None,
        "dtb3_rows": int(len(rates)),
        "history": hist, "history_window": window,
        "history_rules": {"min_price_coin": history.MIN_PRICE, "min_days": history.MIN_DAYS,
                          "min_instruments_per_slice": history.MIN_INSTR_PER_SLICE},
        "source_note": ("Tardis.dev options_chain first-of-month free samples, hourly last quote; "
                        "plus hourly surfaces from Deribit public trades in the back-test window"),
    }
    with open(os.path.join(OUT, "m1_data.json"), "w") as f:
        json.dump(m1, f, indent=2, default=str)
    print(json.dumps({k: m1[k] for k in ("surfaces", "surfaces_tardis", "surfaces_trades",
                                         "tardis_free_tier", "surface_first", "surface_last")},
                     indent=1))


if __name__ == "__main__":
    main()
