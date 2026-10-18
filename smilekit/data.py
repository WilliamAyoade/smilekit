"""Loading and cleaning Deribit snapshots.

Conventions (verified against Deribit mark prices): option prices are quoted in coin;
USD value = coin price x F where F is the forward of that expiry, and Deribit's marks
are Black-76 on F with DF = 1. Expiries settle at 08:00 UTC.
"""
from __future__ import annotations

import glob
import gzip
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import _core

YEAR_MS = 365.0 * 86400e3
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DTB3_PATH = os.path.join(ROOT, "data", "history", "dtb3.csv")

# Cleaning rules (applied in this order; counts are recorded per rule).
MAX_REL_SPREAD = 0.50  # drop if (ask - bid) / mid > 50%
MIN_DAYS = 2.0  # drop expiries closer than 2 days
MIN_STRIKES = 5  # drop expiry slices with fewer than 5 surviving OTM quotes


def parse_instrument(name: str):
    """'BTC-27NOV26-73000-P' -> (expiry datetime 08:00 UTC, strike, is_call)."""
    _, e, k, cp = name.split("-")
    exp = datetime.strptime(e, "%d%b%y").replace(hour=8, tzinfo=timezone.utc)
    return exp, float(k), cp == "C"


def parse_expiry(code: str) -> datetime:
    return datetime.strptime(code, "%d%b%y").replace(hour=8, tzinfo=timezone.utc)


def snapshot_files(directory: str) -> list[str]:
    return sorted(glob.glob(os.path.join(directory, "*.json.gz")))


def load_snapshot(path: str) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def option_frame(snap: dict, ccy: str) -> pd.DataFrame:
    """Raw option quotes of one currency with parsed contract terms and forwards."""
    ts = snap["ts"]
    o = pd.DataFrame(snap[ccy]["option"])
    if o.empty:
        return o
    parsed = [parse_instrument(n) for n in o["instrument_name"]]
    o["expiry"] = [p[0] for p in parsed]
    o["K"] = [p[1] for p in parsed]
    o["call"] = [p[2] for p in parsed]
    o["T"] = (o["expiry"].map(lambda d: d.timestamp() * 1000.0) - ts) / YEAR_MS
    o["ts"] = ts
    o["ccy"] = ccy
    # Forward per expiry: listed future mid where it exists, else Deribit's synthetic underlying.
    fut = pd.DataFrame(snap[ccy]["future"])
    fwd = {}
    for _, r in fut.iterrows():
        code = r["instrument_name"].split("-")[1]
        if code == "PERPETUAL" or not (r["bid_price"] and r["ask_price"]):
            continue
        fwd[parse_expiry(code)] = 0.5 * (r["bid_price"] + r["ask_price"])
    o["F_future"] = o["expiry"].map(fwd)
    o["F"] = o["F_future"].fillna(o["underlying_price"])
    o["F_source"] = np.where(o["F_future"].notna(), "future", "synthetic")
    o["index"] = o["estimated_delivery_price"]
    return o


def parity_forward_df(sl: pd.DataFrame) -> tuple[float, float, int]:
    """Implied (F, DF) from C - P = DF (F - K) over strikes quoted on both sides (USD mids)."""
    c = sl[sl["call"]].set_index("K")["mid_usd"]
    p = sl[~sl["call"]].set_index("K")["mid_usd"]
    both = c.index.intersection(p.index)
    if len(both) < 3:
        return np.nan, np.nan, len(both)
    K = both.values.astype(float)
    y = (c.loc[both] - p.loc[both]).values
    A = np.vstack([np.ones_like(K), -K]).T
    (a, df), *_ = np.linalg.lstsq(A, y, rcond=None)
    return a / df, df, len(both)


@dataclass
class CleanReport:
    counts: dict = field(default_factory=dict)

    def add(self, key: str, n: int):
        self.counts[key] = self.counts.get(key, 0) + int(n)


def load_dtb3(path: str | None = None) -> pd.Series:
    """3-month T-bill discount yield as a decimal, indexed by UTC midnight."""
    p = path or DTB3_PATH
    if not os.path.exists(p):
        return pd.Series(dtype=float)
    df = pd.read_csv(p)
    yld = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    idx = pd.to_datetime(df.iloc[:, 0], utc=True)
    return pd.Series(yld.values / 100.0, index=idx).dropna().sort_index()


def tbill_df(ts_ms, T, rates: pd.Series | None) -> np.ndarray:
    """DF = exp(-r T) from the last DTB3 print on or before each timestamp."""
    ts = np.asarray(ts_ms, float)
    T = np.asarray(T, float)
    if rates is None or len(rates) == 0:
        return np.ones_like(T, dtype=float)
    t = pd.to_datetime(ts, unit="ms", utc=True)
    pos = rates.index.searchsorted(t, side="right") - 1
    pos = np.clip(pos, 0, len(rates) - 1)
    r = rates.to_numpy()[pos]
    r = np.where(pos < 0, 0.0, r)
    return np.exp(-r * T)


def option_frame_quotes(raw: pd.DataFrame) -> pd.DataFrame:
    """Quotes already parsed (Tardis hourly or similar) into the option_frame schema."""
    o = raw.copy()
    if "F" not in o:
        o["F"] = o["underlying_price"]
    if "F_source" not in o:
        o["F_source"] = "synthetic"
    if "index" not in o:
        o["index"] = o["F"]
    return o


def tardis_hour_frame(day_df: pd.DataFrame, hour: int, ccy: str) -> pd.DataFrame:
    """One hourly Tardis downsample → option_frame columns."""
    g = day_df[(day_df["ccy"] == ccy) & (day_df["hour"] == hour)].copy()
    if g.empty:
        return g
    g["instrument_name"] = g["symbol"]
    for col in ("bid_price", "ask_price", "underlying_price", "strike_price", "open_interest",
                "mark_price", "mark_iv"):
        if col in g:
            g[col] = pd.to_numeric(g[col], errors="coerce")
    g["K"] = g["strike_price"]
    g["call"] = g["type"].astype(str).str.lower().eq("call")
    exp_us = pd.to_numeric(g["expiration"], errors="coerce")
    g["expiry"] = pd.to_datetime(exp_us, unit="us", utc=True)
    g["ts"] = int(hour) * 1000
    g["T"] = (g["expiry"].map(lambda d: d.timestamp() * 1000.0) - g["ts"]) / YEAR_MS
    g["F"] = g["underlying_price"]
    g["F_source"] = "synthetic"
    g["index"] = g["F"]
    g["ccy"] = ccy
    return g.reset_index(drop=True)


def clean_options(o: pd.DataFrame, report: CleanReport | None = None,
                  rates: pd.Series | None = None) -> pd.DataFrame:
    """Apply the cleaning rules; return OTM quotes with USD prices and bid/mid/ask IVs."""
    rep = report if report is not None else CleanReport()
    rep.add("raw", len(o))
    o = o.copy()
    no_bid = ~(o["bid_price"].fillna(0) > 0)
    rep.add("drop_no_bid", no_bid.sum())
    o = o[~no_bid]
    no_ask = ~(o["ask_price"].fillna(0) > 0)
    rep.add("drop_no_ask", no_ask.sum())
    o = o[~no_ask]
    mid = 0.5 * (o["bid_price"] + o["ask_price"])
    wide = (o["ask_price"] - o["bid_price"]) / mid > MAX_REL_SPREAD
    rep.add("drop_wide_spread", wide.sum())
    o = o[~wide]
    short = o["T"] * 365.0 < MIN_DAYS
    rep.add("drop_short_expiry", short.sum())
    o = o[~short].copy()
    for side in ("bid", "ask"):
        o[f"{side}_usd"] = o[f"{side}_price"] * o["F"]
    o["mid_usd"] = 0.5 * (o["bid_usd"] + o["ask_usd"])

    # Discount factor from put-call parity per expiry (before the OTM filter).
    dfs = {}
    for e, sl in o.groupby("expiry"):
        Fp, df, n = parity_forward_df(sl)
        dfs[e] = (Fp, df, n)
    o["F_parity"] = o["expiry"].map(lambda e: dfs[e][0])
    o["DF_parity"] = o["expiry"].map(lambda e: dfs[e][1])
    o["DF"] = tbill_df(o["ts"].values, o["T"].values, rates)
    o["r_tbill"] = np.where(o["T"] > 0, -np.log(np.clip(o["DF"], 1e-12, 1.0)) / o["T"], 0.0)

    itm = np.where(o["call"], o["K"] < o["F"], o["K"] >= o["F"])
    rep.add("drop_itm", itm.sum())
    o = o[~itm].copy()
    for side in ("bid", "mid", "ask"):
        o[f"iv_{side}"] = _core.implied_vol(o[f"{side}_usd"].values, o["F"].values, o["K"].values,
                                            o["T"].values, o["DF"].values, o["call"].values)
    bad = ~np.isfinite(o["iv_mid"])
    rep.add("drop_iv_fail", bad.sum())
    o = o[~bad].copy()
    o["iv_bid"] = o["iv_bid"].fillna(0.0)
    o["iv_ask"] = o["iv_ask"].fillna(np.inf)
    o["k"] = np.log(o["K"] / o["F"])
    o["w"] = o["iv_mid"] ** 2 * o["T"]
    o["vega"] = _core.b76_vega(o["F"].values, o["K"].values, o["T"].values, o["iv_mid"].values,
                               o["DF"].values)
    n_per = o.groupby("expiry")["K"].transform("size")
    thin = n_per < MIN_STRIKES
    rep.add("drop_thin_slice", thin.sum())
    o = o[~thin].copy()
    rep.add("kept", len(o))
    return o.sort_values(["T", "K"]).reset_index(drop=True)


def call_prices(sl: pd.DataFrame, col: str = "mid_usd") -> np.ndarray:
    """OTM quotes converted to call prices by parity: C = P + DF (F - K)."""
    p = sl[col].values
    return np.where(sl["call"].values, p, p + sl["DF"].values * (sl["F"].values - sl["K"].values))
