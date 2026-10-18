"""Daily implied-vol surfaces from Deribit option trades (back-test window).

Each day d is anchored at 08:00 UTC (Deribit's expiry time) and uses the trades in the
fetched [04:00, 08:00) window. Trades carry Deribit's trade IV and the index price but
not the forward, so the forward of each expiry is backed out of the trade itself:
price_coin * F = Black76(F, K, T, iv) has a unique root in F (monotone), and the per-expiry
basis ln(F / index) is the median over near-the-money trades.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import _core
from .data import YEAR_MS, parse_instrument, tbill_df

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
HIST = os.path.join(ROOT, "data", "history")

MIN_PRICE = 0.0005  # coin; 5 ticks, drops tick-dominated lottery tickets
MIN_DAYS = 2.0
MIN_INSTR_PER_SLICE = 5


def load_trades(ccy: str) -> pd.DataFrame:
    t = pd.read_parquet(os.path.join(HIST, f"trades_{ccy}.parquet"))
    names = t["instrument_name"].unique()
    parsed = {n: parse_instrument(n) for n in names}
    t["expiry"] = t["instrument_name"].map(lambda n: parsed[n][0])
    t["K"] = t["instrument_name"].map(lambda n: parsed[n][1])
    t["call"] = t["instrument_name"].map(lambda n: parsed[n][2])
    t["T"] = (t["expiry"].map(lambda d: d.timestamp() * 1000.0) - t["timestamp"]) / YEAR_MS
    t["day"] = pd.to_datetime(t["timestamp"], unit="ms", utc=True).dt.floor("D")
    return t


def implied_forward(price, K, T, iv, call, index) -> np.ndarray:
    """Vectorised bisection for F in price * F = B76(F, K, T, iv)."""
    lo, hi = np.log(index * 0.7), np.log(index * 1.4)
    for _ in range(70):
        m = 0.5 * (lo + hi)
        F = np.exp(m)
        h = _core.b76_price(F, K, T, iv, 1.0, call) / F - price
        up = np.where(call, h > 0, h < 0)
        hi = np.where(up, m, hi)
        lo = np.where(up, lo, m)
    return np.exp(0.5 * (lo + hi))


def load_perp(ccy: str) -> pd.Series:
    p = pd.read_parquet(os.path.join(HIST, f"perp_{ccy}.parquet"))
    return pd.Series(p["open"].values, index=pd.to_datetime(p["ticks"], unit="ms", utc=True))


def load_delivery(ccy: str) -> pd.Series:
    d = pd.read_parquet(os.path.join(HIST, f"delivery_{ccy}.parquet"))
    idx = pd.to_datetime(d["date"]).dt.tz_localize("UTC") + pd.Timedelta(hours=8)
    return pd.Series(d["delivery_price"].values, index=idx).sort_index()


def build_daily(ccy: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (quotes, forwards, report).

    quotes: one row per (day, instrument) with the median trade IV, OTM only, shaped like
    cleaned snapshot quotes (T, K, F, DF, call, k, iv_mid/iv_bid/iv_ask, w, vega, mid_usd).
    forwards: per (day, expiry) basis and forward at the 08:00 anchor.
    """
    t = load_trades(ccy)
    rep = {"trades": int(len(t))}
    t = t[np.isfinite(t["iv"]) & (t["iv"] > 1) & (t["iv"] < 400)]
    t = t[t["T"] > 1.0 / 365]
    # Per-trade implied basis from near-the-money trades.
    ntm = t[(t["price"] >= 0.005) & (np.abs(np.log(t["K"] / t["index_price"])) < 0.15)].copy()
    ntm["F"] = implied_forward(ntm["price"].values, ntm["K"].values, ntm["T"].values,
                               ntm["iv"].values / 100, ntm["call"].values, ntm["index_price"].values)
    ntm["basis"] = np.log(ntm["F"] / ntm["index_price"])
    fw = ntm.groupby(["day", "expiry"]).agg(basis=("basis", "median"), n_fwd=("basis", "size")).reset_index()
    # Index at the 08:00 anchor: last index print in the window.
    idx08 = t.sort_values("timestamp").groupby("day")["index_price"].last()
    rep["days"] = int(len(idx08))

    rows = []
    for day, g in t.groupby("day"):
        anchor = day + pd.Timedelta(hours=8)
        S = idx08.loc[day]
        f_day = fw[fw["day"] == day].set_index("expiry")
        # carry rate for expiries without near-the-money trades: median basis / T
        Tf = (f_day.index.map(lambda e: (e - anchor).total_seconds()) / (365 * 86400.0)).values
        rate = float(np.median(f_day["basis"].values / np.maximum(Tf, 1 / 365))) if len(f_day) else 0.0
        agg = g.groupby("instrument_name").agg(
            iv=("iv", "median"), price=("price", "median"), n=("iv", "size"),
            amount=("amount", "sum"), K=("K", "first"), call=("call", "first"),
            expiry=("expiry", "first")).reset_index()
        agg["T"] = (agg["expiry"].map(lambda e: (e - anchor).total_seconds()) / (365 * 86400.0)).values
        agg["basis"] = agg["expiry"].map(f_day["basis"]).astype(float)
        agg["basis"] = agg["basis"].fillna(rate * agg["T"])
        agg["F"] = S * np.exp(agg["basis"])
        agg["day"] = day
        agg["index08"] = S
        rows.append(agg)
    q = pd.concat(rows, ignore_index=True)
    rep["instrument_days"] = int(len(q))
    keep = (q["T"] * 365 >= MIN_DAYS) & (q["price"] >= MIN_PRICE)
    otm = np.where(q["call"], q["K"] >= q["F"], q["K"] < q["F"])
    q = q[keep & otm].copy()
    q["iv_mid"] = q["iv"] / 100.0
    q["iv_bid"] = q["iv_mid"] - 0.01  # no book in trade data: nominal +-1 vol-pt band
    q["iv_ask"] = q["iv_mid"] + 0.01
    q["DF"] = 1.0  # overwritten by caller when DTB3 is loaded
    q["k"] = np.log(q["K"] / q["F"])
    q["w"] = q["iv_mid"] ** 2 * q["T"]
    q["mid_usd"] = _core.b76_price(q["F"].values, q["K"].values, q["T"].values, q["iv_mid"].values,
                                   1.0, q["call"].values)
    q["vega"] = _core.b76_vega(q["F"].values, q["K"].values, q["T"].values, q["iv_mid"].values, 1.0)
    n_slice = q.groupby(["day", "expiry"])["K"].transform("size")
    q = q[n_slice >= MIN_INSTR_PER_SLICE].copy()
    rep["surface_points"] = int(len(q))
    fw["T_anchor"] = [(e - (d + pd.Timedelta(hours=8))).total_seconds() / (365 * 86400.0)
                      for d, e in zip(fw["day"], fw["expiry"])]
    return q.reset_index(drop=True), fw, rep


def apply_tbill(q: pd.DataFrame, rates) -> pd.DataFrame:
    """Stamp T-bill DF on trade surfaces (ts = 08:00 UTC of `day`)."""
    q = q.copy()
    def _ms(d):
        t = pd.Timestamp(d)
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        return int((t + pd.Timedelta(hours=8)).timestamp() * 1000)
    ts = [_ms(d) for d in q["day"]]
    q["ts"] = ts
    q["DF"] = tbill_df(ts, q["T"].values, rates)
    q["mid_usd"] = _core.b76_price(q["F"].values, q["K"].values, q["T"].values, q["iv_mid"].values,
                                   q["DF"].values, q["call"].values)
    q["vega"] = _core.b76_vega(q["F"].values, q["K"].values, q["T"].values, q["iv_mid"].values,
                               q["DF"].values)
    return q


def build_hourly(ccy: str, rates=None) -> tuple[pd.DataFrame, dict]:
    """Hourly surfaces from the downloaded trade window (fallback / extra source)."""
    t = load_trades(ccy)
    t = t[np.isfinite(t["iv"]) & (t["iv"] > 1) & (t["iv"] < 400) & (t["T"] > 2 / 365)]
    t["hour"] = pd.to_datetime(t["timestamp"], unit="ms", utc=True).dt.floor("h")
    ntm = t[(t["price"] >= 0.005) & (np.abs(np.log(t["K"] / t["index_price"])) < 0.15)].copy()
    if ntm.empty:
        return t.iloc[0:0], {"hours": 0, "surfaces": 0}
    ntm["F"] = implied_forward(ntm["price"].values, ntm["K"].values, ntm["T"].values,
                               ntm["iv"].values / 100, ntm["call"].values, ntm["index_price"].values)
    ntm["basis"] = np.log(ntm["F"] / ntm["index_price"])
    fw = ntm.groupby(["hour", "expiry"]).agg(basis=("basis", "median")).reset_index()
    idx_h = t.sort_values("timestamp").groupby("hour")["index_price"].last()
    rows = []
    for hour, g in t.groupby("hour"):
        S = idx_h.loc[hour]
        f_h = fw[fw["hour"] == hour].set_index("expiry")
        Tf = np.array([(pd.Timestamp(e) - hour).total_seconds() / (365 * 86400.0)
                       for e in f_h.index]) if len(f_h) else np.array([])
        rate = float(np.median(f_h["basis"].values / np.maximum(Tf, 1 / 365))) if len(f_h) else 0.0
        agg = g.groupby("instrument_name").agg(
            iv=("iv", "median"), price=("price", "median"), K=("K", "first"),
            call=("call", "first"), expiry=("expiry", "first")).reset_index()
        agg["T"] = [(pd.Timestamp(e) - hour).total_seconds() / (365 * 86400.0) for e in agg["expiry"]]
        mapped = agg["expiry"].map(f_h["basis"]).astype(float)
        agg["basis"] = mapped.where(mapped.notna(), rate * np.asarray(agg["T"], float))
        agg["F"] = S * np.exp(agg["basis"])
        agg["hour"] = hour
        agg["index08"] = S
        rows.append(agg)
    q = pd.concat(rows, ignore_index=True)
    keep = (q["T"] * 365 >= MIN_DAYS) & (q["price"] >= MIN_PRICE)
    otm = np.where(q["call"], q["K"] >= q["F"], q["K"] < q["F"])
    q = q[keep & otm].copy()
    q["iv_mid"] = q["iv"] / 100.0
    q["iv_bid"] = q["iv_mid"] - 0.01
    q["iv_ask"] = q["iv_mid"] + 0.01
    q["k"] = np.log(q["K"] / q["F"])
    q["w"] = q["iv_mid"] ** 2 * q["T"]
    q["ccy"] = ccy
    q["source"] = "trades"
    q["snapshot"] = "trades_" + q["hour"].dt.strftime("%Y%m%dT%H")
    q["ts"] = [int(pd.Timestamp(h).timestamp() * 1000) for h in q["hour"]]
    q["DF"] = tbill_df(q["ts"].values, q["T"].values, rates)
    q["mid_usd"] = _core.b76_price(q["F"].values, q["K"].values, q["T"].values, q["iv_mid"].values,
                                   q["DF"].values, q["call"].values)
    q["vega"] = _core.b76_vega(q["F"].values, q["K"].values, q["T"].values, q["iv_mid"].values,
                               q["DF"].values)
    q["F_source"] = "trade_iv"
    q["open_interest"] = np.nan
    q["index"] = q["index08"]
    n_slice = q.groupby(["hour", "expiry"])["K"].transform("size")
    q = q[n_slice >= MIN_INSTR_PER_SLICE].copy()
    return q.reset_index(drop=True), {"hours": int(q["hour"].nunique()) if len(q) else 0,
                                      "surfaces": int(q["snapshot"].nunique()) if len(q) else 0,
                                      "points": int(len(q))}
