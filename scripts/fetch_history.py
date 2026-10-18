#!/usr/bin/env python3
"""Fetch the back-test window from Deribit public endpoints (no key).

* history.deribit.com public/get_last_trades_by_currency_and_time, kind=option:
  every BTC/ETH option trade in the daily [04:00, 08:00) UTC window
  (price, iv, index_price, instrument) -> data/history/trades_<CCY>.parquet
* www.deribit.com public/get_tradingview_chart_data: hourly <CCY>-PERPETUAL
  candles (the hedge instrument) -> data/history/perp_<CCY>.parquet
* www.deribit.com public/get_delivery_prices: official expiry settlement
  prices -> data/history/delivery_<CCY>.parquet
"""
import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "data", "history")
HIST = "https://history.deribit.com/api/v2/public/"
LIVE = "https://www.deribit.com/api/v2/public/"


def get(url: str, retries: int = 6):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read())["result"]
        except Exception as e:  # rate limit / transient
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    return None


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def fetch_day(ccy: str, d: date, h0: int, h1: int) -> pd.DataFrame:
    path = os.path.join(OUT, "days", f"{ccy}_{d.isoformat()}.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    start = ms(datetime(d.year, d.month, d.day, h0, tzinfo=timezone.utc))
    end = ms(datetime(d.year, d.month, d.day, h1, tzinfo=timezone.utc)) - 1
    rows, cursor = [], start
    while True:
        res = get(f"{HIST}get_last_trades_by_currency_and_time?currency={ccy}&kind=option"
                  f"&start_timestamp={cursor}&end_timestamp={end}&count=1000&sorting=asc")
        trades = res["trades"]
        rows.extend(trades)
        if not res.get("has_more") or not trades:
            break
        cursor = trades[-1]["timestamp"]
    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates("trade_id")
        keep = ["timestamp", "trade_id", "instrument_name", "price", "mark_price", "iv",
                "index_price", "direction", "amount"]
        df = df[[c for c in keep if c in df.columns]]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def fetch_perp(ccy: str, start: date, end: date) -> pd.DataFrame:
    t0 = ms(datetime(start.year, start.month, start.day, tzinfo=timezone.utc))
    t1 = ms(datetime(end.year, end.month, end.day, tzinfo=timezone.utc) + timedelta(days=2))
    frames, cur = [], t0
    step = 1000 * 3600 * 1000  # 1000 hourly bars per request
    while cur < t1:
        r = get(f"{LIVE}get_tradingview_chart_data?instrument_name={ccy}-PERPETUAL"
                f"&start_timestamp={cur}&end_timestamp={min(cur + step, t1)}&resolution=60")
        frames.append(pd.DataFrame({k: r[k] for k in ("ticks", "open", "high", "low", "close", "volume")}))
        cur += step
    df = pd.concat(frames).drop_duplicates("ticks").sort_values("ticks").reset_index(drop=True)
    return df


def fetch_delivery(ccy: str) -> pd.DataFrame:
    rows, offset = [], 0
    while True:
        r = get(f"{LIVE}get_delivery_prices?index_name={ccy.lower()}_usd&offset={offset}&count=1000")
        rows.extend(r["data"])
        offset += len(r["data"])
        if not r["data"] or offset >= r["records_total"] or offset > 1500:
            break
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-07-01")
    ap.add_argument("--end", default="2026-10-17")
    ap.add_argument("--h0", type=int, default=4)
    ap.add_argument("--h1", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    days = [start + timedelta(i) for i in range((end - start).days + 1)]
    os.makedirs(OUT, exist_ok=True)
    for ccy in ("BTC", "ETH"):
        t = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            frames = list(ex.map(lambda d: fetch_day(ccy, d, a.h0, a.h1), days))
        trades = pd.concat([f for f in frames if len(f)], ignore_index=True)
        trades.to_parquet(os.path.join(OUT, f"trades_{ccy}.parquet"), index=False)
        print(f"{ccy}: {len(trades)} option trades over {len(days)} days ({time.time() - t:.0f}s)")
        perp = fetch_perp(ccy, start, end)
        perp.to_parquet(os.path.join(OUT, f"perp_{ccy}.parquet"), index=False)
        dlv = fetch_delivery(ccy)
        dlv.to_parquet(os.path.join(OUT, f"delivery_{ccy}.parquet"), index=False)
        print(f"{ccy}: {len(perp)} hourly perp bars, {len(dlv)} delivery prices")
    with open(os.path.join(OUT, "window.json"), "w") as f:
        json.dump({"start": a.start, "end": a.end, "utc_hours": [a.h0, a.h1]}, f)


if __name__ == "__main__":
    main()
