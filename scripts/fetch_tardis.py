#!/usr/bin/env python3
"""Tardis.dev free Deribit options_chain samples (1st of each month, no key).

Tick files are multi-GB. We stream each day and keep only hourly last-quote
rows in data/tardis/. Existing days are skipped so `make data` can resume.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "data", "tardis")
URL = "https://datasets.tardis.dev/v1/deribit/options_chain/{y:04d}/{m:02d}/{d:02d}/OPTIONS.csv.gz"
COLS = [
    "symbol", "timestamp", "type", "strike_price", "expiration",
    "bid_price", "ask_price", "mark_price", "mark_iv",
    "underlying_index", "underlying_price", "open_interest",
]
MAX_GB_DEFAULT = 7.0


def month_starts(n: int, end: date) -> list[date]:
    y, m = end.year, end.month
    out = []
    for _ in range(n):
        out.append(date(y, m, 1))
        m -= 1
        if m == 0:
            y, m = y - 1, 12
    return list(reversed(out))


def _reduce(chunk: pd.DataFrame) -> pd.DataFrame:
    chunk = chunk[chunk["type"].isin(["call", "put"])]
    ccy = chunk["symbol"].astype(str).str.split("-", n=1).str[0]
    chunk = chunk[ccy.isin(["BTC", "ETH"])].copy()
    if chunk.empty:
        return chunk
    chunk["ccy"] = ccy.loc[chunk.index]
    chunk["hour"] = (chunk["timestamp"].astype("int64") // 1_000_000) // 3600 * 3600
    return chunk.sort_values("timestamp").groupby(["hour", "symbol"], as_index=False).last()


def downsample(src, compression="gzip") -> pd.DataFrame:
    """Hourly last quote per instrument. `src` is a path or a file-like stream."""
    acc = None
    reader = pd.read_csv(src, compression=compression, usecols=COLS, chunksize=250_000,
                         engine="c")
    n = 0
    for chunk in reader:
        n += len(chunk)
        part = _reduce(chunk)
        acc = part if acc is None else pd.concat([acc, part], ignore_index=True)
        if acc is not None and len(acc) > 80_000:
            acc = acc.sort_values("timestamp").groupby(["hour", "symbol"], as_index=False).last()
        if n % 2_000_000 < 250_000:
            print(f"    parsed {n / 1e6:.1f}M ticks", flush=True)
    if acc is None or acc.empty:
        return pd.DataFrame(columns=COLS + ["ccy", "hour"])
    return acc.sort_values("timestamp").groupby(["hour", "symbol"], as_index=False).last()


def _write_json(path: str, info: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(info, f)


def load_index(dest: str) -> dict:
    path = os.path.join(dest, "index.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def write_index(dest: str, extra: list[dict], attempted: int, t0: float) -> dict:
    by = {}
    for d in load_index(dest).get("days", []):
        by[d["day"]] = d
    for path in os.listdir(dest) if os.path.isdir(dest) else []:
        if path.endswith(".json") and path != "index.json":
            with open(os.path.join(dest, path)) as f:
                info = json.load(f)
            if "day" in info:
                by[info["day"]] = info
    for d in extra:
        by[d["day"]] = d
    days = sorted(by.values(), key=lambda x: x["day"])
    ok = [s for s in days if s.get("hourly_rows", 0) > 0]
    report = {
        "free_tier_works": bool(ok),
        "days_ok": len(ok),
        "days_attempted": max(attempted, len(days)),
        "hourly_rows": sum(s.get("hourly_rows", 0) for s in ok),
        "seconds": time.time() - t0,
        "days": days,
    }
    _write_json(os.path.join(dest, "index.json"), report)
    return report


def stream_day(day: date, dest: str, retries: int = 4, max_bytes: float = MAX_GB_DEFAULT * 1e9) -> dict:
    path = os.path.join(dest, f"{day.isoformat()}.parquet")
    meta_path = path.replace(".parquet", ".json")
    if os.path.exists(path) and os.path.exists(meta_path):
        with open(meta_path) as f:
            return json.load(f)
    if os.path.exists(meta_path) and not os.path.exists(path):
        with open(meta_path) as f:
            info = json.load(f)
        if info.get("http") in (404, 403) or info.get("skipped"):
            return info
    url = URL.format(y=day.year, m=day.month, d=day.day)
    raw_path = os.path.join(dest, "raw", f"{day.isoformat()}.csv.gz")
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    last_err = None
    for attempt in range(retries):
        try:
            if os.path.exists(raw_path) and os.path.getsize(raw_path) > 1000:
                print(f"  downsampling cached {raw_path}", flush=True)
                df = downsample(raw_path)
                nbytes = os.path.getsize(raw_path)
            else:
                print(f"  streaming {url} (try {attempt + 1})", flush=True)
                req = urllib.request.Request(url, headers={"User-Agent": "smilekit/1.0"})
                with urllib.request.urlopen(req, timeout=600) as resp:
                    status = getattr(resp, "status", 200)
                    if status != 200:
                        raise urllib.error.HTTPError(url, status, "bad status", resp.headers, None)
                    nbytes = int(resp.headers.get("Content-Length") or 0)
                    if max_bytes and nbytes > max_bytes:
                        info = {"day": day.isoformat(), "url": url, "http": 200,
                                "bytes": nbytes, "hourly_rows": 0,
                                "skipped": "too_large",
                                "max_bytes": int(max_bytes)}
                        _write_json(meta_path, info)
                        print(f"  skip {day}: {nbytes / 1e9:.1f} GB > {max_bytes / 1e9:.1f} GB",
                              flush=True)
                        return info
                    df = downsample(gzip.GzipFile(fileobj=resp), compression=None)
            os.makedirs(dest, exist_ok=True)
            df.to_parquet(path, index=False)
            info = {
                "day": day.isoformat(), "url": url, "http": 200,
                "bytes": nbytes,
                "hourly_rows": int(len(df)),
                "hours": int(df["hour"].nunique()) if len(df) else 0,
                "btc": int((df["ccy"] == "BTC").sum()) if len(df) else 0,
                "eth": int((df["ccy"] == "ETH").sum()) if len(df) else 0,
            }
            _write_json(meta_path, info)
            try:
                os.remove(raw_path)
            except OSError:
                pass
            return info
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (404, 403):
                info = {"day": day.isoformat(), "url": url, "http": e.code, "hourly_rows": 0}
                _write_json(meta_path, info)
                return info
            if attempt + 1 >= retries:
                break
            wait = 90 * (attempt + 1) if e.code == 429 else 5 * (attempt + 1)
            print(f"  {e} — wait {wait}s", flush=True)
            time.sleep(wait)
        except Exception as e:
            last_err = e
            if attempt + 1 >= retries:
                break
            wait = 8 * (attempt + 1)
            print(f"  {type(e).__name__}: {e} — wait {wait}s", flush=True)
            time.sleep(wait)
    info = {"day": day.isoformat(), "url": url, "http": getattr(last_err, "code", 0),
            "hourly_rows": 0, "error": str(last_err)}
    print(f"  give up {day}: {last_err}", flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=24)
    ap.add_argument("--end", default="2026-10-01")
    ap.add_argument("--dest", default=OUT)
    ap.add_argument("--pause", type=float, default=20.0,
                    help="seconds to wait between days (rate limit)")
    ap.add_argument("--max-gb", type=float, default=MAX_GB_DEFAULT,
                    help="skip a day if Content-Length exceeds this (raw gzip)")
    ap.add_argument("--newest-first", action="store_true")
    a = ap.parse_args()
    end = date.fromisoformat(a.end)
    days = month_starts(a.months, end)
    if a.newest_first:
        days = list(reversed(days))
    t0 = time.time()
    os.makedirs(a.dest, exist_ok=True)
    summary = []
    consecutive_429 = 0
    for i, d in enumerate(days):
        t = time.time()
        info = stream_day(d, a.dest, max_bytes=a.max_gb * 1e9)
        summary.append(info)
        print(f"{d} http={info.get('http')} rows={info.get('hourly_rows', 0)} "
              f"hours={info.get('hours', 0)} skip={info.get('skipped', '')} "
              f"{time.time() - t:.0f}s", flush=True)
        write_index(a.dest, summary, len(days), t0)
        if info.get("http") == 429:
            consecutive_429 += 1
            if consecutive_429 >= 2:
                print("rate limited; stopping so make data can resume later", flush=True)
                break
        else:
            consecutive_429 = 0
        if i + 1 < len(days) and info.get("hourly_rows", 0) > 0:
            time.sleep(a.pause)
    report = write_index(a.dest, summary, len(days), t0)
    print(json.dumps({k: report[k] for k in ("free_tier_works", "days_ok", "hourly_rows")},
                     indent=1))
    if not report["free_tier_works"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
