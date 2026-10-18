#!/usr/bin/env python3
"""Download FRED DTB3 (3-month T-bill discount yield), no key."""
import os
import urllib.request

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
OUT = os.path.join(ROOT, "data", "history", "dtb3.csv")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "smilekit/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    with open(OUT, "wb") as f:
        f.write(data)
    df = pd.read_csv(OUT)
    print(f"DTB3 {len(df)} rows, last {df.tail(3).to_dict('records')}")


if __name__ == "__main__":
    main()
