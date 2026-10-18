import os
import sys
from datetime import date

import numpy as np
import pandas as pd

from smilekit import _core, data, history
from smilekit.hedging import summarize


def make_snapshot():
    ts = int(pd.Timestamp("2026-10-01 08:00", tz="UTC").timestamp() * 1000)
    F = 80000.0
    opts = []
    for code, days in (("02OCT26", 1), ("10OCT26", 9), ("30OCT26", 29)):
        T = days / 365
        for K in (60000, 70000, 75000, 80000, 85000, 90000, 100000):
            for cp in ("C", "P"):
                usd = _core.b76_price(F, K, T, 0.5, 1.0, cp == "C")[0]
                px = usd / F
                opts.append({"instrument_name": f"BTC-{code}-{K}-{cp}", "bid_price": px * 0.97,
                             "ask_price": px * 1.03, "underlying_price": F, "mark_iv": 50.0,
                             "estimated_delivery_price": F, "open_interest": 1.0})
    opts.append({"instrument_name": "BTC-30OCT26-200000-C", "bid_price": None, "ask_price": 0.0001,
                 "underlying_price": F, "estimated_delivery_price": F, "open_interest": 0.0})
    opts.append({"instrument_name": "BTC-30OCT26-150000-C", "bid_price": 0.0001, "ask_price": 0.0005,
                 "underlying_price": F, "estimated_delivery_price": F, "open_interest": 0.0})
    fut = [{"instrument_name": "BTC-30OCT26", "bid_price": 80100.0, "ask_price": 80110.0},
           {"instrument_name": "BTC-PERPETUAL", "bid_price": 80000.0, "ask_price": 80001.0}]
    return {"ts": ts, "BTC": {"option": opts, "future": fut}}


def test_parse_instrument():
    exp, K, call = data.parse_instrument("BTC-27NOV26-73000-P")
    assert (exp.year, exp.month, exp.day, exp.hour) == (2026, 11, 27, 8)
    assert K == 73000 and call is False


def test_cleaning_rules_and_counts():
    snap = make_snapshot()
    o = data.option_frame(snap, "BTC")
    # listed future used as forward when available
    assert (o.loc[o["instrument_name"].str.contains("30OCT26"), "F_source"] == "future").all()
    rep = data.CleanReport()
    q = data.clean_options(o, rep)
    c = rep.counts
    assert c["drop_no_bid"] == 1
    assert c["drop_wide_spread"] == 1
    assert c["drop_short_expiry"] == 14
    assert c["raw"] - sum(v for k, v in c.items() if k.startswith("drop")) == c["kept"] == len(q)
    # only OTM survive, IVs recovered
    assert np.all(np.where(q["call"], q["K"] >= q["F"], q["K"] < q["F"]))
    sl = q[q["F_source"] == "synthetic"]
    np.testing.assert_allclose(sl["iv_mid"], 0.5, atol=1e-10)


def test_put_call_parity_discount_factor():
    snap = make_snapshot()
    o = data.option_frame(snap, "BTC")
    o = o[o["bid_price"].fillna(0) > 0].copy()
    o["mid_usd"] = 0.5 * (o["bid_price"] + o["ask_price"]) * o["F"]
    sl = o[o["instrument_name"].str.contains("10OCT26")]
    F, DF, n = data.parity_forward_df(sl)
    assert n == 7 and abs(DF - 1.0) < 1e-10 and abs(F - 80000.0) < 1e-6


def test_tbill_discount_from_dtb3():
    idx = pd.to_datetime(["2026-01-01", "2026-01-03"], utc=True)
    rates = pd.Series([0.04, 0.05], index=idx)
    ts = pd.Timestamp("2026-01-04", tz="UTC").value // 10**6
    df = data.tbill_df([ts], [0.5], rates)
    np.testing.assert_allclose(df, [np.exp(-0.05 * 0.5)])
    empty = data.tbill_df([ts], [0.5], pd.Series(dtype=float))
    np.testing.assert_allclose(empty, [1.0])


def test_tardis_hour_frame_parses_expiration():
    hour = int(pd.Timestamp("2026-09-01 08:00", tz="UTC").timestamp())
    exp = int(pd.Timestamp("2026-09-25 08:00", tz="UTC").timestamp() * 1e6)
    raw = pd.DataFrame({
        "symbol": ["BTC-25SEP26-80000-C"], "ccy": ["BTC"], "hour": [hour],
        "type": ["call"], "strike_price": [80000], "expiration": [exp],
        "bid_price": [0.02], "ask_price": [0.03], "underlying_price": [81000.0],
        "open_interest": [1.0], "mark_iv": [50.0], "mark_price": [0.025],
    })
    o = data.tardis_hour_frame(raw, hour, "BTC")
    assert len(o) == 1 and o["call"].iloc[0] and abs(o["T"].iloc[0] - 24 / 365) < 1e-9
    assert o["F"].iloc[0] == 81000.0


def test_implied_forward_inverts_trade_iv():
    F = np.array([81000.0, 81000.0, 82000.0])
    K = np.array([80000.0, 83000.0, 79000.0])
    T = np.array([0.05, 0.1, 0.3])
    iv = np.array([0.45, 0.5, 0.55])
    call = np.array([True, False, True])
    price = _core.b76_price(F, K, T, iv, 1.0, call) / F
    est = history.implied_forward(price, K, T, iv, call, np.array([80500.0] * 3))
    np.testing.assert_allclose(est, F, rtol=1e-9)


def test_tardis_month_starts_and_book_pick():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import fetch_tardis
    days = fetch_tardis.month_starts(3, date(2026, 3, 1))
    assert days == [date(2026, 1, 1), date(2026, 2, 1), date(2026, 3, 1)]
    q = pd.DataFrame({
        "ccy": ["BTC", "BTC", "ETH"],
        "source": ["trades", "tardis", "tardis"],
        "snapshot": ["trades_20261017T07", "tardis_20241101T08", "tardis_20241101T08"],
    })
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from scripts.run_fit import pick_book
    book = pick_book(q)
    assert book["snapshot"].iloc[0] == "tardis_20241101T08"


def test_hedge_summary_reductions():
    res = pd.DataFrame({"unhedged": [1.0, -1.0, 2.0, -2.0], "bs": [1.0, -1.0, 1.0, -1.0],
                        "mv": [0.5, -0.5, 0.5, -0.5], "heston": [2.0, -2.0, 2.0, -2.0],
                        "heston_plain": [1.0, -1.0, 1.0, -1.0], "S0": [100.0] * 4})
    s = summarize(res, scale="usd")
    assert abs(s["mv"]["std_reduction_pct"] - 50.0) < 1e-9
    assert abs(s["heston"]["std_reduction_pct"] + 100.0) < 1e-9
