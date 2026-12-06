"""Pick one typical Nasdaq-led AAPL move on 2026-10-15 and save each venue's quotes around it.

Typical = all five followers matched within 10 ms, regular hours, and the five latencies are the
closest (in log terms) to that day's pair medians: a representative event, not the fastest or slowest.

Run:  python slides/race_event.py
Out:  slides/race_quotes.csv, slides/race_event.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from p113.load import find_raw, load_raw

ROOT = Path(__file__).resolve().parents[1]
DAY, CLOCK, LEADER, SYM = "2026-10-15", "ts_event", "XNAS", "AAPL"
OUT = ROOT / "slides"


def pick_event():
    e = pd.read_parquet(ROOT / "outputs" / DAY / f"latency_events_{CLOCK}.parquet")
    e = e[(e.leader == LEADER) & (e.symbol == SYM)]
    hm = pd.to_datetime(e.t, utc=True).dt.tz_convert("America/New_York").dt.strftime("%H:%M")
    e = e[hm.between("10:00", "15:29")]
    med = pd.read_csv(ROOT / "outputs" / DAY / f"latency_matrix_{CLOCK}.csv", index_col=0).loc[LEADER]
    m = e[e.status == "matched"].copy()
    n = m.groupby(["t", "side"]).follower.transform("size")
    m = m[n == 5]
    m["err"] = np.abs(np.log(m.latency_ns / 1e3 / m.follower.map(med)))
    score = m.groupby(["t", "side"]).err.sum().sort_values()
    t, side = score.index[0]
    ev = m[(m.t == t) & (m.side == side)].sort_values("latency_ns")
    return int(t), side, ev[["follower", "latency_ns"]].assign(latency_us=lambda d: d.latency_ns / 1e3)


def main():
    t, side, ev = pick_event()
    q = load_raw(find_raw(ROOT / "data" / DAY), keep_all=True)
    q = q[(q.symbol == SYM)]
    lo, hi = t - 2_000_000, t + 3_000_000
    before = q[q[CLOCK] < lo].sort_values(CLOCK).groupby("venue").tail(1)
    win = q[(q[CLOCK] >= lo) & (q[CLOCK] <= hi)]
    keep = pd.concat([before, win]).sort_values(CLOCK)
    keep = keep[["venue", CLOCK, "bid", "ask"]].rename(columns={CLOCK: "t"})
    keep["us"] = (keep.t - t) / 1e3
    keep.to_csv(OUT / "race_quotes.csv", index=False)
    info = {"day": DAY, "clock": CLOCK, "symbol": SYM, "leader": LEADER, "t": t, "side": side,
            "ny_time": str(pd.Timestamp(t, tz="UTC").tz_convert("America/New_York")),
            "followers": ev[["follower", "latency_us"]].round(1).to_dict("records")}
    (OUT / "race_event.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
