"""Does the venue network rewire in volatile seconds?

Same regime split as checks/rth_regimes.py (regular hours only; volatile = top quarter of each
symbol's regular-hours seconds by trailing 5-minute realized vol). For every directed pair
(leader -> follower), day and clock: median matched reaction latency in calm and in volatile
seconds, the match counts, and each venue's leadership share per regime.

Run:  py -3.12 checks/network_regimes.py 2026-08-04 2026-10-13 2026-10-15
Out:  results/network_regimes_edges.csv, results/network_regimes_leaders.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
MIN_MATCHED = 30  # a pair-regime median needs at least this many matched cases


def rth(day, t):
    """09:30:00-15:59:59 ET, by integer bounds (strftime on 30M rows takes most of an hour)."""
    s0 = pd.Timestamp(f"{day} 09:30", tz="America/New_York").value
    return (t >= s0) & (t < s0 + 23_400 * 1_000_000_000)


def regimes(day):
    rv = pd.read_csv(OUT / day / "realized_vol.csv").dropna(subset=["rv"])
    rv = rv[rth(day, rv.t)].copy()
    rv["sec"] = rv.t // 1_000_000_000
    rv["volatile"] = rv.rv >= rv.groupby("symbol").rv.transform(lambda s: s.quantile(0.75))
    return rv[["symbol", "sec", "volatile"]]


def main(days):
    edges, leaders = [], []
    for day in days:
        rv = regimes(day)
        for clock in ["ts_recv", "ts_event"]:
            e = pd.read_parquet(OUT / day / f"latency_events_{clock}.parquet",
                                columns=["leader", "follower", "symbol", "t", "latency_ns", "status"])
            e = e[hm(e.t).between("09:30", "15:59")]
            e["sec"] = e.t // 1_000_000_000
            e = e.merge(rv, on=["symbol", "sec"], how="inner")
            m = e[e.status == "matched"]
            g = m.groupby(["leader", "follower", "volatile"]).latency_ns
            s = pd.DataFrame({"median_us": g.median() / 1e3, "n_matched": g.size()}).reset_index()
            s.loc[s.n_matched < MIN_MATCHED, "median_us"] = float("nan")
            s["regime"] = s.volatile.map({False: "calm", True: "volatile"})
            s = s.drop(columns="volatile").assign(day=day, clock=clock)
            edges.append(s)
            for reg, part in s.groupby("regime"):
                c = part.pivot(index="leader", columns="follower", values="n_matched").fillna(0)
                order = sorted(set(c.index) | set(c.columns))
                c = c.reindex(index=order, columns=order, fill_value=0)
                led, fol = c.sum(axis=1), c.sum(axis=0)
                share = (led / (led + fol)).rename("leadership_share").reset_index()
                leaders.append(share.rename(columns={"leader": "venue"}).assign(day=day, clock=clock, regime=reg))
    edges = pd.concat(edges, ignore_index=True)
    leaders = pd.concat(leaders, ignore_index=True)
    cols = ["day", "clock", "leader", "follower", "regime", "median_us", "n_matched"]
    edges[cols].round(1).to_csv(ROOT / "results" / "network_regimes_edges.csv", index=False)
    leaders[["day", "clock", "regime", "venue", "leadership_share"]].round(3).to_csv(
        ROOT / "results" / "network_regimes_leaders.csv", index=False)

    # print a summary per day/clock
    w = edges.pivot_table(index=["day", "clock", "leader", "follower"], columns="regime", values="median_us")
    w["pct"] = (w.volatile / w.calm - 1) * 100
    for (day, clock), part in w.groupby(level=[0, 1]):
        p = part.dropna()
        print(f"{day} {clock}: {len(p)} directed pairs, slower in volatile {(p.pct > 0).sum()}/{len(p)}, "
              f"median change {p.pct.median():+.1f}%, range {p.pct.min():+.0f}% to {p.pct.max():+.0f}%")
    lw = leaders.pivot_table(index=["day", "clock", "venue"], columns="regime", values="leadership_share")
    print(lw.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or ["2026-08-04", "2026-10-13", "2026-10-15"])
