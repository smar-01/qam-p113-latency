"""Recompute realized_vol_<clock>.csv for multi-day outputs whose regular-hours rv is empty. Written 2026-12-07.

checks/more_days.py called regimes.realized_vol(..., max_age_ms=250). On MBP-1 top-of-book data a venue's
quote often stands unchanged for more than 250 ms, so the age rule marks nearly every venue stale, no second
has enough continuous venues, and rv is NaN for every regular-hours second (2026-09-21: 0 of 70,200).
With max_age_ms=None the current code reproduces the original realized_vol.csv exactly on 2026-08-04
(correlation 1.000, top-quarter labels agree on 100% of seconds, all 3 symbols). The latency counts
(stress_<clock>.npz) do not use rv and are unaffected.

Follows checks/more_days.py: a day is done once its stress_ts_event.npz exists; this waits for each day in
turn, recomputes rv for both clocks from the raw on W:, and rewrites the two CSVs. Stops at --deadline or
when more_days has written its final STATUS line and every finished day is backfilled.

Run:  C:/fordham-s4-classes/venvs/p113/Scripts/python.exe checks/rv_backfill.py --deadline 2026-12-07T12:30
"""
import argparse
import gc
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from p113 import regimes  # noqa: E402
from p113.load import find_raw, load_raw  # noqa: E402

NSEC = 23_400


def rth_empty(path, day):
    rv = pd.read_csv(path, usecols=["t", "rv"])
    s0 = pd.Timestamp(f"{day} 09:30", tz="America/New_York").value
    r = rv[(rv.t >= s0) & (rv.t < s0 + NSEC * 1_000_000_000)]
    return r.rv.notna().mean() < 0.5


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("W:/fordham_p113/data"))
    ap.add_argument("--out-root", type=Path, default=Path("W:/fordham_p113/outputs_v2"))
    ap.add_argument("--deadline", default="2026-12-07T12:30")
    a = ap.parse_args()
    deadline = datetime.fromisoformat(a.deadline)
    status = ROOT / "results" / "more_days" / "STATUS.md"
    done_log = ROOT / "results" / "more_days" / "rv_backfill.txt"
    while datetime.now() < deadline:
        todo = []
        for p in sorted(a.out_root.iterdir()):
            if not (p / "stress_ts_event.npz").exists():
                continue
            # ts_recv only: multiday.py labels both clocks from realized_vol_ts_recv.csv, as the original stress
            # tests did. Exchange-clock rv stays 20-50% covered even with the age rule off (12-07: checking it
            # made this loop redo the same days).
            if rth_empty(p / "realized_vol_ts_recv.csv", p.name):
                todo.append(p.name)
        if not todo:
            finished = status.exists() and "RUNNING" not in status.read_text(encoding="utf-8").splitlines()[0]
            if finished:
                log("more_days finished and every day has rv; done")
                break
            time.sleep(60)
            continue
        for day in todo:
            if datetime.now() >= deadline:
                break
            t0 = time.time()
            q = load_raw(find_raw(a.data_root / day), keep_all=True, quality=False)
            cover = {}
            for clock in ("ts_recv", "ts_event"):
                rv = regimes.label(regimes.realized_vol(q, clock=clock, max_age_ms=None), q=0.75)
                rv.to_csv(a.out_root / day / f"realized_vol_{clock}.csv", index=False)
                s0 = pd.Timestamp(f"{day} 09:30", tz="America/New_York").value
                r = rv[(rv.t >= s0) & (rv.t < s0 + NSEC * 1_000_000_000)]
                cover[clock] = round(float(r.rv.notna().mean()), 4)
            del q
            gc.collect()
            line = f"{day} rv recomputed, max_age_ms=None, regular-hours coverage {cover}, {round(time.time() - t0)} s"
            log(line)
            with done_log.open("a", encoding="utf-8") as f:
                f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {line}\n")
    log("stopped")


if __name__ == "__main__":
    main()
