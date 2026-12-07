"""Pull and process many more days with the same pipeline functions, unattended. Written 2026-12-07.

Sam, 2026-12-07: "three days is definitely not enough ... just download more data". Databento gave the
project its data free (Eric Duncan; Sam 12-07: "We have been given unlimited data by Eric").

Per day, in order (stops cleanly at --deadline, or before a pull if C: has under --min-free-gb):
 1. pull MBP-1 for AAPL, SPY, MSFT on the 6 default venues into data/<day>/<DATASET>/ (skipped if the
    day's raw is already there). A day quoted above --max-day-cost USD is skipped, not bought.
 2. load the raw once; per clock (ts_recv, ts_event): realized vol (current p113.regimes code, the
    quality-aware version merged 11-02), reaction latencies (p113.latency.pair_latencies), and the
    summary, matrix and leadership-share CSVs, into outputs_v2/<day>/. Lead-lag curves, event studies
    and figures are skipped: the multi-day tests do not use them.
 3. per-second counts for the stress tests (checks/stress_tests.counts, compressed), then the
    latency_events parquet is deleted: it is derived, about 0.4 GB per clock-day, and rebuilt from raw.
 4. one line per day in results/more_days/progress.jsonl and results/more_days/STATUS.md rewritten.
The 3 original days are rerun first on the same code so every day in the multi-day test matches.

Run:  C:/fordham-s4-classes/venvs/p113/Scripts/python.exe checks/more_days.py --deadline "2026-12-07 13:00"
"""
import argparse
import gc
import json
import shutil
import sys
import time
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "checks"))

import pull  # noqa: E402
from p113 import latency, regimes  # noqa: E402
from p113.load import bbo_changes, find_raw, from_store, load_raw  # noqa: E402
import stress_tests  # noqa: E402

OUT2 = ROOT / "outputs_v2"  # replaced by --out-root
DATA = ROOT / "data"  # replaced by --data-root
RES = ROOT / "results" / "more_days"
SYMS = ["AAPL", "SPY", "MSFT"]
ORIGINAL = ["2026-08-04", "2026-10-13", "2026-10-15"]
VENUES6 = ["ARCX", "BATS", "EDGX", "IEXG", "XNAS", "XNYS"]
CATS = {"leader": VENUES6, "follower": VENUES6, "symbol": SYMS, "side": ["bid", "ask"],
        "status": ["matched", "censored", "already"], "regime": ["calm", "volatile", "unknown"]}


def trading_days(start, end):
    d, out = date.fromisoformat(start), []
    while d <= date.fromisoformat(end):
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def have_raw(day):
    return len(find_raw(DATA / day)) == len(pull.DEFAULT_DATASETS)


def retry(fn, *args, tries=4, **kw):
    """Databento's transient errors (12-07: a 408 on get_cost lost 2026-09-23) get three more tries."""
    for i in range(tries):
        try:
            return fn(*args, **kw)
        except Exception as e:
            transient = any(s in str(e) for s in ("408", "429", "500", "502", "503", "504", "timed out", "Connection"))
            if i == tries - 1 or not transient:
                raise
            time.sleep(30 * (i + 1))


def pull_day(day, client, max_cost, min_free_gb):
    if have_raw(day):
        return {"pulled": "already"}
    free = shutil.disk_usage(str(DATA.anchor)).free / 1e9
    if free < min_free_gb:
        return {"pulled": False, "why": f"{DATA.anchor} free {free:.0f} GB under {min_free_gb}"}
    nxt = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
    reqs = [pull.request_identity(d, "mbp-1", day, nxt, SYMS) for d in pull.DEFAULT_DATASETS]
    cost = sum(retry(client.metadata.get_cost, **r) for r in reqs)
    if cost > max_cost:
        return {"pulled": False, "quote_usd": cost, "why": f"quote {cost:.2f} above {max_cost}"}
    for d, req in zip(pull.DEFAULT_DATASETS, reqs):
        folder = DATA / day / d
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / pull.out_path(d, "mbp-1", day, nxt, SYMS).name
        if path.exists() and path.with_name(path.name + ".json").exists():
            continue
        tmp = path.with_name(path.name + ".partial")
        tmp.unlink(missing_ok=True)  # 12-07: a pull killed mid-download left a .partial that blocked the retry (11-10, 11-13)
        retry(client.timeseries.get_range, **req, path=tmp)
        tmp.replace(path)
        receipt = {"request": req, "complete": True, "file_size_bytes": path.stat().st_size}
        path.with_name(path.name + ".json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return {"pulled": True, "quote_usd": cost}


def load_by_symbol(paths):
    """Same rows as load_raw(paths, keep_all=True, quality=False), split by symbol while loading.

    12-07: 11-05 (51M quotes) ran out of memory sorting the whole day at once. Every step downstream
    is per symbol (bbo_changes groups by venue+symbol, realized_vol by symbol), so one symbol's rows,
    in the same file order, give the same output. bid_raw/ask_raw are unused downstream and dropped.
    """
    import databento as db
    buckets, attrs, bounds = {}, None, set()
    for path in paths:
        part = from_store(db.DBNStore.from_file(path), quality=False)
        bounds.add((part.attrs.get("requested_start_ns"), part.attrs.get("requested_end_ns")))
        attrs = attrs or dict(part.attrs)
        part = part.drop(columns=["bid_raw", "ask_raw"])
        for sym, g in part.groupby("symbol", sort=False, observed=True):
            buckets.setdefault(str(sym), []).append(g)
        del part
        gc.collect()
    if len(bounds) > 1:
        raise ValueError("Analyze one aligned requested interval per run; do not carry quotes across dates.")
    return buckets, attrs or {}


def process_day(day):
    out = OUT2 / day
    out.mkdir(parents=True, exist_ok=True)
    buckets, attrs = load_by_symbol(find_raw(DATA / day))
    if not buckets:
        return {"rows": 0, "why": "no quotes (holiday or empty pull)"}
    rqs, rvs, n = {}, {"ts_recv": {}, "ts_event": {}}, 0
    for sym in sorted(buckets):  # realized_vol's own groupby order
        qs = pd.concat(buckets.pop(sym), ignore_index=True)
        qs.attrs.update(attrs)
        n += len(qs)
        rqs[sym] = bbo_changes(qs)
        for clock in rvs:
            # max_age_ms=None (12-07): the 250 ms age rule left rv empty on every regular-hours second of MBP-1
            # data; with it off the current code matches the original realized_vol.csv exactly (checks/rv_backfill.py)
            rvs[clock][sym] = regimes.realized_vol(qs, clock=clock, max_age_ms=None)
        del qs
        gc.collect()
    info = {"quote_rows": int(n)}
    for clock in ["ts_recv", "ts_event"]:
        rv = regimes.label(pd.concat([rvs[clock][s] for s in sorted(rvs[clock])], ignore_index=True), q=0.75)
        rv.to_csv(out / f"realized_vol_{clock}.csv", index=False)
        parts = []  # one symbol at a time, text columns as fixed categories: lower peak RAM
        for sym in SYMS:
            if sym not in rqs:
                continue
            p = latency.pair_latencies(rqs[sym], clock=clock, horizon_ns=10_000_000, min_move=0.0)
            p["regime"] = regimes.tag(p, rv)
            for c, cats in CATS.items():
                p[c] = pd.Categorical(p[c], categories=cats)
            parts.append(p)
        lat = pd.concat(parts, ignore_index=True)
        del parts
        lat.to_parquet(out / f"latency_events_{clock}.parquet", index=False)
        s = latency.summarize(lat)
        s.to_csv(out / f"latency_summary_{clock}.csv", index=False)
        latency.latency_matrix(s).to_csv(out / f"latency_matrix_{clock}.csv")
        latency.leadership_share(s).to_csv(out / f"leadership_share_{clock}.csv")
        info[f"events_{clock}"] = int(len(lat))
        del lat
    del rqs, rvs, rv  # 12-07: counts ran with the raw still loaded and hit the 8 GB cap
    gc.collect()
    for clock in ["ts_recv", "ts_event"]:
        stress_tests.counts(day, clock, base=OUT2)
        gc.collect()
        (out / f"latency_events_{clock}.parquet").unlink()
    return info


def status(lines, final=None):
    done = [x for x in lines if x.get("ok")]
    txt = [f"# More days: {(final or 'running').upper()}",
           f"updated {datetime.now():%Y-%m-%d %H:%M:%S} ET; {len(done)} days processed",
           "", "| day | ok | pulled | quote USD | seconds | note |", "|---|---|---|---|---|---|"]
    for x in lines:
        txt.append(f"| {x['day']} | {x.get('ok')} | {x.get('pulled', '')} | {x.get('quote_usd', '')} | "
                   f"{x.get('seconds', '')} | {x.get('why', '')} |")
    (RES / "STATUS.md").write_text("\n".join(txt), encoding="utf-8")


def main():
    global DATA, OUT2
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-09-21")
    ap.add_argument("--end", default="2026-11-13")
    ap.add_argument("--days", nargs="*")
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--out-root", type=Path, default=OUT2)
    ap.add_argument("--deadline", default="2026-12-07 13:00")
    ap.add_argument("--min-free-gb", type=float, default=100)
    ap.add_argument("--max-day-cost", type=float, default=5)
    ap.add_argument("--pull-workers", type=int, default=1)
    a = ap.parse_args()
    DATA, OUT2 = a.data_root, a.out_root
    DATA.mkdir(parents=True, exist_ok=True)
    OUT2.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    deadline = datetime.fromisoformat(a.deadline)
    days = a.days or (ORIGINAL + [d for d in trading_days(a.start, a.end) if d not in ORIGINAL])
    prog = RES / "progress.jsonl"
    lines = [json.loads(x) for x in prog.read_text().splitlines()] if prog.exists() else []
    done = {x["day"] for x in lines if x.get("ok")}
    days = [d for d in days if d not in done]
    import os
    from concurrent.futures import ThreadPoolExecutor
    import databento as db
    client = db.Historical(os.environ["DATABENTO_API_KEY"])
    log(f"{len(days)} days to do; data {DATA}; outputs {OUT2}; deadline {deadline}")
    pool = ThreadPoolExecutor(max_workers=a.pull_workers)  # downloads run ahead of processing
    futures = {d: pool.submit(pull_day, d, client, a.max_day_cost, a.min_free_gb) for d in days}
    final = "done"
    for day in days:
        if datetime.now() > deadline:
            log("deadline reached, stopping")
            final = "stopped at deadline"
            break
        t0 = time.time()
        rec = {"day": day}
        try:
            rec.update(futures[day].result())
            if rec.get("pulled") is False:
                rec["ok"] = False
            else:
                log(f"{day}: processing")
                rec.update(process_day(day))
                rec["ok"] = rec.get("rows", 1) != 0
        except Exception as e:  # one bad day must not stop the night
            rec.update(ok=False, why=f"{type(e).__name__}: {e}"[:300])
            (RES / f"error_{day}.txt").write_text(traceback.format_exc(), encoding="utf-8")
        rec["seconds"] = round(time.time() - t0)
        log(f"{day}: {rec}")
        lines.append(rec)
        with prog.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        status(lines)
    pool.shutdown(wait=False, cancel_futures=True)
    status(lines, final)
    log(f"finished: {final}")


if __name__ == "__main__":
    main()
