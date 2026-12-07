"""Venue event study over many news events, each with a matched control day. Written 2026-12-07.

event_venues.py studies one symbol on one day (META around the Muse launch). This script runs the same
code on every event in events/calendar.json (IBM, WMT, DKS, META, GOOGL, INTC, AMZN, AAPL, NVDA; Jul-Nov
2026) and on one control day per event day, then pools the results with the event as the unit.

Steps
    python event_batch.py plan                      # every ticker-day, its role, control and pull window
    python event_batch.py plan --price              # also price the pull (needs DATABENTO_API_KEY)
    python event_batch.py run --max-day-cost 5      # pull what is missing, then process each ticker-day
    python event_batch.py run --no-pull --sensitivity
    python event_batch.py aggregate                 # pooled tables, bars, figure and EVENTS.md
    python event_batch.py synthetic                 # whole pipeline on generated quotes, offline

Per ticker-day, `run`:
 1. pulls MBP-1 for the ticker from every venue in p113/venues.py, 04:00-20:00 New York time, into
    data/events/<TICKER>/<day>/<DATASET>/ (skipped if the verified files are already there). A day quoted
    above --max-day-cost USD is skipped, not bought. Pulls use pull.py's request identity and receipts.
 2. runs event_venues.run for each session (rth 09:30-16:00 and extended 04:00-20:00) into
    outputs/events/<TICKER>_<day>/<session>/, with the same settings as results/meta_muse/.
 3. where the calendar gives a release time (announce_ny), times each venue's first trip halfway to the
    price 60 s after the release (an event study anchored on the news, not on moves found in the data).
 4. with --sensitivity, reruns the first-to-halfway measure over a grid of move window, move size and
    spread filter, and the reaction-latency engine on the 6 core venues at 10, 50 and 250 ms horizons.

Control days: same weekday one week earlier; step back a week while that day is a holiday or early close,
a market-wide day listed in the calendar, or within one trading day of an event day for the same ticker.
The control's own biggest moves are reported, so a control that was not quiet is visible.

Bars, written 2026-12-07 before any event day was processed. The unit is the event (a day-bootstrap over
events, 5,000 draws, 90% intervals); per-event values average that event's days. Core venues are the
project's 6 (XNAS, XNYS, ARCX, BATS, EDGX, IEXG) so numbers line up with results/RESULTS.md; a pair needs
20 matched reactions. Regular hours (rth) unless stated. Each bar is checked on both clocks.
 B1 Within event days, matched reactions in the 20 biggest-move windows are slower than in the rest of the
    session: geometric-mean pair ratio above 1 on 75%+ of events and the pooled interval above 1.
 B2 Event days are slower than their control days for the same ticker (median of core pair medians):
    pooled interval of the event/control ratio above 1.
 B3 (finding, no bar) Share of behind moves matched within 10 ms, event minus control. If its interval
    excludes 0, B2 compares different selections of reactions and is read as conditional on matching.
 B4 For Nasdaq-listed tickers, XNAS has the highest core leadership share on the exchange clock on 80%+ of
    event days. For NYSE-listed tickers (IBM, DKS) the leader is reported only: two events are too few.
 B5 The core leadership ranking agrees across clocks: Spearman rho >= 0.6 between ts_recv and ts_event on
    75%+ of ticker-days.
 B6 (needs --sensitivity) The venue most often first to halfway in big moves is the same in 80%+ of the
    grid settings on 75%+ of event days, and B1's ratio stays above 1 at all three horizons on 75%+ of
    event days.

Reading the results: big moves are found in the data and are retrospective; "first" and "leader" mean
moved first, not caused the move; the NBBO is built from the loaded venues only; ts_recv includes each
feed's path to Databento and ts_event compares different exchanges' clocks. See README "Event study".
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
import traceback
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import event_venues as ev  # noqa: E402
from p113 import latency  # noqa: E402
from p113.load import bbo_changes, find_raw, load_raw  # noqa: E402

ROOT = Path(__file__).resolve().parent
CALENDAR = ROOT / "events" / "calendar.json"
DATA_ROOT = ROOT / "data" / "events"
OUT_ROOT = ROOT / "outputs" / "events"
RESULTS = ROOT / "results" / "events"
NY = "America/New_York"
SECOND = 1_000_000_000
CORE6 = ["ARCX", "BATS", "EDGX", "IEXG", "XNAS", "XNYS"]
CLOCKS = ["ts_recv", "ts_event"]
SESSIONS = ["rth", "extended"]
MIN_MATCHED = 20
# NYSE/Nasdaq full-day closures and early closes in 2026. Early closes are never used as controls.
HOLIDAYS = {"2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19",
            "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25"}
EARLY_CLOSE = {"2026-11-27", "2026-12-24"}
# Same settings as results/meta_muse (event_venues.py defaults).
EV_PARAMS = dict(move_window_s=10, n_moves=20, min_move_bps=10.0, horizon_ns=10_000_000,
                 max_spread_bps=25.0, min_venues=3, skip_open_close_min=5.0)
ANNOUNCE_WINDOW_S = 60
GRID_WINDOW_S, GRID_MIN_BPS, GRID_SPREAD = (5, 10, 30), (5.0, 10.0, 20.0), (10.0, 25.0, 50.0)
GRID_HORIZON_MS = (10, 50, 250)


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ----------------------------------------------------------------------------- calendar and controls
def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d.isoformat() not in HOLIDAYS


def step_trading(d: date, n: int) -> date:
    """The trading day n trading days from d (n may be negative)."""
    step = 1 if n > 0 else -1
    while n:
        d += timedelta(days=step)
        if is_trading_day(d):
            n -= step
    return d


def control_day(ticker: str, day: str, busy: dict[str, set[str]], market_wide: set[str],
                max_weeks: int = 8) -> str:
    """Same weekday one week earlier, stepping back a week while the day is unusable (see module doc)."""
    d0 = date.fromisoformat(day)
    near = busy.get(ticker, set())
    for k in range(1, max_weeks + 1):
        c = d0 - timedelta(weeks=k)
        s = c.isoformat()
        if not is_trading_day(c) or s in EARLY_CLOSE or s in market_wide:
            continue
        around = {s, step_trading(c, -1).isoformat(), step_trading(c, 1).isoformat()}
        if around & near:
            continue
        return s
    raise ValueError(f"No usable control within {max_weeks} weeks before {ticker} {day}")


def load_calendar(path: Path = CALENDAR) -> dict:
    cal = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [e["id"] for e in cal["events"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Event ids must be unique")
    for e in cal["events"]:
        for d in e["days"]:
            if not is_trading_day(date.fromisoformat(d["day"])):
                raise ValueError(f"{e['id']}: {d['day']} is not a trading day")
            if d["role"] not in ("event", "announce", "reaction"):
                raise ValueError(f"{e['id']}: unknown role {d['role']}")
    return cal


def expand(cal: dict) -> pd.DataFrame:
    """One row per ticker-day: event days from the calendar plus one control per event day."""
    busy: dict[str, set[str]] = {}
    for e in cal["events"]:
        busy.setdefault(e["ticker"], set()).update(d["day"] for d in e["days"])
    market_wide = set(cal.get("market_wide_days", {}))
    rows = []
    for e in cal["events"]:
        ann = e.get("announce_ny")
        ann_ns = pd.Timestamp(ann, tz=NY).value if ann else None
        for d in e["days"]:
            base = {"event_id": e["id"], "ticker": e["ticker"], "listing": e["listing"]}
            own_ann = ann_ns if ann and ann[:10] == d["day"] else None
            rows.append({**base, "day": d["day"], "role": d["role"], "announce_ns": own_ann,
                         "control_for": None})
            c = control_day(e["ticker"], d["day"], busy, market_wide)
            rows.append({**base, "day": c, "role": "control", "announce_ns": None,
                         "control_for": d["day"], "control_role": d["role"]})
    df = pd.DataFrame(rows)
    df["key"] = df["ticker"] + "_" + df["day"]
    clash = df[df.duplicated("key", keep=False)]
    if len(clash):
        raise ValueError(f"A ticker-day is used twice: {sorted(clash['key'].unique())}")
    df["announce_ns"] = df["announce_ns"].astype("Int64")
    return df.sort_values(["day", "ticker"]).reset_index(drop=True)


def ny_window(day: str) -> tuple[str, str]:
    """04:00-20:00 New York as UTC ISO strings (the extended session; DST-correct)."""
    a = pd.Timestamp(f"{day} 04:00", tz=NY).tz_convert("UTC")
    b = pd.Timestamp(f"{day} 20:00", tz=NY).tz_convert("UTC")
    return a.isoformat(), b.isoformat()


# ----------------------------------------------------------------------------- pulling
def day_dir(data_root: Path, ticker: str, day: str) -> Path:
    return Path(data_root) / ticker / day


def requests_for(ticker: str, day: str, datasets: list[str], data_root: Path):
    import pull
    start, end = ny_window(day)
    out = []
    for d in datasets:
        req = pull.request_identity(d, "mbp-1", start, end, [ticker])
        name = pull.out_path(d, "mbp-1", start, end, [ticker]).name
        out.append((d, req, day_dir(data_root, ticker, day) / d / name))
    return out


def retry(fn, *args, tries=4, **kw):
    for i in range(tries):
        try:
            return fn(*args, **kw)
        except Exception as e:  # noqa: BLE001 - Databento raises several client error types
            transient = any(s in str(e) for s in ("408", "429", "500", "502", "503", "504", "timed out",
                                                  "Connection"))
            if i == tries - 1 or not transient:
                raise
            time.sleep(30 * (i + 1))


def quote_day(client, ticker, day, datasets, data_root):
    """Price one ticker-day. Datasets that do not serve MBP-1 for the request are skipped, with the reason."""
    import pull
    priced, skipped, total = [], [], 0.0
    for d, req, path in requests_for(ticker, day, datasets, data_root):
        if path.exists() and pull.cache_reusable(path, req):
            priced.append((d, req, path, 0.0, True))
            continue
        try:
            cost = float(retry(client.metadata.get_cost, **req))
        except Exception as e:  # noqa: BLE001
            skipped.append(f"{d}: {type(e).__name__}: {str(e)[:120]}")
            continue
        priced.append((d, req, path, cost, False))
        total += cost
    return priced, skipped, total


def pull_ticker_day(client, ticker, day, datasets, data_root, max_cost, min_free_gb):
    import pull
    free = shutil.disk_usage(str(Path(data_root).resolve().anchor)).free / 1e9
    if free < min_free_gb:
        return {"pulled": False, "why": f"disk free {free:.0f} GB under {min_free_gb}"}
    priced, skipped, total = quote_day(client, ticker, day, datasets, data_root)
    rec = {"quote_usd": round(total, 4), "datasets": len(priced), "skipped_datasets": skipped}
    if all(have for *_, have in priced) and priced:
        return {**rec, "pulled": "already"}
    if total > max_cost:
        return {**rec, "pulled": False, "why": f"quote {total:.2f} USD above --max-day-cost {max_cost}"}
    for d, req, path, _, have in priced:
        if have:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.partial")
        retry(client.timeseries.get_range, **req, path=tmp)
        tmp.replace(path)
        pull._record_complete(path, req)
    return {**rec, "pulled": True}


# ----------------------------------------------------------------------------- processing
def announcement_study(q_all: pd.DataFrame, announce_ns: int, clocks, window_s: int = ANNOUNCE_WINDOW_S,
                       max_spread_bps: float = 25.0, min_venues: int = 3):
    """Each venue's first trip halfway from the consensus price at the release to the price window_s later.

    Uses event_venues' tight-quote states, consensus midpoint and halfway_crossings, with the one 'move'
    fixed by the release time instead of found in the data. Returns (crossings, summary)."""
    crosses, summary = [], []
    window_ns = window_s * SECOND
    for clock in clocks:
        tight = ev.venue_states(q_all, clock, max_spread_bps)
        grid = np.arange(announce_ns, announce_ns + window_ns + 1, SECOND, dtype=np.int64)
        _, _, cons = ev.grid_mids(tight, grid, min_venues)
        p0, p1 = cons[0], cons[-1]
        row = {"clock": clock, "announce_ns": announce_ns, "window_s": window_s, "p0": p0, "p1": p1,
               "move_bps": (p1 - p0) / p0 * 1e4 if np.isfinite(p0) and np.isfinite(p1) else np.nan}
        if not np.isfinite(row["move_bps"]) or abs(row["move_bps"]) < 1:
            row["status"] = "no consensus price" if not np.isfinite(row["move_bps"]) else "no move"
            summary.append(row)
            continue
        moves = pd.DataFrame([{"move": 1, "start_ns": announce_ns, "end_ns": announce_ns + window_ns,
                               "p0": p0, "p1": p1, "move_bps": row["move_bps"]}])
        c = ev.halfway_crossings(tight, moves, window_ns).assign(clock=clock)
        crosses.append(c)
        ok = c[c["status"] == "crossed"].sort_values("cross_ns")
        row.update(status="ok", n_venues=len(c), n_crossed=int((c["status"] == "crossed").sum()),
                   n_already=int((c["status"] == "already").sum()),
                   first_venue=ok["venue"].iloc[0] if len(ok) else None,
                   first_after_release_ms=(int(ok["cross_ns"].iloc[0]) - announce_ns) / 1e6 if len(ok) else np.nan,
                   order=" > ".join(ok["venue"].tolist()))
        summary.append(row)
    cat = pd.concat(crosses, ignore_index=True) if crosses else pd.DataFrame()
    return cat, pd.DataFrame(summary)


def _excluded(day: str, minutes: float):
    span = int(minutes * 60 * SECOND)
    out = []
    for hhmm, before in (("09:30", 0), ("16:00", 60 * SECOND)):
        at = pd.Timestamp(f"{day} {hhmm}", tz=NY).value
        out.append((at - before, at + span))
    return out


def sensitivity(q_all: pd.DataFrame, day: str, clocks, params=EV_PARAMS):
    """Grid over the event_venues assumptions on the regular session. Returns (first_mover_grid, horizon_grid)."""
    start, end = ev.session_bounds(day, "rth", q_all)
    q = q_all[(q_all["ts_recv"] >= start) & (q_all["ts_recv"] < end)]
    exclude = _excluded(day, params["skip_open_close_min"])
    grid = np.arange(start - start % SECOND + SECOND, end, SECOND, dtype=np.int64)
    fm_rows, hz_rows = [], []
    for clock in clocks:
        for spread in GRID_SPREAD:
            tight = ev.venue_states(q_all, clock, spread)
            _, _, cons = ev.grid_mids(tight, grid, params["min_venues"])
            for w in GRID_WINDOW_S:
                for bps in GRID_MIN_BPS:
                    moves = ev.find_moves(grid, cons, w, params["n_moves"], bps, exclude)
                    fm = ev.first_mover_summary(ev.halfway_crossings(tight, moves, w * SECOND))
                    top = None
                    if len(fm):
                        best = fm["first_share"].max()
                        top = ",".join(sorted(fm.loc[fm["first_share"] == best, "venue"]))
                    share = lambda v: float(fm.loc[fm["venue"] == v, "first_share"].iloc[0]) \
                        if len(fm) and (fm["venue"] == v).any() else np.nan  # noqa: E731
                    fm_rows.append({"clock": clock, "max_spread_bps": spread, "move_window_s": w,
                                    "min_move_bps": bps, "n_moves": len(moves), "top_first": top,
                                    "XNAS_first_share": share("XNAS"), "XNYS_first_share": share("XNYS")})
        # Horizon grid: the base move set, core venues only (the expensive part).
        tight = ev.venue_states(q_all, clock, params["max_spread_bps"])
        _, _, cons = ev.grid_mids(tight, grid, params["min_venues"])
        moves = ev.find_moves(grid, cons, params["move_window_s"], params["n_moves"], params["min_move_bps"],
                              exclude)
        rq = bbo_changes(q[q["venue"].isin(CORE6)])
        for h in GRID_HORIZON_MS:
            overall, by_window, _ = ev.pair_latency_summaries(rq, clock, int(h * 1e6), moves)
            st = core_latency_stats(overall, by_window)
            hz_rows.append({"clock": clock, "horizon_ms": h, **st})
        del rq
        gc.collect()
    return pd.DataFrame(fm_rows), pd.DataFrame(hz_rows)


def process_ticker_day(row: dict, *, out_root: Path, data_root: Path = DATA_ROOT, sessions=SESSIONS,
                       clocks=CLOCKS, run_sensitivity=False, quotes: pd.DataFrame | None = None,
                       params=EV_PARAMS) -> dict:
    """event_venues for each session, the release-time study and optionally the sensitivity grid."""
    ticker, day = row["ticker"], row["day"]
    base = Path(out_root) / f"{ticker}_{day}"
    base.mkdir(parents=True, exist_ok=True)
    if quotes is None:
        files = find_raw(day_dir(data_root, ticker, day))
        if not files:
            raise FileNotFoundError(f"No MBP-1 files under {day_dir(data_root, ticker, day)}")
        quotes = load_raw(files, keep_all=True, quality=False)
    info = {"rows": int((quotes["symbol"] == ticker).sum()), "sessions": {}}
    for session in sessions:
        try:
            r = ev.run(quotes, base / session, symbol=ticker, day=day, session=session, clocks=list(clocks),
                       **params)
            info["sessions"][session] = r["by_clock"]
        except ValueError as e:  # e.g. no quotes in that session
            info["sessions"][session] = {"error": str(e)}
        gc.collect()
    ann = row.get("announce_ns")
    if ann is not None and not pd.isna(ann):
        q_all = quotes[quotes["symbol"] == ticker]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cross, summ = announcement_study(q_all, int(ann), clocks, max_spread_bps=params["max_spread_bps"],
                                             min_venues=params["min_venues"])
        cross.to_csv(base / "announce_crossings.csv", index=False)
        summ.to_csv(base / "announce_summary.csv", index=False)
        info["announce"] = summ.get("status", pd.Series(dtype=str)).tolist()
    if run_sensitivity and "rth" in sessions:
        q_all = quotes[quotes["symbol"] == ticker]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fm, hz = sensitivity(q_all, day, clocks, params)
        fm.to_csv(base / "sensitivity_first_mover.csv", index=False)
        hz.to_csv(base / "sensitivity_horizon.csv", index=False)
        info["sensitivity"] = True
    meta = {k: (None if (v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA) else
                (int(v) if isinstance(v, (np.integer,)) else v)) for k, v in row.items()}
    (base / "day_info.json").write_text(json.dumps({**meta, **info}, indent=2, default=str), encoding="utf-8")
    return info


# ----------------------------------------------------------------------------- per-day statistics
def _read(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def core_latency_stats(overall: pd.DataFrame, by_window: pd.DataFrame) -> dict:
    """Day-level latency numbers on the 6 core venues (pairs need MIN_MATCHED matched reactions)."""
    out = {"core_pairs": 0, "median_pair_median_us": np.nan, "median_match_rate": np.nan,
           "big_vs_other_ratio": np.nan, "ratio_pairs": 0}
    if overall.empty:
        return out
    core = overall[overall["leader"].isin(CORE6) & overall["follower"].isin(CORE6)]
    ok = core[core["n_matched"] >= MIN_MATCHED]
    out.update(core_pairs=int(len(ok)),
               median_pair_median_us=float(ok["median_us"].median()) if len(ok) else np.nan,
               median_match_rate=float(core["match_rate"].median()) if len(core) else np.nan)
    if not by_window.empty:
        bw = by_window[by_window["leader"].isin(CORE6) & by_window["follower"].isin(CORE6)
                       & (by_window["n_matched"] >= MIN_MATCHED)]
        p = bw.pivot_table(index=["leader", "follower"], columns="window", values="median_us")
        if {"big_move", "other"} <= set(p.columns):
            r = (p["big_move"] / p["other"]).replace([np.inf, -np.inf], np.nan).dropna()
            r = r[r > 0]
            if len(r):
                out.update(big_vs_other_ratio=float(np.exp(np.log(r).mean())), ratio_pairs=int(len(r)))
    return out


def core_leadership(overall: pd.DataFrame) -> pd.Series:
    if overall.empty:
        return pd.Series(dtype=float)
    core = overall[overall["leader"].isin(CORE6) & overall["follower"].isin(CORE6)]
    return latency.leadership_share(core) if len(core) else pd.Series(dtype=float)


def session_stats(folder: Path, clock: str) -> dict | None:
    overall = _read(folder / f"latency_summary_{clock}.csv")
    if overall.empty:
        return None
    by_window = _read(folder / f"latency_summary_by_window_{clock}.csv")
    st = core_latency_stats(overall, by_window)
    lead = core_leadership(overall)
    st.update(top_leader=lead.index[0] if len(lead) else None,
              XNAS_lead=float(lead.get("XNAS", np.nan)), XNYS_lead=float(lead.get("XNYS", np.nan)),
              lead_json=json.dumps({k: round(float(v), 4) for k, v in lead.items()}))
    fm = _read(folder / f"first_mover_{clock}.csv")
    if len(fm):
        best = fm["first_share"].max()
        st.update(top_first=",".join(sorted(fm.loc[fm["first_share"] == best, "venue"])),
                  XNAS_first=float(fm.set_index("venue")["first_share"].get("XNAS", np.nan)),
                  first_json=json.dumps({r.venue: [float(r.first_share), int(r.n_moves)] for r in fm.itertuples()}))
    mv = _read(folder / f"big_moves_{clock}.csv")
    st.update(n_big_moves=len(mv), max_abs_move_bps=float(mv["move_bps"].abs().max()) if len(mv) else np.nan,
              median_abs_move_bps=float(mv["move_bps"].abs().median()) if len(mv) else np.nan)
    return st


def collect(days: pd.DataFrame, out_root: Path) -> pd.DataFrame:
    rows = []
    for r in days.itertuples(index=False):
        base = Path(out_root) / f"{r.ticker}_{r.day}"
        for session in SESSIONS:
            for clock in CLOCKS:
                st = session_stats(base / session, clock)
                if st is None:
                    continue
                rows.append({"event_id": r.event_id, "ticker": r.ticker, "listing": r.listing, "day": r.day,
                             "role": r.role, "control_for": r.control_for, "session": session, "clock": clock,
                             **st})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- pooling and bars
def boot(values, n_boot=5000, seed=0):
    """Mean and 90% percentile interval, resampling the values (events) with replacement."""
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan, 0
    if len(v) < 3:
        return float(v.mean()), np.nan, np.nan, len(v)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.05, 0.95])
    return float(v.mean()), float(lo), float(hi), len(v)


def pct(x):
    return 100 * (np.exp(x) - 1)


def event_vs_control(stats: pd.DataFrame) -> pd.DataFrame:
    """One row per event day x clock (rth) with its control's numbers alongside."""
    rth = stats[stats["session"] == "rth"]
    ev_days = rth[rth["role"].isin(["event", "reaction", "announce"])]
    ctl = rth[rth["role"] == "control"].set_index(["ticker", "control_for", "clock"])
    out = []
    for r in ev_days.itertuples(index=False):
        k = (r.ticker, r.day, r.clock)
        if k not in ctl.index:
            continue
        c = ctl.loc[k]
        c = c.iloc[0] if isinstance(c, pd.DataFrame) else c
        out.append({"event_id": r.event_id, "ticker": r.ticker, "day": r.day, "role": r.role, "clock": r.clock,
                    "control_day": c["day"], "event_us": r.median_pair_median_us,
                    "control_us": c["median_pair_median_us"],
                    "log_ratio": np.log(r.median_pair_median_us / c["median_pair_median_us"]),
                    "event_match_rate": r.median_match_rate, "control_match_rate": c["median_match_rate"],
                    "event_max_move_bps": r.max_abs_move_bps, "control_max_move_bps": c["max_abs_move_bps"]})
    return pd.DataFrame(out)


def bars(stats: pd.DataFrame, sens: pd.DataFrame, n_boot=5000) -> pd.DataFrame:
    rows = []
    if stats.empty:
        return pd.DataFrame(columns=["bar", "clock", "value", "verdict"])
    shock = stats[(stats["session"] == "rth") & stats["role"].isin(["event", "reaction"])]
    evc = event_vs_control(stats)
    for clock in CLOCKS:
        s = shock[shock["clock"] == clock]
        # B1
        per_event = s.assign(lr=np.log(s["big_vs_other_ratio"])).groupby("event_id")["lr"].mean()
        m, lo, hi, n = boot(per_event.values, n_boot)
        frac = float((per_event > 0).mean()) if len(per_event) else np.nan
        verdict = "not run" if n == 0 else ("PASS" if (np.isfinite(lo) and lo > 0 and frac >= 0.75) else "FAIL")
        if n and n < 3:
            verdict = "too few events"
        rows.append({"bar": "B1 big-move windows slower than rest of day", "clock": clock, "n_events": n,
                     "value": f"{pct(m):+.1f}% [{pct(lo):+.1f}, {pct(hi):+.1f}], {100 * frac:.0f}% of events > 0",
                     "verdict": verdict})
        # B2 and B3
        e = evc[(evc["clock"] == clock) & evc["role"].isin(["event", "reaction"])]
        per_event = e.groupby("event_id")["log_ratio"].mean()
        m, lo, hi, n = boot(per_event.values, n_boot)
        verdict = "not run" if n == 0 else ("too few events" if n < 3 else ("PASS" if lo > 0 else "FAIL"))
        rows.append({"bar": "B2 event days slower than control days", "clock": clock, "n_events": n,
                     "value": f"{pct(m):+.1f}% [{pct(lo):+.1f}, {pct(hi):+.1f}]", "verdict": verdict})
        d = (e["event_match_rate"] - e["control_match_rate"]).groupby(e["event_id"]).mean()
        m, lo, hi, n = boot(d.values, n_boot)
        note = "differs: read B2 as conditional on matching" if (n >= 3 and (lo > 0 or hi < 0)) else "no clear difference"
        rows.append({"bar": "B3 match rate within 10 ms, event minus control (finding)", "clock": clock,
                     "n_events": n, "value": f"{100 * m:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}]",
                     "verdict": "not run" if n == 0 else note})
    # B4: exchange clock only
    s = shock[shock["clock"] == "ts_event"]
    nas = s[s["listing"] == "XNAS"]
    frac = float((nas["top_leader"] == "XNAS").mean()) if len(nas) else np.nan
    rows.append({"bar": "B4 XNAS top core leader, Nasdaq-listed (ts_event)", "clock": "ts_event",
                 "n_events": int(nas["event_id"].nunique()), "value": f"{100 * frac:.0f}% of {len(nas)} event days",
                 "verdict": "not run" if not len(nas) else ("PASS" if frac >= 0.8 else "FAIL")})
    nyse = s[s["listing"] == "XNYS"]
    rows.append({"bar": "B4 leader for NYSE-listed (descriptive)", "clock": "ts_event",
                 "n_events": int(nyse["event_id"].nunique()),
                 "value": "; ".join(f"{r.ticker} {r.day}: {r.top_leader} (XNYS {r.XNYS_lead:.2f}, XNAS {r.XNAS_lead:.2f})"
                                    for r in nyse.itertuples()) or "none",
                 "verdict": "descriptive: too few events" if len(nyse) else "not run"})
    # B5
    rth = stats[stats["session"] == "rth"]
    rhos = []
    for (_, _), g in rth.groupby(["ticker", "day"]):
        if set(g["clock"]) != set(CLOCKS):
            continue
        a, b = (pd.Series(json.loads(g.loc[g["clock"] == c, "lead_json"].iloc[0])) for c in CLOCKS)
        both = pd.concat([a, b], axis=1, join="inner")
        if len(both) >= 3:
            rhos.append(both.corr(method="spearman").iloc[0, 1])
    frac = float(np.mean(np.array(rhos) >= 0.6)) if rhos else np.nan
    rows.append({"bar": "B5 leadership ranking agrees across clocks (rho >= 0.6)", "clock": "both",
                 "n_events": len(rhos), "value": f"{100 * frac:.0f}% of {len(rhos)} ticker-days, "
                 f"median rho {np.median(rhos) if rhos else np.nan:.2f}",
                 "verdict": "not run" if not rhos else ("PASS" if frac >= 0.75 else "FAIL")})
    # B6
    if sens is None or sens.empty:
        rows.append({"bar": "B6 sensitivity", "clock": "both", "n_events": 0, "value": "",
                     "verdict": "not run (use run --sensitivity)"})
    else:
        sv = sens[sens["role"].isin(["event", "reaction"])]
        f1 = float((sv["first_mover_stability"] >= 0.8).mean()) if len(sv) else np.nan
        f2 = float(sv["ratio_above_1_all_horizons"].mean()) if len(sv) else np.nan
        ok = len(sv) and f1 >= 0.75 and f2 >= 0.75
        rows.append({"bar": "B6 first-to-halfway venue stable over grid; B1 holds at 10/50/250 ms", "clock": "both",
                     "n_events": int(sv["event_id"].nunique()) if len(sv) else 0,
                     "value": f"stable on {100 * f1:.0f}% of day-clocks; ratio > 1 at all horizons on {100 * f2:.0f}%",
                     "verdict": "not run" if not len(sv) else ("PASS" if ok else "FAIL")})
    return pd.DataFrame(rows)


def collect_sensitivity(days: pd.DataFrame, out_root: Path) -> pd.DataFrame:
    rows = []
    for r in days.itertuples(index=False):
        base = Path(out_root) / f"{r.ticker}_{r.day}"
        fm, hz = _read(base / "sensitivity_first_mover.csv"), _read(base / "sensitivity_horizon.csv")
        if fm.empty and hz.empty:
            continue
        for clock in CLOCKS:
            f = fm[fm["clock"] == clock] if len(fm) else fm
            h = hz[hz["clock"] == clock] if len(hz) else hz
            tops = f["top_first"].dropna() if len(f) else pd.Series(dtype=str)
            modal = tops.mode().iloc[0] if len(tops) else None
            rows.append({"event_id": r.event_id, "ticker": r.ticker, "day": r.day, "role": r.role, "clock": clock,
                         "modal_top_first": modal, "grid_cells": len(f),
                         "first_mover_stability": float((tops == modal).sum() / len(f)) if len(f) else np.nan,
                         "XNAS_first_share_range": f"{f['XNAS_first_share'].min():.2f}-{f['XNAS_first_share'].max():.2f}"
                         if len(f) else "",
                         **{f"ratio_{int(x.horizon_ms)}ms": x.big_vs_other_ratio for x in h.itertuples()},
                         **{f"median_us_{int(x.horizon_ms)}ms": x.median_pair_median_us for x in h.itertuples()},
                         **{f"match_rate_{int(x.horizon_ms)}ms": x.median_match_rate for x in h.itertuples()},
                         "ratio_above_1_all_horizons": bool(len(h) and (h["big_vs_other_ratio"] > 1).all())})
    return pd.DataFrame(rows)


def collect_announcements(days: pd.DataFrame, out_root: Path) -> pd.DataFrame:
    parts = []
    for r in days.itertuples(index=False):
        s = _read(Path(out_root) / f"{r.ticker}_{r.day}" / "announce_summary.csv")
        if len(s):
            s.insert(0, "day", r.day)
            s.insert(0, "ticker", r.ticker)
            s.insert(0, "event_id", r.event_id)
            s["release_ny"] = pd.to_datetime(s["announce_ns"], utc=True).dt.tz_convert(NY).dt.strftime("%H:%M")
            parts.append(s)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def pooled_first_mover(stats: pd.DataFrame) -> pd.DataFrame:
    """First-to-halfway counts summed over event days (rth), by listing exchange and clock."""
    s = stats[(stats["session"] == "rth") & stats["role"].isin(["event", "reaction"]) & stats["first_json"].notna()] \
        if "first_json" in stats else pd.DataFrame()
    rows = []
    for r in s.itertuples(index=False):
        for venue, (share, n) in json.loads(r.first_json).items():
            rows.append({"listing": r.listing, "clock": r.clock, "venue": venue, "first": share * n, "moves": n,
                         "event_id": r.event_id})
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    moves = d.groupby(["listing", "clock", "event_id"])["moves"].first().groupby(["listing", "clock"]).sum()
    g = d.groupby(["listing", "clock", "venue"])["first"].sum().reset_index()
    g["moves"] = g.apply(lambda x: moves[(x["listing"], x["clock"])], axis=1)
    g["first_share"] = g["first"] / g["moves"]
    return g.sort_values(["listing", "clock", "first_share"], ascending=[True, True, False])


def plot_forest(stats: pd.DataFrame, path: Path):
    shock = stats[(stats["session"] == "rth") & stats["role"].isin(["event", "reaction"])]
    evc = event_vs_control(stats)
    evc = evc[evc["role"].isin(["event", "reaction"])]
    if shock.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.45 * shock["event_id"].nunique() + 2.5), sharey=True)
    events = sorted(shock["event_id"].unique())
    y = {e: i for i, e in enumerate(events)}
    for clock, mk, off in (("ts_event", "o", -0.12), ("ts_recv", "s", 0.12)):
        a = shock[shock["clock"] == clock].assign(v=lambda d: pct(np.log(d["big_vs_other_ratio"])))
        a = a.groupby("event_id")["v"].mean()
        axes[0].scatter(a.values, [y[e] + off for e in a.index], marker=mk, label=clock)
        b = evc[evc["clock"] == clock].groupby("event_id")["log_ratio"].mean().map(pct)
        axes[1].scatter(b.values, [y[e] + off for e in b.index], marker=mk, label=clock)
    for ax, t in zip(axes, ["big-move windows vs rest of the day (%)", "event day vs control day (%)"]):
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel(t)
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_yticks(range(len(events)), events)
    fig.suptitle("Matched reaction latency, 6 core venues, regular hours (median of pair medians)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional tabulate package."""
    def cell(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        return str(v).replace("|", "/")
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def write_report(cal: dict, days: pd.DataFrame, stats: pd.DataFrame, bars_df: pd.DataFrame,
                 fm: pd.DataFrame, ann: pd.DataFrame, sens: pd.DataFrame, path: Path, title_note: str = ""):
    ev_tab = pd.DataFrame([{"event": e["id"], "ticker": e["ticker"], "listed": e["listing"],
                            "days": ", ".join(f"{d['day']} ({d['role']})" for d in e["days"]),
                            "release (NY)": (e.get("announce_ny") or "")[11:] or "not verified",
                            "reported move": e["reported_move"]} for e in cal["events"]])
    ctl = days[days["role"] == "control"][["ticker", "control_for", "day"]].rename(
        columns={"control_for": "event day", "day": "control day"})
    lines = [f"# Venue event study: {len(cal['events'])} news events{title_note}\n",
             f"Generated {datetime.now():%Y-%m-%d %H:%M} by `event_batch.py aggregate`. Bars were written in the "
             "`event_batch.py` docstring before any event day was processed. Sources for every event are in "
             "`events/calendar.json`.\n",
             "\n## Events\n", md_table(ev_tab), "\n\n## Control days\n",
             md_table(ctl), "\n\n## Bars\n",
             md_table(bars_df) if len(bars_df) else "No processed days yet.", "\n"]
    if len(stats):
        show = stats[stats["session"] == "rth"][["ticker", "day", "role", "clock", "median_pair_median_us",
                                                  "median_match_rate", "big_vs_other_ratio", "top_leader",
                                                  "top_first", "n_big_moves", "max_abs_move_bps"]]
        lines += ["\n## Per ticker-day (regular hours)\n", md_table(show.round(3)), "\n"]
    if len(fm):
        lines += ["\n## First to halfway in big moves, pooled over event days\n",
                  md_table(fm.round(3)), "\n"]
    if len(ann):
        cols = [c for c in ["event_id", "ticker", "day", "release_ny", "clock", "status", "move_bps", "n_venues",
                            "n_crossed", "first_venue", "first_after_release_ms", "order"] if c in ann]
        lines += ["\n## Timed from the release (first 60 s)\n", md_table(ann[cols].round(2)), "\n"]
    if sens is not None and len(sens):
        lines += ["\n## Sensitivity\n", md_table(sens.round(3)), "\n"]
    lines.append(
        "\n## Reading these numbers\n"
        "- The unit is the event; intervals are 90% bootstrap intervals over events. Few events means wide intervals.\n"
        "- Matched latencies are conditional on the follower reaching the price within 10 ms (B3, B6 test this).\n"
        "- Big moves are found from the data (20 largest 10-second moves of the consensus midpoint).\n"
        "- 'Leader' and 'first' mean moved first, not caused the move. The NBBO uses the loaded venues only.\n"
        "- ts_recv includes each feed's path to Databento; ts_event compares different exchanges' clocks.\n"
        "- Controls are one week earlier by rule; check the control's own biggest moves before calling it quiet.\n"
        "- Extended-hours outputs are in outputs/events/*/extended; stale quotes make inside-quote shares there\n"
        "  unreliable, so the bars use regular hours only.\n")
    path.write_text("".join(lines), encoding="utf-8")


def aggregate(cal: dict, days: pd.DataFrame, out_root: Path, results: Path, n_boot=5000, title_note=""):
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    stats = collect(days, out_root)
    sens = collect_sensitivity(days, out_root)
    ann = collect_announcements(days, out_root)
    b = bars(stats, sens, n_boot)
    fm = pooled_first_mover(stats) if len(stats) else pd.DataFrame()
    stats.to_csv(results / "event_days.csv", index=False)
    if len(stats):
        event_vs_control(stats).to_csv(results / "event_vs_control.csv", index=False)
    b.to_csv(results / "bars.csv", index=False)
    fm.to_csv(results / "first_mover_pooled.csv", index=False)
    ann.to_csv(results / "announcements.csv", index=False)
    sens.to_csv(results / "sensitivity.csv", index=False)
    if len(stats):
        plot_forest(stats, results / "fig_events.png")
    write_report(cal, days, stats, b, fm, ann, sens, results / "EVENTS.md", title_note)
    return b


# ----------------------------------------------------------------------------- synthetic
def synthetic_calendar() -> dict:
    return {"about": "synthetic", "market_wide_days": {}, "events": [
        {"id": "SYN_NASDAQ", "ticker": "SYNA", "listing": "XNAS", "what": "synthetic", "timing": "intraday",
         "announce_ny": "2026-10-14 10:45", "days": [{"day": "2026-10-14", "role": "event"}],
         "reported_move": "synthetic", "source": ""},
        {"id": "SYN_NYSE", "ticker": "SYNB", "listing": "XNYS", "what": "synthetic", "timing": "intraday",
         "announce_ny": None, "days": [{"day": "2026-10-15", "role": "event"}],
         "reported_move": "synthetic", "source": ""},
        {"id": "SYN_NASDAQ_2", "ticker": "SYNC", "listing": "XNAS", "what": "synthetic", "timing": "intraday",
         "announce_ny": None, "days": [{"day": "2026-10-16", "role": "event"}],
         "reported_move": "synthetic", "source": ""}]}


def synthetic_quotes(ticker: str, day: str, event: bool, leader: str) -> pd.DataFrame:
    """Known answers: event days have 1.5x the lags of control days, doubled again in the volatile stretch."""
    from p113.synthetic import make_quotes
    us = 1_000
    lags = {"XNAS": 60 * us, "XNYS": 60 * us, "ARCX": 90 * us, "BATS": 150 * us, "EDGX": 160 * us,
            "IEXG": 400 * us}
    lags.pop(leader)
    scale = 1.5 if event else 1.0
    seed = int(pd.Timestamp(day).strftime("%m%d")) + (1000 if event else 0) + sum(map(ord, ticker))
    return make_quotes(leader=leader, symbol=ticker, seconds=1_500, volatile_lag_mult=2.0 if event else 1.0,
                       lags_ns={v: int(x * scale) for v, x in lags.items()},
                       t0_ns=pd.Timestamp(f"{day} 10:30", tz=NY).value, seed=seed)


def run_synthetic(out_root: Path, results: Path, sensitivity_too=True, n_boot=1000):
    cal = synthetic_calendar()
    days = expand(cal)
    for r in days.to_dict("records"):
        q = synthetic_quotes(r["ticker"], r["day"], r["role"] != "control", r["listing"])
        process_ticker_day(r, out_root=out_root, sessions=["rth"], quotes=q,
                           run_sensitivity=sensitivity_too and r["role"] != "control")
    return aggregate(cal, days, out_root, results, n_boot, title_note=" (SYNTHETIC DATA, pipeline check only)")


# ----------------------------------------------------------------------------- driver
def select(days: pd.DataFrame, only: list[str] | None) -> pd.DataFrame:
    if not only:
        return days
    keep = days["event_id"].isin(only) | days["key"].isin(only) | days["ticker"].isin(only)
    if not keep.any():
        sys.exit(f"--only {only} matched nothing; use event ids, tickers or TICKER_YYYY-MM-DD keys")
    return days[keep]


def status(lines, path: Path, final=None):
    done = [x for x in lines if x.get("ok")]
    txt = [f"# Event batch: {(final or 'running').upper()}",
           f"updated {datetime.now():%Y-%m-%d %H:%M:%S}; {len(done)} ticker-days processed", "",
           "| ticker-day | role | event | ok | pulled | quote USD | seconds | note |",
           "|---|---|---|---|---|---|---|---|"]
    for x in lines:
        txt.append(f"| {x['key']} | {x.get('role', '')} | {x.get('event_id', '')} | {x.get('ok')} | "
                   f"{x.get('pulled', '')} | {x.get('quote_usd', '')} | {x.get('seconds', '')} | {x.get('why', '')} |")
    path.write_text("\n".join(txt) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["plan", "run", "aggregate", "synthetic"])
    p.add_argument("--calendar", type=Path, default=CALENDAR)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out-root", type=Path, default=None)
    p.add_argument("--results", type=Path, default=None)
    p.add_argument("--only", nargs="*", help="event ids, tickers or TICKER_YYYY-MM-DD keys")
    p.add_argument("--sessions", nargs="+", choices=SESSIONS, default=SESSIONS)
    p.add_argument("--datasets", nargs="+", default=["all"], help="'all' (every venue) or dataset codes")
    p.add_argument("--price", action="store_true", help="plan: also price the pull (needs DATABENTO_API_KEY)")
    p.add_argument("--no-pull", action="store_true", help="run: process only ticker-days already on disk")
    p.add_argument("--max-day-cost", type=float, default=5.0, help="skip a ticker-day quoted above this (USD)")
    p.add_argument("--max-total-cost", type=float, default=50.0, help="stop pulling once quotes add up to this")
    p.add_argument("--min-free-gb", type=float, default=50.0)
    p.add_argument("--deadline", help="run: stop before starting a ticker-day after this local time")
    p.add_argument("--sensitivity", action="store_true", help="run: also the sensitivity grid on event days")
    p.add_argument("--redo", action="store_true", help="run: reprocess ticker-days already marked ok")
    p.add_argument("--n-boot", type=int, default=5000)
    a = p.parse_args(argv)

    if a.command == "synthetic":
        out = a.out_root or ROOT / "outputs" / "events_synthetic"
        res = a.results or out / "results"
        b = run_synthetic(out, res)
        print(b.to_string(index=False))
        print(f"report: {res / 'EVENTS.md'}")
        return b

    out_root, results = a.out_root or OUT_ROOT, a.results or RESULTS
    cal = load_calendar(a.calendar)
    days = select(expand(cal), a.only)

    if a.command == "plan":
        show = days.assign(window_utc=[" -> ".join(ny_window(d)) for d in days["day"]])
        print(show[["key", "event_id", "role", "control_for", "window_utc"]].to_string(index=False))
        print(f"\n{len(days)} ticker-days ({(days['role'] != 'control').sum()} event, "
              f"{(days['role'] == 'control').sum()} control)")
        if a.price:
            key = os.environ.get("DATABENTO_API_KEY")
            if not key:
                sys.exit("DATABENTO_API_KEY is not set: nothing priced, nothing downloaded.")
            import databento as db
            from pull import resolve_datasets
            client, datasets, total = db.Historical(key), resolve_datasets(a.datasets), 0.0
            for r in days.itertuples():
                _, skipped, cost = quote_day(client, r.ticker, r.day, datasets, a.data_root)
                total += cost
                print(f"{r.key:<18} {cost:>9.4f} USD" + (f"   skipped: {'; '.join(skipped)}" if skipped else ""))
            print(f"TOTAL {total:.4f} USD (already-downloaded files count as 0). Nothing was downloaded.")
        return days

    if a.command == "aggregate":
        b = aggregate(cal, days, out_root, results, a.n_boot)
        print(b.to_string(index=False))
        print(f"report: {results / 'EVENTS.md'}")
        return b

    # run
    results.mkdir(parents=True, exist_ok=True)
    prog = results / "progress.jsonl"
    lines = [json.loads(x) for x in prog.read_text().splitlines()] if prog.exists() else []
    done = {x["key"] for x in lines if x.get("ok")}
    todo = days if a.redo else days[~days["key"].isin(done)]
    client = datasets = None
    if not a.no_pull:
        key = os.environ.get("DATABENTO_API_KEY")
        if not key:
            sys.exit("DATABENTO_API_KEY is not set. Use --no-pull to process data already on disk.")
        import databento as db
        from pull import resolve_datasets
        client, datasets = db.Historical(key), resolve_datasets(a.datasets)
    deadline = datetime.fromisoformat(a.deadline) if a.deadline else None
    spent, final = 0.0, "done"
    log(f"{len(todo)} ticker-days to do; data {a.data_root}; outputs {out_root}")
    for r in todo.to_dict("records"):
        if deadline and datetime.now() > deadline:
            final = "stopped at deadline"
            break
        t0, rec = time.time(), {"key": r["key"], "role": r["role"], "event_id": r["event_id"]}
        try:
            if client is not None:
                if spent >= a.max_total_cost:
                    rec.update(ok=False, pulled=False, why=f"--max-total-cost {a.max_total_cost} reached")
                else:
                    rec.update(pull_ticker_day(client, r["ticker"], r["day"], datasets, a.data_root,
                                               a.max_day_cost, a.min_free_gb))
                    if rec.get("pulled") is True:
                        spent += rec.get("quote_usd", 0.0)
            if rec.get("pulled") is not False:
                log(f"{r['key']}: processing")
                rec.update(process_ticker_day(r, out_root=out_root, data_root=a.data_root, sessions=a.sessions,
                                              run_sensitivity=a.sensitivity and r["role"] != "control"))
                rec["ok"] = True
            else:
                rec["ok"] = False
        except Exception as e:  # noqa: BLE001 - one bad day must not stop the batch
            rec.update(ok=False, why=f"{type(e).__name__}: {e}"[:300])
            (results / f"error_{r['key']}.txt").write_text(traceback.format_exc(), encoding="utf-8")
        rec["seconds"] = round(time.time() - t0)
        log(f"{r['key']}: ok={rec.get('ok')} {rec.get('why', '')}")
        rec.pop("sessions", None)
        lines.append(rec)
        with prog.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        status(lines, results / "STATUS.md")
        gc.collect()
    status(lines, results / "STATUS.md", final)
    b = aggregate(cal, expand(cal), out_root, results, a.n_boot)
    print(b.to_string(index=False))
    return b


if __name__ == "__main__":
    main()
