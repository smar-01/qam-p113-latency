"""event_batch.py: calendar and control rules, pull windows, day statistics and a synthetic end-to-end run."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

import event_batch as eb
import event_venues as ev

S = 1_000_000_000


@pytest.fixture(scope="module")
def cal():
    return eb.load_calendar()


@pytest.fixture(scope="module")
def days(cal):
    return eb.expand(cal)


def test_calendar_events_have_sources_and_trading_days(cal):
    assert len(cal["events"]) >= 10
    for e in cal["events"]:
        assert e["source"].startswith("https://"), e["id"]
        assert e["listing"] in ("XNAS", "XNYS")
        for d in e["days"]:
            assert eb.is_trading_day(date.fromisoformat(d["day"]))
        if e["announce_ny"]:
            assert e["announce_ny"][:10] in {d["day"] for d in e["days"]}, e["id"]


def test_every_event_day_has_one_usable_control(cal, days):
    busy = {}
    for e in cal["events"]:
        busy.setdefault(e["ticker"], set()).update(d["day"] for d in e["days"])
    wide = set(cal["market_wide_days"])
    assert days["key"].is_unique
    ev_days = days[days["role"] != "control"]
    ctl = days[days["role"] == "control"]
    assert len(ev_days) == len(ctl)
    for r in ctl.itertuples():
        c, e = date.fromisoformat(r.day), date.fromisoformat(r.control_for)
        assert c < e and c.weekday() == e.weekday()
        assert eb.is_trading_day(c) and r.day not in wide and r.day not in eb.EARLY_CLOSE
        near = {r.day, eb.step_trading(c, -1).isoformat(), eb.step_trading(c, 1).isoformat()}
        assert not near & busy[r.ticker], r.key


def test_control_rule_steps_past_market_wide_and_adjacent_days():
    busy = {"NVDA": {"2026-11-12", "2026-11-20", "2026-11-23"}}
    wide = {"2026-11-05"}
    assert eb.control_day("NVDA", "2026-11-12", busy, wide) == "2026-10-29"   # 11-05 is market-wide
    assert eb.control_day("NVDA", "2026-11-20", busy, wide) == "2026-11-06"   # 11-13 is next to 11-12
    assert eb.control_day("NVDA", "2026-11-23", busy, wide) == "2026-11-16"
    assert eb.control_day("XYZ", "2026-09-14", {}, set()) == "2026-08-31"     # 09-07 is Labor Day


def test_step_trading_skips_weekends_and_holidays():
    assert eb.step_trading(date(2026, 9, 4), 1) == date(2026, 9, 8)    # Fri -> Tue over Labor Day
    assert eb.step_trading(date(2026, 11, 27), -1) == date(2026, 11, 25)  # over Thanksgiving


def test_pull_window_is_four_to_eight_new_york_across_dst():
    assert eb.ny_window("2026-10-30") == ("2026-10-30T08:00:00+00:00", "2026-10-31T00:00:00+00:00")
    assert eb.ny_window("2026-11-02") == ("2026-11-02T09:00:00+00:00", "2026-11-03T01:00:00+00:00")


def test_requests_name_files_the_way_event_venues_finds_them(tmp_path):
    pytest.importorskip("databento")
    reqs = eb.requests_for("NVDA", "2026-11-23", ["XNAS.ITCH", "XNYS.PILLAR"], tmp_path)
    assert [r[0] for r in reqs] == ["XNAS.ITCH", "XNYS.PILLAR"]
    for d, req, path in reqs:
        assert req["symbols"] == ["NVDA"] and req["schema"] == "mbp-1"
        assert path.parent == tmp_path / "NVDA" / "2026-11-23" / d
        assert path.name.startswith("mbp-1_2026-11-23_")
        path.parent.mkdir(parents=True)
        path.write_bytes(b"")
    assert ev.day_files(tmp_path / "NVDA" / "2026-11-23", "2026-11-23") == sorted(p for *_, p in reqs)


def _quotes(rows, symbol="T"):
    """rows: (venue, t_ns, bid, ask) -> quote frame on both clocks."""
    df = pd.DataFrame(rows, columns=["venue", "ts_event", "bid", "ask"])
    return df.assign(ts_recv=df["ts_event"], symbol=symbol, bid_sz=100, ask_sz=100)


def test_announcement_study_orders_venues_from_the_release_time():
    t = 1_790_000_000 * S
    q = _quotes([("A", t - 10 * S, 99.99, 100.01), ("B", t - 10 * S, 99.99, 100.01),
                 ("C", t - 10 * S, 99.99, 100.01),
                 ("A", t + 2 * S, 100.99, 101.01),                 # first, 2 s after the release
                 ("C", t + 2 * S + 500_000, 100.99, 101.01),       # 0.5 ms later
                 ("B", t + 5 * S, 100.99, 101.01)])
    cross, summ = eb.announcement_study(q, t, ["ts_event"], window_s=60, min_venues=2)
    row = summ.iloc[0]
    assert row["status"] == "ok" and row["order"] == "A > C > B"
    assert row["first_after_release_ms"] == pytest.approx(2000)
    assert row["move_bps"] == pytest.approx(100, rel=1e-3)
    lag = cross.set_index("venue")["lag_us"]
    assert lag["C"] == pytest.approx(500) and lag["B"] == pytest.approx(3_000_000)


def test_announcement_study_reports_no_move():
    t = 1_790_000_000 * S
    q = _quotes([(v, t - S, 99.99, 100.01) for v in "ABC"])
    _, summ = eb.announcement_study(q, t, ["ts_event"], min_venues=2)
    assert summ.iloc[0]["status"] == "no move"


def test_core_latency_stats_ratio_and_minimum_matches():
    pairs = [("XNAS", "XNYS"), ("XNAS", "BATS"), ("XNYS", "BATS"), ("XNAS", "MEMX")]
    overall = pd.DataFrame([{"leader": a, "follower": b, "n_matched": 100, "match_rate": 0.3,
                             "median_us": m} for (a, b), m in zip(pairs, [100, 200, 300, 5])])
    overall.loc[2, "n_matched"] = 5           # too few matches: left out of the median
    bw = pd.DataFrame([{"leader": a, "follower": b, "window": w, "n_matched": 50, "median_us": m}
                       for (a, b), (big, other) in zip(pairs[:2], [(200, 100), (100, 100)])
                       for w, m in (("big_move", big), ("other", other))])
    st = eb.core_latency_stats(overall, bw)
    assert st["core_pairs"] == 2                       # MEMX is not a core venue
    assert st["median_pair_median_us"] == pytest.approx(150)
    assert st["big_vs_other_ratio"] == pytest.approx(np.sqrt(2))   # geometric mean of 2 and 1
    assert st["ratio_pairs"] == 2


def test_bootstrap_is_reproducible_and_needs_three_events():
    a = eb.boot([0.1, 0.2, 0.3, 0.4], n_boot=500, seed=1)
    assert a == eb.boot([0.1, 0.2, 0.3, 0.4], n_boot=500, seed=1)
    assert a[1] < a[0] < a[2]
    m, lo, hi, n = eb.boot([0.1, np.nan, 0.3])
    assert n == 2 and np.isnan(lo) and np.isnan(hi)


def test_synthetic_end_to_end_recovers_planted_answers(tmp_path):
    cal = eb.synthetic_calendar()
    days = eb.expand(cal)
    for r in days.to_dict("records"):
        q = eb.synthetic_quotes(r["ticker"], r["day"], r["role"] != "control", r["listing"])
        eb.process_ticker_day(r, out_root=tmp_path / "out", sessions=["rth"], clocks=["ts_event"], quotes=q)
    b = eb.aggregate(cal, days, tmp_path / "out", tmp_path / "res", n_boot=200).set_index(["bar", "clock"])
    assert b.loc[("B1 big-move windows slower than rest of day", "ts_event"), "verdict"] == "PASS"
    assert b.loc[("B2 event days slower than control days", "ts_event"), "verdict"] == "PASS"
    assert b.loc[("B4 XNAS top core leader, Nasdaq-listed (ts_event)", "ts_event"), "verdict"] == "PASS"
    assert "SYNB 2026-10-15: XNYS" in b.loc[("B4 leader for NYSE-listed (descriptive)", "ts_event"), "value"]
    stats = pd.read_csv(tmp_path / "res" / "event_days.csv")
    ctl = stats[stats["role"] == "control"]
    assert ctl["big_vs_other_ratio"].between(0.9, 1.1).all()     # nothing planted on control days
    ann = pd.read_csv(tmp_path / "res" / "announcements.csv")
    assert ann["first_venue"].iloc[0] == "XNAS"
    assert (tmp_path / "res" / "EVENTS.md").read_text(encoding="utf-8").startswith("# Venue event study")


def test_process_reads_dbn_files_from_the_event_data_tree(tmp_path):
    """Real DBN bytes under data/events/<TICKER>/<day>/<DATASET>/, timed from a release."""
    from test_event_venues import _write_dbn
    t0 = pd.Timestamp("2026-09-09 10:00", tz=eb.NY).value
    t1 = t0 + 60 * S
    jump = t0 + 20 * S + 123_456
    lead = [(t0 + 1, t0 + 1, 650.00, 650.02), (jump, jump + 10_000, 652.00, 652.02)]
    follow = [(t0 + 2, t0 + 2, 650.00, 650.02), (jump + 250_000, jump + 300_000, 652.00, 652.02)]
    root = tmp_path / "data"
    for ds, rows in (("XNAS.ITCH", lead), ("BATS.PITCH", follow)):
        _write_dbn(root / "META" / "2026-09-09" / ds / "mbp-1_2026-09-09_2026-09-10_x.dbn.zst", ds, rows, t0, t1)
    row = {"event_id": "E", "ticker": "META", "listing": "XNAS", "day": "2026-09-09", "role": "event",
           "announce_ns": t0 + 20 * S, "control_for": None, "key": "META_2026-09-09"}
    params = {**eb.EV_PARAMS, "min_venues": 2, "n_moves": 1}
    info = eb.process_ticker_day(row, out_root=tmp_path / "out", data_root=root, sessions=["rth"],
                                 clocks=["ts_event"], params=params)
    assert info["sessions"]["rth"]["ts_event"]["big_moves_found"] == 1
    cross = pd.read_csv(tmp_path / "out" / "META_2026-09-09" / "announce_crossings.csv").set_index("venue")
    assert cross.loc["BATS", "lag_us"] == pytest.approx(250)
    summ = pd.read_csv(tmp_path / "out" / "META_2026-09-09" / "announce_summary.csv")
    assert summ["order"].iloc[0] == "XNAS > BATS"
