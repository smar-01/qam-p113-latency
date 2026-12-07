"""Multi-day test of the p113 findings on days pulled by checks/more_days.py. Written 2026-12-07 00:15 ET,
before any new day was processed.

Unit of inference = the trading day (whole independent units; Sam's doctrine, GOSPEL "locked evals").
Intervals are 90% bootstrap intervals over days (5,000 draws). "New days" = every day except the
3 original ones (2026-08-04, 10-13, 10-15), which shaped the hypotheses.

Bars, fixed before the run:
 M1 Finding 2 replicates. On the new days, the volatile/calm ratio of geometric-mean matched latency
    (volatile = top quarter of each symbol's regular-hours seconds by trailing 5-min rv) is above 1 on
    at least 80% of days, and the day-bootstrap interval of its mean log is above 0. Both clocks.
 M2 Volatility beyond traffic. The same ratio within deciles of per-second quote moves (traffic-matched):
    day-bootstrap interval of the mean log above 0. Both clocks.
 M3 Misses counted. Restricted mean wait up to 10 ms, volatile/calm: a finding only if the
    day-bootstrap interval excludes 1 (either way). Both clocks.
 M4 Frozen HMM. The 3-state HMM from checks/stress_tests.py, refit the same way on 08-04 and 10-13
    (this pipeline's version of them) and frozen, forward-filtered on every new day: high-state ratio
    above 1 on at least 80% of new days and day-bootstrap interval above 0. Both clocks.
 M5 Wider day, slower day? Spearman correlation across all days between the day's mean SPY rv and the
    day's median pair latency (exchange clock); permutation p < 0.05 (10,000 shuffles) or "no evidence".
 M6 Nasdaq leads. Nasdaq has the highest leadership share (exchange clock) on at least 90% of all days.

Run:  py -3.12 checks/multiday.py --out-root W:/fordham_p113/outputs_v2
Out:  results/more_days/multiday_days.csv, results/more_days/MULTIDAY.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "checks"))
import stress_tests as st  # noqa: E402

RES = ROOT / "results" / "more_days"
ORIGINAL = ["2026-08-04", "2026-10-13", "2026-10-15"]
NBOOT_DAYS = 5000


def regime_v2(base, day):
    """Top-quarter labels from this pipeline's realized_vol_ts_recv.csv; NaN rv seconds sit in neither."""
    rv = pd.read_csv(base / day / "realized_vol_ts_recv.csv")
    s0 = st.rth_start(day)
    rv = rv[(rv.t >= s0) & (rv.t < s0 + st.NSEC * 1_000_000_000)]
    vol, valid, lrv = [], [], []
    for s in st.SYMS:
        r = rv[rv.symbol == s]
        a = np.full(st.NSEC, np.nan)
        a[((r.t.to_numpy() - s0) // 1_000_000_000).astype(int)] = r.rv.to_numpy()
        ok = np.isfinite(a) & (a > 0)
        cut = np.quantile(a[ok], 0.75) if ok.any() else np.inf
        vol.append(ok & (a >= cut))
        valid.append(ok)
        f = pd.Series(np.where(ok, np.log(np.where(ok, a, 1.0)), np.nan)).ffill().bfill().to_numpy()
        lrv.append(f)
    return vol, valid, lrv


def pair_effect(X, treat, control):
    W1 = [np.ones((1, st.NSEC), np.float32) * treat[s] for s in range(3)]
    W0 = [np.ones((1, st.NSEC), np.float32) * control[s] for s in range(3)]
    return st.effect(st.stats(*st.agg(W0, X)), st.stats(*st.agg(W1, X)))


def traffic_matched(X, M, vol, valid):
    dec = [pd.qcut(pd.Series(M[s]).rank(method="first"), 10, labels=False).to_numpy() for s in range(3)]
    num, den = np.zeros(st.NP), np.zeros(st.NP)
    for d in range(10):
        e = pair_effect(X, [vol[s] & (dec[s] == d) for s in range(3)],
                        [valid[s] & ~vol[s] & (dec[s] == d) for s in range(3)])
        lg = np.nan_to_num(e["lg"][0])
        w = (~np.isnan(e["lg"][0])).astype(float)
        num += w * lg
        den += w
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(np.exp(np.nanmean(np.where(den > 0, num / den, np.nan))))


def boot_days(x, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    m = x[rng.integers(0, len(x), (NBOOT_DAYS, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 5)), float(np.percentile(m, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("W:/fordham_p113/outputs_v2"))
    a = ap.parse_args()
    base = a.out_root
    RES.mkdir(parents=True, exist_ok=True)
    days = sorted(p.name for p in base.iterdir()
                  if (p / "stress_ts_event.npz").exists() and (p / "stress_ts_recv.npz").exists())
    # a day enters only once checks/rv_backfill.py has filled its rv (12-07, issue #8)
    days = [d for d in days if np.isfinite(regime_v2(base, d)[2][0]).all()]
    print(f"{len(days)} days with both clocks and rv: {days[0]} .. {days[-1]}")
    # frozen HMM, refit on this pipeline's 08-04 and 10-13
    feats = {}
    for day in days:
        _, _, lrv = regime_v2(base, day)
        _, _, M = st.counts(day, "ts_recv", base=base)
        feats[day] = [(lrv[s], np.log1p(M[s])) for s in range(3)]
    assert all(d in feats for d in st.TRAIN), "need 08-04 and 10-13 processed to fit the HMM"
    m, mu, sdv, K, bic, high = st.fit_hmm(feats)
    rows = []
    for day in days:
        vol, valid, _ = regime_v2(base, day)
        hmm_high = []
        for s in range(3):
            P = st.forward_filter(m, (np.column_stack(feats[day][s]) - mu) / sdv)
            hmm_high.append(P.argmax(1) == high)
        for clock in st.CLOCKS:
            H, S, M = st.counts(day, clock, base=base)
            X = st.design(H, S)
            e = pair_effect(X, vol, [valid[s] & ~vol[s] for s in range(3)])
            eh = pair_effect(X, hmm_high, [~hmm_high[s] for s in range(3)])
            allsec = [np.ones(st.NSEC, bool)] * 3
            tot = st.stats(*st.agg([np.ones((1, st.NSEC), np.float32)] * 3, X))
            lat = pd.read_csv(base / day / f"latency_summary_{clock}.csv")
            lead = pd.read_csv(base / day / f"leadership_share_{clock}.csv", index_col=0).iloc[:, 0]
            rows.append({
                "day": day, "clock": clock, "new_day": day not in ORIGINAL,
                "geo_ratio": e["geo_ratio"][0], "rmst_ratio": e["rmst_ratio"][0], "dmatch": e["dmatch"][0],
                "pairs_slower": int(e["pairs_slower"][0]), "pairs": int(e["pairs"][0]),
                "traffic_matched_ratio": traffic_matched(X, M, vol, valid),
                "hmm_geo_ratio": eh["geo_ratio"][0], "hmm_rmst_ratio": eh["rmst_ratio"][0],
                "hmm_share_high": float(np.mean([h.mean() for h in hmm_high])),
                "match_rate_10ms": float(tot["n_match"][0].sum() / tot["n_elig"][0].sum()),
                "median_pair_us": float(lat.filter(like="median").iloc[:, 0].median()),
                "spy_mean_rv": float(np.exp(feats[day][2][0]).mean()),
                "top_leader": str(lead.idxmax()), "xnas_share": float(lead.get("XNAS", np.nan)),
                "moves_per_sec": float(M.mean())})
            print(f"{day} {clock}: geo {rows[-1]['geo_ratio']:.3f} traffic {rows[-1]['traffic_matched_ratio']:.3f} "
                  f"hmm {rows[-1]['hmm_geo_ratio']:.3f} rmst {rows[-1]['rmst_ratio']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "multiday_days.csv", index=False)
    report(df, K, bic)


def report(df, K, bic):
    rng = np.random.default_rng(20261207)
    new = df[df.new_day]
    out = [f"# Multi-day test ({df.day.nunique()} days, {new.day.nunique()} new) - generated by checks/multiday.py",
           "", "Bars were written in the script docstring before any new day was processed.", ""]
    verdict, bars = {}, []
    for clock, g in new.groupby("clock"):
        lg = np.log(g.geo_ratio)
        b = boot_days(lg, rng)
        m1 = (g.geo_ratio > 1).mean() >= 0.8 and b[1] > 0
        bt = boot_days(np.log(g.traffic_matched_ratio), rng)
        br = boot_days(np.log(g.rmst_ratio), rng)
        bh = boot_days(np.log(g.hmm_geo_ratio), rng)
        m4 = (g.hmm_geo_ratio > 1).mean() >= 0.8 and bh[1] > 0
        verdict[clock] = dict(M1=m1, M2=bt[1] > 0, M3=(br[1] > 0) or (br[2] < 0), M4=m4)
        for bar, t, share in (("M1", b, (g.geo_ratio > 1).mean()), ("M2", bt, (g.traffic_matched_ratio > 1).mean()),
                              ("M3", br, (g.rmst_ratio > 1).mean()), ("M4", bh, (g.hmm_geo_ratio > 1).mean())):
            bars.append({"clock": clock, "bar": bar, "n_days": len(g), "pct": (np.exp(t[0]) - 1) * 100,
                         "lo": (np.exp(t[1]) - 1) * 100, "hi": (np.exp(t[2]) - 1) * 100,
                         "share_days_above": share, "pass": bool(verdict[clock][bar])})
        ex = lambda t: f"{(np.exp(t[0]) - 1) * 100:+.1f}% [{(np.exp(t[1]) - 1) * 100:+.1f}%, {(np.exp(t[2]) - 1) * 100:+.1f}%]"
        out += [f"## {clock}, new days (n={len(g)})",
                f"- M1 matched latency, volatile vs calm: {ex(b)}; above 1 on {(g.geo_ratio > 1).mean():.0%} of days -> {'PASS' if m1 else 'FAIL'}",
                f"- M2 same traffic: {ex(bt)} -> {'PASS' if bt[1] > 0 else 'FAIL'}",
                f"- M3 average wait, misses counted: {ex(br)} -> {'finding' if verdict[clock]['M3'] else 'no change'}",
                f"- M4 frozen HMM high state: {ex(bh)}; above 1 on {(g.hmm_geo_ratio > 1).mean():.0%} of days -> {'PASS' if m4 else 'FAIL'}",
                ""]
    ev = df[df.clock == "ts_event"]
    from scipy.stats import spearmanr
    rho = spearmanr(ev.spy_mean_rv, ev.median_pair_us).statistic
    perm = np.array([spearmanr(rng.permutation(ev.spy_mean_rv.to_numpy()), ev.median_pair_us).statistic
                     for _ in range(10000)])
    p = (1 + np.sum(np.abs(perm) >= abs(rho))) / 10001
    lead = (ev.top_leader == "XNAS").mean()
    out += [f"## Across all days (exchange clock, n={len(ev)})",
            f"- M5 day volatility vs day median latency: Spearman {rho:+.2f}, permutation p {p:.4f} -> "
            f"{'finding' if p < 0.05 else 'no evidence'}",
            f"- M6 Nasdaq top leader on {lead:.0%} of days (share {ev.xnas_share.min():.2f}-{ev.xnas_share.max():.2f}) -> "
            f"{'PASS' if lead >= 0.9 else 'FAIL'}",
            f"- match rate within 10 ms: {ev.match_rate_10ms.min():.0%}-{ev.match_rate_10ms.max():.0%}; "
            f"median pair {ev.median_pair_us.min():.0f}-{ev.median_pair_us.max():.0f} µs",
            f"- HMM: K={K}, BIC {', '.join(f'K={k}: {v:,.0f}' for k, v in bic.items())}", "",
            "## Per day", "", df.round(3).to_string(index=False)]
    bars += [{"clock": "ts_event", "bar": "M5", "n_days": len(ev), "pct": rho, "lo": np.nan, "hi": p,
              "share_days_above": np.nan, "pass": bool(p < 0.05)},
             {"clock": "ts_event", "bar": "M6", "n_days": len(ev), "pct": lead * 100, "lo": ev.xnas_share.min(),
              "hi": ev.xnas_share.max(), "share_days_above": lead, "pass": bool(lead >= 0.9)}]
    pd.DataFrame(bars).to_csv(RES / "multiday_bars.csv", index=False)  # M5: pct = Spearman rho, hi = p
    (RES / "MULTIDAY.md").write_text("\n".join(out), encoding="utf-8")
    json.dump({c: {k: bool(v) for k, v in d.items()} for c, d in verdict.items()},
              open(RES / "verdict.json", "w"), indent=2)
    print("\n".join(out[:30]))


if __name__ == "__main__":
    main()
