"""Stress tests for Finding 2 (reaction is slower in volatile seconds). Written 2026-12-06.

Bars, written down BEFORE the first run (Sam's research doctrine: GOSPEL "locked evals",
4_tests/GOSPEL rule 8; Advanced ML class: HMM regime deck, Out_of_sample_R2_pitfalls):

 B1 censoring.  Every eligible leader move counts (matched or censored at 10 ms). Report the
    catch-up curve F(tau) = share of eligible moves matched within tau, and the restricted mean
    time to match up to 10 ms (RMST). No headline is conditional on matched cases without saying so.
 B2 interval.   90% circular moving-block bootstrap (5-minute blocks, 1,000 draws) of the pooled
    volatile/calm ratio of geometric-mean matched latency. The effect holds on a day-clock if the
    lower bound is above 1.
 B3 placebo.    200 circular shifts of the regime labels (one shift per draw, 10 min to 6 h 20 min).
    One-sided p = (1 + #null >= real) / 201. Significant if p < 0.05/6 (Bonferroni, 3 days x 2 clocks).
 B4 traffic.    Within deciles of per-second quote-move count, at least half of the raw log-ratio
    survives (activity-matched >= 0.5 x raw) on at least 5 of the 6 day-clocks.
 B5 fitted regimes, unseen day.  Gaussian HMM (K = 2 or 3 by BIC) on per-second
    [log realized vol, log(1 + quote moves)], fitted on 08-04 and 10-13 only, forward-filtered
    (no look-ahead) on 10-15. On 10-15 the highest-volatility state is slower than the other
    states in >= 25 of 30 pairs and its pooled ratio's 90% interval excludes 1, on both clocks.

Run:  py -3.12 checks/stress_tests.py          (needs outputs/<day>/latency_events_*.parquet)
Out:  results/stress/*.csv, hmm.json, SUMMARY.md; cached counts in outputs/<day>/stress_*.npz
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
RES = ROOT / "results" / "stress"
DAYS = ["2026-08-04", "2026-10-13", "2026-10-15"]
TRAIN, TEST = DAYS[:2], DAYS[2]
CLOCKS = ["ts_recv", "ts_event"]
V = ["ARCX", "BATS", "EDGX", "IEXG", "XNAS", "XNYS"]
SYMS = ["AAPL", "MSFT", "SPY"]
PAIRS = [(a, b) for a in V for b in V if a != b]
PIDX = np.full(36, -1)
for _k, (_a, _b) in enumerate(PAIRS):
    PIDX[V.index(_a) * 6 + V.index(_b)] = _k
NP = len(PAIRS)
TAU = np.geomspace(10, 10_000, 25)  # µs grid for the catch-up curve
TAU[-1] = 10_000.0
K1MS = int(np.argmin(np.abs(TAU - 1000)))
NB = len(TAU) + 1  # last bin = censored
NSEC = 23_400  # regular-hours seconds
MIN_N = 30
BLOCK, NBOOT, NNULL = 300, 1000, 200
SEED = 20261206
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def rth_start(day):
    return pd.Timestamp(f"{day} 09:30", tz="America/New_York").value


# ---------- counts per regular-hours second ----------
def counts(day, clock, base=None, save=True):
    """H[sym, pair, sec, bin] eligible moves by latency bin (last bin censored), S = sum log(µs) over
    matched, M[sym, sec] distinct leader quote moves. Cached to <base>/<day>/stress_<clock>.npz.
    Distinct moves come from one packed int64 key (12-07: the 4-column pandas de-dup ran the multi-day
    job past its 8 GB cap)."""
    base = OUT if base is None else base
    cache = base / day / f"stress_{clock}.npz"
    if save and cache.exists():
        z = np.load(cache)
        return z["H"], z["S"], z["M"]
    s0 = rth_start(day)
    s1 = s0 + NSEC * 1_000_000_000
    tb = pq.read_table(base / day / f"latency_events_{clock}.parquet",
                       columns=["leader", "follower", "symbol", "side", "t", "latency_ns", "status"],
                       filters=[("t", ">=", s0), ("t", "<", s1)],
                       read_dictionary=["leader", "follower", "symbol", "side", "status"])
    df = tb.to_pandas()
    del tb
    sym = df.symbol.cat.set_categories(SYMS).cat.codes.to_numpy().astype(np.int8)
    li = df.leader.cat.set_categories(V).cat.codes.to_numpy().astype(np.int8)
    fi = df.follower.cat.set_categories(V).cat.codes.to_numpy().astype(np.int8)
    sd = df.side.cat.codes.to_numpy().astype(np.int8)
    dt = df.t.to_numpy() - s0  # ns since 09:30, under 2**45
    matched = (df.status == "matched").to_numpy()
    already = (df.status == "already").to_numpy()
    lat = df.latency_ns.to_numpy() / 1e3
    del df
    assert (sym >= 0).all() and (li >= 0).all() and (fi >= 0).all() and (sd >= 0).all() and (sd < 2).all()
    key = np.unique((dt << 6) | (sym.astype(np.int64) << 4) | (li.astype(np.int64) << 1) | sd)
    M = np.bincount(((key >> 4) & 3) * NSEC + (key >> 6) // 1_000_000_000,
                    minlength=3 * NSEC).reshape(3, NSEC).astype(np.float32)
    del key
    sec = dt // 1_000_000_000
    del dt
    sym, li, fi = sym.astype(np.int64), li.astype(np.int64), fi.astype(np.int64)
    p = PIDX[li * 6 + fi]
    b = np.where(matched, np.minimum(np.searchsorted(TAU, np.nan_to_num(lat), side="left"), NB - 2), NB - 1)
    k = ~already & (p >= 0)
    H = np.bincount(((sym[k] * NP + p[k]) * NSEC + sec[k]) * NB + b[k],
                    minlength=3 * NP * NSEC * NB).reshape(3, NP, NSEC, NB).astype(np.float32)
    km = k & matched
    S = np.bincount((sym[km] * NP + p[km]) * NSEC + sec[km], weights=np.log(lat[km]),
                    minlength=3 * NP * NSEC).reshape(3, NP, NSEC).astype(np.float32)
    if save:
        np.savez_compressed(cache, H=H.astype(np.uint16) if H.max() < 65535 else H, S=S, M=M)
    return H, S, M


def design(H, S):
    """Per symbol: (NSEC, NP*NB + NP) so any per-second weighting is one matrix product."""
    return [np.concatenate([H[s].transpose(1, 0, 2).reshape(NSEC, NP * NB), S[s].T], 1) for s in range(3)]


def agg(W, X):
    """W: list over symbols of (D, NSEC) weights. Returns hist (D, NP, NB), sl (D, NP)."""
    A = sum(W[s].astype(np.float32) @ X[s] for s in range(3))
    return A[:, :NP * NB].reshape(-1, NP, NB).astype(np.float64), A[:, NP * NB:].astype(np.float64)


def stats(hist, sl):
    n_elig = hist.sum(-1)
    cum = np.cumsum(hist[..., :NB - 1], -1)
    n_match = cum[..., -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        F = cum / n_elig[..., None]
        geo = np.exp(sl / n_match)
    Sv = 1 - np.concatenate([np.zeros_like(F[..., :1]), F], -1)
    rmst = ((Sv[..., 1:] + Sv[..., :-1]) / 2 * np.diff(np.r_[0.0, TAU])).sum(-1)
    return {"n_elig": n_elig, "n_match": n_match, "F": F, "geo": geo, "rmst": rmst}


def effect(C, Vs):
    ok = (C["n_match"] >= MIN_N) & (Vs["n_match"] >= MIN_N)
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.where(ok, np.log(Vs["geo"] / C["geo"]), np.nan)
        lr = np.where(ok, np.log(Vs["rmst"] / C["rmst"]), np.nan)
        dF = np.where(ok, Vs["F"][..., K1MS] - C["F"][..., K1MS], np.nan)
        dm = np.where(ok, Vs["n_match"] / Vs["n_elig"] - C["n_match"] / C["n_elig"], np.nan)
    return {"geo_ratio": np.exp(np.nanmean(lg, -1)), "rmst_ratio": np.exp(np.nanmean(lr, -1)),
            "dF1ms": np.nanmean(dF, -1), "dmatch": np.nanmean(dm, -1),
            "pairs_slower": (lg > 0).sum(-1), "pairs": ok.sum(-1), "lg": lg}


def two_regimes(X, masks, extra=None):
    """masks: list over symbols of bool (NSEC,) 'treated' seconds. extra: (D, NSEC) weights."""
    D = 1 if extra is None else extra.shape[0]
    base = np.ones((D, NSEC), np.float32) if extra is None else extra
    Wt = [base * masks[s][None, :] for s in range(3)]
    Wc = [base * (~masks[s])[None, :] for s in range(3)]
    return stats(*agg(Wc, X)), stats(*agg(Wt, X))


def boot_weights(rng, D):
    nblk = NSEC // BLOCK
    starts = rng.integers(0, NSEC, (D, nblk))
    idx = (starts[:, :, None] + np.arange(BLOCK)) % NSEC
    rows = np.repeat(np.arange(D), nblk * BLOCK)
    return np.bincount(rows * NSEC + idx.ravel(), minlength=D * NSEC).reshape(D, NSEC).astype(np.float32)


def ci(x, lo=5, hi=95):
    return float(np.nanpercentile(x, lo)), float(np.nanpercentile(x, hi))


def quantile_regime(day):
    rv = pd.read_csv(OUT / day / "realized_vol.csv")
    s0 = rth_start(day)
    rv = rv[(rv.t >= s0) & (rv.t < s0 + NSEC * 1_000_000_000)]
    out, lrv = [], []
    for s in SYMS:
        r = rv[rv.symbol == s].sort_values("t")
        a = np.full(NSEC, np.nan)
        a[((r.t.to_numpy() - s0) // 1_000_000_000).astype(int)] = r.rv.to_numpy()
        assert not np.isnan(a).any(), f"{day} {s}: missing rv seconds"
        out.append(a >= np.quantile(a, 0.75))
        lrv.append(np.log(np.maximum(a, np.min(a[a > 0]))))
    return out, lrv


# ---------- HMM (Advanced ML: HMM_Market_Regime_Example, Lecture 2B) ----------
def forward_filter(model, X):
    """Filtered P(state_t | x_1..x_t): no look-ahead (hmmlearn's predict_proba is smoothed)."""
    from scipy.stats import multivariate_normal
    K = model.n_components
    ll = np.column_stack([multivariate_normal(model.means_[k], model.covars_[k]).logpdf(X) for k in range(K)])
    logA = np.log(model.transmat_)
    a = np.log(model.startprob_) + ll[0]
    a -= np.logaddexp.reduce(a)
    out = np.empty_like(ll)
    out[0] = a
    for i in range(1, len(X)):
        a = np.logaddexp.reduce(a[:, None] + logA, axis=0) + ll[i]
        a -= np.logaddexp.reduce(a)
        out[i] = a
    return np.exp(out)


def fit_hmm(feats):
    from hmmlearn.hmm import GaussianHMM
    tr = [np.column_stack(feats[d][s]) for d in TRAIN for s in range(3)]
    Xtr = np.vstack(tr)
    mu, sdv = Xtr.mean(0), Xtr.std(0)
    Xz = (Xtr - mu) / sdv
    lengths = [len(x) for x in tr]
    best, bic = {}, {}
    for K in (2, 3):
        cands = []
        for seed in range(5):
            m = GaussianHMM(n_components=K, covariance_type="full", n_iter=200, tol=1e-3, random_state=seed)
            m.fit(Xz, lengths)
            cands.append((m.score(Xz, lengths), m))
        ll, best[K] = max(cands, key=lambda c: c[0])
        npar = (K - 1) + K * (K - 1) + K * 2 + K * 3  # start, transitions, means, full 2x2 covariances
        bic[K] = -2 * ll + npar * np.log(len(Xz))
    K = min(bic, key=bic.get)
    m = best[K]
    high = int(np.argmax(m.means_[:, 0]))
    return m, mu, sdv, K, bic, high


# ---------- main ----------
def main():
    RES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    Wb = boot_weights(rng, NBOOT)
    shifts = rng.integers(600, NSEC - 600, NNULL)
    curves, effects, pairrows, feats, act = [], [], [], {}, []
    for day in DAYS:
        qmask, lrv = quantile_regime(day)
        for clock in CLOCKS:
            log(f"{day} {clock}: counting")
            H, S, M = counts(day, clock)
            if clock == "ts_recv":
                feats[day] = [(lrv[s], np.log1p(M[s])) for s in range(3)]
            X = design(H, S)
            del H, S
            # point estimates + curves
            C, Vv = two_regimes(X, qmask)
            e = effect(C, Vv)
            for reg, st in (("calm", C), ("volatile", Vv)):
                hp = None
                for j, (a, b) in enumerate(PAIRS):
                    pairrows.append({"day": day, "clock": clock, "regime": reg, "leader": a, "follower": b,
                                     "n_elig": st["n_elig"][0, j], "n_match": st["n_match"][0, j],
                                     "geo_us": st["geo"][0, j], "rmst_us": st["rmst"][0, j],
                                     "F_1ms": st["F"][0, j, K1MS]})
                    if (a, b) in [("XNAS", "ARCX"), ("XNAS", "XNYS"), ("BATS", "EDGX"), ("XNAS", "IEXG")]:
                        for ti, tau in enumerate(TAU):
                            curves.append({"day": day, "clock": clock, "regime": reg, "pair": f"{a}>{b}",
                                           "tau_us": tau, "F": st["F"][0, j, ti]})
                hist, _ = agg([np.ones((1, NSEC), np.float32) * (qmask[s] if reg == "volatile" else ~qmask[s])
                               for s in range(3)], X)
                pooled = np.cumsum(hist[0].sum(0)[:NB - 1]) / hist[0].sum()
                for ti, tau in enumerate(TAU):
                    curves.append({"day": day, "clock": clock, "regime": reg, "pair": "all pairs",
                                   "tau_us": tau, "F": pooled[ti]})
            # bootstrap
            Cb, Vb = two_regimes(X, qmask, Wb)
            eb = effect(Cb, Vb)
            # placebo: shifted labels
            Wn = [np.stack([np.roll(qmask[s], k) for k in shifts]).astype(np.float32) for s in range(3)]
            Cn = stats(*agg([1 - w for w in Wn], X))
            Vn = stats(*agg(Wn, X))
            en = effect(Cn, Vn)
            p_geo = (1 + np.sum(en["geo_ratio"] >= e["geo_ratio"][0])) / (NNULL + 1)
            p_rmst = (1 + np.sum(en["rmst_ratio"] >= e["rmst_ratio"][0])) / (NNULL + 1)
            # traffic control: deciles of quote-move count
            dec = [pd.qcut(pd.Series(M[s]).rank(method="first"), 10, labels=False).to_numpy() for s in range(3)]
            num, den = np.zeros(NP), np.zeros(NP)
            for d in range(10):
                Wc =[np.ones((1, NSEC), np.float32) * ((dec[s] == d) & ~qmask[s]) for s in range(3)]
                Wt = [np.ones((1, NSEC), np.float32) * ((dec[s] == d) & qmask[s]) for s in range(3)]
                Cd, Vd = stats(*agg(Wc, X)), stats(*agg(Wt, X))
                ok = (Cd["n_match"][0] >= MIN_N) & (Vd["n_match"][0] >= MIN_N)
                w = np.minimum(Cd["n_match"][0], Vd["n_match"][0]) * ok
                with np.errstate(divide="ignore", invalid="ignore"):
                    lg = np.where(ok, np.log(Vd["geo"][0] / Cd["geo"][0]), 0.0)
                num += w * lg
                den += w
            with np.errstate(divide="ignore", invalid="ignore"):
                matched_lg = np.where(den > 0, num / den, np.nan)
            act_ratio = float(np.exp(np.nanmean(matched_lg)))
            raw_lg = float(np.log(e["geo_ratio"][0]))
            survive = float(np.nanmean(matched_lg) / raw_lg) if raw_lg != 0 else float("nan")
            mv_calm = float(np.mean([M[s][~qmask[s]].mean() for s in range(3)]))
            mv_vol = float(np.mean([M[s][qmask[s]].mean() for s in range(3)]))
            effects.append({
                "day": day, "clock": clock, "test": "top-quarter rv",
                "geo_ratio": e["geo_ratio"][0], "geo_lo90": ci(eb["geo_ratio"])[0], "geo_hi90": ci(eb["geo_ratio"])[1],
                "rmst_ratio": e["rmst_ratio"][0], "rmst_lo90": ci(eb["rmst_ratio"])[0],
                "rmst_hi90": ci(eb["rmst_ratio"])[1],
                "dF1ms": e["dF1ms"][0], "dF1ms_lo90": ci(eb["dF1ms"])[0], "dF1ms_hi90": ci(eb["dF1ms"])[1],
                "dmatch10ms": e["dmatch"][0], "pairs_slower": int(e["pairs_slower"][0]), "pairs": int(e["pairs"][0]),
                "null_p_geo": p_geo, "null_p_rmst": p_rmst,
                "null_geo_p95": float(np.percentile(en["geo_ratio"], 95)),
                "activity_matched_geo_ratio": act_ratio, "share_surviving_activity_control": survive,
                "moves_per_sec_calm": mv_calm, "moves_per_sec_volatile": mv_vol})
            log(f"{day} {clock}: geo {e['geo_ratio'][0]:.3f} CI {ci(eb['geo_ratio'])} p {p_geo:.4f} "
                f"rmst {e['rmst_ratio'][0]:.3f} dF1ms {e['dF1ms'][0]:+.4f} act {act_ratio:.3f} surv {survive:.2f}")
            del X, Wn
    # ---------- HMM, fitted on TRAIN, filtered on TEST ----------
    log("fitting HMM")
    m, mu, sdv, K, bic, high = fit_hmm(feats)
    hmm_masks, phigh, agree = {}, {}, {}
    for day in DAYS:
        qmask, _ = quantile_regime(day)
        ms, ph = [], []
        for s in range(3):
            Xz = (np.column_stack(feats[day][s]) - mu) / sdv
            P = forward_filter(m, Xz)
            ms.append(P.argmax(1) == high)
            ph.append(P[:, high])
        hmm_masks[day], phigh[day] = ms, ph
        agree[day] = {"share_high": float(np.mean([x.mean() for x in ms])),
                      "agreement_with_top_quarter": float(np.mean([(ms[s] == qmask[s]).mean() for s in range(3)]))}
    for day in DAYS:
        for clock in CLOCKS:
            H, S, M = counts(day, clock)
            X = design(H, S)
            del H, S
            C, Vv = two_regimes(X, hmm_masks[day])
            e = effect(C, Vv)
            Cb, Vb = two_regimes(X, hmm_masks[day], Wb)
            eb = effect(Cb, Vb)
            effects.append({
                "day": day, "clock": clock, "test": "HMM high state (" + ("held-out" if day == TEST else "in-sample") + ")",
                "geo_ratio": e["geo_ratio"][0], "geo_lo90": ci(eb["geo_ratio"])[0], "geo_hi90": ci(eb["geo_ratio"])[1],
                "rmst_ratio": e["rmst_ratio"][0], "rmst_lo90": ci(eb["rmst_ratio"])[0],
                "rmst_hi90": ci(eb["rmst_ratio"])[1],
                "dF1ms": e["dF1ms"][0], "dF1ms_lo90": ci(eb["dF1ms"])[0], "dF1ms_hi90": ci(eb["dF1ms"])[1],
                "dmatch10ms": e["dmatch"][0], "pairs_slower": int(e["pairs_slower"][0]), "pairs": int(e["pairs"][0])})
            log(f"HMM {day} {clock}: geo {e['geo_ratio'][0]:.3f} CI {ci(eb['geo_ratio'])} "
                f"slower {int(e['pairs_slower'][0])}/{int(e['pairs'][0])}")
            del X
    s0 = rth_start(TEST)
    pd.DataFrame({"t": s0 + np.arange(NSEC) * 1_000_000_000, "log_rv": feats[TEST][2][0],
                  "log1p_moves": feats[TEST][2][1], "p_high": phigh[TEST][2]}).to_csv(RES / "hmm_spy_test_day.csv",
                                                                                        index=False)
    json.dump({"K": K, "bic": {str(k): float(v) for k, v in bic.items()}, "high_state": high,
               "means_z": m.means_.round(3).tolist(), "transmat": m.transmat_.round(4).tolist(),
               "feature_mean": mu.tolist(), "feature_sd": sdv.tolist(), "train": TRAIN, "test": TEST,
               "per_day": agree}, open(RES / "hmm.json", "w"), indent=2)
    pd.DataFrame(curves).to_csv(RES / "catchup_curves.csv", index=False)
    pd.DataFrame(pairrows).to_csv(RES / "pairs_top_quarter.csv", index=False)
    ef = pd.DataFrame(effects)
    ef.to_csv(RES / "effects.csv", index=False)
    summary(ef, K, bic, agree)
    log("done")


def summary(ef, K, bic, agree):
    q = ef[ef.test == "top-quarter rv"]
    h = ef[ef.test.str.contains("held-out")]
    b2 = (q.geo_lo90 > 1).sum()
    b3 = (q.null_p_geo < 0.05 / 6).sum()
    b4 = (q.share_surviving_activity_control >= 0.5).sum()
    b5 = ((h.pairs_slower >= 25) & ((h.geo_lo90 > 1) | (h.geo_hi90 < 1))).sum()
    lines = [
        "# Stress tests for Finding 2 (generated by checks/stress_tests.py)", "",
        "Bars were written in the script docstring before the first run.", "",
        f"- B2 bootstrap interval above 1: {b2}/6 day-clocks -> {'PASS' if b2 == 6 else 'FAIL'}",
        f"- B3 placebo p < 0.05/6: {b3}/6 -> {'PASS' if b3 == 6 else 'FAIL'}",
        f"- B4 at least half survives the traffic control: {b4}/6 -> {'PASS' if b4 >= 5 else 'FAIL'}",
        f"- B5 HMM high state on held-out {TEST}: {b5}/2 clocks -> {'PASS' if b5 == 2 else 'FAIL'}"
        f" (K={K}, BIC {', '.join(f'K={k}: {v:,.0f}' for k, v in bic.items())})", "",
        "## Effects", "", ef.round(4).to_string(index=False), "",
        "## HMM per day", "", json.dumps(agree, indent=2)]
    (RES / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:9]))


if __name__ == "__main__":
    main()
