"""Figures for the stress-test and network-regime slides.

Run after checks/stress_tests.py and checks/network_regimes.py:
    py -3.12 slides/stress_figs.py
Out: slides/fig_catchup.png, fig_forest.png, fig_hmm.png, fig_network_regimes.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "stress"
OUT = ROOT / "slides"
INK, CALM, VOL, TEAL = "#1B2A41", "#3B6EA8", "#E2703A", "#2F8F83"
NAMES = {"XNAS": "Nasdaq", "ARCX": "NYSE Arca", "BATS": "Cboe BZX", "EDGX": "Cboe EDGX", "XNYS": "NYSE", "IEXG": "IEX"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "text.color": INK, "figure.facecolor": "#FFFDF8", "axes.facecolor": "#FFFDF8"})
DAYS = ["2026-08-04", "2026-10-13", "2026-10-15"]


def catchup(day="2026-10-15", clock="ts_event"):
    c = pd.read_csv(RES / "catchup_curves.csv")
    c = c[(c.day == day) & (c.clock == clock)]
    pairs = ["all pairs", "BATS>EDGX", "XNAS>ARCX", "XNAS>XNYS", "XNAS>IEXG"]
    fig, axes = plt.subplots(1, 5, figsize=(16, 4.4), dpi=200, sharey=True)
    for ax, p in zip(axes, pairs):
        for reg, col in (("calm", CALM), ("volatile", VOL)):
            d = c[(c.pair == p) & (c.regime == reg)]
            ax.plot(d.tau_us, d.F * 100, color=col, lw=3, label=f"{reg} seconds")
        ax.set_xscale("log")
        ax.set_xticks([10, 100, 1000, 10000])
        ax.set_xticklabels(["10 µs", "100 µs", "1 ms", "10 ms"], fontsize=10)
        a, b = (p.split(">") + [None])[:2]
        ax.set_title("all 30 pairs" if p == "all pairs" else f"{NAMES[a]} → {NAMES[b]}", fontsize=13,
                     fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("% of leader moves matched", fontsize=12)
    axes[0].legend(frameon=False, fontsize=10, loc="upper left")
    fig.tight_layout()
    p = OUT / "fig_catchup.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def forest(clock="ts_event"):
    """Exchange clock only on the slide; the Databento clock agrees (results/stress/effects.csv)."""
    e = pd.read_csv(RES / "effects.csv")
    e = e[e.clock == clock]
    q = e[e.test == "top-quarter rv"]
    h = e[e.test.str.contains("held-out")]
    rows = [(f"{r.day[5:].replace('-', '/')}", r, VOL) for _, r in q.iterrows()]
    rows += [(f"{r.day[5:].replace('-', '/')}, HMM state,\nmodel never saw this day", r, TEAL) for _, r in h.iterrows()]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), dpi=200, sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, (col, lo, hi, title) in zip(axes, [("geo_ratio", "geo_lo90", "geo_hi90", "matched cases only"),
                                              ("rmst_ratio", "rmst_lo90", "rmst_hi90",
                                               "average wait, misses counted")]):
        for yi, (lab, r, c) in zip(y, rows):
            v = (r[col] - 1) * 100
            ax.plot([(r[lo] - 1) * 100, (r[hi] - 1) * 100], [yi, yi], color=c, lw=5, solid_capstyle="round")
            ax.plot(v, yi, "o", color=c, ms=12, mec=INK)
            ax.text(max((r[hi] - 1) * 100, v) + 0.8, yi, f"{v:+.0f}%", va="center", fontsize=13, fontweight="bold")
            if col == "geo_ratio" and not pd.isna(r.get("activity_matched_geo_ratio", np.nan)):
                a = (r["activity_matched_geo_ratio"] - 1) * 100
                ax.plot(a, yi, "D", color="#FFFDF8", mec=INK, ms=11, mew=2, zorder=4)
        ax.axvline(0, color=INK, lw=1)
        ax.set_title(f"volatile vs calm: {title}", fontsize=14, fontweight="bold")
        ax.set_xlabel("% change, with 90% block-bootstrap interval", fontsize=12)
    axes[0].plot([], [], "D", color="#FFFDF8", mec=INK, ms=10, mew=2, label="same quote traffic (within deciles)")
    axes[0].legend(frameon=False, fontsize=11, loc=(0.0, 0.14))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for lab, _, _ in rows], fontsize=12)
    fig.tight_layout()
    p = OUT / "fig_forest.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def hmm_panel():
    d = pd.read_csv(RES / "hmm_spy_test_day.csv")
    t = pd.to_datetime(d.t, utc=True).dt.tz_convert("America/New_York")
    fig, ax = plt.subplots(figsize=(10, 4.4), dpi=200)
    ax.fill_between(t, 0, d.p_high, color=TEAL, alpha=0.35, lw=0, label="P(high state), filtered, no look-ahead")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("P(high state)", color=TEAL, fontsize=12)
    ax2 = ax.twinx()
    ax2.plot(t, np.exp(d.log_rv), color=INK, lw=1.2, label="SPY trailing 5-min realized vol")
    ax2.set_ylabel("realized vol", fontsize=12)
    ax2.spines["top"].set_visible(False)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=t.dt.tz))
    ax.set_title("SPY on 10/15, a day the model never saw", fontsize=13, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=10, loc="upper center")
    fig.tight_layout()
    p = OUT / "fig_hmm.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def network_regimes(day="2026-10-15", clock="ts_event", edge_us=350):
    e = pd.read_csv(ROOT / "results" / "network_regimes_edges.csv")
    e = e[(e.day == day) & (e.clock == clock)]
    ld = pd.read_csv(ROOT / "results" / "network_regimes_leaders.csv")
    ld = ld[(ld.day == day) & (ld.clock == clock)]
    order = ["XNAS", "ARCX", "XNYS", "IEXG", "EDGX", "BATS"]
    n = len(order)
    ang = np.pi / 2 - np.arange(n) * 2 * np.pi / n
    xy = np.c_[np.cos(ang), np.sin(ang)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), dpi=200)
    out = {}
    for ax, reg in zip(axes, ["calm", "volatile"]):
        m = e[e.regime == reg].pivot(index="leader", columns="follower", values="median_us").reindex(
            index=order, columns=order).to_numpy(float)
        d = np.nanmean(np.stack([m, m.T]), 0)
        out[reg] = d
        share = ld[ld.regime == reg].set_index("venue").leadership_share
        for i in range(n):
            for k in range(i + 1, n):
                if d[i, k] < edge_us:
                    ax.plot(*xy[[i, k]].T, color=CALM if reg == "calm" else VOL,
                            lw=float(np.clip(3000 / d[i, k], 1.5, 16)), alpha=0.6, zorder=1, solid_capstyle="round")
                    f = 0.5 if abs(i - k) in (1, n - 1) else 0.3
                    pos = xy[i] * (1 - f) + xy[k] * f
                    ax.text(*pos, f"{d[i, k]:.0f}", fontsize=10, ha="center", va="center",
                            bbox=dict(boxstyle="round,pad=0.2", fc="#FFFDF8", ec="none", alpha=0.9), zorder=2)
        for i, name in enumerate(order):
            ax.scatter(*xy[i], s=5000 * share.get(name, 0.5), color="#F2B07B", edgecolor=INK, lw=1.5, zorder=3)
            ax.text(*(xy[i] * 1.5), f"{NAMES[name]}\nleads {share.get(name, np.nan):.2f}", ha="center",
                    va="center", fontsize=11, fontweight="bold", zorder=4)
        ax.text(0, 2.05, f"{reg} seconds: {int(np.sum(np.triu(d < edge_us, 1)))} links under {edge_us} µs",
                ha="center", va="center", fontsize=15, fontweight="bold")
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(-1.75, 2.2)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    p = OUT / "fig_network_regimes.png"
    fig.savefig(p)
    plt.close(fig)
    return p, out


def multiday(clock="ts_event"):
    """Per-day dots (left) and the day-bootstrap bars M1-M4 (right), from checks/multiday.py's outputs."""
    md = ROOT / "results" / "more_days"
    d = pd.read_csv(md / "multiday_days.csv")
    d = d[d.clock == clock].sort_values("day").reset_index(drop=True)
    b = pd.read_csv(md / "multiday_bars.csv")
    b = b[(b.clock == clock) & b.bar.isin(["M1", "M2", "M3", "M4"])].set_index("bar")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 4.6), dpi=200, gridspec_kw={"width_ratios": [2.1, 1]})
    dates = pd.to_datetime(d.day)
    x = np.arange(len(d)) + 1.5 * np.r_[0, np.cumsum(dates.diff().dt.days.to_numpy()[1:] > 10)]  # gap after Aug 4
    ax.axhline(0, color=INK, lw=1)
    ax.scatter(x, (d.geo_ratio - 1) * 100, s=46, color=VOL, zorder=3, label="matched reactions, volatile vs calm")
    ax.scatter(x, (d.traffic_matched_ratio - 1) * 100, s=40, marker="D", facecolor="none", edgecolor=INK, lw=1.4,
               zorder=3, label="same comparison at equal quote traffic")
    for i in np.flatnonzero(~d.new_day.to_numpy()):
        ax.axvspan(x[i] - 0.45, x[i] + 0.45, color="#E9E1D0", zorder=0)
    months = d.day.str[5:7].to_numpy()
    ticks = [i for i in range(len(d)) if i == 0 or months[i] != months[i - 1]]
    ax.set_xticks(x[ticks])
    ax.set_xticklabels([f"{pd.Timestamp(d.day[i]):%b} {pd.Timestamp(d.day[i]).day}" for i in ticks], fontsize=11)
    ax.set_xlim(x[0] - 0.8, x[-1] + 0.8)
    ax.set_ylabel("% slower in volatile seconds", fontsize=12)
    ax.set_title(f"Each trading day ({len(d)} days; shaded = the 3 original days)", fontsize=13, fontweight="bold",
                 loc="left")
    ax.grid(axis="y", alpha=0.3)
    lo = min(-2.0, float((d.traffic_matched_ratio.min() - 1) * 100) - 1.5)
    hi = float((d.geo_ratio.max() - 1) * 100)
    ax.set_ylim(lo, hi + (hi - lo) * 0.28)  # headroom for the legend
    ax.legend(frameon=False, fontsize=10.5, loc="upper left", ncol=2)
    labels = {"M1": "matched reactions", "M2": "at equal traffic", "M3": "average wait,\nmisses counted",
              "M4": "HMM state, model\nfrozen on 2 days"}
    for k, bar in enumerate(["M1", "M2", "M3", "M4"]):
        r = b.loc[bar]
        y = 3 - k
        ok = bool(r["pass"])
        col = TEAL if ok else "#9A9285"
        bx.plot([r.lo, r.hi], [y, y], color=col, lw=4, solid_capstyle="round")
        bx.scatter([r.pct], [y], s=80, color=col, zorder=3)
        word = ("finding" if ok else "no change") if bar == "M3" else ("PASS" if ok else "FAIL")
        bx.text(1.02, y, word, transform=bx.get_yaxis_transform(), va="center", fontsize=12, fontweight="bold",
                color=col)
    bx.axvline(0, color=INK, lw=1)
    bx.set_yticks([3, 2, 1, 0])
    bx.set_yticklabels([labels[k] for k in ["M1", "M2", "M3", "M4"]], fontsize=11)
    bx.set_ylim(-0.6, 3.6)
    bx.set_xlabel("% change, new days, 90% day-bootstrap interval", fontsize=11)
    bx.set_title(f"Bars set before the run ({int(b.n_days.iloc[0])} new days)", fontsize=13, fontweight="bold",
                 loc="left")
    bx.grid(axis="x", alpha=0.3)
    fig.tight_layout(rect=[0, 0, 0.965, 1])  # room for the PASS/FAIL words right of the axes
    p = OUT / "fig_multiday.png"
    fig.savefig(p)
    plt.close(fig)
    return p


if __name__ == "__main__":
    for f in (catchup, forest, hmm_panel):
        print(f())
    if (ROOT / "results" / "network_regimes_edges.csv").exists():
        print(network_regimes()[0])
    if (ROOT / "results" / "more_days" / "multiday_bars.csv").exists():
        print(multiday())
