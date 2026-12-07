"""Deck version of Marilyn's event-study forest plot (results/events/fig_events.png), same numbers.

Left: big-move windows vs the rest of the event day; right: event day vs its control day a week earlier.
Per event, the mean log ratio over its regular-hours event/reaction days, as in event_batch.plot_forest.
Run: py -3.12 slides/event_figs.py  -> slides/fig_events_deck.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "results" / "events"
INK, VOL, TEAL = "#1B2A41", "#E2703A", "#2F8F83"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "text.color": INK, "figure.facecolor": "#FFFDF8", "axes.facecolor": "#FFFDF8"})
LABEL = {"IBM_PRELIM_Q2": "IBM prelim Q2 (NYSE)", "WMT_Q2": "Walmart Q2", "DKS_Q2": "Dick's Q2 (NYSE)",
         "META_MUSE_LAUNCH": "META Muse launch", "META_MUSE_RALLY": "META Muse rally", "META_CONNECT": "META Connect",
         "META_Q3": "META Q3", "GOOGL_Q3": "Alphabet Q3", "INTC_Q3": "Intel Q3", "AMZN_Q3": "Amazon Q3",
         "AAPL_Q4": "Apple Q4", "NVDA_CEO_EXIT": "NVIDIA CEO exit", "NVDA_SELLOFF": "NVIDIA sell-off",
         "NVDA_CEO_RETURN": "NVIDIA CEO return"}


def pct(x):
    return (np.exp(x) - 1) * 100


def main():
    days = pd.read_csv(EV / "event_days.csv")
    shock = days[(days.session == "rth") & days.role.isin(["event", "reaction"])]
    evc = pd.read_csv(EV / "event_vs_control.csv")
    evc = evc[evc.role.isin(["event", "reaction"])]
    big = {c: shock[shock.clock == c].assign(v=np.log(shock.big_vs_other_ratio)).groupby("event_id").v.mean().map(pct)
           for c in ["ts_event", "ts_recv"]}
    ctl = {c: evc[evc.clock == c].groupby("event_id").log_ratio.mean().map(pct) for c in ["ts_event", "ts_recv"]}
    events = big["ts_event"].sort_values().index.tolist()
    y = {e: i for i, e in enumerate(events)}
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.4), dpi=200, sharey=True)
    for ax, data, title in ((axes[0], big, "Big-move minutes vs the rest of the event day"),
                            (axes[1], ctl, "Whole event day vs a control day a week earlier")):
        ax.axvline(0, color=INK, lw=1)
        for c, mk, off, col, lab in (("ts_event", "o", -0.15, VOL, "exchange clock"),
                                     ("ts_recv", "D", 0.15, INK, "Databento clock")):
            s = data[c].reindex(events).dropna()
            kw = dict(s=48, color=col) if mk == "o" else dict(s=40, facecolor="none", edgecolor=col, lw=1.4)
            ax.scatter(s.values, [y[e] + off for e in s.index], marker=mk, zorder=3, label=lab, **kw)
        ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
        ax.set_xlabel("% slower in matched reactions, 6 core venues", fontsize=11)
        ax.grid(axis="x", color="#E6E0D4", lw=0.8)
        ax.tick_params(labelsize=11)
    axes[0].set_yticks(range(len(events)), [LABEL.get(e, e) for e in events])
    axes[0].legend(loc="lower right", fontsize=11, frameon=False)
    fig.tight_layout()
    out = ROOT / "slides" / "fig_events_deck.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
