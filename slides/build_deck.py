"""Build the p113 final presentation deck from the repo's own results.

Run:  python slides/race_event.py   (once; needs data/2026-10-15)
      python slides/build_deck.py
Out:  slides/p113_final_presentation.pptx (+ slides/fig_*.png)
Every number on a slide comes from results/RESULTS.md, results/rth_regimes.csv,
results/meta_muse/summary_2026-09-09_rth.md, outputs/2026-10-15/*.csv or slides/race_event.json.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "slides"
DAY = ROOT / "outputs" / "2026-10-15"
MM = ROOT / "results" / "meta_muse"
NAVY = RGBColor(0x14, 0x2B, 0x4C)
GREY = RGBColor(0x5F, 0x63, 0x68)
INK = RGBColor(0x22, 0x22, 0x22)
ORANGE = RGBColor(0xD9, 0x6C, 0x1E)
LIGHT = RGBColor(0xEE, 0xF2, 0xF7)
NAMES = {"XNAS": "Nasdaq", "ARCX": "NYSE Arca", "BATS": "Cboe BZX", "EDGX": "Cboe EDGX",
         "XNYS": "NYSE", "IEXG": "IEX"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})


# ---------- figures ----------
def fig_volatility():
    df = pd.read_csv(ROOT / "results" / "rth_regimes.csv")
    df = df[df["cut"] == "all regular hours"].copy()
    df["label"] = (df["day"].str[5:].str.replace("-", "/") + "\n" + df["clock"].map(
        {"ts_recv": "Databento clock", "ts_event": "exchange clock"}) + "\n"
        + df["pairs_slower_in_volatile"] + " pairs slower")
    df["pct"] = (df["volatile_us"] / df["calm_us"] - 1) * 100
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=200)
    x = np.arange(len(df))
    ax.bar(x - 0.2, df["calm_us"], 0.4, label="calm seconds", color="#4C72B0")
    ax.bar(x + 0.2, df["volatile_us"], 0.4, label="volatile seconds (top quarter)", color="#DD8452")
    for i, (_, r) in enumerate(df.iterrows()):
        ax.text(i + 0.2, r["volatile_us"] + 8, f"+{r['pct']:.0f}%", ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(df["label"], fontsize=9)
    ax.set_ylabel("median of 30 venue-pair medians (µs)")
    ax.set_ylim(0, df["volatile_us"].max() * 1.2)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    fig.tight_layout()
    p = OUT / "fig_volatility.png"
    fig.savefig(p)
    plt.close(fig)
    return p, df["pct"].min(), df["pct"].max()


def fig_race():
    info = json.loads((OUT / "race_event.json").read_text())
    q = pd.read_csv(OUT / "race_quotes.csv")
    side = info["side"]
    lead = q[(q.venue == info["leader"]) & (q.us >= 0)].iloc[0]
    target = round(float(lead[side]), 2)
    order = [info["leader"]] + [f["follower"] for f in info["followers"]]
    arrive = {info["leader"]: 0.0, **{f["follower"]: f["latency_us"] for f in info["followers"]}}
    x0, x1 = -150, 800
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=200)
    for row, v in enumerate(order):
        y = len(order) - 1 - row
        before = q[(q.venue == v) & (q.us < arrive[v] - 0.5)]  # arrival times are rounded to 0.1 µs
        old = round(float(before[side].iloc[-1]), 2) if len(before) else None
        ax.barh(y, arrive[v] - x0, left=x0, height=0.5, color="#C9CED6")
        ax.barh(y, x1 - arrive[v], left=arrive[v], height=0.5, color="#DD8452" if v != info["leader"] else "#142B4C")
        ax.plot(arrive[v], y, "o", color="black", ms=6, zorder=3)
        lab = "moves first" if v == info["leader"] else f"+{arrive[v]:.0f} µs"
        ax.text(arrive[v] + 12, y + 0.33, lab, fontsize=11, fontweight="bold", va="bottom")
        if old is not None and v != info["leader"]:
            ax.text(x0 + 8, y, f"ask ${old:.2f}", fontsize=8, va="center", color="#333")
        ax.text(x1 - 8, y, f"ask ${target:.2f}", fontsize=8, va="center", ha="right", color="white")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([NAMES[v] for v in reversed(order)], fontsize=11)
    ax.set_xlim(x0, x1)
    ax.set_ylim(-0.6, len(order) - 0.2)
    ax.axvline(0, color="#142B4C", lw=1, ls="--")
    ax.set_xlabel("microseconds after Nasdaq's best ask moved (exchange clock)")
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    p = OUT / "fig_race.png"
    fig.savefig(p)
    plt.close(fig)
    return p, info, target


def fig_network():
    """Venues as nodes; an edge joins two venues whose average two-way median reaction is under EDGE_US."""
    edge_us = 350
    m = pd.read_csv(DAY / "latency_matrix_ts_event.csv", index_col=0)
    order = ["XNAS", "ARCX", "XNYS", "IEXG", "EDGX", "BATS"]
    a = m.loc[order, order].to_numpy(float)
    d = (np.where(np.isnan(a), a.T, a) + np.where(np.isnan(a.T), a, a.T)) / 2
    n = len(order)
    ang = np.pi / 2 - np.arange(n) * 2 * np.pi / n
    xy = np.c_[np.cos(ang), np.sin(ang)]
    share = pd.read_csv(DAY / "leadership_share_ts_event.csv", index_col=0)["leadership_share"]
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=200)
    for i in range(n):
        for k in range(i + 1, n):
            if d[i, k] < edge_us:
                ax.plot(*xy[[i, k]].T, color="#4C72B0", lw=float(np.clip(3000 / d[i, k], 1.5, 16)),
                        alpha=0.6, zorder=1, solid_capstyle="round")
                adjacent = abs(i - k) in (1, n - 1)
                f = 0.5 if adjacent else 0.3  # long diagonals cross at the centre: label nearer the end
                pos = xy[i] * (1 - f) + xy[k] * f
                ax.text(*pos, f"{d[i, k]:.0f} µs", fontsize=9, color="#1f3b63", ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9), zorder=2)
    for i, name in enumerate(order):
        ax.scatter(*xy[i], s=5000 * share[name], color="#DD8452", edgecolor="#142B4C", lw=1.5, zorder=3)
        ax.text(*(xy[i] * 1.5), f"{NAMES[name]}\nmoves first {share[name]:.2f}", ha="center", va="center",
                fontsize=10, fontweight="bold", color="#142B4C", zorder=4)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-1.75, 1.75)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    p = OUT / "fig_network.png"
    fig.savefig(p)
    plt.close(fig)
    return p


# ---------- slide helpers ----------
def chrome(slide, n, speaker, title, sub=None):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.12))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(1.0))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size, p.font.bold, p.font.color.rgb = Pt(28), True, NAVY
    if sub:
        p2 = tf.add_paragraph()
        p2.text = sub
        p2.font.size, p2.font.color.rgb = Pt(14), GREY
    ft = slide.shapes.add_textbox(Inches(0.5), Inches(7.05), Inches(12.3), Inches(0.35)).text_frame
    p = ft.paragraphs[0]
    p.text = f"p113 · Exchange Latency and Market Reaction · Databento    |    {speaker}    |    {n}"
    p.font.size, p.font.color.rgb = Pt(10), GREY


def bullets(slide, items, left, top, width, height, size=17):
    tf = slide.shapes.add_textbox(left, top, width, height).text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        head = it.startswith("**")
        p.text = it.strip("*") if head else "• " + it
        p.font.size = Pt(size + (1 if head else 0))
        p.font.bold = head
        p.font.color.rgb = NAVY if head else INK
        p.space_after = Pt(6 if head else 8)
        if head and i:
            p.space_before = Pt(8)


def callout(slide, left, top, big, small, w=Inches(3.8)):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, w, Inches(1.7))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.fill.background()
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text, p.alignment = big, PP_ALIGN.CENTER
    p.font.size, p.font.bold, p.font.color.rgb = Pt(36), True, ORANGE
    q = tf.add_paragraph()
    q.text, q.alignment = small, PP_ALIGN.CENTER
    q.font.size, q.font.color.rgb = Pt(14), NAVY


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def main():
    vol_png, vmin, vmax = fig_volatility()
    race_png, race, target = fig_race()
    net_png = fig_network()
    lat = {f["follower"]: f["latency_us"] for f in race["followers"]}
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    pic = lambda s, p, l, t, w=None, h=None: s.shapes.add_picture(str(p), l, t, width=w, height=h)

    # 1 title
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    tf = s.shapes.add_textbox(Inches(0.9), Inches(1.9), Inches(11.5), Inches(4)).text_frame
    tf.word_wrap = True
    lines = [("How fast does a price move travel across US stock exchanges?", 38, True, RGBColor(255, 255, 255)),
             ("p113 Exchange Latency and Market Reaction Study · sponsored by Databento", 20, False, RGBColor(0xF2, 0xB0, 0x7B)),
             ("Samuel Marriott · Marilyn Risinger · Macdonald Makgolo", 20, False, RGBColor(255, 255, 255)),
             ("QAM Capstone, Fordham Gabelli · Prof. Michael Robbins · Sponsor: Eric Duncan, Databento", 14, False,
              RGBColor(0xC8, 0xD0, 0xDC))]
    for i, (t, sz, b, c) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text, p.font.size, p.font.bold, p.font.color.rgb = t, Pt(sz), b, c
        p.space_before = Pt(0 if i == 0 else 14)
    notes(s, "SAM (0:45). Good afternoon. We are p113, sponsored by Databento. Our question: when a stock's price "
             "changes on one exchange, how long until the other exchanges show it, and does that get worse when the "
             f"market is busy. Short answer: a few hundred microseconds, and {vmin:.0f} to {vmax:.0f} percent slower "
             "in volatile seconds.")

    # 2 question
    s = prs.slides.add_slide(blank)
    chrome(s, 2, "Sam", "The question, and why Databento cares")
    bullets(s, [
        "**The question",
        "A US stock is quoted on more than a dozen exchanges at once. When one exchange's best price moves, how long until the others follow?",
        "Does that delay change when the market is volatile?",
        "**Why it matters",
        "Databento sells timestamped data from every venue. Its clients need to know which feed moves first and how stale each one is.",
        "A measured, checkable venue-timing picture is public material showing what the data can do.",
        "**Where we started",
        "Nothing was handed to us: no code, no data, no prior results. Kickoff with Eric Duncan on 10/5.",
    ], Inches(0.6), Inches(1.4), Inches(12.1), Inches(5.5))
    notes(s, "SAM (1:15). Databento records every US exchange's feed with precise timestamps. At our 10/5 kickoff "
             "Eric asked us to measure how fast information moves between venues and whether that changes in "
             "volatile periods. We started from zero: we built the data pull, the method and the tests ourselves. "
             "Macdonald will walk through the data and method.")

    # 3 data + method
    s = prs.slides.add_slide(blank)
    chrome(s, 3, "Macdonald", "Data and method")
    bullets(s, [
        "**Data: Databento MBP-1, every top-of-book quote change, per venue",
        "AAPL, SPY, MSFT on Nasdaq, NYSE, NYSE Arca, Cboe BZX, Cboe EDGX and IEX.",
        "Three days chosen by SPY's daily range: widest (8/4, 1.98%), middle (10/15, 1.14%), narrowest (10/13, 0.37%).",
        "**Reaction latency",
        "A leader venue's best bid or ask moves to a new price; we time how long until each follower's quote reaches that price.",
        "Follower already at that price: dropped. No match within 10 ms: censored.",
        "**Two clocks, reported side by side",
        "Databento clock (ts_recv): when Databento received the message, so it includes the network path.",
        "Exchange clock (ts_event): each exchange's own timestamp, so it compares different exchanges' clocks.",
    ], Inches(0.6), Inches(1.4), Inches(12.1), Inches(5.6), size=16)
    notes(s, "MACDONALD (1:45). We use top-of-book quotes for three of the most liquid symbols on six venues, on "
             "three days picked on purpose: the widest, a middle and the narrowest SPY day from August to October. "
             "The measure: a venue moves its best price, and we time how long until each other venue's quote gets "
             "to that price. If the follower was already there it doesn't count; if it doesn't get there in 10 "
             "milliseconds we call it censored. We report two clocks because neither is perfect: Databento's "
             "receive time includes the network path, the exchange timestamp compares different exchanges' clocks. "
             "Back to Sam for what one of these events looks like.")

    # 4 race
    s = prs.slides.add_slide(blank)
    chrome(s, 4, "Sam", "One real move: Nasdaq moves first, the others follow within 0.6 ms",
           f"AAPL, 10/15 at {race['ny_time'][11:23]} ET: Nasdaq's best ask drops one cent to ${target:.2f}. "
           "A typical event, chosen as the closest to that day's pair medians.")
    pic(s, race_png, Inches(0.5), Inches(1.6), w=Inches(12.3))
    notes(s, "SAM (1:30). This is one real event, and we chose it as the most typical one of the day, not the most "
             f"dramatic. At 12:53 Nasdaq's best ask for Apple drops one cent. NYSE Arca follows in {lat['ARCX']:.0f} "
             f"microseconds, the two Cboe venues in about {lat['BATS']:.0f} and {lat['EDGX']:.0f}, NYSE in "
             f"{lat['XNYS']:.0f}, and IEX last at {lat['IEXG']:.0f}. For scale, a blink is about 100,000 microseconds. "
             "Now we do this millions of times.")

    # 5 heatmap
    s = prs.slides.add_slide(blank)
    chrome(s, 5, "Sam", "Finding 1: most venue pairs react within a few hundred microseconds",
           "Median reaction latency by leader (row) and follower (column), 10/15, exchange clock, µs")
    pic(s, DAY / "heatmap_ts_event.png", Inches(0.4), Inches(1.5), h=Inches(5.45))
    bullets(s, [
        "Median pair across the three days: 222-337 µs (exchange clock), 355-473 µs (Databento clock).",
        "Cboe BZX and EDGX react to each other in 9-29 µs: two venues of the same operator.",
        "IEX stands apart: others take ~400-585 µs to reach its price (Databento clock), consistent with its 350 µs speed bump.",
        "Nasdaq moves first most often on the exchange clock: leadership share 0.68-0.71 each day.",
    ], Inches(7.5), Inches(1.6), Inches(5.4), Inches(5.3), size=15)
    notes(s, "SAM (2:00). Rows are the venue that moved first, columns the venue that reacts. Most cells are 200 to "
             "500 microseconds. Two patterns: the two Cboe exchanges, BZX and EDGX, react to each other in 16 and 43 "
             "microseconds here. And the IEX row is dark: when IEX moves first the others take about a millisecond "
             "to match, which fits IEX's 350-microsecond speed bump. On the exchange clock, Nasdaq is the venue "
             "that moves first most often: its leadership share is about 0.7 on every day.")

    # 6 volatility
    s = prs.slides.add_slide(blank)
    chrome(s, 6, "Sam", f"Finding 2: reaction is {vmin:.0f}-{vmax:.0f}% slower in volatile seconds",
           "Regular hours only. Volatile = the top quarter of seconds by trailing 5-minute realized volatility")
    pic(s, vol_png, Inches(0.4), Inches(1.5), w=Inches(8.5))
    bullets(s, [
        "Holds on every day and both clocks: 28-30 of 30 venue pairs are slower when volatile.",
        "Still holds with the first and last 5 minutes dropped (27-30 of 30).",
        "But a wider day is not a slower day: the widest day (8/4) had the lowest latency.",
        "So the effect is about the moment, not the day.",
    ], Inches(9.1), Inches(1.6), Inches(3.9), Inches(5.3), size=15)
    notes(s, "SAM (1:45). Within each day we split seconds into calm and volatile by trailing realized volatility. "
             f"On all three days and both clocks, latency is {vmin:.0f} to {vmax:.0f} percent higher in volatile "
             "seconds, and almost every one of the 30 pairs agrees. Dropping the open and close doesn't change it. "
             "The surprise: the widest day was the fastest day. What matters is the moment, not the day. "
             "Marilyn will show what happens on a real news day.")

    # 7 META
    s = prs.slides.add_slide(blank)
    chrome(s, 7, "Marilyn", "Event study: META around the Muse launch, across 14 venues",
           "9/9 regular hours · 1.76M quote updates · 20 big moves (10+ bps within 10 s)")
    pic(s, MM / "nbbo_time_share_2026-09-09_rth.png", Inches(0.4), Inches(1.5), w=Inches(7.5))
    bullets(s, [
        "Nasdaq quotes the best price ~70% of the session; Arca, BZX and EDGX follow.",
        "In the 20 biggest moves the major venues' shares all fall: the best quote thins exactly when prices jump.",
        "First to reach the new price in big moves: NYSE 35%, MIAX Pearl 30%, Cboe BZX 20%, Nasdaq 0%.",
        "Over the whole session, among the 7 tight-spread venues, Nasdaq moves first most often (share 0.64, exchange clock).",
        "Combined best bid/offer locked or crossed only 0.014% of the session.",
    ], Inches(8.1), Inches(1.6), Inches(4.9), Inches(5.3), size=14)
    notes(s, "MARILYN (3:00). We took one news day, META on 9/9 around the Muse launch, and widened to 14 "
             "venues in Databento's feed. This chart is how much of the time each venue is quoting the best price. "
             "Nasdaq is there about 70 percent of the session. During the 20 biggest moves, in orange, the big "
             "venues' shares fall: liquidity thins exactly when prices jump. The surprise is who gets to the new "
             "price first in a big move: NYSE 35 percent of the time, MIAX Pearl 30, BZX 20, and Nasdaq never, "
             "even though Nasdaq leads small moves all day. Day-to-day quoting and big-move price discovery are "
             "different things. This is a template for a news-day venue race Databento could publish.")

    # 8 checks + limits
    s = prs.slides.add_slide(blank)
    chrome(s, 8, "Macdonald", "How we know the numbers are right, and what they can't say yet")
    bullets(s, [
        "**Checks",
        "57 automated tests pass, including recovery of known lags planted in synthetic quote streams.",
        "A separate script recomputed 6 symbol-pair cases straight from the raw files: identical counts and medians.",
        "An early precision bug (midpoint rounding, lead-lag scaling) was found, fixed, and is now covered by tests.",
        "Locked or crossed quotes: 0.000% of regular-hours rows (AAPL and SPY, 4 venues).",
        "**Limits",
        "Three days and three symbols: descriptive numbers, no confidence intervals yet.",
        "Only 24-29% of cases match within 10 ms; the rest are censored, so the medians describe matched cases.",
        "'Moved first' is not 'caused'. Volume may rise with volatility, and our split doesn't separate the two.",
    ], Inches(0.6), Inches(1.4), Inches(12.1), Inches(5.6), size=16)
    notes(s, "MACDONALD (1:45). Before trusting any of this we tested it. We plant known delays in synthetic data "
             "and the code recovers them; 57 tests pass. A second script, written separately, recomputed six cases "
             "from the raw files and matched exactly. Early on a precision bug gave absurd ratios; we caught it and "
             "the tests keep it fixed. The limits, plainly: three days is a sample, not a law; most cases don't "
             "match within 10 milliseconds; and moving first is not causing. Those limits are the plan for next "
             "semester. Sam will show the graph view.")

    # 9 network
    s = prs.slides.add_slide(blank)
    chrome(s, 9, "Sam", "A first graph view: the venue network",
           "10/15, exchange clock. A line joins two venues whose average two-way reaction is under 350 µs "
           "(thicker = faster); dot size = leadership share")
    pic(s, net_png, Inches(0.5), Inches(1.4), h=Inches(5.6))
    bullets(s, [
        "The two Cboe venues are one tight pair: 30 µs.",
        "Nasdaq links fast to Arca and both Cboe venues, but not to NYSE: Nasdaq-NYSE averages 477 µs, the slowest pair outside IEX.",
        "IEX has no fast link at all: its speed bump cuts it out of the network.",
        "This is the graph view Professor Robbins asked for. Next: directed edges, and whether the network rewires in volatile seconds.",
    ], Inches(7.4), Inches(1.7), Inches(5.6), Inches(5.0), size=15)
    notes(s, "SAM (1:30). Professor Robbins asked us to think about graph theory, so here is a first pass. Each "
             "venue is a node; a line joins two venues that react to each other in under 350 microseconds on "
             "average, thicker means faster, and bigger dots move first more often. Three things: the two Cboe "
             "venues are one tight pair at 30 microseconds; Nasdaq links fast to Arca and both Cboe venues but not to NYSE, and that "
             "Nasdaq-NYSE pair is surprisingly slow; and IEX has no fast links at all because of its speed bump. "
             "Next we make the edges directed and ask whether the network rewires when volatility rises. "
             "Marilyn, next semester.")

    # 10 next semester
    s = prs.slides.add_slide(blank)
    chrome(s, 10, "Marilyn", "Next semester: three directions")
    bullets(s, [
        "**1. Scale up with confidence intervals",
        "60+ trading days, 10+ symbols, bootstrap intervals on every headline number, a horizon longer than 10 ms.",
        "**2. Market-by-order data, as Databento suggested",
        "Order-level data shows why a quote moved (new order, cancel or trade), not just when.",
        "**3. The venue graph over time",
        "Directed lead-lag networks for calm vs volatile periods; test whether the graph predicts the next leader on held-out days.",
        "**Handoff",
        "Public repo smar-01/qam-p113-latency: cost-guarded data pull, analysis, 57 tests, results and this deck's code.",
    ], Inches(0.6), Inches(1.4), Inches(12.1), Inches(5.6), size=16)
    notes(s, "MARILYN (1:15). Three directions. First, scale: many more days and symbols with confidence intervals, "
             "and a longer horizon so fewer cases are censored. Second, market-by-order data, which Eric suggested, "
             "to see why a quote moved. Third, the venue graph over time, and whether it predicts who leads next. "
             "Everything is in a public repo with tests, so the next team starts on the science, not the setup.")

    # 11 summary
    s = prs.slides.add_slide(blank)
    chrome(s, 11, "Sam", "Summary")
    callout(s, Inches(0.6), Inches(1.5), "~300 µs", "median venue-to-venue reaction")
    callout(s, Inches(4.75), Inches(1.5), f"+{vmin:.0f}-{vmax:.0f}%", "slower in volatile seconds")
    callout(s, Inches(8.9), Inches(1.5), "57 tests", "plus an independent recomputation")
    bullets(s, [
        "Venue reaction on Databento data is measurable in microseconds, and the venues' structure shows up clearly: "
        "IEX's speed bump, Cboe's twin venues, Nasdaq's lead in everyday moves.",
        "With one more semester: confidence intervals, order-level evidence and the venue graph over time.",
        "**Thank you to Eric Duncan and Databento, and to Professor Robbins. Questions?",
    ], Inches(0.6), Inches(3.6), Inches(12.1), Inches(3.3), size=18)
    notes(s, "SAM (0:45). Three numbers: about 300 microseconds, 12 to 22 percent slower when volatile, and checks "
             "we trust. Thank Eric and Databento for the data, and Professor Robbins. Questions.")

    # 12 backup
    s = prs.slides.add_slide(blank)
    chrome(s, 12, "Backup", "Backup: hard questions")
    bullets(s, [
        "**Is three days enough?  No. That is why next semester starts with many more days and bootstrap intervals.",
        "**Does 'moved first' mean caused?  No. It is ordering, not causation; a follower may react to its own order flow.",
        "**Why are 70-76% of cases censored at 10 ms?  Many followers never reach the exact price; a longer horizon is the first test.",
        "**Why do the two clocks disagree?  Databento's clock adds each feed's network path; exchange clocks are not perfectly synchronized.",
        "**Is it volatility or volume?  Our split can't separate them yet; volume-matched seconds are the next check.",
        "**Why fund another semester?  The pipeline exists and is tested; new students start on the science, not the setup.",
    ], Inches(0.6), Inches(1.4), Inches(12.1), Inches(5.6), size=15)
    notes(s, "Not presented. For Q&A.")

    out = OUT / "p113_final_presentation.pptx"
    prs.save(out)
    print(out, f"volatility {vmin:.1f}-{vmax:.1f}%")


if __name__ == "__main__":
    main()
