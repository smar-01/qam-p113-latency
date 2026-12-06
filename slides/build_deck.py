"""Build the p113 final presentation deck from the repo's own results.

Run:  py -3.12 slides/build_deck.py
Out:  slides/p113_final_presentation.pptx  (+ slides/fig_*.png)
Every number on a slide comes from results/RESULTS.md, results/rth_regimes.csv
or results/meta_muse/summary_2026-09-09_rth.md.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "slides"
NAVY = RGBColor(0x14, 0x2B, 0x4C)
GREY = RGBColor(0x55, 0x55, 0x55)
ACCENT = RGBColor(0xD9, 0x6C, 0x1E)


def fig_volatility():
    df = pd.read_csv(ROOT / "results" / "rth_regimes.csv")
    df = df[df["cut"] == "all regular hours"].copy()
    df["label"] = df["day"].str[5:] + "\n" + df["clock"]
    df["pct"] = (df["volatile_us"] / df["calm_us"] - 1) * 100
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=200)
    x = range(len(df))
    ax.bar([i - 0.2 for i in x], df["calm_us"], 0.4, label="calm seconds", color="#4C72B0")
    ax.bar([i + 0.2 for i in x], df["volatile_us"], 0.4, label="volatile seconds", color="#DD8452")
    for i, (_, r) in enumerate(df.iterrows()):
        ax.text(i + 0.2, r["volatile_us"] + 8, f"+{r['pct']:.0f}%\n{r['pairs_slower_in_volatile']} pairs",
                ha="center", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["label"], fontsize=9)
    ax.set_ylabel("median of 30 pair medians (µs)")
    ax.set_ylim(0, df["volatile_us"].max() * 1.25)
    ax.set_title("Regular hours: reaction latency in calm vs volatile seconds")
    ax.legend(loc="upper left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p = OUT / "fig_volatility.png"
    fig.savefig(p)
    plt.close(fig)
    return p, df["pct"].min(), df["pct"].max()


def add_title(slide, text, sub=None):
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.9))
    p = tb.text_frame.paragraphs[0]
    p.text = text
    p.font.size, p.font.bold, p.font.color.rgb = Pt(30), True, NAVY
    if sub:
        p2 = tb.text_frame.add_paragraph()
        p2.text = sub
        p2.font.size, p2.font.color.rgb = Pt(15), GREY


def add_bullets(slide, items, left, top, width, height, size=17):
    tf = slide.shapes.add_textbox(left, top, width, height).text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        bold = it.startswith("**")
        p.text = ("• " if not bold else "") + it.strip("*")
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = NAVY if bold else RGBColor(0x22, 0x22, 0x22)
        p.space_after = Pt(8)


def add_pic(slide, path, left, top, width=None, height=None):
    slide.shapes.add_picture(str(path), left, top, width=width, height=height)


def footer(slide, n, speaker):
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(7.05), Inches(12.3), Inches(0.35))
    p = tb.text_frame.paragraphs[0]
    p.text = f"p113 · Exchange Latency and Market Reaction · Databento        {speaker}        {n}"
    p.font.size, p.font.color.rgb = Pt(10), GREY


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def main():
    vol_png, vmin, vmax = fig_volatility()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    o = ROOT / "outputs" / "2026-10-15"
    mm = ROOT / "results" / "meta_muse"

    # 1 title
    s = prs.slides.add_slide(blank)
    tb = s.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(11.7), Inches(3))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "How fast does a price move travel across US equity venues?"
    p.font.size, p.font.bold, p.font.color.rgb = Pt(38), True, NAVY
    for line, sz, col in [
        ("p113 Exchange Latency and Market Reaction Study, for Databento", 22, GREY),
        ("Samuel Marriott · Marilyn Risinger · Macdonald Makgolo", 20, RGBColor(0x22, 0x22, 0x22)),
        ("QAM Capstone, Fordham Gabelli · Prof. Michael Robbins · Sponsor: Eric Duncan, Databento", 15, GREY),
    ]:
        q = tf.add_paragraph()
        q.text, q.font.size, q.font.color.rgb = line, Pt(sz), col
        q.space_before = Pt(12)
    notes(s, "SAM (0:45). Thank you. We are p113, sponsored by Databento. One question: when the price of a stock "
             "changes on one exchange, how long until the other exchanges show it, and does that get worse when "
             "the market is busy. Answer up front: a few hundred microseconds, and about 12 to 22 percent slower "
             "in volatile seconds.")

    # 2 question
    s = prs.slides.add_slide(blank)
    add_title(s, "The question and why Databento cares")
    add_bullets(s, [
        "**The question",
        "A US stock trades on 16+ exchanges at once. When one exchange's best price moves, how long until the others follow?",
        "Does that delay change when the market is volatile?",
        "**Why it matters to Databento and its clients",
        "Databento sells timestamped data from every venue. Clients need to know which feed moves first and how stale each one is.",
        "A measured venue-timing picture is public material showing what the data can do.",
        "**What we delivered",
        "A tested, public pipeline (GitHub: smar-01/qam-p113-latency), venue latency maps, a volatility result, and a news-day event study.",
    ], Inches(0.6), Inches(1.4), Inches(12.1), Inches(5.5))
    footer(s, 2, "Sam")
    notes(s, "SAM (1:30). Databento records every US exchange's feed with precise timestamps. Eric asked us at the "
             "10/5 kickoff to measure how fast information moves between venues, and whether it changes in volatile "
             "periods. Nothing was handed to us: we built the data pull, the method and the tests from scratch.")

    # 3 data + method
    s = prs.slides.add_slide(blank)
    add_title(s, "Data and method")
    add_bullets(s, [
        "**Data",
        "Databento MBP-1: every top-of-book quote change, per venue.",
        "AAPL, SPY, MSFT on Nasdaq, NYSE, NYSE Arca, Cboe BZX, Cboe EDGX, IEX.",
        "Three days picked by SPY's range: widest (8/4, 1.98%), middle (10/15, 1.14%), narrowest (10/13, 0.37%).",
        "**Reaction latency",
        "Leader venue's best bid or ask moves to a new price → time until the follower's quote reaches that price.",
        "Follower already there: dropped. No match within 10 ms: censored.",
        "**Two clocks",
        "ts_recv: when Databento received the message. ts_event: the exchange's own timestamp. We report both.",
    ], Inches(0.6), Inches(1.4), Inches(12.1), Inches(5.5), size=16)
    footer(s, 3, "Sam")
    notes(s, "SAM (2:00). We use top-of-book quotes for three of the most liquid symbols on six venues. We picked "
             "three days on purpose: the widest, a middle and the narrowest SPY day between August and October. "
             "Our measure: a venue moves its best price; we time how long until each other venue's quote reaches "
             "that price. If the follower was already there it doesn't count. If it doesn't get there in 10 ms we "
             "call it censored. We run everything on two clocks because they answer different questions: "
             "Databento's receive time includes the network path, the exchange timestamp compares different "
             "exchanges' clocks.")

    # 4 finding 1 heatmap
    s = prs.slides.add_slide(blank)
    add_title(s, "Finding 1: most venue pairs react within a few hundred microseconds",
              "Median reaction latency by leader and follower, 2026-10-15, exchange clock (µs)")
    add_pic(s, o / "heatmap_ts_event.png", Inches(0.4), Inches(1.45), height=Inches(5.5))
    add_bullets(s, [
        "Median pair: 222-337 µs (exchange clock), 355-473 µs (Databento clock) across the three days.",
        "Cboe BZX and EDGX move almost together: 9-29 µs.",
        "IEX stands apart: others reach its price in ~400-585 µs, consistent with its 350 µs speed bump; moves starting on IEX are matched slowly.",
        "Nasdaq moves first most often on the exchange clock (leadership share 0.68-0.71).",
    ], Inches(7.6), Inches(1.6), Inches(5.3), Inches(5.3), size=15)
    footer(s, 4, "Sam")
    notes(s, "SAM (2:30). Read rows as the venue that moved first, columns as the venue that reacts. Most cells are "
             "200 to 500 microseconds. Two things jump out. BZX and EDGX, both Cboe, react to each other in 16 and "
             "43 microseconds: they sit in the same data center. And the IEX row is dark: when IEX moves first, "
             "others take about a millisecond, and others reach IEX's price slowly too, which fits its 350 "
             "microsecond speed bump. On the exchange clock Nasdaq is the venue that moves first most often.")

    # 5 finding 2 volatility
    s = prs.slides.add_slide(blank)
    add_title(s, f"Finding 2: reaction is {vmin:.0f}-{vmax:.0f}% slower in volatile seconds",
              "Regular hours; volatile = trailing 5-minute realized vol above the day's median")
    add_pic(s, vol_png, Inches(0.4), Inches(1.5), width=Inches(8.4))
    add_bullets(s, [
        "Holds on every day and both clocks: 28-30 of 30 venue pairs slower when volatile.",
        "Still holds with the first and last 5 minutes dropped (27-30 of 30).",
        "But a wider day is not a slower day: the widest day (8/4) had the lowest latency.",
        "So the effect is within the day, not across days.",
    ], Inches(9.0), Inches(1.6), Inches(4.0), Inches(5.3), size=15)
    footer(s, 5, "Sam")
    notes(s, "SAM (2:00). Within each day we split seconds into calm and volatile by trailing realized volatility. "
             "On all three days and both clocks, latency is 12 to 22 percent higher in volatile seconds, and almost "
             "every one of the 30 pairs agrees. We checked that the open and close aren't driving it. A surprise: "
             "the widest day overall was the fastest day. So what matters is the moment, not the day. Hand to Marilyn.")

    # 6 META event study
    s = prs.slides.add_slide(blank)
    add_title(s, "Event study: META on a news day across 14 venues",
              "2026-09-09, regular hours, 1.76M quote updates, 20 moves of 10+ bps in 10 s")
    add_pic(s, mm / "nbbo_time_share_2026-09-09_rth.png", Inches(0.4), Inches(1.5), width=Inches(7.4))
    add_bullets(s, [
        "Nasdaq is at the best bid or ask ~70% of the session; Arca, BZX, EDGX follow.",
        "During the 20 biggest moves every venue's share drops: the quote gets thinner exactly when it matters.",
        "Who reaches the new price first: NYSE in 35% of big moves, Cboe BZX 20%.",
        "Leadership share (exchange clock): Nasdaq 0.65, BZX 0.58; IEX 0.29.",
        "Combined NBBO locked or crossed only 0.014% of the session.",
    ], Inches(8.0), Inches(1.6), Inches(5.0), Inches(5.3), size=14)
    footer(s, 6, "Marilyn")
    notes(s, "MARILYN (3:30). We took one news day, META on 9/9, and widened to all 14 lit venues Databento carries. "
             "This chart is how much of the time each venue is quoting the best price. Nasdaq is there about 70 "
             "percent of the session. During the 20 biggest moves, orange, every venue's share falls: liquidity "
             "thins exactly when prices jump. On who gets to the new price first in a big move, NYSE leads 35 "
             "percent of the time, BZX 20 percent. Over the whole session Nasdaq moves first most often. "
             "This is the template for a news-day 'race' visual Databento could publish.")

    # 7 checks + limits
    s = prs.slides.add_slide(blank)
    add_title(s, "How we know the numbers are right, and what they can't say yet")
    add_bullets(s, [
        "**Checks",
        "19 unit tests recover known lags planted in synthetic quote streams.",
        "An independent script recomputed 6 symbol-pair cases from the raw files with separate code: identical counts and medians.",
        "A numeric bug (midpoint precision, lead-lag normalization) was found and fixed early; tests now guard it.",
        "Locked or crossed quotes: 0.000% of regular-hours rows (AAPL, SPY, 4 venues).",
        "**Limits",
        "Three days, three symbols: descriptive, no confidence intervals yet.",
        "Only 24-29% of cases match within 10 ms; the rest are censored, so medians describe matched cases.",
        "'Leader' means moved first, not caused. Volume may rise with volatility; our split doesn't separate them.",
    ], Inches(0.6), Inches(1.4), Inches(12.1), Inches(5.6), size=16)
    footer(s, 7, "Macdonald")
    notes(s, "MACDONALD (2:00). Before trusting any of this we tested it. We planted known delays in synthetic data "
             "and the code recovers them. A second script, written separately, recomputed six cases from the raw "
             "files and matched exactly. Early on a precision bug gave absurd ratios; we found it, fixed it, and "
             "the tests keep it fixed. Limits, honestly: three days is a sample, not a result; most cases don't "
             "match within 10 ms; and moving first is not causing. Those limits are the plan for next semester.")

    # 8 next semester
    s = prs.slides.add_slide(blank)
    add_title(s, "Next semester: three directions")
    add_bullets(s, [
        "**1. Scale up with confidence intervals",
        "60+ trading days, 10+ symbols, bootstrap intervals on every headline number, longer horizon than 10 ms.",
        "**2. Market-by-order (MBO), as Databento suggested",
        "Order-level data shows why a venue's quote moved (new order, cancel, trade), not just when.",
        "**3. A venue network (graph) of who leads whom",
        "Venues as nodes, lead-lag as weighted edges; track how the graph changes in volatile periods and forecast the next leader on held-out days.",
        "**Handoff",
        "Public repo with cost-guarded data pull, analysis, tests and results; next cohort can start on the science, not the setup.",
    ], Inches(0.6), Inches(1.4), Inches(12.1), Inches(5.6), size=16)
    footer(s, 8, "Macdonald → Sam")
    notes(s, "MACDONALD then SAM (2:00). First, scale: many more days and symbols with intervals, and a longer "
             "horizon so fewer cases are censored. Second, market-by-order data, which Eric suggested, to see why a "
             "quote moved. SAM: third, Professor Robbins suggested a graph view: each venue a node, lead-lag the "
             "edges, and watch the network change when volatility rises. Everything is in a public repo with tests, "
             "so the next team starts on the science.")

    # 9 close
    s = prs.slides.add_slide(blank)
    add_title(s, "Summary")
    add_bullets(s, [
        "Venue reaction latency on Databento data is measurable in microseconds: a few hundred for most pairs.",
        f"It is {vmin:.0f}-{vmax:.0f}% slower in volatile seconds, on every day and clock we tested.",
        "IEX's speed bump and Cboe's co-located venues show up clearly in the data.",
        "With one more semester we can put intervals and order-level evidence behind it.",
        "**Thank you to Eric Duncan and Databento, and to Professor Robbins. Questions?",
    ], Inches(0.6), Inches(1.6), Inches(12.1), Inches(5.0), size=20)
    footer(s, 9, "Sam")
    notes(s, "SAM (0:45). Read the four lines. Thank Eric and Databento for the data access, and Professor Robbins. "
             "Open for questions. Backup answers: three days is not enough, that's why next semester starts with "
             "intervals. Moved first is not causation. 70-76% censored at 10 ms is the first thing to test. The "
             "clocks disagree because ts_recv includes the network path to Databento.")

    out = OUT / "p113_final_presentation.pptx"
    prs.save(out)
    print(out, f"volatility range {vmin:.1f}-{vmax:.1f}%")


if __name__ == "__main__":
    main()
