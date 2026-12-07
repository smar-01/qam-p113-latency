"""Put short talking points at the top of every slide's notes (the <aside>), full script kept below. Run from p113deck/."""
import json, re
from pathlib import Path

TP = {
"cover": ["We are p113, sponsored by Databento (Eric Duncan).",
          "Question: a price changes on one exchange. How long until the others show it?",
          "And does that get slower when the market is busy?"],
"question": ["Databento timestamps every US exchange feed.",
             "Eric's ask at the 10/5 kickoff: how fast does information move between venues, and does volatility change it?",
             "We started from zero: data pull, method and tests all built this semester.",
             "-> Macdonald: the data and the method."],
"data": ["Top-of-book quotes for AAPL, MSFT and SPY on six venues.",
         "Three days picked on purpose: the widest, a middle and the narrowest SPY day, August to October.",
         "Then 35 more days and 14 news events to test what we found.",
         "Two clocks on every quote: the exchange's time and Databento's receive time. Neither is perfect, so we use both."],
"moves": ["A move = a venue changes its best bid or ask to a new price.",
          "Another venue already at that price did not react: dropped.",
          "Latency = time until the follower reaches the new price. Over 10 ms = a miss, kept, not dropped.",
          "Volatile = top 25% of seconds by 5-minute realized volatility. The cut was fixed before the run.",
          "We compare in logs because latencies are skewed. Every result must hold on both clocks.",
          "-> back to Sam."],
"race": ["One real, typical event: at 12:53 Nasdaq's best ask for Apple drops one cent.",
         "Arca follows in 245 µs, the two Cboe venues in about 272 and 293, NYSE 479, IEX last at 579.",
         "A blink is about 100,000 µs. We do this millions of times."],
"finding1": ["Rows = the venue that moved first, columns = the venue that reacts.",
             "When a follower reacts within 10 ms, most pairs take 200 to 500 µs.",
             "The Cboe twins react to each other in tens of µs; IEX stands apart (its 350 µs speed bump).",
             "On the exchange clock Nasdaq moves first most often, about 0.7 every day.",
             "Stress the word 'when': the next slide shows why."],
"catchup": ["Now we count every leader move, including the misses.",
            "Only about 30% are matched within 10 ms; for the rest the price moves on first.",
            "The Cboe twins are the exception: a fifth matched within 10 µs.",
            "Volatile (orange) sits on top of calm (blue): this sets up finding 2."],
"finding2": ["Matched reactions are 16 to 21% slower in volatile seconds.",
             "We tried to break it with bars written first: it passes the bootstrap intervals and 200 placebo shifts.",
             "But it is mostly traffic: 2.5x the quote updates. At equal traffic only 2 to 6% is left.",
             "Counting misses, the average wait barely changes: more followers catch up, just later.",
             "Honest version: busy markets slow the reactions that happen."],
"multiday": ["Three days was not enough: 35 more days, 9/21 to 11/12, same pipeline, bars written before.",
             "Slower in volatile seconds on every new day: about 17%.",
             "At equal traffic about 6% survives: a third of the effect, clearly above zero.",
             "Wider days are slower days (Spearman +0.51). Nasdaq moves first on all 38 days.",
             "The HMM regime model failed on the new days (71% vs an 80% bar), so we dropped it."],
"network": ["Professor Robbins asked us to think in graphs: venues are nodes, a line = they react to each other in under 350 µs.",
            "Calm seconds: 9 fast links. Volatile seconds: 5. NYSE loses all of its fast links.",
            "Nasdaq still leads about 68% of the time. Same slowdown as finding 2, same traffic caveat.",
            "Next semester: directed edges, and test whether the graph predicts who leads next.",
            "-> Marilyn."],
"events": ["14 news events in 9 stocks on all 14 venues, each with a control day a week earlier. Bars written first.",
           "Left: in the biggest-move minutes, matched reactions are about 21% slower than the rest of that day, on both clocks.",
           "Right: the whole news day vs its control day is not clearly slower (passes one clock only; NVIDIA carries it).",
           "Nasdaq is the top leader on all 11 Nasdaq-listed event days.",
           "No stable first mover. After-hours releases are too thin to time.",
           "-> Macdonald."],
"checks": ["Pass/fail bars were in the code before each run, so no moving goalposts.",
           "On the 3 days: bootstrap and placebo passed; traffic control and the model regime failed. We report both.",
           "On the 35 new days: 5 of 6 bars met; the model regime failed again.",
           "Did not work: lead-lag cross-correlation, model-chosen regimes, a stable first mover.",
           "69 tests, planted delays recovered, an independent recompute matched. Limits: 3 symbols; moving first is not causing.",
           "-> Marilyn: next semester."],
"next": ["Three directions, each with its test written down first.",
         "1. Scale: 10+ symbols and a full year. Is it three liquid names or the whole market?",
         "2. Market-by-order (Eric's idea): are the slower big-move minutes new orders, cancels or trades?",
         "3. The venue graph over time: predict the next leader on unseen days, scored against 'Nasdaq always leads'.",
         "Public repo with 69 tests: the next team starts on the science, not the setup.",
         "-> Sam."],
"continue": ["Built: a tested public pipeline on Databento data, from zero; 38 days and 14 events; bars set first; results reproduce.",
             "Still open: 3 symbols; two thirds of moves never matched in 10 ms; after-hours too thin; 11/5 too heavy to run.",
             "Our ask of Databento: a year of data, 10+ symbols and market-by-order; Eric's pick of direction; a public write-up crediting Databento."],
"summary": ["About 300 µs for a venue to follow, when it follows.",
            "+17% slower when volatile on all 35 new days; two thirds of it is traffic.",
            "5 of 6 bars set before the run were met; the one failure (the HMM) is reported.",
            "Venue timing is measurable now; one more semester makes it a reference."],
"book": ["Two clocks: the book warns a time stamp can be arrival time, not event time (Ch 10).",
         "Bars set first: theory before statistics, count your trials (Ch 2, 14). Multiple-testing correction in the placebo (Ch 6).",
         "HMM for regimes (Ch 17): we tried it; it failed out of sample, so the simple cut stays.",
         "Serial correlation: whole unseen days, resample whole days. Placebos because prediction is not causation (Ch 10, 14).",
         "Thank Eric, Databento and Professor Robbins. Take questions."],
}

deck = json.loads(Path("project/deck.json").read_text(encoding="utf-8"))
for sid in deck["order"]:
    p = Path(f"project/slides/{sid}.html"); t = p.read_text(encoding="utf-8")
    m = re.search(r"<aside>\s*([A-Z]+ \(\d+:\d\d\)\.)\s*(?:TALKING POINTS.*?SCRIPT\s*)?(.*?)</aside>", t, re.S)
    head, script = m.group(1), m.group(2).strip()
    pts = "\n".join(f"• {x}" for x in TP[sid])
    assert "<" not in pts and "&" not in pts
    aside = f"<aside>{head} TALKING POINTS\n{pts}\n\nSCRIPT\n{script}</aside>"
    assert len(aside) < 4000, sid
    p.write_text(t[:m.start()] + aside + t[m.end():], encoding="utf-8")
    print(sid, len(aside))
