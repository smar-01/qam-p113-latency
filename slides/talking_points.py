"""Speaker notes = conversational talking points, one per line (<br>), for every slide. Run from the folder holding project/."""
import json, re
from pathlib import Path

TP = {
"cover": ["Hi everyone, I'm Sam, and this is Marilyn and Macdonald. We're p113, and our sponsor is Databento.",
          "Our question is simple: when a stock's price changes on one exchange, how long until the other exchanges show it?",
          "And does that get slower when the market gets busy?"],
"question": ["Databento records every US exchange feed, with really precise timestamps.",
             "At our kickoff on October 5th, Eric asked us two things: how fast does information move between venues, and does volatility change that?",
             "We started from scratch. The data pull, the method, the tests: we built all of it this semester.",
             "Macdonald's going to walk you through the data and how we measure it."],
"data": ["We use top-of-book quotes, so the best bid and ask, for Apple, Microsoft and SPY on six exchanges.",
         "We started with three days we picked on purpose: the widest SPY day, a middle one and the narrowest, between August and October.",
         "Later we added 35 more days and 14 news events to test what we found.",
         "Every quote has two timestamps: when the exchange says it happened, and when Databento got it. Neither one is perfect, so we use both.",
         "Next, exactly what we count as a move."],
"moves": ["A move is simple: one venue changes its best bid or ask to a new price.",
          "Then we look at every other venue. If it's already at that price, it didn't react to anything, so we drop it.",
          "If not, the latency is how long it takes to get to that price. Over 10 milliseconds we call it a miss, and we keep the misses.",
          "Volatile means the top quarter of seconds by five-minute realized volatility, and we fixed that cut before we ran anything.",
          "We compare in logs, because a few really long waits would swamp a plain average. And every result has to hold on both clocks.",
          "Back to Sam for what one of these moves actually looks like."],
"race": ["Here's one real event. We picked a typical one, not the most dramatic.",
         "At 12:53, Nasdaq's best ask for Apple drops one cent.",
         "Arca follows in 245 microseconds, the two Cboe venues at about 272 and 293, NYSE at 479, and IEX comes in last at 579.",
         "For scale, a blink is about 100,000 microseconds. Now we do this millions of times."],
"finding1": ["Rows are the venue that moved first, columns are the venue reacting.",
             "When a venue does react within 10 milliseconds, most pairs take 200 to 500 microseconds.",
             "Two things jump out: the two Cboe exchanges react to each other in tens of microseconds, and IEX is the slow one, which fits its 350-microsecond speed bump.",
             "On the exchange clock, Nasdaq moves first most often, about 70 percent of the time, every day.",
             "Notice I said 'when it reacts'. The next slide shows why that matters."],
"catchup": ["This time we count every leader move, including the ones nobody matched.",
            "Only about 30 percent get matched within 10 milliseconds. For the rest, the price moves on before the follower gets there.",
            "The Cboe twins are the exception: a fifth of their moves are matched within 10 microseconds.",
            "And see how the orange line, volatile seconds, sits right on top of the blue one? Keep that in mind for finding 2."],
"finding2": ["Our first finding: when a venue does react, it's 16 to 21 percent slower in volatile seconds.",
             "Then we tried to break it, and we wrote the pass and fail bars into the code before running anything.",
             "It's not chance: the bootstrap intervals stay above zero every day, and none of 200 placebo shifts comes close.",
             "But it's mostly traffic. Volatile seconds have about two and a half times the quote updates, and at the same traffic only 2 to 6 percent is left.",
             "So the honest version is: busy markets slow down the reactions that do happen."],
"multiday": ["Three days wasn't enough, so we pulled 35 more trading days, late September to mid November, and wrote the bars down before running them.",
             "Each dot is a day. Reactions are slower in volatile seconds on every single new day, about 17 percent.",
             "At equal traffic about 6 percent survives. So about a third of the effect isn't just traffic, and with this many days it's clearly real.",
             "Across days, wider days are slower days, and Nasdaq moves first on all 38.",
             "We also tried a hidden Markov model to pick the regimes for us. It missed its bar on the new days, so we dropped it."],
"network": ["Professor Robbins asked us to think in graphs. Each venue is a node, and a line means two venues react to each other in under 350 microseconds.",
            "In calm seconds there are nine fast links. In volatile seconds there are five, and NYSE loses all of its fast links.",
            "The leader doesn't change, though: Nasdaq still moves first about 68 percent of the time.",
            "It's the same slowdown as finding 2, so it comes with the same traffic caveat.",
            "Marilyn's going to take us through the news events."],
"events": ["We wanted to go beyond our three symbols, so we looked at 14 news events in 9 stocks, from IBM's worst day in July to NVIDIA's CEO news in November.",
           "Each event day is compared with a control day one week earlier, on all 14 venues, and again we wrote the bars down first.",
           "On the left: in the minutes with the biggest price moves, reactions are about 21 percent slower than the rest of that day, on both clocks.",
           "On the right: the whole news day against its control day isn't clearly slower. It passes on one clock but not the other, and a few events like NVIDIA carry it.",
           "Nasdaq leads on all 11 Nasdaq-listed event days. But there's no stable first mover, and after-hours releases were too thin to time.",
           "Macdonald's going to talk about how we checked all of this."],
"checks": ["Before trusting any of this we tried to break it, and we wrote the pass and fail bars into the code first, so we couldn't move the goalposts.",
           "On the first three days, the bootstrap and the placebo passed. The traffic control and the model-picked regimes failed, and we report both.",
           "On the 35 new days, five of six bars were met, and the model regime failed again.",
           "What didn't work: lead-lag cross-correlation, letting a model pick the regimes, and finding a stable first mover.",
           "Underneath it all are 69 automated tests, including delays we plant in fake data and get back. The limits: only three symbols, and moving first isn't the same as causing.",
           "Marilyn has what we'd do next semester."],
"next": ["We see three directions for next semester, and each one comes with its test written down first, like we did this time.",
         "First, scale up: ten or more symbols and a full year, to see if this is about three very liquid names or the whole market.",
         "Second, market-by-order data, which Eric suggested. The big-move minutes are a fifth slower, and order-level data can show whether that's new orders, cancels or trades.",
         "Third, the venue graph over time: can it predict which venue leads next on days it's never seen? We'd score it against the simple rule that Nasdaq always leads.",
         "Everything is in a public repo with 69 tests, so the next team starts on the research, not the setup.",
         "From Databento we'd need a year of data on more symbols, market-by-order, Eric's pick of direction, and a public write-up crediting the data.",
         "Back to Sam to wrap up."],
"summary": ["So, three numbers.",
            "About 300 microseconds for a venue to follow, when it follows at all.",
            "17 percent slower when the market's volatile, on every one of the 35 new days, and about two thirds of that is traffic.",
            "Five of the six bars we set before running were met, and we reported the one that failed.",
            "In one semester we showed venue timing in Databento's data can be measured and tested in advance. With one more, it can become something the market actually uses."],
"book": ["Last, how this connects to the course and Professor Robbins' book.",
         "The book warns that a timestamp is often when the data arrived, not when it happened. That's exactly why we kept two clocks.",
         "Theory before statistics, and count your trials. That's why every bar was written before we ran anything, and why our placebo uses a multiple-testing correction.",
         "The book suggests hidden Markov models for regimes. We tried one, it didn't hold up out of sample, so we kept the simple cut.",
         "Serial correlation is why we tested on whole unseen days, and 'prediction isn't causation' is why we ran placebos.",
         "Thank you to Eric and Databento, and to Professor Robbins. We're happy to take questions."],
}

deck = json.loads(Path("project/deck.json").read_text(encoding="utf-8"))
assert set(deck["order"]) == set(TP), set(deck["order"]) ^ set(TP)
for sid in deck["order"]:
    p = Path(f"project/slides/{sid}.html"); t = p.read_text(encoding="utf-8")
    m = re.search(r"<aside>\s*([A-Z]+ \(\d+:\d\d\)\.).*?</aside>", t, re.S)
    body = "<br>\n".join(f"• {x}" for x in TP[sid])
    assert "<" not in "".join(TP[sid]) and "&" not in "".join(TP[sid])
    aside = f"<aside>{m.group(1)}<br>\n{body}</aside>"
    assert len(aside) < 4000, sid
    p.write_text(t[:m.start()] + aside + t[m.end():], encoding="utf-8")
print("ok", len(deck["order"]))
