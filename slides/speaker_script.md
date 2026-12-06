# p113 final presentation: speaker script

Mon 12/7, 3:20-3:40 PM ET, Zoom, 20 minutes strict. Planned talk: 17:15, leaving about 2:45 for Zoom handoffs. Speaker split is a proposal; Sam, Marilyn and Macdonald confirm.

## Slide 1: How fast does a price move travel across US stock exchanges?

SAM (0:45). Good afternoon. We are p113, sponsored by Databento. Our question: when a stock's price changes on one exchange, how long until the other exchanges show it, and does that get worse when the market is busy. Short answer: a few hundred microseconds, and 12 to 22 percent slower in volatile seconds.

## Slide 2: p113 · Exchange Latency and Market Reaction · Databento    |    Sam    |    2

SAM (1:15). Databento records every US exchange's feed with precise timestamps. At our 10/5 kickoff Eric asked us to measure how fast information moves between venues and whether that changes in volatile periods. We started from zero: we built the data pull, the method and the tests ourselves. Macdonald will walk through the data and method.

## Slide 3: p113 · Exchange Latency and Market Reaction · Databento    |    Macdonald    |    3

MACDONALD (1:45). We use top-of-book quotes for three of the most liquid symbols on six venues, on three days picked on purpose: the widest, a middle and the narrowest SPY day from August to October. The measure: a venue moves its best price, and we time how long until each other venue's quote gets to that price. If the follower was already there it doesn't count; if it doesn't get there in 10 milliseconds we call it censored. We report two clocks because neither is perfect: Databento's receive time includes the network path, the exchange timestamp compares different exchanges' clocks. Back to Sam for what one of these events looks like.

## Slide 4: p113 · Exchange Latency and Market Reaction · Databento    |    Sam    |    4

SAM (1:30). This is one real event, and we chose it as the most typical one of the day, not the most dramatic. At 12:53 Nasdaq's best ask for Apple drops one cent. NYSE Arca follows in 245 microseconds, the two Cboe venues in about 272 and 293, NYSE in 479, and IEX last at 579. For scale, a blink is about 100,000 microseconds. Now we do this millions of times.

## Slide 5: p113 · Exchange Latency and Market Reaction · Databento    |    Sam    |    5

SAM (2:00). Rows are the venue that moved first, columns the venue that reacts. Most cells are 200 to 500 microseconds. Two patterns: the two Cboe exchanges, BZX and EDGX, react to each other in 16 and 43 microseconds here. And the IEX row is dark: when IEX moves first the others take about a millisecond to match, which fits IEX's 350-microsecond speed bump. On the exchange clock, Nasdaq is the venue that moves first most often: its leadership share is about 0.7 on every day.

## Slide 6: p113 · Exchange Latency and Market Reaction · Databento    |    Sam    |    6

SAM (1:45). Within each day we split seconds into calm and volatile by trailing realized volatility. On all three days and both clocks, latency is 12 to 22 percent higher in volatile seconds, and almost every one of the 30 pairs agrees. Dropping the open and close doesn't change it. The surprise: the widest day was the fastest day. What matters is the moment, not the day. Marilyn will show what happens on a real news day.

## Slide 7: p113 · Exchange Latency and Market Reaction · Databento    |    Marilyn    |    7

MARILYN (3:00). We took one news day, META on 9/9 around the Muse launch, and widened to 14 venues in Databento's feed. This chart is how much of the time each venue is quoting the best price. Nasdaq is there about 70 percent of the session. During the 20 biggest moves, in orange, the big venues' shares fall: liquidity thins exactly when prices jump. The surprise is who gets to the new price first in a big move: NYSE 35 percent of the time, MIAX Pearl 30, BZX 20, and Nasdaq never, even though Nasdaq leads small moves all day. Day-to-day quoting and big-move price discovery are different things. This is a template for a news-day venue race Databento could publish.

## Slide 8: p113 · Exchange Latency and Market Reaction · Databento    |    Macdonald    |    8

MACDONALD (1:45). Before trusting any of this we tested it. We plant known delays in synthetic data and the code recovers them; 57 tests pass. A second script, written separately, recomputed six cases from the raw files and matched exactly. Early on a precision bug gave absurd ratios; we caught it and the tests keep it fixed. The limits, plainly: three days is a sample, not a law; most cases don't match within 10 milliseconds; and moving first is not causing. Those limits are the plan for next semester. Sam will show the graph view.

## Slide 9: p113 · Exchange Latency and Market Reaction · Databento    |    Sam    |    9

SAM (1:30). Professor Robbins asked us to think about graph theory, so here is a first pass. Each venue is a node; a line joins two venues that react to each other in under 350 microseconds on average, thicker means faster, and bigger dots move first more often. Three things: the two Cboe venues are one tight pair at 30 microseconds; Nasdaq links fast to Arca and both Cboe venues but not to NYSE, and that Nasdaq-NYSE pair is surprisingly slow; and IEX has no fast links at all because of its speed bump. Next we make the edges directed and ask whether the network rewires when volatility rises. Marilyn, next semester.

## Slide 10: p113 · Exchange Latency and Market Reaction · Databento    |    Marilyn    |    10

MARILYN (1:15). Three directions. First, scale: many more days and symbols with confidence intervals, and a longer horizon so fewer cases are censored. Second, market-by-order data, which Eric suggested, to see why a quote moved. Third, the venue graph over time, and whether it predicts who leads next. Everything is in a public repo with tests, so the next team starts on the science, not the setup.

## Slide 11: p113 · Exchange Latency and Market Reaction · Databento    |    Sam    |    11

SAM (0:45). Three numbers: about 300 microseconds, 12 to 22 percent slower when volatile, and checks we trust. Thank Eric and Databento for the data, and Professor Robbins. Questions.

## Slide 12: p113 · Exchange Latency and Market Reaction · Databento    |    Backup    |    12

Not presented. For Q&A.
