# p113 final presentation: speaker script

Generated from the speaker notes in slides/artifact/project/slides/*.html (the Claude artifact deck,
https://claude.ai/artifact/5aahumihWQVwuFarmPTrhM). Robbins asked for about 15 minutes (12/6 message); the slot is 20.

Planned: 14:35 total; Sam 9:35, Macdonald 2:15, Marilyn 2:45. The split is a proposal until Marilyn and Macdonald confirm.

## 1. How fast does a price move travel across US stock exchanges? (Sam, 0:30)

Good afternoon. We are p113, sponsored by Databento. Our question: when a stock’s price changes on one exchange, how long until the others show it, and does that get worse when the market is busy.

## 2. When one exchange moves its price, how long until the others follow? (Sam, 0:50)

Databento records every US exchange’s feed with precise timestamps. At our 10/5 kickoff Eric asked us to measure how fast information moves between venues and whether that changes in volatile periods. We started from zero: we built the data pull, the method and the tests ourselves. Macdonald will walk through the data and method.

## 3. Every top-of-book change, on six venues, timed two ways (Macdonald, 1:15)

We use top-of-book quotes for three of the most liquid symbols on six venues, on three days picked on purpose: the widest, a middle and the narrowest SPY day from August to October. The measure: a venue moves its best price, and we time how long until each other venue’s quote gets to that price. If the follower was already there it doesn’t count; if it doesn’t get there in 10 milliseconds we call it censored, and we keep it as a miss rather than drop it. We report two clocks because neither is perfect. Back to Sam for what one of these events looks like.

## 4. Nasdaq moves first; the others follow within 0.6 ms (Sam, 1:00)

This is one real event, chosen as the most typical of the day, not the most dramatic. At 12:53 Nasdaq’s best ask for Apple drops one cent. NYSE Arca follows in 245 microseconds, the two Cboe venues in about 272 and 293, NYSE in 479, and IEX last at 579. For scale, a blink is about 100,000 microseconds. Now we do this millions of times.

## 5. When a venue follows, it takes a few hundred microseconds (Sam, 1:15)

Rows are the venue that moved first, columns the venue that reacts. When the follower does react within 10 milliseconds, most pairs take 200 to 500 microseconds. Two patterns: the two Cboe exchanges react to each other in tens of microseconds, and IEX stands apart, which fits its 350-microsecond speed bump. On the exchange clock Nasdaq moves first most often, about 0.7 every day. The word “when” matters, and the next slide shows why.

## 6. Most leader moves are never matched within 10 ms (Sam, 1:00)

Here we count every leader move, including the ones the follower never matched. The curve is the share matched by each delay. Across all pairs only about 30 percent are matched within 10 milliseconds; the rest the follower never reaches before the price moves on. The twin Cboe venues are the exception: a fifth of moves are matched within 10 microseconds. And notice the orange line, volatile seconds, sits on top of the blue one. That matters for finding 2.

## 7. Slower when volatile, but mostly because it is busy (Sam, 1:45)

Our original finding: matched reactions are 16 to 21 percent slower in volatile seconds. Tonight we tried to break it, with pass and fail bars written into the code before it ran. It survives chance: block-bootstrap intervals are above zero every day, and when we shift the volatility labels in time as a placebo, none of 200 shifts matches the real effect. But it is mostly traffic: volatile seconds have two and a half times the quote updates, and comparing seconds with the same traffic, only 2 to 6 percent is left. And if we count misses, the average wait barely changes: in volatile seconds more followers catch up, they just take longer. So the honest version is: busy markets slow the reactions that happen.

## 8. A hidden Markov model, on a day it never saw (Sam, 1:30)

The top-quarter cut is a number we picked. So we let a model pick the regimes: a three-state hidden Markov model on volatility and quote traffic, fitted on two days and run forward, with no look-ahead, on the third day it never saw. For SPY the high state is the opening burst. In that state reactions are slower, more moves go unmatched, and the average wait is 15 percent longer. But we set the bar at 25 of 30 pairs before running it, and it got 20, and on the August day the same state was faster. So we report it as a lead, not a result.

## 9. A news day across 14 venues (Marilyn, 2:00)

We took one news day, META on 9/9 around the Muse launch, and widened to 14 venues. This chart is how much of the time each venue quotes the best price. Nasdaq is there about 70 percent of the session. During the 20 biggest moves the big venues’ shares fall: liquidity thins exactly when prices jump. Who gets to the new price first in a big move: NYSE 35 percent, MIAX Pearl 30, BZX 20, and Nasdaq never, even though Nasdaq leads small moves all day. Twenty moves is a small sample, so read these as a direction, not a law. Over the whole session, among the 7 tight-spread venues, Nasdaq moves first most often, share 0.64.

## 10. In volatile seconds the fast network thins out (Sam, 1:15)

Professor Robbins asked us to think in graphs. Each venue is a node; a line means the two venues react to each other in under 350 microseconds. Calm seconds on the left: nine fast links. Volatile seconds on the right: five. NYSE loses all its fast links, while the Cboe twins stay tied together. The leaders don’t change: Nasdaq still moves first about 68 percent of the time. This is the same slowdown as finding 2, shown as a network, so it carries the same traffic caveat. Next semester we would make the edges directed and test whether the graph predicts who leads next. Marilyn.

## 11. We wrote the bars before we ran the tests (Macdonald, 1:00)

Before trusting any of this we tried to break it, and we wrote the pass and fail bars into the code before running it, so we couldn’t move the goalposts. Two tests passed: the bootstrap interval and the placebo. Two failed: the traffic control and the model-chosen regime on an unseen day. We report both. Underneath that: 57 automated tests, including delays we plant in synthetic data and recover, and an independent recomputation that matched exactly. The limits are plain: three days, three symbols, and moving first is not causing.

## 12. Three directions (Marilyn, 0:45)

Three directions. First, scale: many more days and symbols, on days nobody has looked at, with the pass and fail bars written down first. Second, market-by-order data, which Eric suggested, to see why a quote moved. Third, the venue graph over time, and whether it predicts who leads next. Everything is in a public repo with tests, so the next team starts on the science, not the setup.

## 13. Three numbers (Sam, 0:30)

Three numbers: about 300 microseconds when a venue follows; 16 to 21 percent slower when volatile, mostly from traffic; and two of four stress tests passed, with both failures reported. Thank you to Eric and Databento, and to Professor Robbins. Questions.

## 14. Hard questions (backup)

Not presented. For questions.
