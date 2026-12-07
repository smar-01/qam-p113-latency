# p113 first results (run 2026-11-02)

Data: Databento MBP-1 (top of book per venue) for AAPL, SPY and MSFT on 6 venues: Nasdaq (XNAS), NYSE (XNYS),
NYSE Arca (ARCX), Cboe BZX (BATS), Cboe EDGX (EDGX), IEX (IEXG). Three days, picked by SPY's high-low range
among 2026-08-03 to 2026-10-30.

| day | SPY range | why |
|---|---|---|
| 2026-08-04 | 1.98% | widest day in the window |
| 2026-10-15 | 1.14% | middle, the first day pulled |
| 2026-10-13 | 0.37% | narrowest day in the window |

Reaction latency: after a leader venue's best bid or ask moves to a new price, how long until the follower's
quote reaches that price. Cases where the follower was already there are dropped. No match within 10 ms is censored.
Tables and charts per day are in the dated folders here.

## What we see

Median of the 30 pair medians, in microseconds:

| day | Databento clock (ts_recv) | exchange clocks (ts_event) |
|---|---|---|
| 2026-08-04 | 354.6 | 222.0 |
| 2026-10-15 | 472.5 | 337.0 |
| 2026-10-13 | 413.1 | 275.8 |

1. **Most venue pairs react in a few hundred microseconds.** Excluding IEX, the median pair is about 200-350 us.
2. **Cboe BZX and EDGX move almost together:** 9-29 us depending on day and clock.
3. **IEX stands apart.** Other venues reach IEX's price in about 400-585 us on ts_recv, consistent with its 350 us
   speed bump. Moves that start on IEX get matched slowly (660-2,240 us) and it has the lowest leadership share.
4. **Nasdaq's lead depends on the clock.** On ts_event it has the highest leadership share each day (0.68-0.71). On
   ts_recv it is about level with Cboe BZX (0.61-0.66).
5. **Latency is higher in volatile stretches inside a day.** Within regular hours, volatile seconds are about 12-22%
   slower than calm ones, in 27-30 of 30 pairs on every day and clock, also with the first and last 5 minutes dropped
   (`rth_regimes.csv`).
6. **A wider day is not a slower day.** The widest day has the lowest latency of the three, so the within-day effect
   does not carry over to day-level volatility in this sample.

## What this can't say yet

- Three days and three symbols. These are descriptive numbers with no confidence intervals.
- Only 24-29% of behind cases match within 10 ms. The rest are censored, so the medians describe the cases where the
  follower reached the price, and a longer horizon could change them. This is the first thing to test.
- "Leader" means moved first, not caused. A follower may be reacting to something else, such as its own order flow.
- ts_recv includes each feed's path to Databento's capture point. ts_event compares different exchanges' clocks.
  Neither is pure propagation time, and the two give different pair rankings.
- Lead-lag peak correlations on 10/15 are very small (mostly under 0.05), so the peak lags are weak evidence.
- Volatile seconds use a trailing 5-minute realized vol. Volume and quote traffic may rise at the same times, and this
  split does not separate them.
- Odd lots and auctions get no special treatment. MBO is not analyzed yet.

## Checks

- 19 unit tests recover known lags on synthetic data.
- `checks/independent_check.py` recomputes 6 symbol-pair cases from the raw files with separate code. Match counts and
  medians were identical to the pipeline on 2026-10-15.
- Locked or crossed quotes were 0.000% of regular-hours rows for AAPL and SPY on the 4 venues that check covers.

## Next

Test the 10 ms horizon, add more days and symbols with bootstrap intervals, add the remaining venues, then move to MBO
as Databento suggested.

## Stress tests of the volatility finding (run 2026-12-06 23:40 ET)

`checks/stress_tests.py`. The pass/fail bars are in its docstring and were committed (97542ff) before the first run. Full table: `results/stress/SUMMARY.md` and `effects.csv`.

| test | bar | result |
|---|---|---|
| block bootstrap (5-min circular blocks, 1,000 draws) | 90% interval of the volatile/calm ratio of geometric-mean matched latency above 1 on all 6 day-clocks | PASS 6/6: +16% to +21%, lower bounds +11% to +15% |
| time-shift placebo (200 circular shifts of the regime labels, 10 min to 6 h 20 min) | p < 0.05/6 | PASS 6/6: p = 0.005, the smallest possible; no shift reached the real effect |
| same quote traffic (within deciles of per-second quote moves) | at least half of the raw log effect survives on 5 of 6 | FAIL 0/6: 9-37% survives (+2% to +6%). Volatile seconds have 2.5-2.6x the quote moves |
| HMM regimes (3 states by BIC, fitted on 8/4 and 10/13, forward-filtered with no look-ahead on 10/15) | high state slower in 25+ of 30 pairs and interval excludes 1, both clocks | FAIL: 20/30 pairs; +10% to +12%, interval [+2%, +20%]. In-sample on 8/4 the high state was faster (-9% to -11%) |

Counting misses (every eligible leader move, censored at 10 ms): 23-31% are matched within 10 ms. The restricted mean wait up to 10 ms changes -2% to +1% between calm and volatile seconds, and volatile seconds match 1-3 points more moves by 10 ms. So the slowdown is in the reactions that happen, not in the average wait.

Corrected claims: Finding 1 is conditional on a match ("when a venue follows, it takes a few hundred µs"). The volatility finding is mostly quote traffic. "A wider day is not a slower day" rested on 3 days and is dropped. META's first-to-the-price shares rest on 20 moves and are labelled as too few.

Venue network by regime (`checks/network_regimes.py`, `results/network_regimes_*.csv`): on 10/15 (exchange clock) 9 venue pairs react to each other in under 350 µs in calm seconds, 5 in volatile ones. NYSE loses all its fast links; leadership shares barely move (Nasdaq 0.68 in both).

A multi-day run on about 40 more days (9/21 to 11/13) is in `checks/more_days.py` and `checks/multiday.py`, with its own bars written before any new day was processed. Raw and derived files are on accela at `W:\fordham_p113\`. Results: `results/more_days/`.

## Multi-day test, 35 new days (run 2026-12-07)

Same pipeline on 35 more trading days, 9/21 to 11/12, plus the 3 original days (38 in all). Bars M1-M6 were written in the `checks/multiday.py` docstring before any new day was processed. Intervals are 90% day-bootstrap intervals (5,000 draws) over the 35 new days. Volatile = top quarter of each symbol's regular-hours seconds by trailing 5-minute realized volatility, labelled from the Databento clock, as in the stress tests. Per-day table: `results/more_days/MULTIDAY.md`; bars: `results/more_days/multiday_bars.csv`; figure: `slides/fig_multiday.png`.

| bar | exchange clock | Databento clock | verdict |
|---|---|---|---|
| M1 matched reactions slower in volatile seconds (80%+ of days above 1, interval above 0) | +16.9% [+15.1, +18.8], 100% of days | +15.7% [+13.9, +17.5], 100% | PASS |
| M2 same comparison within traffic deciles (interval above 0) | +5.7% [+4.1, +7.3] | +5.0% [+3.7, +6.5] | PASS: about a third survives traffic |
| M3 restricted mean wait to 10 ms, misses counted (interval excludes 0) | -1.5% [-2.1, -1.0] | -1.4% [-2.0, -0.9] | finding: the average wait is slightly shorter |
| M4 HMM frozen on 8/4 and 10/13, high state slower (80%+ of days, interval above 0) | +5.0% [+2.8, +7.2], 71% of days | +0.8% [-1.7, +3.3], 57% | FAIL: dropped |
| M5 day volatility vs day median latency, Spearman, permutation p < 0.05 (38 days) | +0.51, p 0.001 | | finding: wider days are slower days |
| M6 Nasdaq top leader on 90%+ of days (38 days) | 100%, leadership share 0.64-0.71 | (BATS or EDGX lead on this clock) | PASS |

Matched within 10 ms: 24-34% of eligible moves per day. Median pair latency 222-392 µs on the exchange clock.

What changed from the 3-day results: the traffic-matched effect is small but now clearly above zero; "a wider day is not a slower day" (3 days) reverses with 38 days; the HMM does not carry over.

Reproduction: the current code with the realized-vol age rule off (`max_age_ms=None`) gives the original 3 days' effects exactly (8/4, 10/13, 10/15 on both clocks match `results/stress/effects.csv`). The 250 ms age rule had left every regular-hours second without a volatility value (issue #8). The per-symbol loader gives identical volatility files and count arrays on 10/12.

Not included: 11/5 (68M quotes, out of memory even with the per-symbol loader), 11/10 and 11/13 (a pull killed mid-download left a `.partial` file that blocked the retry; fixed in `checks/more_days.py`, not rerun). Errors in `results/more_days/error_<day>.txt`; issue #11.
