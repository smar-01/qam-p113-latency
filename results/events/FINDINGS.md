# Event study findings: 14 news events, 38 ticker-days

Run on 2026-12-07 with `python event_batch.py run --max-day-cost 5 --sensitivity`; all 38 ticker-days
processed (`STATUS.md`). The tables this reads from are `EVENTS.md`, `bars.csv`, `event_vs_control.csv`,
`sensitivity.csv`, `first_mover_pooled.csv` and `announcements.csv` in this folder. The bars B1-B6 were
fixed in the `event_batch.py` docstring before any event day was processed. Anything below marked
**post hoc** was looked at after seeing the results and is a lead to check, not a tested claim.

Setup in one line: MBP-1 from every venue for each event day and a control day one week earlier;
matched reaction latency on the 6 core venues (pairs need 20 matches, 10 ms horizon); 13 events have a
regular-hours event day (AAPL's only day is the after-hours announcement); intervals are 90% bootstrap
over events.

## What holds up (robust enough to act on)

| claim | evidence | why we trust it |
|---|---|---|
| Venues react more slowly to each other during the biggest price moves of a news day, by about a fifth | B1: +21.0% [+14.6, +28.2] on ts_recv, +22.3% [+14.7, +30.7] on ts_event; above 0 for 100% / 85% of events | Passes on both clocks; still above 1 at 10, 50 and 250 ms horizons on 81% of event day-clocks (B6 horizon half); match rates do not differ between event and control days (B3), so it is not a selection artefact |
| For Nasdaq-listed stocks, on the exchange clock, Nasdaq is the venue the other core venues follow | B4: XNAS has the highest core leadership share on 11 of 11 event days | Pre-registered, no exceptions; ranking of all six venues agrees across clocks on 95% of 38 ticker-days, median Spearman 0.91 (B5) |

The largest big-move slowdowns are on GOOGL Q3, AMZN Q3 and META Q3 (+40 to +55%); the smallest
are IBM and the Muse launch day (about 0, sign differs by clock). See `fig_events.png`, left panel.

## What does not hold up (do not present as findings)

**News days as a whole are not clearly slower than ordinary days (B2).** Passes on ts_recv
(+13.8% [+2.7, +26.4]) but fails on ts_event (+7.3% [-1.2, +17.1]); a bar has to pass on both clocks.
The average is carried by a few events: NVDA (+21 to +83% on all three days), DKS (+25 to +41%) and
IBM on ts_recv only (+33%). META and GOOGL event days were *faster* than their controls on most
day-clocks (-24% to +7%). The slowdown is concentrated in the big-move minutes (B1), not spread across
the day.

**There is no stable "first mover" venue (B6 fails).** The venue most often first to halfway in big
moves is the same in at least 80% of the 27 settings (move window 5/10/30 s x move size 5/10/20 bps x
spread filter 10/25/50 bps) on none of the 26 event day-clocks; the best is 63% (DKS). The modal
venue itself changes from day to day (MIAX Pearl, EDGA, BYX, NYSE, Nasdaq). With 20 moves a day and
15 venues, one day's ranking is noise.

## Market-data frictions found along the way

- **Latency levels depend on the matching window; ratios much less so (B6 horizon grid).** Median of
  core pair medians on event days is 170-580 us at 10 ms, but grows to 0.4-26 ms at 250 ms (NVDA
  11/23: 374 us to 21 ms on ts_event). Only 11-52% of behind moves are matched within 10 ms. Quote
  microsecond levels only with the horizon attached; the big-move/other ratio is the portable number.
- **The release-time event study mostly failed for lack of quotes.** Timing each venue from the news
  release needs at least 3 venues quoting within 25 bps. That held only for AMZN after hours (16:05):
  the price moved 73 bps in 60 s, NYSE Arca reached halfway first 12 s after the release, and only 7
  of 14 venues got there within the minute. META (16:01), INTC (16:01), AAPL (16:30) and NVDA's 08:55
  pre-market return had no consensus price. Outside regular hours the consolidated picture is too thin
  for this method as specified.
- **Which venue leads depends on the clock at the top of the ranking.** On ts_event Nasdaq tops the core
  leadership share on 18 of 19 non-control days (IBM is the exception, BZX). On ts_recv BZX tops 10 of
  19 and Nasdaq 9. The full ranking agrees (B5), but "the leader" does not: Databento's receive clock
  includes each feed's path, which appears to favour BZX.
- **Some controls were not quiet.** META's September controls (9/2, 9/14) had biggest 10-second moves as
  large as the event days (58 and 45 bps vs 51 and 42), because META moved all month after the Muse
  launch. NVDA's 10/29 control fell on the GOOGL/INTC earnings day. The control rule excludes
  same-ticker event days and listed market-wide days only.

## Post hoc observations (leads, not results)

- **The listing exchange is rarely first to halfway in big moves.** Pooled over event days, Nasdaq is
  first in 1.8% of big moves on Nasdaq-listed stocks (4 of 220) while NYSE is first in 22% and MIAX
  Pearl in 20%; on the two NYSE-listed stocks NYSE is first in 2.5% (1 of 40) and Nasdaq in 37.5%.
  Same pattern on both clocks. This sits oddly beside B4 (Nasdaq leads in matched reactions) and may be
  mechanical: a venue with less displayed size at the inside can flip its quote before the deepest book
  does. B6 says per-day rankings are unstable, so test this pooled pattern before using it.
- **NYSE-listed names do not show a clear Nasdaq lead** (IBM: BZX tops, NYSE 0.54 vs Nasdaq 0.50; DKS:
  Nasdaq 0.57 vs NYSE 0.56). Two events, so this is a reason to add NYSE-listed events, not a finding.

## Suggested next steps

1. Add 6-10 NYSE-listed events so the listing-venue question (B4, first-to-halfway) has a real sample.
2. Rerun the release-time study with `min_venues=2` and a wider spread limit, labelled post hoc, and
   find exact release timestamps for the events marked "not verified".
3. Restrict first-to-halfway to the 6 core venues and recheck stability over the same grid.
4. Replace rule-based controls with the quietest same-weekday day in the prior month, judged by the
   control's own biggest moves, chosen before looking at latency.
