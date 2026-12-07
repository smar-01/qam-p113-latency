# p113: Exchange latency and market reaction study

Fordham QAM capstone (Fall 2026), client Databento. This project measures how
quickly one venue's bid or ask reaches another venue's changed price, alongside
midpoint responses, lead-lag diagnostics and descriptive volatility regimes.

## Combined project and research studies

The original standalone commands remain at the repository root. The complete
ColonyLab research project is included under [`research/colonylab/`](research/colonylab/README.md),
with its own source package, protocols, tests, comparison fixtures and aggregate
results. Its scientific pipelines keep their project-relative paths.

| Work | Start here |
| --- | --- |
| Standalone venue-latency analysis | The commands and measurement rules below |
| Execution-context clustering, native-feed access and public market context | [ColonyLab overview](research/colonylab/README.md) |
| Multi-date venue-network prediction and time/volume-candle comparisons | [Earlier study results](research/colonylab/results/earlier/README.md) |
| Full-session MBO reconstruction and recurrent SIRS prediction | [SIRS design and findings](research/colonylab/README.md#full-session-mbo-venue-network-and-recurrent-sirs-test) |
| Corrected-code comparison, native latency, Apple events and stationarity diagnostics | [Audited aggregate results](research/colonylab/results/README.md) |
| Historical baseline and corrected comparison source | [Source provenance](research/colonylab/comparisons/README.md) |

Use Python 3.11 for the validated combined environment. Run from this
repository's root after activating your environment:

```text
python -m venv .venv
# Activate .venv using your platform's normal activation command.
python -m pip install -r requirements-research.txt
python -m pytest
python analyze.py --synthetic --clock both
python -m colonylab.cli demo
```

`requirements-research.txt` installs the nested editable ColonyLab package and
the combined dependency constraints. The root test command collects both
`tests/` and `research/colonylab/tests/`; it excludes historical comparison
fixtures from automatic collection. Tests and synthetic demonstrations need no
API key or market-data downloads. See the [research setup notes](research/colonylab/CLOUD_SETUP.md)
for environment and saved-data details.

The imported `wide_network.toml`, `fresh_confirmation.toml` and `mbo_sir.toml`
retain `billing_assumed_included = true` as the original account's historical
acquisition policy. This does not establish free downloads or entitlement for
another account. Review those settings and use the pipeline's explicit planning
and acquisition controls before any live request; installation, tests and
synthetic demonstrations do not download market data.

The tracked results are aggregate publication snapshots. Credentials, raw
market data, model caches and complete local output directories are excluded.
Earlier results remain historical evidence; importing source does not rerun or
revalidate a market-data study. The original `requirements.txt` below remains
available for a separate standalone environment.

## Numerical and input corrections

The standalone default is **numerical-only**. `analysis_mode.json` records the
rules used for each run. No external research package is required.

- Midpoint event detection and response ratios use native integer bid+ask
  prices. This removes float-only zero-price-change events and their nearly
  zero response-ratio denominators. Synthetic dollar quotes are quantized on
  the nanodollar lattice before averaging.
- Lead-lag increments are summed in fixed 10-microsecond bins anchored at the
  UTC epoch before energy normalization. The result is a bounded, uncentered
  normalized cross-product, not a Pearson correlation. Zero energy is undefined.
- DBN loading retains original integer prices, flags and raw size/state updates.
  Each invocation must use one aligned request interval across its input files.
- Volatility is calculated separately on each clock from raw states, retaining
  size-only freshness updates. It requires a full 300-return warmup and explicit
  supported observations. Unavailable regimes remain `unknown`.
- Download caches include the full symbol set and exact intraday start/end in
  their identity. Reuse requires a successful completion receipt, matching byte
  count and SHA-256. An existing unverified or changed cache is rejected.

**The bid/ask reaction-latency algorithm and its original event selection remain
unchanged.** Its matched medians are conditional on matching within the chosen
horizon. The volatility freshness rules do not filter reaction-latency events;
this patch does not supply a full flags/ties/freshness-aware latency engine.

## Standalone setup and offline verification

Use Python 3.12 and the existing pinned requirements:

```text
python -m venv .venv
# Activate .venv using your platform's normal activation command.
python -m pip install -r requirements.txt
python -m pytest tests
python analyze.py --synthetic --clock both
python analyze.py --synthetic --clock both --event-support complete --out outputs/synthetic_complete
```

Both synthetic commands run without an API key or network requests. The
`--numerical-only` flag explicitly acknowledges the default mode; it does not
change its rules. Tests include integer-midpoint counterexamples, an independent
dense-grid normalization check, cache identity/integrity, known lags, unsupported
endpoints and raw-state volatility support.

## Midpoint-response support policy

`--event-support legacy` is the default. It retains the starter's per-offset
cohorts and last-state carrying so arithmetic fixes can be assessed separately
from observation-policy changes.

`--event-support complete` uses raw rows, a strict prior baseline and one
continuously observed source/follower cohort across all requested offsets. It
excludes unsupported request endpoints. It does not resolve conflicting tied
states, add a quote-age rule to midpoint responses or qualify bid/ask latency.
The complete cohort is fixed separately for each follower, so compare the
reported `n` counts as well as ratios. Signed response ratios can legitimately
be negative or exceed one and are not clipped.

## Real-data acquisition and analysis

The API key is read only from `DATABENTO_API_KEY`; it is never written to disk.
Without a key, `pull.py` stops before constructing an API client or writing data.
First price a request, then choose an explicit cost ceiling:

```text
python pull.py --cost-only
python pull.py --max-cost 0 --yes
python analyze.py --data data/raw --clock both --out outputs/real
```

Defaults are AAPL, SPY and MSFT; MBP-1; October 15, 2026 (UTC day); Nasdaq,
NYSE, Arca, Cboe BZX, Cboe EDGX and IEX. Use `--symbols`, `--start`, `--end` and
`--datasets` to select exact requests. `--datasets all` selects the venue table.
The cost gate remains in place. `--schema mbo` can retrieve MBO, but this
analysis reads MBP-1 only.

Analyze each aligned date/window separately. Mixing requests with different
start/end boundaries is rejected. Preserve the original DBN metadata and cache
receipts; changing a filename is not evidence of matching request identity.

## Event study across news events

`event_venues.py` looks at one symbol on one day (META around the Muse launch, `results/meta_muse/`).
`event_batch.py` runs the same code on every event in `events/calendar.json` and on a matched control
day for each event day, then pools the results with the event as the unit. The calendar has 14 events
from July to November 2026, each with a cited source and reported move:

| ticker | listed | events |
|---|---|---|
| META | Nasdaq | Muse launch (9/8-9/9), Muse rally +11% (9/21), Connect +4.5% (9/24), Q3 results (10/21 after close, 10/22) |
| IBM | NYSE | preliminary Q2, -25% (7/14) |
| WMT | Nasdaq | Q2, about -9% (8/20) |
| DKS | NYSE | Q2, about -25% (8/25) |
| GOOGL | Nasdaq | Q3 (10/28 after close), -12.6% (10/29) |
| INTC | Nasdaq | Q3 (10/29 after close), -28.6% (10/30) |
| AMZN | Nasdaq | Q3 (10/29 after close), -11% after hours, mostly reversed 10/30 |
| AAPL | Nasdaq | fiscal Q4 (11/2 after close), about -3% after hours |
| NVDA | Nasdaq | CEO exit -14% (11/12), sell-off -14% (11/20), CEO return +30% (11/23, 08:55 release) |

That is 38 ticker-days (19 event, 19 control) of MBP-1 from every venue in `p113/venues.py`, 04:00-20:00
New York time. The two NYSE-listed names test whether Nasdaq's lead is just its being the listing
exchange. Where the calendar gives a release time (META, INTC, AMZN, AAPL, NVDA 11/23), each venue's
first trip halfway to the new price is also timed from the release itself.

```text
python event_batch.py synthetic                    # offline check on generated quotes
python event_batch.py plan                         # ticker-days, roles, controls, pull windows
python event_batch.py plan --price                 # price the pull; downloads nothing
python event_batch.py run --max-day-cost 5 --sensitivity
python event_batch.py aggregate                    # results/events/EVENTS.md, bars.csv, fig_events.png
```

`run` pulls only what is missing (verified receipts, as in `pull.py`), skips any ticker-day quoted
above `--max-day-cost`, stops pulling at `--max-total-cost`, and records each ticker-day in
`results/events/progress.jsonl` and `STATUS.md`, so it can be stopped and restarted. Raw data goes to
`data/events/<TICKER>/<day>/<DATASET>/`, per-day outputs to `outputs/events/<TICKER>_<day>/<session>/`.
`--only` limits a run to event ids, tickers or `TICKER_YYYY-MM-DD` keys. Use `--sessions rth` to halve
memory and time on very active days (NVDA).

Results from the 2026-12-07 run, and which conclusions hold up, are in
`results/events/FINDINGS.md`.

The pass/fail bars B1-B6 are in the `event_batch.py` docstring and were committed before any event day
was processed: big-move windows slower than the rest of the day (B1), event days slower than controls
(B2), the match-rate check on B2 (B3), Nasdaq's lead by listing exchange (B4), agreement across clocks
(B5), and stability over the move window, move size, spread filter and 10/50/250 ms horizon (B6). The
control day is the same weekday one week earlier, stepping back past holidays, early closes, market-wide
days and days next to another event for the same ticker. Controls are not checked for news; their own
biggest moves are listed in the report.

## Outputs and interpretation

Each output directory contains `analysis_mode.json`. Each selected clock gets
its own `latency_summary_*`, `latency_matrix_*`, `leadership_share_*`,
`latency_summary_by_regime_*`, `realized_vol_*`, `leadlag_*`, `event_study_*` and
`latency_events_*.parquet` files. Figures label the corrected cross-product and
signed response ratio explicitly. In particular, volatility now uses
`realized_vol_ts_recv.csv` and `realized_vol_ts_event.csv` rather than one shared
receive-clock regime file.

`ts_recv` includes feed transport to the capture point; `ts_event` compares
exchanges' own clocks. Neither is pure propagation time. Counting leadership is
not Hasbrouck information share, and matching does not identify causality.
Volatility labels are retrospective; these outputs do not establish forecasting
skill or statistical significance. Quote-quality gaps, stale observations,
auctions and odd-lot conventions still require a separately specified quality
study. Numerical corrections alone do not solve these measurement issues.

Existing `results/` documents describe earlier runs; they are not automatically
regenerated or validated by this source patch. Re-run the appropriate saved
input windows with explicit policies before replacing published figures.
