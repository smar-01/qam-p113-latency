# Venue event study: 14 news events
Generated 2026-12-07 12:18 by `event_batch.py aggregate`. Bars were written in the `event_batch.py` docstring before any event day was processed. Sources for every event are in `events/calendar.json`.

## Events
| event | ticker | listed | days | release (NY) | reported move |
|---|---|---|---|---|---|
| META_MUSE_LAUNCH | META | XNAS | 2026-09-08 (announce), 2026-09-09 (reaction) | not verified | about +5-6% pre-market and early session Sept 9 (shares near $649) |
| META_MUSE_RALLY | META | XNAS | 2026-09-21 (event) | not verified | +11.4%, close $741.25 |
| META_CONNECT | META | XNAS | 2026-09-24 (event) | not verified | +4.5% to $777.59 |
| META_Q3 | META | XNAS | 2026-10-21 (announce), 2026-10-22 (reaction) | 16:01 | about +3% after hours Oct 21, then fell in the Oct 22 session |
| IBM_PRELIM_Q2 | IBM | XNYS | 2026-07-14 (event) | not verified | -25.2%, close $217.07, worst day in IBM's recorded history |
| WMT_Q2 | WMT | XNAS | 2026-08-20 (event) | not verified | about -9% ($114.03 to $103.59), worst day since 2022 |
| DKS_Q2 | DKS | XNYS | 2026-08-25 (event) | not verified | -23% in the first 15 minutes; more than -25% on the day |
| GOOGL_Q3 | GOOGL | XNAS | 2026-10-28 (announce), 2026-10-29 (reaction) | not verified | about -10% after hours Oct 28; -12.6% Oct 29, worst day since the 2004 listing |
| INTC_Q3 | INTC | XNAS | 2026-10-29 (announce), 2026-10-30 (reaction) | 16:01 | more than -22% after hours Oct 29; -28.6% Oct 30 ($92.07 to $65.76) |
| AMZN_Q3 | AMZN | XNAS | 2026-10-29 (announce), 2026-10-30 (reaction) | 16:05 | down as much as 11% after hours Oct 29; Oct 30 opened $232.54, closed $240.35 (-1.4%) |
| AAPL_Q4 | AAPL | XNAS | 2026-11-02 (announce) | 16:30 | down as much as 4.4% after hours, ended after hours -2.8% |
| NVDA_CEO_EXIT | NVDA | XNAS | 2026-11-12 (event) | not verified | more than -13% pre-market; 14.3% intraday drop |
| NVDA_SELLOFF | NVDA | XNAS | 2026-11-20 (event) | not verified | -14.0%, close $125.53 |
| NVDA_CEO_RETURN | NVDA | XNAS | 2026-11-23 (event) | 08:55 | about +30% (opened $167.04 vs $125.53 prior close) |

## Control days
| ticker | event day | control day |
|---|---|---|
| IBM | 2026-07-14 | 2026-07-07 |
| WMT | 2026-08-20 | 2026-08-13 |
| DKS | 2026-08-25 | 2026-08-18 |
| META | 2026-09-08 | 2026-09-01 |
| META | 2026-09-09 | 2026-09-02 |
| META | 2026-09-21 | 2026-09-14 |
| META | 2026-09-24 | 2026-09-17 |
| META | 2026-10-21 | 2026-10-14 |
| META | 2026-10-22 | 2026-10-15 |
| GOOGL | 2026-10-28 | 2026-10-21 |
| AMZN | 2026-10-29 | 2026-10-22 |
| GOOGL | 2026-10-29 | 2026-10-22 |
| INTC | 2026-10-29 | 2026-10-22 |
| AMZN | 2026-10-30 | 2026-10-23 |
| INTC | 2026-10-30 | 2026-10-23 |
| AAPL | 2026-11-02 | 2026-10-26 |
| NVDA | 2026-11-12 | 2026-10-29 |
| NVDA | 2026-11-20 | 2026-11-06 |
| NVDA | 2026-11-23 | 2026-11-16 |

## Bars
| bar | clock | n_events | value | verdict |
|---|---|---|---|---|
| B1 big-move windows slower than rest of day | ts_recv | 13 | +21.0% [+14.6, +28.2], 100% of events > 0 | PASS |
| B2 event days slower than control days | ts_recv | 13 | +13.8% [+2.7, +26.4] | PASS |
| B3 match rate within 10 ms, event minus control (finding) | ts_recv | 13 | +2.2 pts [-1.4, +5.0] | no clear difference |
| B1 big-move windows slower than rest of day | ts_event | 13 | +22.3% [+14.7, +30.7], 85% of events > 0 | PASS |
| B2 event days slower than control days | ts_event | 13 | +7.3% [-1.2, +17.1] | FAIL |
| B3 match rate within 10 ms, event minus control (finding) | ts_event | 13 | +2.6 pts [-0.6, +5.3] | no clear difference |
| B4 XNAS top core leader, Nasdaq-listed (ts_event) | ts_event | 11 | 100% of 11 event days | PASS |
| B4 leader for NYSE-listed (descriptive) | ts_event | 2 | IBM 2026-07-14: BATS (XNYS 0.54, XNAS 0.50); DKS 2026-08-25: XNAS (XNYS 0.56, XNAS 0.57) | descriptive: too few events |
| B5 leadership ranking agrees across clocks (rho >= 0.6) | both | 38 | 95% of 38 ticker-days, median rho 0.91 | PASS |
| B6 first-to-halfway venue stable over grid; B1 holds at 10/50/250 ms | both | 13 | stable on 0% of day-clocks; ratio > 1 at all horizons on 81% | FAIL |

## Per ticker-day (regular hours)
| ticker | day | role | clock | median_pair_median_us | median_match_rate | big_vs_other_ratio | top_leader | top_first | n_big_moves | max_abs_move_bps |
|---|---|---|---|---|---|---|---|---|---|---|
| IBM | 2026-07-07 | control | ts_recv | 315.298 | 0.161 | 1.206 | EDGX | XNAS | 20 | 33.657 |
| IBM | 2026-07-07 | control | ts_event | 231.996 | 0.211 | 1.146 | XNYS | EDGX,XNAS | 20 | 33.657 |
| IBM | 2026-07-14 | event | ts_recv | 419.638 | 0.218 | 1.022 | BATS | EPRL,XNAS | 20 | 76.07 |
| IBM | 2026-07-14 | event | ts_event | 236.284 | 0.277 | 0.963 | BATS | XNAS | 20 | 76.07 |
| WMT | 2026-08-13 | control | ts_recv | 272.162 | 0.376 | 1.132 | BATS | XASE | 16 | 17.743 |
| WMT | 2026-08-13 | control | ts_event | 182.039 | 0.373 | 1.034 | XNAS | XASE | 16 | 17.743 |
| DKS | 2026-08-18 | control | ts_recv | 298.246 | 0.143 | 1.322 | EDGX | MEMX | 20 | 28.209 |
| DKS | 2026-08-18 | control | ts_event | 233.544 | 0.164 | 1.231 | XNYS | MEMX | 20 | 28.209 |
| WMT | 2026-08-20 | event | ts_recv | 292.804 | 0.475 | 1.25 | BATS | EPRL | 20 | 36.941 |
| WMT | 2026-08-20 | event | ts_event | 170.66 | 0.482 | 1.204 | XNAS | EPRL | 20 | 36.941 |
| DKS | 2026-08-25 | event | ts_recv | 420.682 | 0.229 | 1.052 | BATS | XNAS | 20 | 53.772 |
| DKS | 2026-08-25 | event | ts_event | 291.131 | 0.229 | 1.125 | XNAS | XNAS | 20 | 53.772 |
| META | 2026-09-01 | control | ts_recv | 439.977 | 0.21 | 1.374 | BATS | EDGA | 20 | 30.779 |
| META | 2026-09-01 | control | ts_event | 396.085 | 0.207 | 1.321 | XNAS | EDGA | 20 | 30.779 |
| META | 2026-09-02 | control | ts_recv | 451.093 | 0.215 | 1.217 | XNAS | EDGA,EPRL,IEXG,XNYS | 20 | 57.596 |
| META | 2026-09-02 | control | ts_event | 414.97 | 0.209 | 1.209 | XNAS | EDGA,EPRL,IEXG,XNYS | 20 | 57.596 |
| META | 2026-09-08 | announce | ts_recv | 391.328 | 0.211 | 1.018 | XNAS | MEMX,XNYS | 20 | 53.964 |
| META | 2026-09-08 | announce | ts_event | 345.847 | 0.215 | 1.043 | XNAS | EDGA,XNYS | 20 | 53.964 |
| META | 2026-09-09 | reaction | ts_recv | 408.888 | 0.258 | 1.04 | BATS | XNYS | 20 | 50.829 |
| META | 2026-09-09 | reaction | ts_event | 365.375 | 0.255 | 0.97 | XNAS | XNYS | 20 | 50.829 |
| META | 2026-09-14 | control | ts_recv | 402.895 | 0.2 | 1.166 | XNAS | BATS | 20 | 45.065 |
| META | 2026-09-14 | control | ts_event | 389.633 | 0.204 | 1.141 | XNAS | XNYS | 20 | 45.065 |
| META | 2026-09-17 | control | ts_recv | 379.794 | 0.206 | 1.306 | XNAS | EPRL,XNYS | 20 | 27.644 |
| META | 2026-09-17 | control | ts_event | 337.889 | 0.205 | 1.188 | XNAS | BATS,XNYS | 20 | 27.644 |
| META | 2026-09-21 | event | ts_recv | 404.404 | 0.196 | 1.126 | BATS | XNYS | 20 | 42.289 |
| META | 2026-09-21 | event | ts_event | 338.501 | 0.232 | 1.16 | XNAS | XNYS | 20 | 42.289 |
| META | 2026-09-24 | event | ts_recv | 396.245 | 0.195 | 1.184 | XNAS | BATS | 20 | 73.608 |
| META | 2026-09-24 | event | ts_event | 361.542 | 0.201 | 1.199 | XNAS | BATS,EDGA | 20 | 73.608 |
| META | 2026-10-14 | control | ts_recv | 429.47 | 0.119 | 1.452 | BATS | EDGA | 20 | 29.901 |
| META | 2026-10-14 | control | ts_event | 347.515 | 0.13 | 1.525 | XNAS | EDGA | 20 | 29.901 |
| META | 2026-10-15 | control | ts_recv | 418.636 | 0.144 | 1.346 | XNAS | XNYS | 20 | 33.93 |
| META | 2026-10-15 | control | ts_event | 388.444 | 0.164 | 1.343 | XNAS | XNYS | 20 | 33.93 |
| GOOGL | 2026-10-21 | control | ts_recv | 498.898 | 0.12 | 1.262 | XNAS | EPRL | 18 | 16.714 |
| GOOGL | 2026-10-21 | control | ts_event | 417.488 | 0.133 | 1.286 | XNAS | EPRL | 18 | 16.714 |
| META | 2026-10-21 | announce | ts_recv | 410.172 | 0.173 | 1.463 | XNAS | BATS,EPRL | 20 | 85.303 |
| META | 2026-10-21 | announce | ts_event | 359.28 | 0.205 | 1.451 | XNAS | BATS,EPRL | 20 | 85.303 |
| AMZN | 2026-10-22 | control | ts_recv | 348.111 | 0.214 | 1.466 | BATS | EDGA,EPRL | 20 | 27.333 |
| AMZN | 2026-10-22 | control | ts_event | 274.46 | 0.209 | 1.348 | XNAS | EDGA,EPRL | 20 | 27.333 |
| GOOGL | 2026-10-22 | control | ts_recv | 515.393 | 0.117 | 1.818 | XNAS | EPRL | 15 | 28.132 |
| GOOGL | 2026-10-22 | control | ts_event | 384.215 | 0.13 | 1.972 | XNAS | EDGA | 15 | 28.132 |
| INTC | 2026-10-22 | control | ts_recv | 287.757 | 0.432 | 1.268 | EDGX | EDGA | 20 | 39.129 |
| INTC | 2026-10-22 | control | ts_event | 186.538 | 0.425 | 1.249 | XNAS | EDGA | 20 | 39.129 |
| META | 2026-10-22 | reaction | ts_recv | 405.818 | 0.174 | 1.393 | XNAS | XNYS | 20 | 40.539 |
| META | 2026-10-22 | reaction | ts_event | 386.969 | 0.209 | 1.447 | XNAS | XNYS | 20 | 40.539 |
| AMZN | 2026-10-23 | control | ts_recv | 305.102 | 0.199 | 1.19 | BATS | EDGA | 19 | 17.328 |
| AMZN | 2026-10-23 | control | ts_event | 264.528 | 0.205 | 1.055 | XNAS | EDGA | 19 | 17.328 |
| INTC | 2026-10-23 | control | ts_recv | 285.826 | 0.427 | 1.132 | EDGX | EDGA | 20 | 37.782 |
| INTC | 2026-10-23 | control | ts_event | 186.727 | 0.426 | 1.169 | XNAS | EDGA | 20 | 37.782 |
| AAPL | 2026-10-26 | control | ts_recv | 434.633 | 0.225 | 1.305 | XNAS | IEXG,MEMX | 20 | 25.85 |
| AAPL | 2026-10-26 | control | ts_event | 378.501 | 0.214 | 1.438 | XNAS | IEXG | 20 | 25.85 |
| GOOGL | 2026-10-28 | announce | ts_recv | 459.605 | 0.115 | 1.839 | XNAS | EDGA,EPRL | 20 | 27.015 |
| GOOGL | 2026-10-28 | announce | ts_event | 386.858 | 0.116 | 1.883 | XNAS | EDGA | 20 | 27.015 |
| AMZN | 2026-10-29 | announce | ts_recv | 295.572 | 0.284 | 1.246 | BATS | EPRL | 20 | 44.582 |
| AMZN | 2026-10-29 | announce | ts_event | 241.969 | 0.296 | 1.203 | XNAS | EPRL | 20 | 44.582 |
| GOOGL | 2026-10-29 | reaction | ts_recv | 389.494 | 0.172 | 1.428 | XNAS | EPRL,XBOS | 20 | 29.241 |
| GOOGL | 2026-10-29 | reaction | ts_event | 346.52 | 0.176 | 1.481 | XNAS | EPRL,XBOS | 20 | 29.241 |
| INTC | 2026-10-29 | announce | ts_recv | 289.834 | 0.395 | 1.189 | BATS | IEXG,XNYS | 20 | 66.366 |
| INTC | 2026-10-29 | announce | ts_event | 186.171 | 0.399 | 1.202 | XNAS | IEXG,XNYS | 20 | 66.366 |
| NVDA | 2026-10-29 | control | ts_recv | 298.27 | 0.361 | 1.503 | EDGX | XPSX | 20 | 18.448 |
| NVDA | 2026-10-29 | control | ts_event | 215.478 | 0.372 | 1.473 | XNAS | XPSX | 20 | 18.448 |
| AMZN | 2026-10-30 | reaction | ts_recv | 345.955 | 0.2 | 1.48 | XNAS | EPRL | 20 | 53.773 |
| AMZN | 2026-10-30 | reaction | ts_event | 278.445 | 0.217 | 1.551 | XNAS | EPRL | 20 | 53.773 |
| INTC | 2026-10-30 | reaction | ts_recv | 285.828 | 0.522 | 1.206 | BATS | XNYS | 20 | 79.742 |
| INTC | 2026-10-30 | reaction | ts_event | 170.726 | 0.523 | 1.225 | XNAS | XNYS | 20 | 79.742 |
| AAPL | 2026-11-02 | announce | ts_recv | 462.779 | 0.243 | 1.315 | XNAS | EDGA,EPRL | 20 | 29.491 |
| AAPL | 2026-11-02 | announce | ts_event | 331.062 | 0.249 | 1.377 | XNAS | EDGA,EPRL | 20 | 29.491 |
| NVDA | 2026-11-06 | control | ts_recv | 334.275 | 0.291 | 1.151 | BATS | XNYS | 20 | 49.48 |
| NVDA | 2026-11-06 | control | ts_event | 243.904 | 0.282 | 1.211 | XNAS | XNYS | 20 | 49.48 |
| NVDA | 2026-11-12 | event | ts_recv | 451.573 | 0.333 | 1.252 | BATS | BATY | 20 | 62.687 |
| NVDA | 2026-11-12 | event | ts_event | 325.866 | 0.341 | 1.236 | XNAS | BATY | 20 | 62.687 |
| NVDA | 2026-11-16 | control | ts_recv | 315.56 | 0.347 | 1.237 | BATS | XNYS | 20 | 54.159 |
| NVDA | 2026-11-16 | control | ts_event | 238.115 | 0.315 | 1.296 | XNAS | XNYS | 20 | 54.159 |
| NVDA | 2026-11-20 | event | ts_recv | 404.501 | 0.327 | 1.08 | BATS | XNYS | 20 | 125.12 |
| NVDA | 2026-11-20 | event | ts_event | 302.76 | 0.306 | 1.126 | XNAS | XNYS | 20 | 125.12 |
| NVDA | 2026-11-23 | event | ts_recv | 579.054 | 0.166 | 1.331 | XNAS | EDGA | 20 | 88.619 |
| NVDA | 2026-11-23 | event | ts_event | 374.25 | 0.156 | 1.369 | XNAS | EDGA | 20 | 88.619 |

## First to halfway in big moves, pooled over event days
| listing | clock | venue | first | moves | first_share |
|---|---|---|---|---|---|
| XNAS | ts_event | XNYS | 49.0 | 220 | 0.223 |
| XNAS | ts_event | EPRL | 43.0 | 220 | 0.195 |
| XNAS | ts_event | EDGA | 31.0 | 220 | 0.141 |
| XNAS | ts_event | IEXG | 19.0 | 220 | 0.086 |
| XNAS | ts_event | XBOS | 18.0 | 220 | 0.082 |
| XNAS | ts_event | BATY | 17.0 | 220 | 0.077 |
| XNAS | ts_event | BATS | 14.0 | 220 | 0.064 |
| XNAS | ts_event | MEMX | 7.0 | 220 | 0.032 |
| XNAS | ts_event | XPSX | 7.0 | 220 | 0.032 |
| XNAS | ts_event | ARCX | 4.0 | 220 | 0.018 |
| XNAS | ts_event | XCHI | 4.0 | 220 | 0.018 |
| XNAS | ts_event | XNAS | 4.0 | 220 | 0.018 |
| XNAS | ts_event | XASE | 2.0 | 220 | 0.009 |
| XNAS | ts_event | EDGX | 1.0 | 220 | 0.005 |
| XNAS | ts_recv | XNYS | 45.0 | 220 | 0.205 |
| XNAS | ts_recv | EPRL | 44.0 | 220 | 0.2 |
| XNAS | ts_recv | EDGA | 33.0 | 220 | 0.15 |
| XNAS | ts_recv | IEXG | 20.0 | 220 | 0.091 |
| XNAS | ts_recv | XBOS | 18.0 | 220 | 0.082 |
| XNAS | ts_recv | BATS | 17.0 | 220 | 0.077 |
| XNAS | ts_recv | BATY | 17.0 | 220 | 0.077 |
| XNAS | ts_recv | MEMX | 8.0 | 220 | 0.036 |
| XNAS | ts_recv | XPSX | 6.0 | 220 | 0.027 |
| XNAS | ts_recv | ARCX | 4.0 | 220 | 0.018 |
| XNAS | ts_recv | XNAS | 3.0 | 220 | 0.014 |
| XNAS | ts_recv | XASE | 2.0 | 220 | 0.009 |
| XNAS | ts_recv | XCHI | 2.0 | 220 | 0.009 |
| XNAS | ts_recv | EDGX | 1.0 | 220 | 0.005 |
| XNYS | ts_event | XNAS | 15.0 | 40 | 0.375 |
| XNYS | ts_event | BATS | 7.0 | 40 | 0.175 |
| XNYS | ts_event | EPRL | 6.0 | 40 | 0.15 |
| XNYS | ts_event | EDGA | 4.0 | 40 | 0.1 |
| XNYS | ts_event | EDGX | 3.0 | 40 | 0.075 |
| XNYS | ts_event | ARCX | 2.0 | 40 | 0.05 |
| XNYS | ts_event | IEXG | 1.0 | 40 | 0.025 |
| XNYS | ts_event | MEMX | 1.0 | 40 | 0.025 |
| XNYS | ts_event | XNYS | 1.0 | 40 | 0.025 |
| XNYS | ts_event | BATY | 0.0 | 40 | 0.0 |
| XNYS | ts_event | XASE | 0.0 | 40 | 0.0 |
| XNYS | ts_event | XBOS | 0.0 | 40 | 0.0 |
| XNYS | ts_event | XCHI | 0.0 | 40 | 0.0 |
| XNYS | ts_event | XPSX | 0.0 | 40 | 0.0 |
| XNYS | ts_recv | XNAS | 14.0 | 40 | 0.35 |
| XNYS | ts_recv | EPRL | 7.0 | 40 | 0.175 |
| XNYS | ts_recv | EDGX | 6.0 | 40 | 0.15 |
| XNYS | ts_recv | BATS | 5.0 | 40 | 0.125 |
| XNYS | ts_recv | EDGA | 5.0 | 40 | 0.125 |
| XNYS | ts_recv | ARCX | 1.0 | 40 | 0.025 |
| XNYS | ts_recv | IEXG | 1.0 | 40 | 0.025 |
| XNYS | ts_recv | MEMX | 1.0 | 40 | 0.025 |
| XNYS | ts_recv | BATY | 0.0 | 40 | 0.0 |
| XNYS | ts_recv | XASE | 0.0 | 40 | 0.0 |
| XNYS | ts_recv | XBOS | 0.0 | 40 | 0.0 |
| XNYS | ts_recv | XCHI | 0.0 | 40 | 0.0 |
| XNYS | ts_recv | XNYS | 0.0 | 40 | 0.0 |
| XNYS | ts_recv | XPSX | 0.0 | 40 | 0.0 |

## Timed from the release (first 60 s)
| event_id | ticker | day | release_ny | clock | status | move_bps | n_venues | n_crossed | first_venue | first_after_release_ms | order |
|---|---|---|---|---|---|---|---|---|---|---|---|
| META_Q3 | META | 2026-10-21 | 16:01 | ts_recv | no consensus price |  |  |  |  |  |  |
| META_Q3 | META | 2026-10-21 | 16:01 | ts_event | no consensus price |  |  |  |  |  |  |
| AMZN_Q3 | AMZN | 2026-10-29 | 16:05 | ts_recv | ok | 73.13 | 14.0 | 7.0 | ARCX | 12000.57 | ARCX > EDGX > XNAS > BATS > MEMX > XBOS > XPSX |
| AMZN_Q3 | AMZN | 2026-10-29 | 16:05 | ts_event | ok | 73.13 | 14.0 | 7.0 | ARCX | 12000.36 | ARCX > EDGX > XNAS > BATS > MEMX > XBOS > XPSX |
| INTC_Q3 | INTC | 2026-10-29 | 16:01 | ts_recv | no consensus price |  |  |  |  |  |  |
| INTC_Q3 | INTC | 2026-10-29 | 16:01 | ts_event | no consensus price |  |  |  |  |  |  |
| AAPL_Q4 | AAPL | 2026-11-02 | 16:30 | ts_recv | no consensus price |  |  |  |  |  |  |
| AAPL_Q4 | AAPL | 2026-11-02 | 16:30 | ts_event | no consensus price |  |  |  |  |  |  |
| NVDA_CEO_RETURN | NVDA | 2026-11-23 | 08:55 | ts_recv | no consensus price |  |  |  |  |  |  |
| NVDA_CEO_RETURN | NVDA | 2026-11-23 | 08:55 | ts_event | no consensus price |  |  |  |  |  |  |

## Sensitivity
| event_id | ticker | day | role | clock | modal_top_first | grid_cells | first_mover_stability | XNAS_first_share_range | ratio_10ms | ratio_50ms | ratio_250ms | median_us_10ms | median_us_50ms | median_us_250ms | match_rate_10ms | match_rate_50ms | match_rate_250ms | ratio_above_1_all_horizons |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IBM_PRELIM_Q2 | IBM | 2026-07-14 | event | ts_recv | EPRL | 27 | 0.444 | 0.00-0.30 | 1.022 | 1.015 | 0.912 | 419.638 | 641.653 | 2393.262 | 0.218 | 0.27 | 0.367 | False |
| IBM_PRELIM_Q2 | IBM | 2026-07-14 | event | ts_event | XNAS | 27 | 0.333 | 0.00-0.35 | 0.963 | 0.978 | 0.901 | 236.284 | 287.213 | 623.084 | 0.277 | 0.321 | 0.411 | False |
| WMT_Q2 | WMT | 2026-08-20 | event | ts_recv | EPRL | 27 | 0.444 | 0.00-0.25 | 1.25 | 1.419 | 1.318 | 292.804 | 379.778 | 447.364 | 0.475 | 0.526 | 0.604 | True |
| WMT_Q2 | WMT | 2026-08-20 | event | ts_event | EPRL | 27 | 0.37 | 0.00-0.17 | 1.204 | 1.358 | 1.411 | 170.66 | 190.896 | 260.018 | 0.482 | 0.541 | 0.615 | True |
| DKS_Q2 | DKS | 2026-08-25 | event | ts_recv | XNAS | 27 | 0.444 | 0.00-0.45 | 1.052 | 1.109 | 1.368 | 420.682 | 631.287 | 915.119 | 0.229 | 0.267 | 0.327 | True |
| DKS_Q2 | DKS | 2026-08-25 | event | ts_event | XNAS | 27 | 0.63 | 0.05-0.45 | 1.125 | 1.212 | 1.506 | 291.131 | 421.586 | 733.09 | 0.229 | 0.264 | 0.322 | True |
| META_MUSE_LAUNCH | META | 2026-09-08 | announce | ts_recv | XNAS | 27 | 0.333 | 0.00-0.62 | 1.018 | 1.374 | 3.734 | 391.328 | 577.729 | 1261.665 | 0.211 | 0.251 | 0.304 | True |
| META_MUSE_LAUNCH | META | 2026-09-08 | announce | ts_event | XNAS | 27 | 0.333 | 0.00-0.62 | 1.043 | 1.47 | 3.958 | 345.847 | 535.001 | 1202.772 | 0.215 | 0.249 | 0.312 | True |
| META_MUSE_LAUNCH | META | 2026-09-09 | reaction | ts_recv | EPRL | 27 | 0.444 | 0.00-0.25 | 1.04 | 1.227 | 1.528 | 408.888 | 681.079 | 1329.569 | 0.258 | 0.307 | 0.385 | True |
| META_MUSE_LAUNCH | META | 2026-09-09 | reaction | ts_event | EPRL | 27 | 0.444 | 0.00-0.50 | 0.97 | 1.177 | 1.52 | 365.375 | 550.858 | 1200.69 | 0.255 | 0.305 | 0.38 | False |
| META_MUSE_RALLY | META | 2026-09-21 | event | ts_recv | XNYS | 27 | 0.37 | 0.00-0.11 | 1.126 | 1.237 | 1.301 | 404.404 | 791.458 | 2793.182 | 0.196 | 0.255 | 0.356 | True |
| META_MUSE_RALLY | META | 2026-09-21 | event | ts_event | XNYS | 27 | 0.481 | 0.00-0.22 | 1.16 | 1.325 | 1.419 | 338.501 | 578.385 | 2231.119 | 0.232 | 0.294 | 0.366 | True |
| META_CONNECT | META | 2026-09-24 | event | ts_recv | EPRL | 27 | 0.333 | 0.00-0.30 | 1.184 | 1.556 | 2.16 | 396.245 | 747.188 | 2024.748 | 0.195 | 0.234 | 0.303 | True |
| META_CONNECT | META | 2026-09-24 | event | ts_event | EDGA | 27 | 0.222 | 0.00-0.35 | 1.199 | 1.652 | 2.369 | 361.542 | 589.607 | 1744.72 | 0.201 | 0.237 | 0.302 | True |
| META_Q3 | META | 2026-10-21 | announce | ts_recv | BATS | 27 | 0.222 | 0.00-0.57 | 1.463 | 2.374 | 4.002 | 410.172 | 865.869 | 2864.507 | 0.173 | 0.215 | 0.297 | True |
| META_Q3 | META | 2026-10-21 | announce | ts_event | BATS | 27 | 0.333 | 0.00-0.57 | 1.451 | 2.236 | 4.421 | 359.28 | 615.549 | 1982.177 | 0.205 | 0.245 | 0.318 | True |
| META_Q3 | META | 2026-10-22 | reaction | ts_recv | XNYS | 27 | 0.519 | 0.00-0.25 | 1.393 | 1.514 | 1.562 | 405.818 | 803.681 | 3543.91 | 0.174 | 0.223 | 0.313 | True |
| META_Q3 | META | 2026-10-22 | reaction | ts_event | XNYS | 27 | 0.519 | 0.00-0.25 | 1.447 | 1.708 | 1.833 | 386.969 | 689.514 | 2755.157 | 0.209 | 0.256 | 0.342 | True |
| GOOGL_Q3 | GOOGL | 2026-10-28 | announce | ts_recv | EDGA | 27 | 0.259 | 0.00-1.00 | 1.839 | 2.645 | 2.222 | 459.605 | 844.593 | 7215.458 | 0.115 | 0.147 | 0.226 | True |
| GOOGL_Q3 | GOOGL | 2026-10-28 | announce | ts_event | EDGA | 27 | 0.333 | 0.00-1.00 | 1.883 | 3.295 | 2.617 | 386.858 | 682.338 | 4768.04 | 0.116 | 0.145 | 0.219 | True |
| AMZN_Q3 | AMZN | 2026-10-29 | announce | ts_recv | EPRL | 27 | 0.519 | 0.00-0.20 | 1.246 | 1.173 | 1.186 | 295.572 | 481.388 | 771.482 | 0.284 | 0.356 | 0.426 | True |
| AMZN_Q3 | AMZN | 2026-10-29 | announce | ts_event | EPRL | 27 | 0.444 | 0.00-0.20 | 1.203 | 1.292 | 1.442 | 241.969 | 368.778 | 616.755 | 0.296 | 0.363 | 0.444 | True |
| GOOGL_Q3 | GOOGL | 2026-10-29 | reaction | ts_recv | EDGA | 27 | 0.296 | 0.00-0.25 | 1.428 | 2.223 | 2.569 | 389.494 | 920.548 | 9730.704 | 0.172 | 0.233 | 0.35 | True |
| GOOGL_Q3 | GOOGL | 2026-10-29 | reaction | ts_event | EDGA | 27 | 0.296 | 0.00-0.25 | 1.481 | 2.582 | 2.7 | 346.52 | 840.002 | 9085.873 | 0.176 | 0.238 | 0.344 | True |
| INTC_Q3 | INTC | 2026-10-29 | announce | ts_recv | XNYS | 27 | 0.444 | 0.00-0.10 | 1.189 | 1.146 | 1.158 | 289.834 | 402.204 | 1020.341 | 0.395 | 0.486 | 0.629 | True |
| INTC_Q3 | INTC | 2026-10-29 | announce | ts_event | XNYS | 27 | 0.444 | 0.00-0.10 | 1.202 | 1.28 | 1.342 | 186.171 | 300.076 | 777.049 | 0.399 | 0.474 | 0.595 | True |
| AMZN_Q3 | AMZN | 2026-10-30 | reaction | ts_recv | EPRL | 27 | 0.556 | 0.00-0.15 | 1.48 | 1.75 | 1.288 | 345.955 | 703.548 | 3376.8 | 0.2 | 0.248 | 0.338 | True |
| AMZN_Q3 | AMZN | 2026-10-30 | reaction | ts_event | EPRL | 27 | 0.556 | 0.00-0.25 | 1.551 | 1.91 | 1.453 | 278.445 | 479.122 | 1999.008 | 0.217 | 0.266 | 0.358 | True |
| INTC_Q3 | INTC | 2026-10-30 | reaction | ts_recv | XNYS | 27 | 0.333 | 0.00-0.15 | 1.206 | 1.223 | 1.433 | 285.828 | 391.432 | 523.345 | 0.522 | 0.621 | 0.75 | True |
| INTC_Q3 | INTC | 2026-10-30 | reaction | ts_event | XNYS | 27 | 0.333 | 0.00-0.15 | 1.225 | 1.4 | 1.844 | 170.726 | 216.72 | 443.148 | 0.523 | 0.637 | 0.766 | True |
| AAPL_Q4 | AAPL | 2026-11-02 | announce | ts_recv | XNYS | 27 | 0.333 | 0.00-0.42 | 1.315 | 1.395 | 1.51 | 462.779 | 597.779 | 1625.438 | 0.243 | 0.293 | 0.376 | True |
| AAPL_Q4 | AAPL | 2026-11-02 | announce | ts_event | XNYS | 27 | 0.333 | 0.00-0.42 | 1.377 | 1.564 | 1.645 | 331.062 | 500.161 | 1623.229 | 0.249 | 0.304 | 0.383 | True |
| NVDA_CEO_EXIT | NVDA | 2026-11-12 | event | ts_recv | BATY | 27 | 0.444 | 0.00-0.20 | 1.252 | 1.281 | 1.075 | 451.573 | 1050.35 | 7075.756 | 0.333 | 0.461 | 0.637 | True |
| NVDA_CEO_EXIT | NVDA | 2026-11-12 | event | ts_event | BATY | 27 | 0.444 | 0.00-0.25 | 1.236 | 1.409 | 1.039 | 325.866 | 860.844 | 6905.588 | 0.341 | 0.459 | 0.628 | True |
| NVDA_SELLOFF | NVDA | 2026-11-20 | event | ts_recv | XNYS | 27 | 0.444 | 0.00-0.25 | 1.08 | 1.008 | 0.637 | 404.501 | 1169.299 | 12302.549 | 0.327 | 0.46 | 0.652 | False |
| NVDA_SELLOFF | NVDA | 2026-11-20 | event | ts_event | XNYS | 27 | 0.444 | 0.00-0.35 | 1.126 | 1.013 | 0.634 | 302.76 | 1003.775 | 12701.686 | 0.306 | 0.444 | 0.637 | False |
| NVDA_CEO_RETURN | NVDA | 2026-11-23 | event | ts_recv | EDGA | 27 | 0.222 | 0.00-0.35 | 1.331 | 1.389 | 1.039 | 579.054 | 2363.14 | 25837.022 | 0.166 | 0.259 | 0.424 | True |
| NVDA_CEO_RETURN | NVDA | 2026-11-23 | event | ts_event | EDGA | 27 | 0.222 | 0.00-0.40 | 1.369 | 1.507 | 1.019 | 374.25 | 1936.671 | 21095.747 | 0.156 | 0.25 | 0.416 | True |

## Reading these numbers
- The unit is the event; intervals are 90% bootstrap intervals over events. Few events means wide intervals.
- Matched latencies are conditional on the follower reaching the price within 10 ms (B3, B6 test this).
- Big moves are found from the data (20 largest 10-second moves of the consensus midpoint).
- 'Leader' and 'first' mean moved first, not caused the move. The NBBO uses the loaded venues only.
- ts_recv includes each feed's path to Databento; ts_event compares different exchanges' clocks.
- Controls are one week earlier by rule; check the control's own biggest moves before calling it quiet.
- Extended-hours outputs are in outputs/events/*/extended; stale quotes make inside-quote shares there
  unreliable, so the bars use regular hours only.
