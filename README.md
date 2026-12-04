# Undervisited Radar — Rank the Next Roblox Breakout

Entry for make.fun `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500, free entry). The program reads one snapshot
(`$MAKEFUN_INPUT_DIR/<id>.in`, default `/input/<id>.in`) and writes a ranked
shortlist of at most 10 eligible game ids
(`$MAKEFUN_OUTPUT_DIR/<id>.out`, default `/output/<id>.out`).

## Method

Two logistic scorers, fitted offline on the 12 public practice snapshots
(weights are the fitted constants in `main.ts`):

- **Mean scorer** — recent level, exponential projection of the last-3-day
  level against the 100,000-visit target, level vs the daily visits still
  needed, live-window growth (days with visits > 0, so fresh launches are
  not divided by pre-release zeros), live and 7-day log-trends, a spike
  penalty, favorites share, session length, age, up-day share, last-day
  jump, and the week's drift.
- **Median scorer** — the same ideas with medians instead of means, so one
  spike day cannot carry a game; plus a smoothed log-trend (slope of a
  3-day rolling median) and the noise of the daily series around its
  log-linear fit. Steady ramps score; spiky series do not.

Their probabilities are averaged. The week kind is read off the established
games (visits ≥ 25,000): their median last-3/first-3 ratio tells whether
the platform is drifting down (dead week → empty list), quiet, normal or
viral — and how many picks the week can support (3 / 6 / 10, the breakout
counts the rules give per kind). A probability floor of 0.05 drops
hopeless picks.

## Results (official kit checker, in-sample)

| case | score | bar 0.4 |
| --- | --- | --- |
| ex1 | 1.000 | pass |
| p01 | 0.000 | fail |
| p02 | 0.191 | fail |
| p03 | 0.704 | pass |
| p04 | 0.450 | pass |
| p05 | 0.420 | pass |
| p06 | 0.567 | pass |
| p07 | 0.492 | pass |
| p08 | 0.867 | pass |
| p09 | 0.382 | fail |
| p10 | 1.000 | pass |
| p11 | 1.000 | pass |
| p12 | 1.000 | pass |

9 of 12 practice weeks pass at bar 0.4 (76/100 on `grade-local`).
Leave-one-snapshot-out (honest): total 6.70/12, 8/12 weeks at bar 0.4 —
the best of five model variants tried (single logistic, ridge on 30-day
gain, adaptive thresholds, fixed-k ensemble).

Weak spots, honestly noted: p01's two breakouts are a 3-day launch whose
last days decline and a near-cap steady grower — both rank outside the top
10 under every variant tried. p09 misses the bar by 0.02.

## Run

```sh
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out node main.ts
```

Node.js 22, no dependencies, no network, deterministic, ~0.2 s per case.
