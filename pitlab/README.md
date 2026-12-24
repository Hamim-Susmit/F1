# Pit stop study

[Save the interactive explorer as HTML](https://raw.githubusercontent.com/Hamim-Susmit/F1/main/docs/stops.html) · [Driver, circuit, team and tyre summaries](summary.csv) · [Adjusted associations](factors.csv) · [Every visit, compressed CSV](stops.csv.gz)

## Results

| Grand Prix sample | Stops | Median gain vs peers | 95% interval | Median six-lap cost |
|---|---:|---:|---:|---:|
| Matched | 6,792 | 1.069 s/lap | 1.003 to 1.129 | 16.590 s |
| Balanced | 6,057 | 1.023 s/lap | 0.962 to 1.084 | 16.758 s |
| Screened | 1,064 | 1.219 s/lap | 1.118 to 1.292 | 16.745 s |

Within the 493-stop adjusted subset from 36 races, an additional stationary second was associated with 1.08 seconds more six-lap cost (95% interval 0.91 to 1.26) and 0.21 fewer places gained (0.05 to 0.36 fewer). Fitting a previously used set was associated with 0.95 seconds more cost (0.09 to 1.80). Its relative pace estimate was −0.15 s/lap (−0.34 to +0.03), which leaves the direction uncertain. The model cannot isolate why a team chose a used set.

The modern sample contains 3,495 Grand Prix visits. Stint boundaries identify 2,938 transitions, and 1,531 stops have stationary timing. Six early 2023 sessions returned no OpenF1 pit feed. Historical lap records still supply their stop windows.

## Two questions, two clocks

A stop can improve lap pace while costing track position. For each visit on lap L, measure the following separately.

| Measure | Definition | Positive means |
|---|---|---|
| Raw pace gain | Median time on L−4 through L−1 minus median on L+2 through L+5 | Driver went faster |
| Relative pace gain | Raw gain minus median gain among nearby drivers staying out | Improved more than peers |
| Six-lap cost | Time on L through L+5 minus six pre-stop median laps, less the same quantity for the median peer | Time still lost |
| Places after five | Position at L−1 minus position at L+5 | Advanced in the field |
| Teammate gain | Driver gain minus the non-stopping teammate's gain when available | Improved more than teammate |
| Finish change | Pre-stop position minus reported final order | Finished further forward |

The pace window omits the in-lap and out-lap. The six-lap clock includes both. Lane time includes transit and differs from stationary service time and estimated time lost. Finish change includes everything that happened afterward. Peer crossings record changes in order, which can occur without an on-track overtake.

## Coverage and selection

[Jolpica](../archive/README.md) supplies the lap and pit history. The 13,303 visits include 13,129 Grand Prix stops and 174 Sprint visits over 2011–2026. The Sprint sample stays separate. The race_date field identifies the weekend's Grand Prix date in the historical source. [OpenF1](https://openf1.org/docs/) adds context for the 93 Grands Prix from 2023 onward. Join the unique race within one calendar day, then car number and stop lap. Compound labels require consecutive stints ending at L and starting at L+1. The same compound can appear on both sides of a tyre change. Age leaving the car includes laps on the old stint and its initial reported age.

- **All recorded** preserves early stops, repeat stops, missing data and retirements. Empty measurements mean unavailable. Absence of an alert is conditional on feed coverage.
- **Matched** requires L≥6, valid observed laps from L−4 through L+5, no other stop on L−5 through L+5, and two or three comparison cars within five positions before the stop. Peers need complete laps and no visit throughout that window. Rank candidates by absolute position difference plus twice the absolute pre-stop pace difference in seconds. These are same-numbered laps, which may occur at different times for lapped drivers.
- **Balanced** also requires pre-stop pace and trend differences of at most two seconds in absolute value and removes known lane-duration disagreements over one second. The trend compares the first two and last two pre-stop laps. The raw matched sample remains available.
- **Screened** additionally requires a known transition, a dry reading within two minutes of the stop, race control coverage and no yellow, red, safety-car or driver penalty notice within eight minutes either way. This screen can discard unrelated alerts and miss a long-running intervention. Post-stop flags and missing completed laps introduce selection. Screened stops represent a subset of race conditions.

All group summaries use Grand Prix data. Driver, year, team, circuit and transition summaries use balanced observations unless explicitly labelled screened. Median pace intervals resample whole race sessions 1,000 times for the primary samples and transitions spanning at least five races. Individual drivers with few visits are especially uncertain.

## Separating correlated changes

The exploratory linear models in [factors.py](factors.py) compare stops within the same race. They jointly include old and new compounds (medium reference), previously used versus fresh incoming set, outgoing age, stationary duration, track temperature, race progress, position and initial pace gap. Each coefficient is a conditional association in seconds per lap, seconds over six laps or positions. Intervals use race-clustered standard errors. There is no correction for multiple comparisons.

Require screened dry compounds, complete measurements, stationary time 1–15 seconds, absolute pace gain up to 8 seconds, absolute six-lap cost up to 90 seconds and at least two retained observations per race. These restrictions affect generalization. Raw comparisons remain in the explorer. Pace change and initial pace gap share pre-stop measurements, so regression toward the mean is possible.

Strategy timing, traffic, fuel, team and driver differences, safety cars and unrecorded repairs all influence these outcomes. A delayed stop cannot establish tyre trouble, chassis damage, a front-wing change, pressure adjustment or a particular penalty. No private setup values are imputed. This study uses post-race information and is isolated from pre-race features.

## Reproduce

Use the repository's Python 3.12 analysis environment from the root. The first command creates a fresh SQLite file and verifies the source archives. The remaining commands are offline.

```bash
python -m backtest.history history.sqlite
python -m pitlab.report history.sqlite
python -m pitlab.factors
python -m pitlab.explorer
python -m unittest pitlab.test_study
```

The compressed context file retains the fields used in the analysis. Control messages are reduced to flag and keyword indicators. To collect fresh feeds in a separate working copy, run `python -m pitlab.snapshot .race-cache/pitlab`. A missing endpoint can stop the refresh. Review coverage before replacing the pinned snapshot. The original study captures missing feeds as empty lists.

The [race clock](../.github/workflows/race-clock.yml) writes a separate pit-study.json for future completed sessions with recorded stops and position updates. Future lap-end position is the most recent reported position by the calculated lap end. The post-race report stores those updates for replay. Missing or ambiguous data can delay publication. Only archived results are shown in the offline explorer.
