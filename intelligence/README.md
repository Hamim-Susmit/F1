# Driver and constructor comparisons · 2023–26

[Session entries](entries.csv) · [Driver seasons](drivers.csv) · [Constructor seasons](constructors.csv) · [Phase 2 criteria](../IDEA.md#phase-2)

## How much does the lap filter matter?

At Interlagos in 2024 Pierre Gasly went from 13th on the grid to ninth at the end of lap one. He then ran a median 13 ms slower than Alpine teammate Esteban Ocon on 55 matched laps. Keeping unusually slow and extreme laps increases the gap to 61 ms. On the same weekend Gasly was 538 ms quicker on matched Sprint laps. Neither estimate isolates driver ability.

| Gasly vs Ocon | Session evidence | Grid → lap 1 | Matched laps | Gap (ms) | Broader sample (ms) |
|---|---|---:|---:|---:|---:|
| Bahrain 2024 GP | Dry | 20 → 17 | 46 | −294.5 | −294.5 |
| São Paulo 2024 GP | Wet tyres used | 13 → 9 | 55 | +13 | +61 |
| São Paulo 2024 Sprint | Weather unknown | 7 → 7 | 21 | −538 | −576 |
| Australia 2023 GP | Dry, interrupted | 9 → 8 | 44 | −214 | −225 |

Negative gaps mean faster. Filter entries by year, round, kind (R or SR) and driver. For example, use 2024, 21, R and gasly. Join the [Phase 1 crosswalk](../engineering/crosswalk.sql) on year, round, kind and driver_ref. The same driver and lap numbers in [Jolpica timing](../pitlab/study.py) supply the comparisons.

## Coverage

| Session group | Sessions | Entries | Grid to lap 1 | Field pace | Paired pace |
|---|---:|---:|---:|---:|---:|
| Dry GP | 70 | 1,433 | 1,354 | 1,374 | 1,320 |
| Wet-tyre GP | 11 | 226 | 204 | 212 | 200 |
| GP with rain signal only | 10 | 204 | 185 | 193 | 182 |
| GP with unknown conditions | 2 | 42 | 39 | 37 | 34 |
| Sprint | 24 | 492 | 361 | 374 | 360 |

Five 2023 Sprints lack lap positions and have at most one timing per driver. Only round 9 supports teammate comparisons that year among Sprints. Missing measurements stay blank. Counts include source entries even without usable timing.

## Reading the estimates

- **Conditions** use one OpenF1 GP within one day of the calendar date. An intermediate or wet stint takes precedence over sensor signals. Otherwise any rain reading means rain-signal. Dry requires only slicks and only zero rainfall readings in available samples. Sparse observations can miss rain. Sprint weather stays unknown. These are session labels, never lap-level weather.
- **Qualifying** uses F1DB qualifying rank before grid changes. Positive advantage means qualifying ahead of the other car in an exact two-driver pairing. A win requires a positive difference. Interquartile ranges require three observations. Positive start gain means places gained from numeric grid to lap one, including effects of retirements and incidents. It cannot identify overtakes.
- **Broader pace** drops lap one, missing or deleted times, recorded pit laps and the following lap. Require at least eight timed cars after exclusions. Field pace is the median percentage difference from that lap's median. Teammate pace is the median time difference in milliseconds on equal lap numbers for two-car teams. Lapped drivers can encounter different conditions.
- **Screened pace** also removes laps with a field median above 107% of the session's typical lap median and individual times outside 93–107% of their lap median. Both estimates require five observations per metric. The heuristic can remove weather transitions and retain incidents. It does not identify exact neutralization windows.
- **Season summaries** take medians over available driver entries with equal weight, split by format and conditions. Driver rows separate constructors. Constructor rows separate engine suppliers and include observed stationary service seconds from [Pit Lab](../pitlab/README.md). Long repairs and penalties can affect service spread. A zero count means no measured service. Compare circuit layouts in entries before attributing a trend to upgrades.

## Reproduce from the repository root

Use the pinned backtest requirements and archived inputs.

```sh
python -m backtest.history history.sqlite
python -m pitlab.report history.sqlite
python -m intelligence.report history.sqlite
python -m unittest intelligence.test_report
git diff --exit-code -- intelligence/*.csv
```

These post-session measurements are excluded from the live prediction pipeline. Next, align tyre ages and race-control windows with timed laps and compare exclusions against this baseline.
