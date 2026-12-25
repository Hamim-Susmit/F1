"""Rolling GP model screening. All results are retrospective."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRanker, XGBRegressor

from backtest.run import (
    FEATURES,
    SOURCE,
    features,
    predict,
    ranks,
    replay,
    shocks,
    validate,
)

OUT = Path(__file__).parent
CANDIDATES = ("ridge", "xgb", "lgb", "ranker")
REFERENCES = ("grid", "forest")
DRAWS = 20000


def elo(data):
    ratings = defaultdict(lambda: 1500.0)
    scores = pd.Series(index=data.index, dtype=float)
    for _, race in data.groupby("date"):
        r = np.array([ratings[d] for d in race.driver])
        scores.loc[race.index] = -r
        y = race.finish.to_numpy()
        expected = 1 / (1 + 10 ** ((r[None, :] - r[:, None]) / 400))
        actual = (y[:, None] < y[None, :]).astype(float)
        np.fill_diagonal(actual, 0.5)
        for d, change in zip(
            race.driver, 32 * (actual - expected).sum(axis=1) / (len(r) - 1)
        ):
            ratings[d] += change
    return scores


def fold(data, year):
    train = data[data.year < year]
    test = data[data.year == year].sort_values(["date", "start", "driver"]).copy()
    if train.empty or test.empty or train.date.max() >= test.date.min():
        raise ValueError("Invalid time split")
    x, z = train[FEATURES], test[FEATURES]
    y = train.finish
    test["grid"] = test.groupby("date").cumcount() + 1
    test["recent"] = test.driver_form
    test["forest"] = predict(train, test, FEATURES)
    test["no_weather"] = predict(train, test, FEATURES[:-2])
    test["ridge"] = (
        make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(x, y).predict(z)
    )
    args = {
        "n_estimators": 80,
        "max_depth": 3,
        "learning_rate": 0.05,
        "random_state": 42,
        "n_jobs": 1,
    }
    test["xgb"] = XGBRegressor(**args).fit(x, y).predict(z)
    test["lgb"] = (
        LGBMRegressor(
            **args, num_leaves=8, verbosity=-1, deterministic=True, force_col_wise=True
        )
        .fit(x, y)
        .predict(z)
    )
    model = XGBRanker(**args, objective="rank:pairwise")
    model.fit(
        x,
        train.groupby("date").finish.transform("max") - y,
        group=train.groupby("date").size().to_numpy(),
    )
    test["ranker"] = -model.predict(z)
    noise = {n: shocks(train, n) for n in test.groupby("date").size().unique()}
    for date, race in test.groupby("date"):
        for name in (*REFERENCES, *CANDIDATES, "recent", "elo", "no_weather"):
            scores = race[name].to_numpy()
            if not np.isfinite(scores).all():
                raise ValueError((date, name))
            order = ranks(scores)
            # Put ordinal scores on a position scale before applying grid shocks.
            sim = replay(
                order if name in ("elo", "ranker") else scores, noise[len(race)]
            )
            low, high = np.quantile(sim, [0.1, 0.9], axis=0, method="nearest")
            yield race[["year", "date", "circuit", "driver", "finish"]].assign(
                model=name,
                predicted=order,
                podium=(sim <= 3).mean(axis=0),
                low=low,
                high=high,
                new_circuit=~race.circuit.isin(train.circuit),
            )


def race_scores(rows):
    records = []
    for (date, name), group in rows.groupby(["date", "model"]):
        p = group.predicted.to_numpy()
        y = group.finish.to_numpy()
        a, b = np.triu_indices(len(y), 1)
        records.append(
            {
                "date": date,
                "model": name,
                "mae": np.abs(p - y).mean(),
                "concordance": ((p[a] < p[b]) == (y[a] < y[b])).mean(),
                "brier": ((group.podium - (y <= 3).astype(float)) ** 2).mean(),
                "coverage": ((group.low <= y) & (y <= group.high)).mean(),
                "width": (group.high - group.low).mean(),
            }
        )
    return pd.DataFrame(records)


def calibration(rows):
    data = rows.assign(
        bin_id=np.minimum((rows.podium * 5).astype(int), 4),
        weight=1 / rows.groupby(["date", "model"]).driver.transform("size"),
    )
    data["forecast"] = data.weight * data.podium
    data["observed"] = data.weight * data.finish.le(3)
    bins = data.groupby(["model", "bin_id"])[["forecast", "observed", "weight"]].sum()
    bins["share"] = bins.weight / bins.groupby(level=0).weight.transform("sum")
    for col in ("forecast", "observed"):
        bins[col] /= bins.weight
    bins["contribution"] = bins.share * (bins.forecast - bins.observed).abs()
    return bins.drop(columns="weight")


def intervals(delta, idx):
    means = delta[idx].mean(axis=1)
    tail = 0.025 / (len(CANDIDATES) * len(REFERENCES))
    lo, hi, adj_low, adj_high = np.quantile(means, [0.025, 0.975, tail, 1 - tail])
    return {
        "gain": delta.mean(),
        "lo": lo,
        "hi": hi,
        "adj_low": adj_low,
        "adj_high": adj_high,
    }


def screen(scores, summary):
    errors = scores.pivot(index="date", columns="model", values="mae")
    if errors.isna().any().any():
        raise ValueError("Missing race score")
    draws = np.random.default_rng(42).integers(len(errors), size=(DRAWS, len(errors)))
    records = []
    for name in CANDIDATES:
        for ref in REFERENCES:
            stats = intervals((errors[ref] - errors[name]).to_numpy(), draws)
            passed = (
                len(errors) >= 60
                and stats["gain"] >= 0.1
                and stats["adj_low"] > 0
                and summary.loc[name, "brier"] <= summary.loc["forest", "brier"] + 0.005
                and summary.loc[name, "ece"] <= summary.loc["forest", "ece"] + 0.01
            )
            records.append(
                dict(candidate=name, reference=ref, **stats, passes_contrast=passed)
            )
    return pd.DataFrame(records)


def main():
    raw = pd.read_csv(SOURCE)
    validate(raw.to_dict("records"))
    data = features(raw)
    data["elo"] = elo(data)
    rows = pd.concat(
        [part for year in range(2024, 2027) for part in fold(data, year)],
        ignore_index=True,
    )
    expected = (
        data[data.year.between(2024, 2026)]
        .set_index(["date", "driver"])
        .finish.sort_index()
    )
    for _, group in rows.groupby("model"):
        pd.testing.assert_series_equal(
            group.set_index(["date", "driver"]).finish.sort_index(), expected
        )
    scores = race_scores(rows)
    events = rows.drop_duplicates("date").set_index("date")
    slices = []
    for label, mask in {
        "unseen": events.new_circuit,
        "seen": ~events.new_circuit,
        "2024-25": events.year.lt(2026),
        "2026": events.year.eq(2026),
    }.items():
        group = scores[scores.date.isin(events.index[mask])].groupby("model")
        slices.append(
            group.mae.agg(["size", "mean"]).reset_index().assign(subset=label)
        )
    pd.concat(slices).to_csv(OUT / "subsets.csv", index=False, float_format="%.6f")
    bins = calibration(rows)
    summary = scores.groupby("model").mean(numeric_only=True)
    summary["ece"] = bins.contribution.groupby(level=0).sum()
    comparisons = screen(scores, summary)
    scores["season"] = scores.date.str[:4]
    annual = scores.groupby(["season", "model"]).mean(numeric_only=True)
    for name, table in [
        ("metrics", summary),
        ("annual", annual),
        ("calibration", bins),
        ("screen", comparisons),
        ("races", scores),
        ("predictions", rows),
    ]:
        table.to_csv(
            OUT / f"{name}.csv",
            index=name in ("metrics", "annual", "calibration"),
            float_format="%.6f",
        )
    print(summary.to_string(), comparisons.to_string(), sep="\n")


if __name__ == "__main__":
    main()
