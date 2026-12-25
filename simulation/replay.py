"""Joint finishing-order scenarios from conditional pace and a single exit draw."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve

from backtest.run import SOURCE, ranks
from comparison.study import calibration, race_scores
from reliability.models import archive, design, survival

OUT = Path(__file__).parent
N = 10000
KEY = ["year", "round", "driver"]
IDS = ["driverId", "constructorId", "engineManufacturerId"]
BASE = ["grid", "forest", "ridge"]
ARMS = ["no_exits", "field", "joint"]


def entries(results):
    raw = pd.read_csv(SOURCE).rename(columns={"rnd": "round"})
    ids = pd.read_csv("intelligence/entries.csv", usecols=KEY + IDS + ["kind"])
    rows = raw.merge(ids[ids.kind == "R"], on=KEY, how="left", validate="1:1")
    if rows[IDS].isna().any().any():
        raise ValueError("Missing entrant identity")
    rows = rows.merge(
        results[["year", "round", "driverId", "cause"]],
        on=["year", "round", "driverId"],
        how="left",
        validate="1:1",
    )
    rows["start"] = rows.grid.mask(rows.grid.eq(0), 99)
    rows["car"] = rows.team + "_" + rows.year.astype(str)
    return rows.sort_values(["date", "start", "driver"]).reset_index(drop=True)


def conditional(history, test):
    # Remove exits before computing BOTH ranks. No free gains from retired rivals.
    train = history[
        history.cause.eq("none") & history.status.isin(["Finished", "Lapped"])
    ].copy()
    groups = train.groupby("date")
    size = groups.driver.transform("size")
    if size.min() < 2:
        raise ValueError("Insufficient finisher field")
    train["start"] = 1 + 19 * groups.cumcount() / (size - 1)
    target = 1 + 19 * (groups.finish.rank() - 1) / (size - 1)
    terms = ["team", "car", "driver"]
    x = design(train, terms)
    z = design(test.assign(start=10.5), terms).reindex(columns=x.columns, fill_value=0)
    # Gaussian partial pooling with SD 3 for pace noise and 1.5 for level effects.
    penalty = np.where(x.columns.isin(["intercept", "grid"]), 0.09, 4.0)
    beta = solve(x.T @ x + np.diag(penalty), x.T @ target, assume_a="pos")
    train["resid"] = target - x @ beta
    profiles = np.array(
        [
            np.interp(np.linspace(1, 20, 101), race.start, race.resid)
            for _, race in train.groupby("date")
        ]
    )
    return (z @ beta).to_numpy(), beta[1], profiles - profiles.mean(axis=0)


def scenarios(curve, offset, slope, profiles, random):
    u, tie, index = random
    if not (
        np.isfinite(curve).all()
        and (curve >= 0).all()
        and (curve <= 1).all()
        and (np.diff(curve, axis=1) <= 0).all()
    ):
        raise ValueError("Invalid survival probabilities")
    # One uniform maps to one absorbing interval or survival through all five.
    stage = np.sum(u[:, :, None] < curve[None, :, :], axis=2)
    alive = stage == 5
    slot = (alive.cumsum(axis=1) - 1) / np.maximum(
        1, alive.sum(axis=1, keepdims=True) - 1
    )
    slot = np.maximum(slot, 0)
    profile = profiles[index[:, None], np.rint(slot * 100).astype(int)]
    pace = offset + slope * (slot - 0.5) * 1.9 + profile
    # Offset beyond the largest survivor score so late exits always beat earlier exits.
    score = np.where(alive, pace, pace.max(axis=1, keepdims=True) + 5 - stage + tie)
    return ranks(score), stage


def race(history, test, prior, n=N, seed=42):
    if history.date.max() >= test.date.min() or prior.year.max() >= test.year.min():
        raise ValueError("History reaches forecast date")
    offset, slope, profiles = conditional(history, test)
    rng = np.random.default_rng(
        [seed, int(test.year.iloc[0]), int(test["round"].iloc[0])]
    )
    random = (
        rng.random((n, len(test))),
        rng.random((n, len(test))),
        rng.integers(len(profiles), size=n),
    )
    for name in ARMS:
        curve = (
            np.ones((len(test), 5))
            if name == "no_exits"
            else survival(prior, test[IDS], name == "joint")[:, :5]
        )
        draws, stage = scenarios(curve, offset, slope, profiles, random)
        low, high = np.quantile(draws, [0.1, 0.9], axis=0, method="nearest")
        yield test[["date", "driver"]].assign(
            model=name,
            predicted=ranks(draws.mean(axis=0)),
            expected=draws.mean(axis=0),
            win=(draws == 1).mean(axis=0),
            podium=(draws <= 3).mean(axis=0),
            top10=(draws <= 10).mean(axis=0),
            low=low,
            high=high,
            risk=1 - curve[:, -1],
            exit_share=(stage < 5).mean(axis=0),
        )


def replay(data, results, seed=42):
    for date, test in data[data.year.between(2024, 2026)].groupby("date"):
        year = test.year.iloc[0]
        prior = results[results.year.between(year - 5, year - 1)]
        yield from race(
            data[data.date < date],
            test.drop(columns=["finish", "status", "cause"]),
            prior,
            seed=seed,
        )


def contrasts(scores):
    refs = BASE + ARMS[:-1]
    tail = 0.025 / (2 * len(refs))
    for metric in ["mae", "brier"]:
        table = scores.pivot(index="date", columns="model", values=metric)
        if table.isna().any().any():
            raise ValueError("Incomplete score pairing")
        for ref in refs:
            diff = (table[ref] - table.joint).to_numpy()
            means = (
                np.random.default_rng(42).choice(diff, (20000, len(diff))).mean(axis=1)
            )
            lo, hi, adj_lo, adj_hi = np.quantile(means, [0.025, 0.975, tail, 1 - tail])
            yield {
                "metric": metric,
                "reference": ref,
                "gain": diff.mean(),
                "low": lo,
                "high": hi,
                "adjusted_low": adj_lo,
                "adjusted_high": adj_hi,
            }


def main():
    results = archive()
    data = entries(results)
    sim = pd.concat(replay(data, results), ignore_index=True)
    keys = ["date", "driver"]
    sim = sim.merge(data[keys + ["finish"]], on=keys, validate="m:1", how="left")
    bench = pd.read_csv("comparison/predictions.csv")
    bench = bench[bench.model.isin(BASE)]
    for _, group in pd.concat([sim, bench]).groupby("model"):
        pd.testing.assert_series_equal(
            group.set_index(keys).finish.sort_index(),
            bench[bench.model == "grid"].set_index(keys).finish.sort_index(),
        )
    all_rows = pd.concat([bench, sim], ignore_index=True)
    scores = race_scores(all_rows)
    bins = calibration(all_rows)
    summary = scores.groupby("model").mean(numeric_only=True)
    summary["ece"] = bins.contribution.groupby(level=0).sum()
    paired = pd.DataFrame(contrasts(scores))
    annual = scores.groupby([scores.date.str[:4].rename("year"), "model"]).mean(
        numeric_only=True
    )
    for name, frame in [
        ("predictions", sim),
        ("metrics", summary.reset_index()),
        ("paired", paired),
        ("annual", annual.reset_index()),
        ("races", scores),
        ("calibration", bins.reset_index()),
    ]:
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6f")
    print(summary.to_string(), paired.to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
