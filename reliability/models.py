"""Separate finishing-order and competing retirement risk replays."""

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from backtest.history import EXPECTED, SNAPSHOT
from backtest.run import SOURCE, features, ranks

OUT = Path(__file__).parent
CAUSES = ["technical", "incident", "other"]
# Conservative allowlist. Unclear damage and tyre events stay in other.
TECH = {
    "Engine",
    "Brakes",
    "Gearbox",
    "Suspension",
    "Power unit",
    "Electrical",
    "Hydraulics",
    "Oil leak",
    "Overheating",
    "Power loss",
    "Exhaust",
    "Battery",
    "Water leak",
    "Water pressure",
    "Fuel system",
    "Mechanical",
    "Clutch",
    "Turbo",
    "Oil pressure",
    "Transmission",
    "Driveshaft",
    "Turbocharger",
    "Fuel pressure",
    "Steering",
    "Fuel pump",
    "Electronics",
    "Throttle",
    "Radiator",
    "Coolant leak",
    "Technical defect",
    "Hybrid system",
    "Drivetrain",
    "Spark plugs",
    "Fuel cell",
    "Mechenical",
    "Fuel leak",
    "Cooling system",
    "Differential",
}
INCIDENT = {
    "Collision",
    "Collision damage",
    "Accident",
    "Spun off",
    "Accident damage",
    "Fatal accident",
    "Accident on formation lap",
}


def archive():
    if hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Unexpected F1DB snapshot")
    with zipfile.ZipFile(SNAPSHOT) as z:
        data = pd.read_csv(z.open("f1db-races-race-results.csv"), low_memory=False)
        races = pd.read_csv(z.open("f1db-races.csv"))
    data = data[
        data.year.between(2019, 2026) & ~data.positionText.isin(["DSQ", "DNS", "DNP"])
    ].copy()
    data["distance"] = data.raceId.map(races.set_index("id").laps)
    if data[["distance", "laps"]].isna().any().any() or not data.distance.gt(0).all():
        raise ValueError("Invalid exposure")
    reason = data.reasonRetired
    data["cause"] = np.select(
        [
            reason.isin(TECH),
            reason.isin(INCIDENT),
            reason.notna() | data.positionText.eq("DNF"),
        ],
        CAUSES,
        default="none",
    )
    data["stage"] = np.where(
        data.cause.eq("none"), 5, np.minimum(4, np.floor(5 * data.laps / data.distance))
    ).astype(int)
    return data


def survival(train, test, personal, adaptive=False):
    """Five conditional multinomial hazards, with parallel risks and absorbing exits."""
    alive = np.ones(len(test))
    cumulative = np.zeros((len(test), 3))
    curve = []
    for stage in range(5):
        risk = train[train.stage >= stage]
        counts = pd.DataFrame(
            {c: (risk.cause.eq(c) & risk.stage.eq(stage)).astype(float) for c in CAUSES}
        )
        base = (counts.sum().to_numpy() + 0.5) / (len(risk) + 2)
        hazard = np.tile(base, (len(test), 1))
        if personal:
            # Average three complete distributions so competing risks cannot sum above one.
            parts = []
            for name in ["constructorId", "engineManufacturerId", "driverId"]:
                group = counts.groupby(risk[name])
                sums = group.sum().reindex(test[name], fill_value=0).to_numpy()
                n = group.size().reindex(test[name], fill_value=0).to_numpy()
                parts.append((sums + 40 * base) / (n[:, None] + 40))
            hazard = np.mean(parts, axis=0)
        if adaptive:
            # Update the annual hazard using only earlier rounds of this season.
            events = pd.DataFrame(
                {
                    c: (test.cause.eq(c) & test.stage.eq(stage)).astype(float)
                    for c in CAUSES
                }
            )
            events["exposed"] = test.stage.ge(stage).astype(float)
            prior = (
                events.groupby(test["round"])
                .sum()
                .sort_index()
                .cumsum()
                .shift(fill_value=0)
            )
            prior = prior.reindex(test["round"])
            hazard = (200 * hazard + prior[CAUSES].to_numpy()) / (
                200 + prior[["exposed"]].to_numpy()
            )
        cumulative += alive[:, None] * hazard
        alive *= 1 - hazard.sum(axis=1)
        curve.append(alive.copy())
    return np.column_stack([*curve, cumulative])


def risks(data):
    for year in range(2024, 2027):
        train = data[data.year.between(year - 5, year - 1)]
        test = data[data.year == year]
        for model in ("field", "pooled", "adaptive"):
            out = test[
                [
                    "year",
                    "round",
                    "driverId",
                    "constructorId",
                    "engineManufacturerId",
                    "reasonRetired",
                    "cause",
                    "stage",
                ]
            ].copy()
            out["model"] = model
            out[["s20", "s40", "s60", "s80", "s100", *CAUSES]] = survival(
                train, test, model != "field", adaptive=model == "adaptive"
            )
            yield out


def design(data, terms):
    x = pd.DataFrame(
        {"intercept": 1.0, "grid": (data.start - 10.5) / 10}, index=data.index
    )
    for name in terms:
        dummy = pd.get_dummies(data[name], prefix=name, dtype=float)
        x = pd.concat([x, dummy], axis=1)
    return x


def posterior(train, test, terms):
    """Gaussian model with fixed prior scales. New levels retain their prior."""
    x = design(train, terms)
    z = design(test, terms)
    names = x.columns.union(z.columns, sort=False)
    x = x.reindex(columns=names, fill_value=0).to_numpy()
    z = z.reindex(columns=names, fill_value=0).to_numpy()
    scales = np.array([10 if name in ("intercept", "grid") else 1.5 for name in names])
    precision = x.T @ x / 25 + np.diag(1 / scales**2)
    factor = cho_factor(precision)
    mean = cho_solve(factor, x.T @ train.finish.to_numpy() / 25)
    var = np.diag(cho_solve(factor, np.eye(len(names))))
    effects = pd.DataFrame({"term": names, "mean": mean, "sd": np.sqrt(var)})
    return z @ mean, effects


def orders(raw):
    data = features(raw)
    data["car"] = data.team + "_" + data.year.astype(str)
    data = data.sort_values(["date", "start", "driver"])
    for date, test in data[data.year.between(2024, 2026)].groupby("date"):
        train = data[data.date < date]
        out = test[["date", "driver", "team", "finish"]].copy()
        for name, terms in [
            ("team_only", ["team", "car"]),
            ("crossed", ["team", "car", "driver"]),
        ]:
            scores, effects = posterior(train, test, terms)
            out[name] = ranks(scores)
        effects["date"] = date
        yield out, effects


def paired(frame, base, model):
    delta = (frame[base] - frame[model]).to_numpy()
    means = np.random.default_rng(42).choice(delta, (20000, len(delta))).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "baseline": base,
        "model": model,
        "races": len(frame),
        "base_score": frame[base].mean(),
        "score": frame[model].mean(),
        "gain": delta.mean(),
        "low": lo,
        "high": hi,
    }


def evaluate(ret, order):
    records = []
    for cause in ["all", *CAUSES]:
        target = ret.cause.ne("none") if cause == "all" else ret.cause.eq(cause)
        p = 1 - ret.s100 if cause == "all" else ret[cause]
        errors = (p - target.astype(float)) ** 2
        table = errors.groupby([ret.year, ret["round"], ret.model]).mean().unstack()
        records.append({"metric": cause + "_brier", **paired(table, "field", "pooled")})
        records.append(
            {"metric": cause + "_brier", **paired(table, "pooled", "adaptive")}
        )
    for base in ["grid", "forest", "ridge", "team_only"]:
        errors = (
            order[[base, "crossed"]]
            .sub(order.finish, axis=0)
            .abs()
            .groupby(order.date)
            .mean()
        )
        records.append({"metric": "mae", **paired(errors, base, "crossed")})
    return pd.DataFrame(records)


def checkpoints(ret):
    for (year, model), group in ret.groupby(["year", "model"]):
        for stage, col in enumerate(["s20", "s40", "s60", "s80", "s100"]):
            p = 1 - group[col]
            observed = group.stage.le(stage).astype(float)
            yield {
                "year": year,
                "model": model,
                "distance_pct": 20 * (stage + 1),
                "entries": len(group),
                "events": int(observed.sum()),
                "observed": observed.mean(),
                "predicted": p.mean(),
                "brier": ((p - observed) ** 2).groupby(group["round"]).mean().mean(),
            }


def main():
    ret = pd.concat(risks(archive()), ignore_index=True)
    entries, coeffs = zip(*orders(pd.read_csv(SOURCE)))
    order = pd.concat(entries)
    reference = pd.read_csv("comparison/predictions.csv")
    keys = ["date", "driver", "finish"]
    wide = reference.pivot(index=keys, columns="model", values="predicted")
    order = order.merge(
        wide[["grid", "forest", "ridge"]], on=keys, how="outer", validate="1:1"
    )
    if order.isna().any().any():
        raise ValueError("Unmatched benchmark entry")
    summary = evaluate(ret, order)
    print(summary.to_string(index=False))
    for name, frame in [
        ("checkpoints", pd.DataFrame(checkpoints(ret))),
        ("scores", summary),
        ("retirements", ret),
        ("orders", order),
        ("effects", pd.concat(coeffs)),
    ]:
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
