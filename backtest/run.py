"""Pre-race ranking and empirical race replay. Run from the repository root."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .ingest import SOURCE, validate

FEATURES = ["start", "qual", "driver_form", "team_form", "track_form", "risk", "temp", "wet"]


def features(raw):
    data = raw.sort_values(["date", "driver"]).reset_index(drop=True).copy()
    data["start"] = data.grid.mask(data.grid == 0, data.groupby("date").grid.transform("size")+1)
    data["qual"] = data.qualifying.fillna(data.start)
    data["incident"] = ~data.status.str.match(r"^(Finished|Lapped|\+)")
    data["gain"] = data.start - data.finish
    # Collapse team mates before rolling to exclude both current race outcomes.
    for name, keys, field, window, default in [
        ("driver_form", ["driver"], "finish", 6, 10.5),
        ("team_form", ["team"], "finish", 6, 10.5),
        ("track_form", ["driver", "circuit"], "gain", 3, 0),
        ("risk", ["team"], "incident", 10, .12),
    ]:
        history = data.groupby(["date", *keys], as_index=False)[field].mean()
        history[name] = history.groupby(keys)[field].transform(
            lambda s: s.shift().rolling(window, min_periods=1).mean())
        data = data.merge(history[["date", *keys, name]], on=["date", *keys], validate="m:1")
        data[name] = data[name].fillna(default)
    return data


def ranks(scores):
    return np.argsort(np.argsort(scores, axis=-1, kind="stable"), axis=-1, kind="stable") + 1


def predict(train, test, cols):
    model = RandomForestRegressor(n_estimators=160, min_samples_leaf=20, random_state=42)
    model.fit(train[cols], train.finish)
    return model.predict(test[cols])


def shocks(train, size):
    # Preserve joint upsets, matching historical changes by ordered grid slot.
    rows = []
    for _, race in train.groupby("date"):
        ordered = race.sort_values(["start", "driver"])
        delta = ordered.finish.to_numpy() - np.arange(1, len(ordered)+1)
        rows.append(np.interp(np.linspace(0, 1, size), np.linspace(0, 1, len(delta)), delta) * size / len(delta))
    a = np.array(rows)
    return a - a.mean(axis=0)


def replay(scores, noise):
    return ranks(np.asarray(scores)[None, :] + noise[:, :len(scores)])


def fold(data, year):
    train = data[data.year < year]
    test = data[data.year == year].sort_values(["date", "start", "driver"]).copy()
    if train.date.max() >= test.date.min():
        raise ValueError("Training dates overlap evaluation")
    for name, cols in [("form", FEATURES[:4]), ("model", FEATURES)]:
        test[name] = predict(train, test, cols)
    # Leave one group out and refit for held-out importance.
    for name, omit in {"grid": ["start"], "qualifying": ["qual"], "driver": ["driver_form"],
                       "constructor": ["team_form", "risk"], "circuit": ["track_form"],
                       "weather": ["temp", "wet"]}.items():
        test["omit_" + name] = predict(train, test, [c for c in FEATURES if c not in omit])
    noises = {n: shocks(train, n) for n in test.groupby("date").size().unique()}
    for _, race in test.groupby("date"):
        race = race.copy()
        race["baseline"] = np.arange(1, len(race)+1)
        for name in ("model", "baseline"):
            sim = replay(race[name], noises[len(race)])
            race[name + "_podium"] = (sim <= 3).mean(axis=0)
            if name == "model":
                race["low"], race["high"] = np.quantile(sim, [.1, .9], axis=0, method="nearest")
        for name in ["model", "form", *test.filter(regex="^omit_").columns]:
            race[name] = ranks(race[name])
        yield race


def adapt(out):
    """Select a grid/model blend using only completed evaluation races."""
    weights = np.arange(5) / 4
    history = []
    for _, race in out.groupby("date"):
        race = race.copy()
        candidates = ranks(np.outer(1-weights, race.baseline) + np.outer(weights, race.model))
        chosen = np.argmin(np.mean(history[-10:], axis=0)) if history else 0
        race["weight"] = weights[chosen]
        race["adaptive"] = candidates[chosen]
        history.append(np.abs(candidates - race.finish.to_numpy()).mean(axis=1))
        yield race


def summary(out):
    errors = {}
    for name in ["baseline", "form", "model", "adaptive", *out.filter(regex="^omit_").columns]:
        errors[name] = (out[name]-out.finish).abs().groupby(out.date).mean()
    gain = errors["baseline"] - errors["model"]
    rng = np.random.default_rng(42)
    ci = np.quantile(rng.choice(gain, (10000, len(gain))).mean(axis=1), [.025, .975])
    podium = (out.finish <= 3).astype(float)
    return dict(races=len(gain), entries=len(out), wins=int((gain > 0).sum()),
                ties=int((gain == 0).sum()), gain=gain.mean(), ci=ci.tolist(),
                mae={k: v.mean() for k, v in errors.items()},
                brier={k: ((out[k+"_podium"]-podium)**2).mean() for k in ["baseline", "model"]},
                coverage=out.finish.between(out.low, out.high).mean())


def main():
    raw = pd.read_csv(SOURCE)
    validate(raw.fillna("").to_dict("records"))
    data = features(raw)
    out = pd.concat([race for year in (2024, 2025, 2026) for race in fold(data, year)])
    out = pd.concat(list(adapt(out)))
    out[["low","high"]] = out[["low","high"]].astype(int)
    report = {str(y): summary(group) for y, group in out.groupby("year")}
    report["all"] = summary(out)
    Path("backtest/metrics.json").write_text(json.dumps(report, indent=2)+"\n")
    out.drop(columns=out.filter(regex="^omit_").columns).to_csv("backtest/predictions.csv",
                                                               index=False, float_format="%.8f")
    columns = "year rnd date circuit temp wet driver team grid qualifying finish status baseline form model adaptive weight model_podium baseline_podium low high".split()
    payload = dict(metrics=report, rows=json.loads(out[columns].to_json(orient="records", double_precision=6)))
    page = Path("backtest/dashboard.html").read_text()
    Path("docs/index.html").write_text(page.replace("/*DATA*/", json.dumps(payload).replace("</", "<\\/")))
    print(json.dumps(report["all"], indent=2))


if __name__ == "__main__":
    main()
