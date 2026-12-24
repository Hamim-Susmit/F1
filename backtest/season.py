"""Prospective race log. The supplied start must be the official UTC start."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .ingest import SOURCE, entries, sessions, weather, CACHE
from .run import adapt, FEATURES, features, predict, ranks, replay, shocks

LOG = Path("forecasts")
FIELDS = "driver team grid qualifying temp wet".split()


def prepare(rnd):
    for pattern in ("*2027_qualifying*", "*sessions?year=2027*"):
        for cached in CACHE.glob(pattern):
            cached.unlink()
    selected = [(race, row) for race, row in entries(2027, "qualifying")
                if int(race["round"]) == rnd]
    if not selected:
        raise ValueError("Qualifying pending")
    race = selected[0][0]
    _, temp, wet = weather(race, sessions(2027))
    rows = [dict(driver=row["Driver"]["driverId"], team=row["Constructor"]["constructorId"],
                 grid="", qualifying=row["position"], temp=temp, wet=wet)
            for _, row in selected]
    path = Path(f"grid-{rnd:02}.csv")
    pd.DataFrame(rows).to_csv(path, index=False, mode="x")
    print(path, race["date"], race["time"], race["Circuit"]["circuitId"])


def freeze(grid, start, rnd, circuit, now, root=LOG):
    if start.tzinfo is None or start.utcoffset().total_seconds() != 0 or start.year != 2027:
        raise ValueError("Supply a 2027 UTC race start")
    if now >= start or rnd < 1 or not circuit.strip():
        raise ValueError("Closed or invalid event")
    if set(grid.columns) != set(FIELDS) or grid.drop(columns="qualifying").isna().any().any():
        raise ValueError(FIELDS)
    grid = grid.assign(qualifying=grid.qualifying.fillna(grid.grid))
    n = len(grid)
    if (not 16 <= n <= 26 or grid.driver.nunique() != n
            or sorted(grid.grid) != list(range(1, n+1))
            or grid.temp.nunique() != 1 or not grid.temp.between(-10, 85).all()
            or grid.wet.nunique() != 1 or not grid.wet.isin([0, 1]).all()
            or not grid.qualifying.isin(range(1, 27)).all()):
        raise ValueError("Check field, qualifying and qualifying weather")
    history = pd.read_csv(SOURCE)
    prior = []
    previous = [pd.read_csv(SOURCE.with_name("predictions.csv"))]
    for i in range(1, rnd):
        scored = json.loads((root / f"2027-{i:02}-score.json").read_text())
        if scored["date"] >= start.date().isoformat():
            raise ValueError("Invalid race chronology")
        prior.extend(scored["history"])
        earlier = root / f"2027-{i:02}.json"
        if hashlib.sha256(earlier.read_bytes()).hexdigest() != scored["forecast_sha256"]:
            raise ValueError("Earlier forecast has changed")
        picks = pd.DataFrame(json.loads(earlier.read_text())["predictions"])
        results = pd.DataFrame(scored["history"])[["driver", "finish", "date"]]
        previous.append(picks.merge(results, on="driver").rename(columns={"grid": "baseline"}))
    event = grid.assign(year=2027, rnd=rnd, date=start.date().isoformat(), circuit=circuit,
                        finish=np.nan, status="Pending")
    data = features(pd.concat([history, pd.DataFrame(prior), event], ignore_index=True))
    train = data[data.year < 2027]
    test = data[data.date == start.date().isoformat()].sort_values("grid")
    scores = predict(train, test, FEATURES)
    sim = replay(scores, shocks(train, n))
    result = test[FIELDS].copy()
    result["model"] = ranks(scores)
    result["form"] = ranks(predict(train, test, FEATURES[:4]))
    # The placeholder finish enters history only after this round's blend is chosen.
    previous.append(result.rename(columns={"grid":"baseline"}).assign(
        date=start.date().isoformat(), finish=np.nan))
    inputs = pd.concat([p[["date","baseline","model","finish"]] for p in previous],
                       ignore_index=True)
    blend = list(adapt(inputs))[-1]
    result["adaptive"] = blend.adaptive.to_numpy()
    result["weight"] = blend.weight.to_numpy()
    result["podium"] = (sim <= 3).mean(axis=0)
    result["lo"], result["hi"] = np.quantile(sim, [.1, .9], axis=0, method="nearest")
    record = dict(start=start.isoformat(), issued=now.isoformat(), rnd=rnd, circuit=circuit,
                  snapshot=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  predictions=result.to_dict("records"))
    root.mkdir(exist_ok=True)
    path = root / f"2027-{rnd:02}.json"
    with path.open("x") as file:
        json.dump(record, file, indent=2, allow_nan=False)
    return path


def score(path, results, now):
    record = json.loads(path.read_text())
    start = datetime.fromisoformat(record["start"])
    if not datetime.fromisoformat(record["issued"]) < start < now:
        raise ValueError("Check forecast and race timestamps")
    picks = pd.DataFrame(record["predictions"])
    if set(results.driver) != set(picks.driver) or sorted(results.finish) != list(range(1,len(picks)+1)):
        raise ValueError("Reconcile changed entrants or incomplete results")
    joined = picks.merge(results, on="driver", validate="1:1")
    errors = {k: float((joined[k]-joined.finish).abs().mean()) for k in ["grid","form","model","adaptive"]}
    errors["podium_brier"] = float(((joined.podium-(joined.finish<=3).astype(float))**2).mean())
    history = joined[FIELDS+["finish","status"]].assign(
        year=2027, date=start.date().isoformat(), rnd=record["rnd"], circuit=record["circuit"])
    report = dict(date=start.date().isoformat(), metrics=errors, history=history.to_dict("records"),
                  forecast_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with path.with_name(path.stem+"-score.json").open("x") as file:
        json.dump(report, file, indent=2)
    return errors


def official(record):
    rows = []
    for race, entry in entries(2027, "results"):
        if int(race["round"]) == record["rnd"]:
            if race["Circuit"]["circuitId"] != record["circuit"]:
                raise ValueError("Circuit mismatch")
            rows.append(dict(driver=entry["Driver"]["driverId"], finish=int(entry["position"]),
                             status=entry["status"]))
    if not rows:
        raise ValueError("Results pending. Retry with a fresh cache.")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare").add_argument("round", type=int)
    new = commands.add_parser("freeze")
    new.add_argument("grid", type=Path)
    new.add_argument("start", type=datetime.fromisoformat)
    new.add_argument("round", type=int)
    new.add_argument("circuit")
    commands.add_parser("score").add_argument("file", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.round)
    elif args.command == "freeze":
        print(freeze(pd.read_csv(args.grid), args.start, args.round, args.circuit, datetime.now(timezone.utc)))
    else:
        for cached in Path(".race-cache").glob("*2027_results*"):
            cached.unlink()
        print(score(args.file, official(json.loads(args.file.read_text())), datetime.now(timezone.utc)))
