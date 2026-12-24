"""Convert previously scored Grands Prix to the seasonal model's field-relative inputs."""
import json
import pandas as pd

from .eras import future_order


def update(folder, score):
    df = pd.DataFrame(score["entries"])
    n = len(df)
    df["x"] = (df.grid-1)/(n-1)
    df["q"] = (df.qualifying-1)/(n-1)
    df["target"] = (df.finish-1)/(n-1)
    df["failure"] = df.status.ne("Finished").astype(float)
    df["movement"] = (df.x-df.target).abs()
    df["driverId"] = df.driver
    df["constructorId"] = df.team
    df["engineManufacturerId"] = "unknown"
    df["raceId"] = folder.name
    df["circuitId"] = score["venue"]
    details = folder/"details.json"
    if details.exists():
        data = json.loads(details.read_text())
        laps = pd.DataFrame(data["laps"])
        if {"lap_duration","lap_number","driver_number"} <= set(laps):
            laps = laps[laps.lap_number.gt(1) & laps.lap_duration.gt(0)].copy()
            laps["gap"] = laps.lap_duration/laps.groupby("lap_number").lap_duration.transform("median")-1
            agg = laps.groupby("driver_number").gap.agg(["median","std","count"])
            agg = agg[agg["count"]>=5]
            df["pace"] = df.number.map(agg["median"])
            df["spread"] = df.number.map(agg["std"])
        if data["pit"]:
            stops = pd.Series([r["driver_number"] for r in data["pit"]]).value_counts()
            df["stops"] = df.number.map(stops).fillna(0)
    return df


def predict_seasonal(root, grid, venue, practice, start):
    history = [pd.read_csv("archive/recent.csv.gz",low_memory=False)]
    for path in sorted(root.glob("*/*/score.json")):
        score = json.loads(path.read_text())
        if score["kind"]=="Race" and score["complete"] and score["date"] < start.date().isoformat():
            history.append(update(path.parent,score))
    ranks = {row["driver_number"]:row.get("position") for row in practice}
    return future_order(pd.concat(history,ignore_index=True),grid,venue,ranks,start)
