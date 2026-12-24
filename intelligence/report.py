"""Post-session comparisons from the pinned 2023–26 archive."""

import gzip
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from pitlab.study import historical

OUT = Path(__file__).parent
EVENT = ["year", "round", "kind"]
KEY = EVENT + ["driver"]
PAIR = EVENT + ["constructorId"]
SEASON = ["year", "kind", "conditions"]
SQL = """
WITH results AS (
 SELECT raceId,positionDisplayOrder,'R' kind,gridPositionNumber,qualificationPositionNumber,engineManufacturerId FROM races_race_results
 UNION ALL
 SELECT raceId,positionDisplayOrder,'SR',gridPositionNumber,qualificationPositionNumber,engineManufacturerId FROM races_sprint_race_results
)
SELECT cast(h.year as integer) year,cast(h.round as integer) round,h.kind,h.circuitLayoutId,
 h.driver_ref driver,h.driverId,h.constructorId,r.engineManufacturerId,
 NULLIF(r.gridPositionNumber,'') grid,NULLIF(r.qualificationPositionNumber,'') qualifying,h.state
FROM historical_entry h JOIN results r ON h.raceId=r.raceId AND h.kind=r.kind AND h.source_row=r.positionDisplayOrder
WHERE h.year BETWEEN '2023' AND '2026'
ORDER BY year,round,h.kind,h.driverId
"""


def conditions(data):
    if not data:
        return "unknown"
    rain = {row.get("rainfall") for row in data["weather"]}
    compounds = {row.get("compound") for row in data["stints"]}
    if compounds & {"INTERMEDIATE", "WET"}:
        return "wet-tyres"
    if 1 in rain:
        return "rain-signal"
    if rain == {0} and compounds and compounds <= {"SOFT", "MEDIUM", "HARD"}:
        return "dry"
    return "unknown"


def read_inputs(path):
    with sqlite3.connect(path) as db:
        db.executescript(Path("engineering/crosswalk.sql").read_text())
        entries = pd.read_sql_query(SQL, db)
    if not entries.state.eq("linked").all() or entries.duplicated(KEY).any():
        raise ValueError("Review historical entry links")
    for col in ["grid", "qualifying"]:
        values = pd.to_numeric(entries[col])
        entries[col] = values.where(values > 0)
    laps = historical(path).query("2023 <= year <= 2026").copy()
    with gzip.open("pitlab/sessions.json.gz") as file:
        sessions = json.load(file)
    labels = []
    for row in laps[EVENT + ["race_date"]].drop_duplicates().itertuples():
        if row.kind != "R":
            continue
        dates = [
            date
            for date in sessions
            if abs((pd.Timestamp(date) - pd.Timestamp(row.race_date)).days) <= 1
        ]
        if len(dates) != 1:
            raise ValueError(row)
        labels.append(
            (row.year, row.round, row.kind, dates[0], conditions(sessions[dates[0]]))
        )
    weather = pd.DataFrame(labels, columns=EVENT + ["context_date", "conditions"])
    if weather.context_date.duplicated().any():
        raise ValueError("Duplicate weather match")
    entries = entries.merge(weather, on=EVENT, how="left", validate="m:1")
    entries["conditions"] = entries.conditions.fillna("unknown")
    return entries.drop(columns="state"), laps


def pace(laps, screen):
    """Use a common field sample and only compare teammates on matched laps."""
    x = laps.loc[laps.lap.gt(1) & laps.seconds.gt(0) & ~laps.pit].copy()
    group = EVENT + ["lap"]
    field = x.groupby(group).seconds
    x["median"] = field.transform("median")
    valid = field.transform("size").ge(8)
    x = x[valid].copy()
    if screen:
        typical = x.groupby(EVENT)["median"].transform("median")
        x = x[
            x["median"].le(1.07 * typical)
            & x.seconds.between(0.93 * x["median"], 1.07 * x["median"])
        ].copy()
    x["field_pct"] = 100 * (x.seconds / x["median"] - 1)
    pair = x.groupby(PAIR + ["lap"]).seconds
    x["mate_ms"] = ((x.seconds - pair.transform("mean")) * 2000).where(
        pair.transform("size").eq(2) & x.two
    )
    result = x.groupby(KEY).agg(
        field_laps=("field_pct", "count"),
        field_pct=("field_pct", "median"),
        paired_laps=("mate_ms", "count"),
        mate_ms=("mate_ms", "median"),
    )
    for metric, n in [("mate_ms", "paired_laps"), ("field_pct", "field_laps")]:
        result.loc[result[n] < 5, metric] = float("nan")
    return result


def compare(entries, laps):
    if laps.duplicated(KEY + ["lap"]).any():
        raise ValueError("Duplicate lap")
    entries = entries.copy()
    team = entries.groupby(PAIR).qualifying
    entries["two"] = team.transform("size").eq(2)
    entries["qual_advantage"] = (team.transform("sum") - 2 * entries.qualifying).where(
        entries.two & team.transform("count").eq(2)
    )
    x = laps.merge(
        entries[KEY + ["constructorId", "two"]], on=KEY, how="left", validate="m:1"
    )
    if x.constructorId.isna().any():
        raise ValueError("Unmapped timing row")
    x = x.sort_values(KEY + ["lap"])
    x["pit"] = x.stop_id.notna()
    previous = x.groupby(KEY)
    x["pit"] |= previous.pit.shift(fill_value=False) & previous.lap.diff().eq(1)
    result = entries.drop(columns="two").join(
        x.groupby(KEY).seconds.count().rename("timed_laps"), on=KEY
    )
    result = result.join(
        x[x.lap.eq(1) & x.pos.gt(0)].set_index(KEY).pos.rename("lap1"), on=KEY
    )
    result["start_gain"] = result.grid - result.lap1
    for screen in (True, False):
        result = result.join(
            pace(x, screen).add_prefix("" if screen else "broad_"), on=KEY
        )
    for col in result.filter(regex="_laps$"):
        result[col] = result[col].fillna(0).astype(int)
    return result


def iqr(x):
    return x.quantile(0.75) - x.quantile(0.25) if x.count() >= 3 else None


def summaries(rows):
    metrics = {
        "entries": ("driverId", "size"),
        "starts": ("start_gain", "count"),
        "median_gain": ("start_gain", "median"),
        "scored": ("field_pct", "count"),
        "field_pct": ("field_pct", "median"),
    }
    drivers = rows.groupby(SEASON + ["driverId", "constructorId"]).agg(
        **metrics,
        qual_sessions=("qualifying", "count"),
        qual_median=("qualifying", "median"),
        qual_iqr=("qualifying", iqr),
        qual_pairs=("qual_advantage", "count"),
        qual_wins=("qual_advantage", lambda x: x.gt(0).sum()),
        paired_sessions=("mate_ms", "count"),
        mate_ms=("mate_ms", "median"),
    )
    teams = rows.groupby(SEASON + ["constructorId", "engineManufacturerId"]).agg(
        **metrics, drivers=("driverId", "nunique")
    )
    stops = pd.read_csv("pitlab/stops.csv.gz", usecols=KEY + ["stationary_s"]).dropna(
        subset=["stationary_s"]
    )
    stops = stops.merge(
        rows[KEY + ["conditions", "constructorId", "engineManufacturerId"]],
        on=KEY,
        validate="m:1",
    )
    service = (
        stops.groupby(teams.index.names)
        .stationary_s.agg(["count", "median", iqr])
        .add_prefix("service_")
    )
    teams = teams.join(service)
    teams.service_count = teams.service_count.fillna(0).astype(int)
    return drivers.reset_index(), teams.reset_index()


def main(path):
    rows = compare(*read_inputs(path))
    drivers, teams = summaries(rows)
    for name, frame in [
        ("entries", rows),
        ("drivers", drivers),
        ("constructors", teams),
    ]:
        for col in ["grid", "qualifying", "qual_advantage", "lap1", "start_gain"]:
            if col in frame:
                frame[col] = frame[col].astype("Int64")
        frame.round(4).replace(-0.0, 0.0).to_csv(
            OUT / f"{name}.csv", index=False, float_format="%.4f"
        )
    print(
        rows.groupby(["kind", "conditions"]).agg(
            entries=("round", "size"),
            pace=("field_pct", "count"),
            paired=("mate_ms", "count"),
            starts=("start_gain", "count"),
        )
    )


if __name__ == "__main__":
    main(sys.argv[1])
