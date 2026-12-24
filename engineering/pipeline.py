"""Reconcile a complete race weekend, withhold on unresolved identifier conflicts."""

import csv
import json
import math
import sqlite3
import zipfile
from datetime import UTC, datetime

from .providers import FEEDS, ROOT, read

SESSIONS = {
    "Practice 1": "free_practice_1",
    "Practice 2": "free_practice_2",
    "Practice 3": "free_practice_3",
    "Qualifying": "qualifying",
    "Race": "race",
    "Sprint": "sprint_race",
}
TEAMS = {"red bull racing": "red-bull", "haas f1 team": "haas"}
JTEAMS = {"red_bull": "red-bull", "rb": "racing-bulls"}


class Conflict(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise Conflict(reason)


def utc(value):
    dt = datetime.fromisoformat(value)
    require(dt.tzinfo is not None, "timestamp without zone")
    return dt.astimezone(UTC)


def number(x, low, high, nullable=False):
    if x is None and nullable:
        return None
    require(
        type(x) in (int, float) and math.isfinite(x) and low <= x <= high,
        "range or type",
    )
    return x


def unique(rows, keys):
    out = {}
    for r in rows:
        k = tuple(r[key] for key in keys)
        require(k not in out and None not in k, f"duplicate or absent key {k}")
        out[k] = r
    return out


def sources():
    with zipfile.ZipFile(ROOT / "weekend.zip") as bundle:
        return read(bundle, json.loads(bundle.read("manifest.json")))


def records(db):
    db.row_factory = sqlite3.Row
    db.executescript((ROOT / "crosswalk.sql").read_text())
    return dict(
        event=dict(db.execute("SELECT * FROM races WHERE id='1172'").fetchone()),
        historical=[
            dict(r)
            for r in db.execute(
                "SELECT * FROM historical_entry ORDER BY CAST(raceId AS int),kind,CAST(source_row AS int)"
            )
        ],
        sessions={
            name: [
                dict(row)
                for row in db.execute(
                    f"""SELECT a.*, d.abbreviation FROM races_{table}_results a
                    JOIN drivers d ON a.driverId=d.id WHERE a.raceId='1172'
                    ORDER BY CAST(a.positionDisplayOrder AS int)"""
                )
            ]
            for name, table in SESSIONS.items()
        },
    )


def session_key(year, rnd, kind):
    return f"{int(year)}-{int(rnd):02d}-{SESSIONS[kind]}"


def reconcile(f, idata, without=None):
    if without == "OpenF1":
        raise Conflict("missing complete weekend timing")
    if without == "F1DB":
        raise Conflict("missing reviewed layout and entry list")
    event = idata["event"]
    j = (
        f["classification"]["MRData"]["RaceTable"]["Races"][0]
        if without != "Jolpica"
        else None
    )
    days = [
        s
        for s in f["calendar"]
        if s["meeting_key"] == 1302 and not s.get("is_cancelled")
    ]
    require(
        {r["session_name"] for r in days} == set(SESSIONS) - {"Sprint"},
        "calendar incomplete",
    )
    unique(days, ["session_name"])
    unique(days, ["session_key"])
    tables = {
        name: []
        for name in [
            "sessions",
            "entries",
            "laps",
            "stints",
            "stops",
            "weather",
            "control",
            "results",
            "documents",
            "penalties",
            "forecasts",
            "regional",
        ]
    }
    checks = {}
    for s in sorted(days, key=lambda v: v["date_start"]):
        key, kind = s["session_key"], s["session_name"]
        sid = session_key(event["year"], event["round"], kind)
        clock = utc(s["date_start"])
        require(
            s["year"] == int(event["year"]) and s["circuit_key"] == 70,
            "calendar identity",
        )
        prefix = {
            "Practice 1": "freePractice1",
            "Practice 2": "freePractice2",
            "Practice 3": "freePractice3",
            "Qualifying": "qualifying",
            "Race": "",
        }[kind]
        day = event[prefix + "Date" if prefix else "date"]
        hour = event[prefix + "Time" if prefix else "time"]
        require(
            clock == utc(day + "T" + hour + "Z") and clock < utc(s["date_end"]),
            "calendar timestamp conflict",
        )
        tables["sessions"].append(
            dict(
                sid=sid,
                season=s["year"],
                rnd=int(event["round"]),
                kind=kind,
                start=s["date_start"],
                end_at=s["date_end"],
                session_key=key,
                meeting=s["meeting_key"],
                circuit=event["circuitId"],
                layout=event["circuitLayoutId"],
                race_id=event["id"],
            )
        )
        feeds = {n: f[f"{key}-{n}"] for n in FEEDS}
        for n, rows in feeds.items():
            require(isinstance(rows, list) and rows, f"missing feed {key}-{n}")
            require(
                all(v["session_key"] == key and v["meeting_key"] == 1302 for v in rows),
                "session mismatch",
            )
        drivers = unique(feeds["drivers"], ["driver_number"])
        official = idata["sessions"][kind]
        require(len(drivers) == len(official) == 22, "partial grid")
        for row in official:
            car = int(row["driverNumber"])
            person = drivers[car,]
            team = person["team_name"].lower()
            require(
                person["name_acronym"] == row["abbreviation"]
                and TEAMS.get(team, team.replace(" ", "-")) == row["constructorId"],
                "driver or team conflict",
            )
            tables["entries"].append(
                dict(
                    sid=sid,
                    car=car,
                    driver=row["driverId"],
                    team=row["constructorId"],
                    code=row["abbreviation"],
                    source_team=person["team_name"],
                )
            )
        for n in ("laps", "stints", "pit", "session_result"):
            require(
                all((v["driver_number"],) in drivers for v in feeds[n]),
                "unknown driver",
            )
        unique(feeds["laps"], ["driver_number", "lap_number"])
        unique(feeds["pit"], ["driver_number", "lap_number"])
        unique(feeds["stints"], ["driver_number", "stint_number"])
        unique(feeds["weather"], ["date"])
        results = unique(feeds["session_result"], ["driver_number"])
        require(results.keys() == drivers.keys(), "partial results")
        for r in feeds["laps"]:
            nums = [
                number(r[x], 0, 14400, True)
                for x in [
                    "lap_duration",
                    "duration_sector_1",
                    "duration_sector_2",
                    "duration_sector_3",
                ]
            ]
            tables["laps"].append(
                dict(
                    sid=sid,
                    car=r["driver_number"],
                    lap=number(r["lap_number"], 1, 500),
                    seconds=nums[0],
                    s1=nums[1],
                    s2=nums[2],
                    s3=nums[3],
                    observed=r["date_start"],
                )
            )
        for r in feeds["stints"]:
            require(1 <= r["lap_start"] <= r["lap_end"] <= 500, "stint bounds")
            tables["stints"].append(
                dict(
                    sid=sid,
                    car=r["driver_number"],
                    stint=r["stint_number"],
                    start_lap=r["lap_start"],
                    end_lap=r["lap_end"],
                    compound=r["compound"],
                    age=number(r["tyre_age_at_start"], 0, 500, True),
                )
            )
        for r in feeds["pit"]:
            tables["stops"].append(
                dict(
                    sid=sid,
                    car=r["driver_number"],
                    lap=r["lap_number"],
                    lane_s=number(
                        r.get("lane_duration", r.get("pit_duration")), 0, 14400, True
                    ),
                    stationary_s=number(r.get("stop_duration"), 0, 14400, True),
                    observed=r["date"],
                )
            )
        for r in feeds["weather"]:
            tables["weather"].append(
                dict(
                    sid=sid,
                    observed=r["date"],
                    track_c=number(r["track_temperature"], -50, 100, True),
                    air_c=number(r["air_temperature"], -50, 70, True),
                    rain=number(r["rainfall"], 0, 1, True),
                )
            )
        for idx, r in enumerate(feeds["race_control"]):
            tables["control"].append(
                dict(
                    sid=sid,
                    seq=idx,
                    observed=r["date"],
                    category=r["category"],
                    flag=r.get("flag"),
                    car=r.get("driver_number"),
                    message=r["message"],
                )
            )
        for (car,), r in sorted(results.items()):
            tables["results"].append(
                dict(
                    sid=sid,
                    car=car,
                    position=r["position"],
                    completed=r["number_of_laps"],
                    dnf=r["dnf"],
                    dsq=r["dsq"],
                )
            )
        if kind == "Race":
            if j:
                require(
                    j["Circuit"]["circuitId"] == "yas_marina"
                    and int(j["round"]) == 23
                    and utc(j["date"] + "T" + j["time"]) == clock,
                    "Jolpica event conflict",
                )
                jr = unique(j["Results"], ["number"])
                require(len(jr) == len(official), "partial Jolpica")
            for row in official:
                r = results[int(row["driverNumber"]),]
                rank = int(row["positionDisplayOrder"])
                require(
                    (r["position"] == rank or (r["position"] is None and r["dnf"]))
                    and r["number_of_laps"] == int(row["laps"]),
                    "result conflict",
                )
                if j:
                    other = jr[row["driverNumber"],]
                    team = other["Constructor"]["constructorId"]
                    require(
                        other["Driver"]["code"] == row["abbreviation"]
                        and JTEAMS.get(team, team.replace("_", "-"))
                        == row["constructorId"]
                        and other["position"] == str(rank)
                        and other["laps"] == row["laps"]
                        and other["grid"] == row["gridPositionNumber"],
                        "classification mismatch",
                    )
            with open("backtest/predictions.csv") as file:
                forecasts = [
                    p
                    for p in csv.DictReader(file)
                    if p["year"] == "2026" and p["rnd"] == "23"
                ]
            require(len(unique(forecasts, ["driver"])) == 22, "forecast field")
            ids = {
                h["driver_ref"]: h["driverId"]
                for h in idata["historical"]
                if h["raceId"] == event["id"]
                and h["kind"] == "R"
                and h["state"] == "linked"
            }
            require(set(ids) == {p["driver"] for p in forecasts}, "forecast identity")
            for p in forecasts:
                tables["forecasts"].append(
                    dict(
                        sid=sid,
                        driver=ids[p["driver"]],
                        stage="retrospective",
                        version="modern-v1",
                        issued=None,
                        pick=int(p["model"]),
                        podium=float(p["model_podium"]),
                    )
                )
        checks[sid] = {
            k: len(feeds[n])
            for k, n in zip(
                ["entries", "laps", "stints", "stops", "weather", "control", "results"],
                FEEDS,
            )
        }
        checks[sid].update(
            lap_ms=sum(round(1000 * (r["lap_duration"] or 0)) for r in feeds["laps"]),
            car_total=sum(x["driver_number"] for x in feeds["drivers"]),
            laps_completed=sum(
                x["number_of_laps"] or 0 for x in feeds["session_result"]
            ),
        )
    if without != "Open-Meteo":
        for name in ("history", "forecast"):
            src = f[name]
            require(
                src["utc_offset_seconds"] == 0
                and src["hourly_units"]
                == {
                    "time": "iso8601",
                    "temperature_2m": "°C",
                    "precipitation": "mm",
                    "wind_speed_10m": "km/h",
                },
                "weather units",
            )
            h = src["hourly"]
            require(
                len(set(h["time"])) == 72 and all(len(seq) == 72 for seq in h.values()),
                "hourly coverage",
            )
            for i, ts in enumerate(h["time"]):
                tables["regional"].append(
                    dict(
                        product=name,
                        valid_at=ts + "Z",
                        issued=None,
                        air_c=number(h["temperature_2m"][i], -70, 70),
                        mm=number(h["precipitation"][i], 0, 500),
                        wind_kmh=number(h["wind_speed_10m"][i], 0, 500),
                    )
                )
    if without != "FIA":
        for doc in json.loads((ROOT / "fia.json").read_text()):
            tables["documents"].append(doc)
            if doc["kind"] == "penalty":
                tables["penalties"].append(
                    dict(
                        sid="2026-23-race",
                        doc=doc["id"],
                        car=doc["car"],
                        seconds=doc["seconds"],
                        incident=doc["incident"],
                    )
                )
    timed = [
        r
        for r in tables["laps"]
        if r["sid"] == "2026-23-race" and r["seconds"] is not None
    ]
    for row in official:
        car = int(row["driverNumber"])
        require(
            sum(r["car"] == car for r in timed) == int(row["laps"]),
            "lap count conflict",
        )
    return tables, checks


def compare_fast(rows, tables):
    """Reject unexplained shared lap discrepancies instead of blending related feeds."""
    modern = {
        (r["car"], r["lap"]): r for r in tables["laps"] if r["sid"] == "2026-23-race"
    }
    tyres = {
        (r["car"], lap): r["compound"]
        for r in tables["stints"]
        if r["sid"] == "2026-23-race"
        for lap in range(r["start_lap"], r["end_lap"] + 1)
    }
    seen = unique(rows, ["car", "lap"])
    require(len(seen) > 0, "empty FastF1 export")
    comparable = 0
    for key, row in seen.items():
        require(key in modern, "unmatched FastF1 lap")
        current = modern[key]
        for field in ("seconds", "s1", "s2", "s3"):
            if row[field] is not None and current[field] is not None:
                require(
                    abs(number(row[field], 0, 14400) - current[field]) <= 0.005,
                    "FastF1 timing conflict",
                )
                comparable += 1
        if key in tyres and row["compound"] not in ("UNKNOWN", ""):
            require(row["compound"] == tyres[key], "compound conflict")
    require(comparable > 0, "no comparable FastF1 timing")
    return comparable
