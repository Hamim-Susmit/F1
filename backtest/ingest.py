"""Cache and validate completed seasons. Use a fresh cache for upstream revisions."""
import csv
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen

CACHE = Path(".race-cache")
SOURCE = Path("backtest/races.csv")
OPEN = "https://api.openf1.org/v1/"
JOL = "https://api.jolpi.ca/ergast/f1/"


def fetch(url):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / url.split("://")[1].replace("/", "_")
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(4):
        try:
            time.sleep(1.2)
            with urlopen(Request(url, headers={"User-Agent": "RaceAudit/1.0"}), timeout=30) as response:
                payload = json.load(response)
            path.write_text(json.dumps(payload))
            return payload
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(3 * 2**attempt)


def entries(year, kind):
    key = "Results" if kind == "results" else "QualifyingResults"
    offset = 0
    while True:
        data = fetch(f"{JOL}{year}/{kind}/?limit=100&offset={offset}")["MRData"]
        if int(data["offset"]) != offset:
            raise ValueError("Unexpected page")
        before = offset
        for race in data["RaceTable"]["Races"]:
            for row in race[key]:
                yield race, row
                offset += 1
        if offset == int(data["total"]):
            return
        if offset <= before or offset > int(data["total"]):
            raise ValueError("Incomplete page")


def sessions(year):
    return fetch(f"{OPEN}sessions?year={year}&session_name=Qualifying")


def samples(session):
    return fetch(f"{OPEN}weather?session_key={session['session_key']}")


def weather(race, calendar):
    start = datetime.fromisoformat(race["date"] + "T" + race["time"])
    matches = [s for s in calendar if not s.get("is_cancelled")
               and timedelta(0) < start - datetime.fromisoformat(s["date_end"]) < timedelta(days=4)]
    if len(matches) != 1:
        raise ValueError(f"Check qualifying join for {race['date']}")
    session = matches[0]
    obs = [x for x in samples(session)
           if x["session_key"] == session["session_key"]
           and datetime.fromisoformat(session["date_start"]) <= datetime.fromisoformat(x["date"])
           <= datetime.fromisoformat(session["date_end"])
           and x["track_temperature"] is not None and x["rainfall"] is not None]
    if not obs:
        raise ValueError(session["session_key"])
    return session["session_key"], round(mean(x["track_temperature"] for x in obs), 2), max(x["rainfall"] for x in obs)


def season(year):
    qualifying = {}
    for race, row in entries(year, "qualifying"):
        key = race["round"], row["Driver"]["driverId"]
        if key in qualifying:
            raise ValueError(key)
        qualifying[key] = int(row["position"])
    calendar = sessions(year)
    conditions = {}
    for race, row in entries(year, "results"):
        rnd = race["round"]
        # Jolpica has paired the local Vegas date with the UTC start time.
        if race["Circuit"]["circuitId"] == "vegas" and race["date"] == "2024-11-23" and race["time"] == "06:00:00Z":
            race["date"] = "2024-11-24"
        driver = row["Driver"]["driverId"]
        if rnd not in conditions:
            conditions[rnd] = weather(race, calendar)
        session, temp, wet = conditions[rnd]
        yield dict(year=year, rnd=int(rnd), date=race["date"], circuit=race["Circuit"]["circuitId"],
                   session=session, temp=temp, wet=wet, driver=driver,
                   team=row["Constructor"]["constructorId"], grid=int(row["grid"]),
                   qualifying=qualifying.get((rnd, driver), ""), finish=int(row["position"]),
                   status=row["status"])


def validate(rows):
    for year, count in [(2023, 22), (2024, 24), (2025, 24), (2026, 23)]:
        races = [r for r in rows if int(r["year"]) == year]
        if {int(r["rnd"]) for r in races} != set(range(1, count+1)):
            raise ValueError(year)
        for rnd in range(1, count+1):
            group = [r for r in races if int(r["rnd"]) == rnd]
            if not (18 <= len(group) <= 22 and len({r["driver"] for r in group}) == len(group)
                    and sorted(int(r["finish"]) for r in group) == list(range(1, len(group)+1))
                    and sum(bool(r["qualifying"]) for r in group) >= 15
                    and all(str(r["date"]).startswith(str(year)) for r in group)):
                raise ValueError((year, rnd, len(group)))


if __name__ == "__main__":
    data = [r for y in range(2023, 2027) for r in season(y)]
    validate(data)
    with SOURCE.with_suffix(".tmp").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(data, key=lambda r: (r["date"], r["driver"])))
    SOURCE.with_suffix(".tmp").replace(SOURCE)
