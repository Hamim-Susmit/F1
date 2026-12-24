"""OpenF1 pre-start publisher. Fresh network reads per invocation, immutable records."""
import hashlib
import json
import re
import os
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from pitlab.live import analyze
from .live_features import predict_seasonal
from .history import historic_podium
from .ingest import OPEN, SOURCE
from .run import FEATURES, adapt, features, predict, ranks, replay, shocks

ROOT = Path("archive/live")
CIRCUITS = {
    10:"albert_park", 49:"shanghai", 46:"suzuka", 63:"bahrain", 149:"jeddah", 151:"miami",
    23:"villeneuve", 22:"monaco", 15:"catalunya", 19:"red_bull_ring", 2:"silverstone",
    7:"spa", 4:"hungaroring", 55:"zandvoort", 39:"monza", 153:"madring", 144:"baku",
    12:"sepang", 61:"marina_bay", 9:"americas", 65:"rodriguez", 14:"interlagos",
    152:"vegas", 150:"losail", 70:"yas_marina", 6:"imola", 147:"portimao", 59:"istanbul"}
TEAMS = {"red_bull_racing":"red_bull", "haas_f1_team":"haas", "racing_bulls":"rb"}
DRIVERS = {"verstappen":"max_verstappen","camara":"rafael_camara","lindblad":"arvid_lindblad"}
VENUES = {"monte_carlo":"monaco","kuala_lumpur":"sepang","singapore":"marina-bay",
          "yas_marina_circuit":"yas-marina","algarve_international_circuit":"portimao"}


def slug(value):
    ascii_text = unicodedata.normalize("NFKD", value).encode("ascii","ignore").decode()
    return re.sub("[^a-z0-9]+","_",ascii_text.lower()).strip("_")


def utc():
    return datetime.now(timezone.utc)


def stamp(value):
    t = datetime.fromisoformat(value)
    if t.tzinfo is None:
        raise ValueError("Missing time zone")
    return t.astimezone(timezone.utc)


def get(endpoint, **params):
    url = OPEN + endpoint + "?" + "&".join(f"{k}={int(v)}" for k,v in params.items())
    for i in range(3):
        time.sleep(1.3 + i*4)
        try:
            with urlopen(Request(url,headers={"User-Agent":"GridLab/2"}),timeout=25) as response:
                rows = json.load(response)
            if not isinstance(rows,list):
                raise ValueError("Unexpected API response")
            if "session_key" in params and any(r["session_key"] != params["session_key"] for r in rows):
                raise ValueError("Wrong session")
            return rows
        except HTTPError as e:
            if e.code == 404:
                return []
            if i == 2:
                raise
        except OSError:
            if i == 2:
                raise


def save(path, record):
    payload = json.dumps(record, indent=2, sort_keys=True, allow_nan=False)+"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(payload)


def calendar(rows, now, directory=Path("archive/calendars")):
    events = sorted([s for s in rows if s["session_name"] in ("Race","Sprint")
                     and not s.get("is_cancelled")],key=lambda s:s["date_start"])
    if len({e["session_key"] for e in events}) != len(events):
        raise ValueError("Duplicate session keys")
    if events:
        digest = hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()[:12]
        path = directory/f"{now:%Y-%m}-{int(events[0]['year'])}-{digest}.json"
        if not path.exists():
            save(path, dict(observed=now.isoformat(),sessions=rows))
    return events


def make_grid(roster, qualifying, grid, weather):
    q = {r["driver_number"]:r["position"] for r in qualifying if r.get("position")}
    g = {r["driver_number"]:r["position"] for r in grid if r.get("position")}
    if not 16 <= len(roster) <= 26 or len(q) < len(roster)-5:
        raise ValueError("Incomplete roster or qualifying")
    roster = sorted(roster, key=lambda r:(g.get(r["driver_number"], 99),
                                         q.get(r["driver_number"], 99),r["driver_number"]))
    complete = (set(g) == {r["driver_number"] for r in roster}
                and sorted(g.values()) == list(range(1,len(roster)+1)))
    if not complete:
        roster.sort(key=lambda r:(q.get(r["driver_number"],99),r["driver_number"]))
    good = [w for w in weather if w.get("track_temperature") is not None and w.get("rainfall") is not None]
    temp = float(np.mean([w["track_temperature"] for w in good])) if good else np.nan
    wet = int(any(w["rainfall"] for w in good)) if good else np.nan
    records = []
    for rank, row in enumerate(roster,1):
        number = row["driver_number"]
        name, team = slug(row["last_name"]),slug(row["team_name"])
        records.append(dict(driver=DRIVERS.get(name,name),team=TEAMS.get(team,team),
                            number=number,grid=rank,qualifying=q.get(number,rank),temp=temp,wet=wet))
    frame = pd.DataFrame(records)
    if frame.driver.duplicated().any() or frame.number.duplicated().any():
        raise ValueError("Ambiguous driver identifiers")
    return frame, "grid" if complete else "qualifying"


def forecast(event, grid, root, practice):
    start = stamp(event["date_start"])
    date = start.date().isoformat()
    circuit = CIRCUITS.get(event["circuit_key"],slug(event["circuit_short_name"]))
    history = pd.read_csv(SOURCE)
    past = pd.read_csv(SOURCE.with_name("predictions.csv"))
    previous = [past[past.date < date]]
    for path in sorted(root.glob("*/*/score.json")):
        score = json.loads(path.read_text())
        if score["kind"] != "Race" or score["date"] >= date or not score["complete"]:
            continue
        block = pd.DataFrame(score["entries"])
        previous.append(block.rename(columns={"grid":"baseline"}))
        history = pd.concat([history,block],ignore_index=True)
    history = history[history.date < date]
    test = grid.assign(date=date,year=start.year,circuit=circuit,status="Pending",finish=np.nan)
    data = features(pd.concat([history,test],ignore_index=True))
    train = data[data.year < start.year]
    test = data[data.date == date].sort_values("grid")
    if len(test) != len(grid) or train.empty:
        raise ValueError("Invalid field or training history")
    full = test[FEATURES].notna().all().all()
    form = predict(train,test,FEATURES[:4])
    scores = predict(train,test,FEATURES) if full else form
    sim = replay(scores, shocks(train,len(test)))
    out = test[["number","driver","team","grid","qualifying","temp","wet","driver_form",
                "team_form","track_form","risk","date","year","circuit"]].copy()
    out["form"],out["model"] = ranks(form),ranks(scores)
    previous.append(out.rename(columns={"grid":"baseline"}).assign(finish=np.nan))
    cols = ["date","baseline","model","finish"]
    last = list(adapt(pd.concat([r[cols] for r in previous],ignore_index=True)))[-1]
    out["adaptive"] = last.adaptive.to_numpy()
    out["weight"] = last.weight.to_numpy()
    out["podium"] = (sim <= 3).mean(axis=0)
    out["win"] = (sim == 1).mean(axis=0)
    out["low"],out["high"] = np.quantile(sim,[.1,.9],axis=0,method="nearest")
    venue = slug(event["circuit_short_name"])
    out["seasonal"] = predict_seasonal(root,grid,VENUES.get(venue,venue.replace("_","-")),practice,start)
    out["fp"] = out.number.map({r["driver_number"]:r.get("position") for r in practice})
    out["all_era_band"],out["circuit_band"] = historic_podium(
        len(out), VENUES.get(venue,venue.replace("_","-")))
    return dict(method="full" if full else "form-only", training_races=train.date.nunique(),
                entries=json.loads(out.to_json(orient="records")))


def optional(read, endpoint, key):
    try:
        return read(endpoint,session_key=key)
    except (OSError,ValueError) as exc:
        print("Optional input unavailable",endpoint,key,exc)
        return []


def issue(event, sessions, folder, root, read=get, clock=utc):
    if clock() >= stamp(event["date_start"]) or (folder/"grid.json").exists():
        return
    kind = "Qualifying" if event["session_name"] == "Race" else "Sprint Qualifying"
    matches = [s for s in sessions if s["meeting_key"] == event["meeting_key"]
               and s["session_name"] == kind and not s.get("is_cancelled")]
    if len(matches)!=1 or stamp(matches[0]["date_end"]) >= clock():
        return
    q = matches[0]
    key = q["session_key"]
    roster = read("drivers",session_key=key)
    positions = read("session_result",session_key=key)
    if not roster or not positions:
        return
    grid = optional(read,"starting_grid",event["session_key"])
    weather = [w for w in optional(read,"weather",key)
               if stamp(q["date_start"]) <= stamp(w["date"]) <= stamp(q["date_end"])]
    field, phase = make_grid(roster,positions,grid,weather)
    path = folder/(phase+".json")
    if path.exists():
        return
    fp = [s for s in sessions if s["meeting_key"] == event["meeting_key"]
          and s["session_name"]=="Practice 1" and stamp(s["date_end"]) < clock()]
    practice = optional(read,"session_result",fp[0]["session_key"]) if fp else []
    prediction = forecast(event,field,root,practice)
    now = clock()
    if now + timedelta(minutes=10) >= stamp(event["date_start"]):
        raise ValueError("Too late to publish")
    save(path,dict(event=event,issued=now.isoformat(),basis=phase,qualifying=q,
                   practice=practice,positions=positions,starting_grid=grid,weather=weather,roster=roster,
                   source_commit=os.getenv("GITHUB_SHA"),**prediction))


def settle(event, folder, read=get):
    key = event["session_key"]
    path = folder/"score.json"
    if path.exists():
        return
    rows = read("session_result",session_key=key)
    if not rows:
        return
    # Null positions go after finishers, ordered by laps completed then provider order.
    ordered = sorted(rows,key=lambda r:(r.get("position") or 100,-(r.get("number_of_laps") or 0)))
    results = {r["driver_number"]:(i,r) for i,r in enumerate(ordered,1)}
    if len(results) != len(rows) or len(results)<16:
        raise ValueError("Incomplete results")
    report = {}
    entries = []
    complete = False
    for phase in ("qualifying","grid"):
        source = folder/(phase+".json")
        if not source.exists():
            continue
        data = json.loads(source.read_text())
        if stamp(data["issued"]) >= stamp(event["date_start"]):
            raise ValueError("Schedule moved before forecast")
        picks = data["entries"]
        complete = {p["number"] for p in picks} == set(results)
        entries = []
        for p in picks:
            if p["number"] not in results:
                continue
            finish, r = results[p["number"]]
            entries.append(dict(p,finish=finish,status="Retired" if any(
                r.get(k) for k in ("dnf","dns","dsq")) else "Finished"))
        metrics = {}
        if complete:
            for model in ("grid","model","form","adaptive","seasonal"):
                metrics[model] = float(np.mean([abs(e[model]-e["finish"]) for e in entries]))
            metrics["brier"] = float(np.mean([(e["podium"]-(e["finish"]<=3))**2 for e in entries]))
        report[phase] = dict(metrics=metrics,sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    venue = slug(event["circuit_short_name"])
    save(path,dict(venue=VENUES.get(venue,venue.replace("_","-")),kind=event["session_name"],date=event["date_start"][:10],
                   complete=complete,phases=report,entries=entries,results=rows))


def run(now, read=get, root=ROOT, clock=utc):
    failures = []
    years = {now.year}
    if now.month == 12:
        years.add(now.year+1)
    if now.month == 1:
        years.add(now.year-1)
    for year in sorted(y for y in years if y>=2027):
        rows = read("sessions",year=year)
        events = calendar(rows,now,root.parent/"calendars")
        print(year,len(events),"active sessions")
        if not events and year==now.year:
            failures.append(f"No calendar for {year}")
        for event in events:
            key = int(event["session_key"])
            start = stamp(event["date_start"])
            folder = root/str(year)/str(key)
            try:
                if timedelta(minutes=10) < start-now < timedelta(hours=48):
                    issue(event,rows,folder,root,read,clock)
                    if start-now < timedelta(hours=4) and not any(folder.glob("*.json")):
                        raise ValueError("No pre-race inputs yet")
                elif timedelta(hours=3) < now-stamp(event["date_end"]) < timedelta(days=30):
                    settle(event,folder,read)
                    if not (folder/"score.json").exists():
                        raise ValueError("Classification pending")
                    if not (folder/"details.json").exists():
                        details = {k:read(k,session_key=key) for k in
                                   ["laps","pit","stints","race_control","weather","drivers"]}
                        if details["laps"]:
                            save(folder/"details.json",details)
                    if (folder/"details.json").exists() and not (folder/"pit-study.json").exists():
                        details = json.loads((folder/"details.json").read_text())
                        if details["pit"]:
                            updates = read("position",session_key=key)
                            if not updates:
                                raise ValueError("Position updates pending")
                            score = json.loads((folder/"score.json").read_text())
                            report = analyze(event,details,updates,score["results"])
                            report["positions"] = updates
                            save(folder/"pit-study.json",report)
            except (OSError,ValueError,KeyError,TypeError) as exc:
                failures.append(f"{key}: {exc}")
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    run(utc())
