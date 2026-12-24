"""Apply the same window definitions to archived OpenF1 sessions after classification."""
import json
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime

import pandas as pd

from .study import event_study, timestamp


def analyze(event, details, positions, results):
    names = {r["driver_number"]:r for r in details["drivers"]}
    finish = {r["driver_number"]:r for r in results}
    changes = defaultdict(list)
    for r in positions:
        if r.get("position"):
            changes[r["driver_number"]].append((timestamp(r),r["position"]))
    for series in changes.values():
        series.sort()
    visits = {}
    counts = defaultdict(int)
    for p in sorted(details["pit"],key=timestamp):
        car = p["driver_number"]
        counts[car] += 1
        pair = car,p["lap_number"]
        if pair in visits:
            raise ValueError("Multiple visits on one lap require manual review")
        visits[pair] = (counts[car],p)
    rows = []
    key = event["session_key"]
    for lap in details["laps"]:
        car,number = lap["driver_number"],lap["lap_number"]
        if not number:
            continue
        driver = names.get(car,{})
        position = None
        series = changes[car]
        if lap.get("date_start") and lap.get("lap_duration"):
            end = datetime.fromisoformat(lap["date_start"]).timestamp()+lap["lap_duration"]
            ix = bisect_right(series,(end,float("inf")))-1
            if ix>=0:
                position = series[ix][1]
        visit,p = visits.get((car,number),(None,{}))
        res = finish.get(car,{})
        rows.append(dict(year=event["year"],session=key,race=event["circuit_short_name"],
                         kind="R" if event["session_name"]=="Race" else "SR",
                         race_date=event["date_start"][:10],round=None,car=car,lap=number,
                         driver=driver.get("name_acronym") or str(car),
                         team=driver.get("team_name") or str(car),pos=position,
                         finish=res.get("position"),status=next((k for k in ("dnf","dsq","dns")
                                                                if res.get(k)),None),
                         seconds=lap.get("lap_duration"),visit=visit,
                         lane_s=p.get("lane_duration") or p.get("pit_duration"),
                         stop_id=f"{key}-{car}-{number}" if p else None))
    table = pd.DataFrame(rows)
    if table.empty or table.stop_id.count()!=len(visits):
        raise ValueError("Missing lap for pit visit")
    for col in ("seconds","pos","finish"):
        table[col] = pd.to_numeric(table[col],errors="coerce")
    events = pd.DataFrame(event_study(table,details))
    return dict(session=key,position_updates=len(positions),
                visits=json.loads(events.to_json(orient="records")))
