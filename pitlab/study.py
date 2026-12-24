"""Estimate changes around pit visits. Positive pace and position deltas favor the driver."""
import sqlite3
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

QUERY = """
SELECT CAST(y.year AS INTEGER) year, CAST(r.number AS INTEGER) round, r.name race,
       s.id session, s.type kind, r.date race_date, CAST(re.car_number AS INTEGER) car, d.reference driver,
       t.reference team, e.detail status, CAST(e.position AS INTEGER) finish,
       CAST(l.number AS INTEGER) lap, CAST(NULLIF(l.position,'') AS INTEGER) pos,
       CASE WHEN l.is_deleted='f' THEN l.time END lap_time, p.duration lane_time,
       p.id stop_id, CAST(p.number AS INTEGER) visit
FROM formula_one_session s
JOIN formula_one_round r ON s.round_id=r.id
JOIN formula_one_season y ON y.id=r.season_id
JOIN formula_one_sessionentry e ON e.session_id=s.id
JOIN formula_one_roundentry re ON re.id=e.round_entry_id
JOIN formula_one_teamdriver td ON td.id=re.team_driver_id
JOIN formula_one_driver d ON d.id=td.driver_id
JOIN formula_one_team t ON t.id=td.team_id
JOIN formula_one_lap l ON l.session_entry_id=e.id
LEFT JOIN formula_one_pitstop p ON p.lap_id=l.id
WHERE s.type IN ('R','SR') AND CAST(y.year AS INTEGER)>=2011
ORDER BY y.year, CAST(r.number AS INTEGER), car, lap
"""


def historical(db_path):
    with sqlite3.connect(db_path) as db:
        df = pd.read_sql_query(QUERY,db)
    for src,dst in [('lap_time','seconds'),('lane_time','lane_s')]:
        df[dst] = pd.to_timedelta(df.pop(src),errors='coerce').dt.total_seconds()
    return df


def timestamp(row):
    return datetime.fromisoformat(row["date"]).timestamp()


def context(data):
    tyres = defaultdict(list)
    stops = defaultdict(list)
    for s in data.get("stints",[]):
        tyres[s["driver_number"]].append(s)
    for s in data.get("pit",[]):
        stops[s["driver_number"],s["lap_number"]].append(s)
    weather = data.get("weather",[])
    flags = data.get("race_control",[])

    def enrich(car,lap,lane):
        out = {}
        before = [s for s in tyres[car] if s.get("lap_end")==lap]
        after = [s for s in tyres[car] if s.get("lap_start")==lap+1]
        if len(before)==len(after)==1:
            old,new = before[0],after[0]
            if new["stint_number"]==old["stint_number"]+1:
                out.update(old=old.get("compound"),new=new.get("compound"),
                           new_age=new.get("tyre_age_at_start"))
                if old.get("tyre_age_at_start") is not None and old.get("lap_start"):
                    out["old_age"] = old["tyre_age_at_start"]+lap-old["lap_start"]+1
        matches = stops[car,lap]
        if len(matches)!=1:
            return out
        stop = matches[0]
        other = stop.get("lane_duration") or stop.get("pit_duration")
        if other is not None and pd.notna(lane):
            out["lane_disagreement"] = abs(other-lane)>1
        out["stationary_s"] = stop.get("stop_duration")
        at = timestamp(stop)
        nearby = [w for w in weather if abs(timestamp(w)-at)<=120]
        if nearby:
            w = min(nearby,key=lambda w:abs(timestamp(w)-at))
            out.update(track_c=w.get("track_temperature"),rain=w.get("rainfall"))
        if flags or data.get("has_control"):
            messages = [r for r in flags if abs(timestamp(r)-at)<=480]
            out["control_alert"] = any(
                r.get("flag") in {"RED","YELLOW","DOUBLE YELLOW"} or
                "SAFETY CAR" in (r.get("message") or "").upper() for r in messages)
            out["penalty_notice"] = any(
                r.get("driver_number")==car and "PENALTY" in (r.get("message") or "").upper()
                for r in messages)
        return out
    return enrich


def event_study(table, supplemental=None):
    """One session only. Retain every visit even when no comparison is possible."""
    if table.session.nunique()!=1 or table.duplicated(["car","lap"]).any():
        raise ValueError("Ambiguous race laps")
    table = table.reset_index(drop=True)
    enrich = context(supplemental or {})
    cars = sorted(table.car.unique())
    lookup = {c:i for i,c in enumerate(cars)}
    teams = table.groupby("car").team.first().reindex(cars).to_numpy()
    size = (len(cars), int(table.lap.max())+6)
    times = np.full(size,np.nan)
    places = np.full(size,np.nan)
    pits = np.zeros(size,dtype=bool)
    idx = (table.car.map(lookup).to_numpy(),table.lap.to_numpy())
    times[idx] = table.seconds
    places[idx] = table.pos
    pits[idx] = table.stop_id.notna()
    times[times<=0] = np.nan
    for p in table[table.stop_id.notna()].itertuples():
        i,L = lookup[p.car],p.lap
        out = {k:getattr(p,k) for k in
               "year round race session kind race_date stop_id driver team car visit lap lane_s finish status".split()}
        out.update(enrich(p.car,L,p.lane_s))
        out["progress"] = L / table.lap.max()
        if L>1:
            out["before"] = places[i,L-1]
            out["exit_change"] = out["before"]-places[i,L+1]
            out["places_5"] = out["before"]-places[i,L+5]
            out["finish_change"] = out["before"]-p.finish if p.finish else np.nan
        reason = None
        if L<6:
            reason="early"
        elif pits[i,L-5:L+6].sum()!=1:
            reason="another stop"
        elif not np.isfinite(times[i,L-4:L+6]).all() or not np.isfinite(places[i,L-1]):
            reason="incomplete window"
        if reason:
            yield dict(out,quality=reason)
            continue
        pre = np.median(times[:,L-4:L],axis=1)
        post = np.median(times[:,L+2:L+6],axis=1)
        change = pre-post
        out.update(pre_s=pre[i],post_s=post[i],raw_gain=change[i])
        # Peers are selected using pre-stop rank and pace, never post-stop speed.
        distance = abs(places[:,L-1]-places[i,L-1])
        eligible = (~pits[:,L-5:L+6].any(axis=1) & (distance<=5)
                    & np.isfinite(times[:,L-4:L+6]).all(axis=1))
        teammate = np.flatnonzero((teams==p.team) & (np.arange(len(cars))!=i)
                                   & ~pits[:,L-5:L+6].any(axis=1)
                                   & np.isfinite(times[:,L-4:L+6]).all(axis=1))
        if len(teammate)==1:
            out["teammate_gain"] = change[i]-change[teammate[0]]
        peers = np.flatnonzero(eligible)
        cost = distance + 2*abs(pre-pre[i])
        peers = peers[np.argsort(cost[peers],kind="stable")[:3]]
        out["peers"] = len(peers)
        if len(peers)<2:
            yield dict(out,quality="few peers")
            continue
        out["peer_cars"] = "|".join(str(cars[j]) for j in peers)
        out["peer_gain"] = np.median(change[peers])
        out["pace_gain"] = change[i]-out["peer_gain"]
        # Placebo compares two adjacent pre-stop windows using the same peers.
        drift = times[:,L-4:L-2].mean(axis=1)-times[:,L-2:L].mean(axis=1)
        out["pretrend"] = drift[i]-np.median(drift[peers])
        out["gained_on_peers"] = int(sum(places[j,L-1]<places[i,L-1] and
            places[j,L+5]>places[i,L+5] for j in peers)) if np.isfinite(places[[i,*peers],L+5]).all() else np.nan
        # Subtract the six-lap cost expected from the existing pace difference.
        elapsed = times[:,L:L+6].sum(axis=1)-6*pre
        out["cost_6"] = elapsed[i]-np.median(elapsed[peers])
        out["gap_before"] = pre[i]-np.median(pre[peers])
        out["quality"] = "matched"
        yield out
