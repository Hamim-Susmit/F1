"""Generate row-level evidence, descriptive summaries and race-clustered intervals."""
import gzip
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .snapshot import PATH
from .study import historical, event_study

ROOT = Path("pitlab")


def quantify(table):
    history = json.loads(gzip.decompress(PATH.read_bytes()))
    records = []
    for session, block in table.groupby("session"):
        first = block.iloc[0]
        data = {}
        if first.year>=2023 and first.kind=="R":
            dates = [d for d in history if abs((date.fromisoformat(d)-date.fromisoformat(first.race_date)).days)<=1]
            if len(dates)!=1:
                raise ValueError(f"Check calendar around {first.race_date}")
            data = history[dates[0]]
        for record in event_study(block,data):
            records.append(dict(record,openf1=data.get("key")))
    rows = pd.DataFrame(records)
    if rows.stop_id.duplicated().any() or len(rows)!=table.stop_id.notna().sum():
        raise ValueError("Stop integrity check failed")
    rows['transition'] = rows.old+' → '+rows.new
    rows["usable"] = (rows.quality.eq("matched") & rows.gap_before.abs().le(2)
                      & rows.pretrend.abs().le(2) & ~rows.lane_disagreement.eq(True))
    rows["screened"] = (rows.usable & rows.control_alert.eq(False) & rows.rain.eq(0)
                        & rows.penalty_notice.eq(False) & rows.transition.notna())
    return rows


def interval(part):
    clusters = [v.to_numpy() for _,v in part.groupby("session").pace_gain]
    if len(clusters)<5:
        return [None,None]
    rng = np.random.default_rng(23)
    estimates = [np.median(np.concatenate([clusters[j] for j in indices]))
                 for indices in rng.integers(len(clusters),size=(1000,len(clusters)))]
    return np.quantile(estimates,[.025,.975])


def summary(rows):
    gp = rows[rows.kind=="R"]
    groups = []
    def add(category,key,g):
        if g.empty:
            return
        lo,hi = interval(g) if category in ("sample","transition") else (None,None)
        groups.append(dict(category=category,group=key,stops=len(g),races=g.session.nunique(),
                           median_pace_gain=g.pace_gain.median(),lo=lo,hi=hi,
                           median_cost_6=g.cost_6.median(),median_places_5=g.places_5.median(),
                           faster_share=g.pace_gain.gt(0).mean(),teammate_pairs=g.teammate_gain.count(),
                           median_teammate_gain=g.teammate_gain.dropna().median()))
    add("sample","all matched",gp[gp.quality=="matched"])
    add("sample","balanced",gp[gp.usable])
    add("sample","screened",gp[gp.screened])
    for name in ["transition","year","team","driver","race","rain","control_alert","penalty_notice"]:
        for key, group in gp[gp.usable].groupby(name):
            add(name,key,group)
    for key,group in gp[gp.screened].groupby("transition"):
        add("screened transition",key,group)
    return pd.DataFrame(groups)


def export(rows):
    rows.to_csv(ROOT/"stops.csv.gz",index=False,float_format="%.4f",
                compression={"method":"gzip","mtime":0})
    summary(rows).to_csv(ROOT/"summary.csv",index=False,float_format="%.4f")
    print(rows.groupby(["kind","quality"]).size())
    print(rows[["openf1","transition","stationary_s","rain","control_alert"]].count())


if __name__=="__main__":
    export(quantify(historical(sys.argv[1])))
