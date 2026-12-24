"""Walk-forward study with observed feature coverage for each held-out season."""
import sqlite3
import sys

import numpy as np
import pandas as pd


# All cross-provider driver joins require the same year, round, car and date of birth.
LAPS = """
SELECT y.year, r.number AS round, re.car_number AS car, d.date_of_birth AS dob,
       l.number AS lap, l.time, s.id AS session, e.id AS entry
FROM formula_one_session s JOIN formula_one_round r ON s.round_id=r.id
JOIN formula_one_season y ON y.id=r.season_id
JOIN formula_one_sessionentry e ON e.session_id=s.id
JOIN formula_one_roundentry re ON re.id=e.round_entry_id
JOIN formula_one_teamdriver td ON td.id=re.team_driver_id
JOIN formula_one_driver d ON d.id=td.driver_id
JOIN formula_one_lap l ON l.session_entry_id=e.id
WHERE s.type='R' AND l.is_deleted='f' AND l.time!='' AND d.date_of_birth!=''
"""
KEY = ["year","round","car","dob"]
RESULTS = """
SELECT r.raceId, r.year, r.round, r.driverNumber AS car, d.dateOfBirth AS dob,
       r.driverId, r.constructorId, r.engineManufacturerId, c.circuitId, c.date,
       r.positionDisplayOrder AS finish, r.gridPositionNumber AS grid,
       r.qualificationPositionNumber AS qual, r.positionText AS status,
       r.pitStops AS stops, p.positionNumber AS practice
FROM races_race_results r JOIN races c ON r.raceId=c.id
JOIN drivers d ON r.driverId=d.id
LEFT JOIN races_free_practice_1_results p ON p.raceId=r.raceId AND p.driverId=r.driverId
WHERE r.gridPositionNumber!='' AND r.sharedCar='false'
AND r.positionText NOT IN ('DNP','DNPQ','DNQ','EX')
"""


def inputs(db):
    laps = pd.read_sql_query(LAPS,db)
    laps["seconds"] = pd.to_timedelta(laps.time,errors="coerce").dt.total_seconds()
    laps = laps[laps.seconds.gt(0) & laps.lap.ne("1")].copy()
    laps["relative"] = laps.seconds/laps.groupby(["session","lap"]).seconds.transform("median")-1
    pace = laps.groupby(KEY).relative.agg(["median","std","count"]).reset_index()
    pace = pace[pace["count"]>=5].rename(columns={"median":"pace","std":"spread"})
    raw = pd.read_sql_query(RESULTS,db).merge(pace,on=KEY,how="left",validate="m:1")
    for col in ["year","round","finish","grid","qual","stops","practice"]:
        raw[col] = pd.to_numeric(raw[col],errors="coerce")
    raw = raw[raw.grid.gt(0)].drop_duplicates(["raceId","driverId"])
    raw = raw[raw.groupby("raceId").grid.transform("size")>=6].copy()
    raw = raw.sort_values(["date","grid","driverId"]).reset_index(drop=True)
    raw["n"] = raw.groupby("raceId").grid.transform("size")
    raw["base"] = raw.groupby("raceId").cumcount()+1
    raw["actual"] = raw.groupby("raceId").finish.rank(method="first")
    raw["x"] = (raw.base-1)/(raw.n-1)
    raw["target"] = (raw.actual-1)/(raw.n-1)
    raw["failure"] = raw.status.isin(["DNF","DSQ","DNS","NC"]).astype(float)
    raw["q"] = (raw.qual-1)/(raw.n-1)
    raw["fp"] = (raw.practice-1)/(raw.n-1)
    raw["movement"] = (raw.x-raw.target).abs()
    return raw


def prior(raw):
    raw = raw.copy()
    for name, groups, value, window in [
        ("driver",["driverId"],"target",6),("team",["constructorId"],"target",6),
        ("failure_rate",["constructorId"],"failure",8),
        ("engine",["engineManufacturerId"],"failure",8),
        ("track_churn",["circuitId"],"movement",5),
        ("lap_pace",["driverId"],"pace",6),("lap_spread",["driverId"],"spread",6),
        ("pit_load",["constructorId"],"stops",6)]:
        keys = ["date",*groups]
        hist = raw.groupby(keys,as_index=False)[value].mean()
        hist[name] = hist.groupby(groups)[value].transform(
            lambda v:v.shift().rolling(window,min_periods=1).mean())
        raw = raw.merge(hist[keys+[name]],on=keys,validate="m:1",how="left")
    raw["circuit_effect"] = raw.track_churn*(raw.x-.5)
    return raw


def ridge(train,test,columns):
    a,b = train[columns],test[columns]
    avg,sd = a.mean(),a.std()
    valid = sd.gt(1e-7) & a.count().ge(40)
    def design(df):
        x = ((df.loc[:,valid]-avg[valid])/sd[valid]).clip(-4,4)
        return np.column_stack([np.ones(len(x)),x.fillna(0),x.isna().astype(float)])
    x = design(a)
    beta = np.linalg.solve(x.T@x + 25*np.eye(x.shape[1]),x.T@train.target.to_numpy())
    return design(b)@beta


CORE = ["x","q","driver","team","failure_rate","engine","circuit_effect"]
DETAIL = ["fp","lap_pace","lap_spread","pit_load"]


def evaluate(data):
    summaries = []
    results = []
    for year in range(1951,2027):
        train = data[(data.year>=year-10)&(data.year<year)]
        test = data[data.year==year].copy()
        if train.date.max() >= test.date.min():
            raise ValueError(year)
        names = {"core":CORE,"rich":CORE+DETAIL,"no_laps":CORE+["fp","pit_load"]}
        for name,columns in names.items():
            test[name] = ridge(train,test,columns)
            test[name] = test.groupby("raceId")[name].rank(method="first")
        # Choose using up to three prior seasons, never the held-out year.
        choice = min(["base",*names],key=lambda k:np.mean([s[k] for s in summaries[-3:]])) if summaries else "base"
        test["selected"] = test[choice]
        row = dict(year=year,train_end=year-1,train_races=train.raceId.nunique(),
                   races=test.raceId.nunique(),drivers=len(test),choice=choice)
        for col in ["q",*DETAIL]:
            row[col+"_coverage"] = test[col].notna().mean()
        for name in ["base",*names,"selected"]:
            row[name] = (test[name]-test.actual).abs().groupby(test.raceId).mean().mean()
        row["gain"] = row["base"]-row["rich"]
        row["lap_gain"] = row["no_laps"]-row["rich"]
        summaries.append(row)
        results.append(test[["year","round","raceId","driverId","base","core","rich","no_laps","selected","actual"]])
    return pd.DataFrame(summaries),pd.concat(results)


if __name__=="__main__":
    with sqlite3.connect(sys.argv[1]) as db:
        raw = inputs(db)
        data = prior(raw)
        recent = raw[raw.year>=2017].copy()
        alias = {"max-verstappen":"max_verstappen","carlos-sainz-jr":"sainz",
                 "arvid-lindblad":"arvid_lindblad","rafael-camara":"rafael_camara"}
        recent["driverId"] = recent.driverId.map(lambda x:alias.get(x,x.split("-")[-1]))
        recent["constructorId"] = recent.constructorId.str.replace("-","_").replace({"racing_bulls":"rb"})
        recent.to_csv("archive/recent.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    annual, entries = evaluate(data)
    annual.to_csv("archive/yearly.csv",index=False,float_format="%.6f")
    entries.to_csv("archive/annual-picks.csv",index=False,float_format="%.0f")
    print(annual.tail().round(3).to_string(index=False))


def future_order(history, entries, venue, practice, start):
    """Reuse the historical transformations for a new, unclassified field."""
    field = entries.copy()
    n = len(field)
    field["date"] = start.date().isoformat()
    field["year"] = start.year
    field["raceId"] = "pending"
    field["circuitId"] = venue
    field["base"] = field.grid
    field["x"] = (field.grid-1)/(n-1)
    field["q"] = (field.qualifying-1)/(n-1)
    field["fp"] = (field.number.map(practice)-1)/(n-1)
    field["driverId"] = field.driver
    field["constructorId"] = field.team
    field["engineManufacturerId"] = "unknown"
    earlier = history[history.date < start.date().isoformat()]
    combined = prior(pd.concat([earlier,field],ignore_index=True).drop(columns=["driver","team"]))
    train = combined[combined.year.between(start.year-10,start.year-1)]
    if train.empty:
        raise ValueError("Refresh the training archive")
    test = combined[combined.raceId=="pending"]
    values = ridge(train,test,CORE+DETAIL)
    return pd.Series(values).rank(method="first").astype(int).tolist()
