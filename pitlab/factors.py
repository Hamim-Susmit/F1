"""Exploratory within-race associations. Cluster uncertainty by race."""
import numpy as np
import pandas as pd
from scipy.stats import t


def contrasts(rows):
    r = rows[rows.screened & rows.old.isin(["SOFT","MEDIUM","HARD"])
             & rows.new.isin(["SOFT","MEDIUM","HARD"])].copy()
    r = r.dropna(subset=["old_age","new_age","stationary_s","track_c","places_5"])
    r = r[r.stationary_s.between(1,15) & r.pace_gain.abs().le(8) & r.cost_6.abs().le(90)]
    r = r.groupby("session").filter(lambda g:len(g)>=2)
    if r.session.nunique()<10:
        raise ValueError("Not enough races for cluster inference")
    x = pd.DataFrame({"old_soft":r.old.eq("SOFT"),"old_hard":r.old.eq("HARD"),
                      "new_soft":r.new.eq("SOFT"),"new_hard":r.new.eq("HARD"),
                      "new_set_used":r.new_age.gt(0),"old_age_10_laps":r.old_age/10,
                      "stationary_second":r.stationary_s,"track_10C":r.track_c/10,
                      "race_10pct":r.progress*10,"position_5":r.before/5,
                      "pre_gap_second":r.gap_before},dtype=float)
    outcomes = ["pace_gain","cost_6","places_5"]
    a = pd.concat([x,r[outcomes]],axis=1)
    a -= a.groupby(r.session).transform("mean")
    X = a[x.columns].to_numpy()
    n,k = X.shape
    clusters = r.session.nunique()
    if np.linalg.matrix_rank(X)!=k or n<=k+clusters:
        raise ValueError("Insufficient independent variation")
    inv = np.linalg.inv(X.T@X)
    for outcome in outcomes:
        y = a[outcome].to_numpy()
        beta = inv@X.T@y
        scores = X*(y-X@beta)[:,None]
        sums = np.stack([scores[r.session.to_numpy()==key].sum(axis=0) for key in r.session.unique()])
        cov = inv@sums.T@sums@inv*clusters/(clusters-1)*(n-1)/(n-k-clusters)
        width = t.ppf(.975,clusters-1)*np.sqrt(cov.diagonal())
        for name,b,w in zip(x.columns,beta,width):
            yield dict(outcome=outcome,factor=name,estimate=b,lo=b-w,hi=b+w,stops=n,races=clusters)


if __name__=="__main__":
    rows = pd.read_csv("pitlab/stops.csv.gz")
    pd.DataFrame(contrasts(rows)).to_csv("pitlab/factors.csv",index=False,float_format="%.5f")
