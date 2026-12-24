"""Paired race bootstrap and offline season explorer."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def render():
    annual = pd.read_csv("archive/yearly.csv")
    picks = pd.read_csv("archive/annual-picks.csv")
    rng = np.random.default_rng(2027)
    rows = []
    for record in annual.to_dict("records"):
        year = record["year"]
        test = picks[picks.year==year]
        errors = (test[["base","core","no_laps","rich","selected"]]
                  .sub(test.actual,axis=0).abs().groupby(test.raceId).mean())
        if any(abs(errors[k].mean()-record[k])>1e-5 for k in errors):
            raise ValueError(year)
        for baseline,key in [("base","gain"),("no_laps","lap_gain")]:
            delta = errors[baseline] - errors.rich
            samples = rng.choice(delta,(5000,len(delta))).mean(axis=1)
            record[key+"_lo"],record[key+"_hi"] = np.quantile(samples,[.025,.975])
        rows.append(record)
    pd.DataFrame(rows).to_csv("archive/intervals.csv",index=False,float_format="%.6f")
    html = Path("backtest/trends.html").read_text()
    Path("docs/seasons.html").write_text(html.replace("/*DATA*/",json.dumps(rows)))


if __name__ == "__main__":
    render()
