import base64
import gzip
from pathlib import Path

import pandas as pd


def render():
    rows = pd.read_csv("pitlab/stops.csv.gz")
    columns = ("year round race kind lap driver team transition old_age new_age stationary_s lane_s "
               "track_c rain control_alert penalty_notice pre_s post_s peer_gain pace_gain "
               "cost_6 places_5 teammate_gain quality usable screened car peer_cars before exit_change "
               "finish status").split()
    encoded = rows[columns].to_json(orient="split",index=False,double_precision=4)
    payload = base64.b64encode(gzip.compress(encoded.encode(),mtime=0)).decode()
    template = Path("pitlab/template.html").read_text()
    Path("docs/stops.html").write_text(template.replace("PAYLOAD",payload))


if __name__=="__main__":
    render()
