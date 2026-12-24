"""Refresh optional timing context. The pinned archive is sufficient for offline use."""
import gzip
import json
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

PATH = Path("pitlab/sessions.json.gz")
FIELDS = {
    "stints":"driver_number lap_start lap_end compound tyre_age_at_start stint_number",
    "pit":"driver_number lap_number date lane_duration pit_duration stop_duration",
    "weather":"date track_temperature rainfall",
    "race_control":"date driver_number message flag",
}


def collect(cache, offline=False):
    cache.mkdir(parents=True,exist_ok=True)

    def read(name, url):
        file = cache/(name+".json")
        if not file.exists() and not offline:
            for backoff in [2,10,60]:
                time.sleep(backoff)
                try:
                    with urlopen(Request("https://api.openf1.org/v1/"+url,
                                         headers={"User-Agent":"GridLab-PitStudy/1"}),timeout=40) as resp:
                        payload = json.load(resp)
                    if not isinstance(payload,list):
                        raise ValueError(name)
                    file.write_text(json.dumps(payload))
                    break
                except OSError:
                    if backoff == 60:
                        raise
        return json.loads(file.read_text()) if file.exists() else []

    sessions = {}
    for year in range(2023,2027):
        for event in read(str(year),f"sessions?year={year}&session_name=Race"):
            if event.get("is_cancelled") or event["session_name"]!="Race":
                continue
            key = event["session_key"]
            data = {"key":key}
            for endpoint, fields in FIELDS.items():
                rows = read(f"{key}-{endpoint}",f"{endpoint}?session_key={key}")
                if any(r["session_key"]!=key for r in rows):
                    raise ValueError("Session mismatch")
                if endpoint=="race_control":
                    rows = [r for r in rows if r.get("flag") in ("RED","YELLOW","DOUBLE YELLOW")
                            or "SAFETY CAR" in (r.get("message") or "").upper()
                            or "PENALTY" in (r.get("message") or "").upper()]
                data[endpoint] = [{k:r.get(k) for k in fields.split()} for r in rows]
                if endpoint=="race_control":
                    for r in data[endpoint]:
                        msg=(r["message"] or "").upper()
                        r["message"]=" ".join(k for k in ("SAFETY CAR","PENALTY") if k in msg)
                    data["has_control"] = (cache/f"{key}-{endpoint}.json").exists()
            sessions[event["date_start"][:10]]=data
    if len(sessions)!=93:
        raise ValueError("Expected 93 active Grands Prix")
    PATH.write_bytes(gzip.compress(json.dumps(sessions,sort_keys=True).encode(),mtime=0))


if __name__=="__main__":
    collect(Path(sys.argv[1]),"--offline" in sys.argv)
