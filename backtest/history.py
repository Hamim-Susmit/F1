"""Preserve F1DB as published and provide a searchable race index."""
import hashlib
import io
import json
import sqlite3
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("archive")
SNAPSHOT = BASE / "f1db-2026.23.0.zip"
EXPECTED = "4507ecb6ccdaba59a65432bcf2645bee9473a5d7ee04e70295c420a57a353780"


def lap_source():
    data = b"".join((BASE / f"jolpica.part{i:02}").read_bytes() for i in range(3))
    if hashlib.sha256(data).hexdigest() != "fbfba0e79619613313ae5f40ed3c9972a03fa1f375d57c26a2193fd17e525be9":
        raise ValueError("Jolpica checksum mismatch")
    return data


def tables():
    if hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("F1DB checksum mismatch")
    with zipfile.ZipFile(SNAPSHOT) as z:
        for name in sorted(z.namelist(), key=lambda x: x != "f1db-races.csv"):
            key = name.removeprefix("f1db-").removesuffix(".csv").replace("-", "_")
            if not key.isidentifier():
                raise ValueError(key)
            yield key, pd.read_csv(z.open(name), low_memory=False, dtype=str, keep_default_na=False)


def build(database=None):
    stats = {}
    conn = sqlite3.connect(database) if database else None
    try:
        for key, frame in tables():
            stats[key] = len(frame)
            if conn:
                frame.to_sql(key, conn, index=False, if_exists="fail", chunksize=2000)
                if "raceId" in frame:
                    conn.execute(f'CREATE INDEX "idx_{key}" ON "{key}"(raceId)')
            if key == "races":
                index = frame.set_index("id", verify_integrity=True)
            elif key.startswith("races_"):
                counts = frame.groupby("raceId").size()
                if not counts.index.isin(index.index).all():
                    raise ValueError(key)
                index[key[6:]] = counts.reindex(index.index, fill_value=0)
        with zipfile.ZipFile(io.BytesIO(lap_source())) as z:
            for name in z.namelist():
                key = name.removesuffix(".csv")
                stats[key] = 0
                for chunk in pd.read_csv(z.open(name), dtype=str, keep_default_na=False, chunksize=20000):
                    if conn:
                        chunk.to_sql(key, conn, index=False,
                                     if_exists="append" if stats[key] else "fail")
                    stats[key] += len(chunk)
        if conn:
            conn.execute("CREATE INDEX by_entry ON formula_one_lap(session_entry_id)")
            conn.execute("""CREATE VIEW lap_history AS
                SELECT y.year, r.number AS round, r.name, s.type, d.reference AS driver,
                       t.reference AS team, l.number AS lap, l.position, l.time, l.is_deleted
                FROM formula_one_lap l
                JOIN formula_one_sessionentry e ON l.session_entry_id=e.id
                JOIN formula_one_session s ON s.id=e.session_id
                JOIN formula_one_round r ON r.id=s.round_id
                JOIN formula_one_season y ON y.id=r.season_id
                JOIN formula_one_roundentry re ON re.id=e.round_entry_id
                JOIN formula_one_teamdriver td ON td.id=re.team_driver_id
                JOIN formula_one_driver d ON d.id=td.driver_id
                JOIN formula_one_team t ON t.id=td.team_id""")
        if len(index) != 1172 or not index.race_results.gt(0).all():
            raise ValueError("Incomplete F1DB races")
        index.to_csv(BASE/"events.csv")
        (BASE/"coverage.json").write_text(json.dumps(stats, indent=2)+"\n")
        if conn:
            conn.commit()
    finally:
        if conn:
            conn.close()


def historic_podium(field, circuit):
    """Descriptive podium frequency by relative grid band, with counts."""
    with zipfile.ZipFile(SNAPSHOT) as z:
        races = pd.read_csv(z.open("f1db-races.csv"), usecols=["id","circuitId"])
        r = pd.read_csv(z.open("f1db-races-race-results.csv"),
                        usecols=["raceId","gridPositionNumber","positionNumber","sharedCar"])
    r = r[r.gridPositionNumber.gt(0) & ~r.sharedCar].copy()
    r["podium"] = r.positionNumber.le(3)
    r["band"] = ((r.gridPositionNumber-1) * 5 /
                 r.groupby("raceId").gridPositionNumber.transform("max")).astype(int)
    local = r[r.raceId.isin(races.loc[races.circuitId == circuit, "id"])]
    def rates(group):
        result = group.groupby("band").podium.agg(["sum","size"])
        return [dict(starts=int(result.loc[b,"size"]), podiums=int(result.loc[b,"sum"]))
                if b in result.index else dict(starts=0, podiums=0)
                for b in np.arange(field)*5//field]
    return rates(r), rates(local)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv)>1 else None)
