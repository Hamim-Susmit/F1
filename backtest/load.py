"""Replace only the dedicated historical mart in one PostgreSQL transaction."""
import csv
import json
import os
from pathlib import Path

import psycopg

ROOT = Path(__file__).parent


def load():
    with psycopg.connect(os.environ["DATABASE_URL"]) as db:
        db.execute((ROOT / "warehouse.sql").read_text())
        db.execute("TRUNCATE race_lab.forecast, race_lab.result, race_lab.event")
        seen = set()
        with (ROOT / "races.csv").open() as source:
            for row in csv.DictReader(source):
                if row["date"] not in seen:
                    db.execute("INSERT INTO race_lab.event VALUES (%s,%s,%s,%s,%s,%s,%s)",
                               [row[k] for k in "date year rnd circuit session temp wet".split()])
                    seen.add(row["date"])
                db.execute("INSERT INTO race_lab.result VALUES (%s,%s,%s,%s,%s,%s,%s)",
                           [row[k] or None for k in "date driver team grid qualifying finish status".split()])
        with (ROOT / "predictions.csv").open() as source:
            with db.cursor().copy("COPY race_lab.forecast FROM STDIN") as stream:
                for row in csv.DictReader(source):
                    stream.write_row([row[k] for k in
                                      "date driver baseline form model adaptive weight model_podium low high".split()])
        check = json.loads((ROOT / "metrics.json").read_text())["all"]
        races, mae, wins = db.execute(
            "SELECT races,mae,wins FROM race_lab.scorecard WHERE season IS NULL").fetchone()
        if (races != check["races"] or abs(float(mae)-check["mae"]["model"]) > 1e-8
                or wins != check["wins"]):
            raise ValueError("Warehouse and Python disagree")
        print(db.execute("SELECT * FROM race_lab.scorecard ORDER BY season").fetchall())


if __name__ == "__main__":
    load()
