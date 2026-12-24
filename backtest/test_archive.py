import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .automatic import run, issue, stamp
from .eras import prior
from .live_features import update


class ArchiveTest(unittest.TestCase):
    def test_annual(self):
        scores = pd.read_csv("archive/yearly.csv")
        self.assertEqual(list(scores.year),list(range(1951,2027)))
        self.assertTrue((scores.train_end < scores.year).all())
        self.assertEqual(scores.races.sum(),1165)
        self.assertFalse(scores[scores.year<1996].lap_pace_coverage.any())
        rows = pd.read_csv("archive/annual-picks.csv")
        self.assertEqual(len(rows),scores.drivers.sum())
        self.assertTrue((rows.groupby("raceId").rich.nunique()==rows.groupby("raceId").size()).all())

    def test_future_data_excluded(self):
        r = pd.read_csv("archive/recent.csv.gz",low_memory=False).tail(500)
        first = prior(r)
        cols = ["lap_pace","lap_spread","driver","team","failure_rate","engine","circuit_effect","pit_load"]
        r.loc[r.date>=r.date.max(),["target","pace","spread","stops","failure","movement"]] = -999
        pd.testing.assert_frame_equal(first[cols],prior(r)[cols])

    def test_live(self):
        with tempfile.TemporaryDirectory(dir=".") as temp:
            root = Path(temp)/"live"
            sessions = json.loads(next(Path("archive/calendars").glob("2026-12-2027*.json")).read_text())["sessions"]
            for kind in ("Sprint","Race"):
                event = next(s for s in sessions if s["session_name"]==kind)
                start = stamp(event["date_start"])
                key = event["session_key"]
                folder = root/"2027"/str(key)
                phase = False
                def read(endpoint,**kwargs):
                    if endpoint=="sessions":
                        return sessions if kwargs["year"]==2027 else []
                    if endpoint=="drivers":
                        return [dict(driver_number=i,last_name=f"D{i}",team_name=f"T{i//2}") for i in range(1,23)]
                    if endpoint=="session_result" or (phase and endpoint=="starting_grid" and kwargs["session_key"]==key):
                        return [dict(driver_number=i,position=i) for i in range(1,23)]
                    if endpoint=="laps":
                        return [dict(lap_number=lap,driver_number=i,lap_duration=90+i/10)
                                for lap in range(1,9) for i in range(1,23)]
                    return []
                now=start-timedelta(hours=6)
                run(now,read,root,lambda:now)
                original = (folder/"qualifying.json").read_bytes()
                self.assertEqual(json.loads(original)["method"],"form-only")
                phase = True
                now=start-timedelta(hours=2)
                run(now,read,root,lambda:now)
                self.assertEqual((folder/"qualifying.json").read_bytes(),original)
                self.assertEqual(len(json.loads((folder/"grid.json").read_text())["entries"]),22)
                now=start+timedelta(hours=8)
                run(now,read,root,lambda:now)
                score=json.loads((folder/"score.json").read_text())
                self.assertEqual(score["phases"]["grid"]["metrics"]["grid"],0)
                self.assertTrue(update(folder,score).pace.notna().all())
                self.assertIn("seasonal",score["phases"]["grid"]["metrics"])
