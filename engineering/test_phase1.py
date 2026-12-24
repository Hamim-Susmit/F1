import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

from .pipeline import Conflict, compare_fast, session_key, utc
from .providers import fast_rows, read, retain
from .validate import quarantine


class Gate(unittest.TestCase):
    def test_immutable(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            folder = Path(tmp)
            a = retain(folder, "provider", "test", b"[1]")
            self.assertEqual(a, retain(folder, "provider", "test", b"[1]"))
            b = retain(folder, "provider", "test", b"[2]")
            self.assertNotEqual(a, b)
            self.assertEqual(read(folder, {"provider": a})[0]["provider"], [1])
            manifest = folder / "test.json"
            manifest.write_text(json.dumps({"provider": b}))
            quarantine(manifest, "bad timestamp")
            self.assertEqual(len(list((folder / "quarantine").glob("*.json"))), 1)

    def test_times(self):
        self.assertEqual(utc("2024-11-23T22:00:00-08:00"), utc("2024-11-24T06:00:00Z"))
        self.assertNotEqual(
            session_key(2027, 1, "Sprint"), session_key(2027, 1, "Race")
        )
        with self.assertRaises(Conflict):
            utc("2026-12-06T13:00:00")

    def test_sector_adapter(self):
        sec = timedelta(seconds=30)
        sample = SimpleNamespace(
            DriverNumber="3",
            LapNumber=2,
            LapTime=sec * 3,
            Sector1Time=sec,
            Sector2Time=sec,
            Sector3Time=sec,
            Compound="SOFT",
            TyreLife=4,
        )
        rows = fast_rows(SimpleNamespace(itertuples=lambda: [sample]))
        table = {
            "laps": [dict(rows[0], sid="2026-23-race")],
            "stints": [
                dict(sid="2026-23-race", car=3, start_lap=1, end_lap=5, compound="SOFT")
            ],
        }
        self.assertEqual(compare_fast(rows, table), 4)
        rows[0]["s1"] = 29
        with self.assertRaises(Conflict):
            compare_fast(rows, table)
