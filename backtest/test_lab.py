import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .ingest import SOURCE, validate
from .run import FEATURES, adapt, features, summary
from .season import FIELDS, freeze, score


class Lab(unittest.TestCase):
    def setUp(self):
        self.raw = pd.read_csv(SOURCE)
        self.out = pd.read_csv("backtest/predictions.csv")

    def test_snapshot(self):
        validate(self.raw.fillna("").to_dict("records"))
        self.assertEqual(len(self.raw), 1904)
        self.assertEqual(len(self.out), 1464)
        for _, race in self.out.groupby("date"):
            for k in ["baseline", "form", "model", "adaptive"]:
                self.assertEqual(sorted(race[k]), list(range(1, len(race)+1)))
            self.assertAlmostEqual(race.model_podium.sum(), 3, places=5)
        metrics = json.loads(Path("backtest/metrics.json").read_text())
        self.assertAlmostEqual(summary(self.out)["gain"], metrics["all"]["gain"])

    def test_no_current_outcomes(self):
        before = features(self.raw)
        date = "2026-03-08"
        self.raw.loc[self.raw.date >= date, ["finish","status"]] = [100,"Retired"]
        after = features(self.raw)
        pd.testing.assert_frame_equal(before.loc[before.date <= date, FEATURES],
                                      after.loc[after.date <= date, FEATURES])
        self.out.loc[self.out.date >= date,"finish"] = 100
        replay = pd.concat(list(adapt(self.out)))
        self.assertEqual(list(replay[replay.date <= date].adaptive),
                         list(self.out[self.out.date <= date].adaptive))

    def test_dress_rehearsal(self):
        start = datetime(2027,3,1,tzinfo=timezone.utc)
        early, late = start-timedelta(hours=1), start+timedelta(hours=3)
        rows = self.raw[self.raw.date=="2026-03-08"]
        grid = rows[FIELDS].copy()
        actual = rows[["driver","finish","status"]]
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp)
            args = (grid, start, 1, "albert_park")
            with self.assertRaises(ValueError):
                freeze(*args, late, root)
            path = freeze(*args, early, root)
            with self.assertRaises(FileExistsError):
                freeze(*args, early, root)
            with self.assertRaises(ValueError):
                score(path, actual.iloc[1:], late)
            self.assertIn("model", score(path, actual, late))
            freeze(grid, start+timedelta(days=7), 2, "test", late, root)
