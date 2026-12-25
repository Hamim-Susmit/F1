import unittest

import numpy as np
import pandas as pd

from comparison.study import FEATURES, OUT, SOURCE, elo, features, fold, screen


class Study(unittest.TestCase):
    def test_leakage(self):
        raw = pd.read_csv(SOURCE)
        cutoff = raw.loc[raw.year.eq(2025), "date"].unique()[5]
        changed = raw.copy()
        after = changed.date.ge(cutoff)
        changed.loc[after, "finish"] = (
            changed.groupby("date").finish.transform("size")[after]
            + 1
            - changed.finish[after]
        )
        changed.loc[after, "status"] = "Changed"

        def replay(frame):
            data = features(frame)
            data["elo"] = elo(data)
            prior = data[data.date <= cutoff]
            predictions = pd.concat(list(fold(prior, 2025))).drop(columns="finish")
            return prior[FEATURES + ["elo"]], predictions

        for a, b in zip(replay(raw), replay(changed)):
            pd.testing.assert_frame_equal(a, b, check_exact=True)

    def test_complete_fields(self):
        rows = pd.read_csv(OUT / "predictions.csv")
        self.assertEqual(rows.date.nunique(), 71)
        self.assertEqual(rows.model.nunique(), 9)
        self.assertFalse(rows.isna().any().any())
        self.assertTrue(rows.groupby(["date", "driver"]).model.nunique().eq(9).all())
        for _, race in rows.groupby(["date", "model"]):
            np.testing.assert_array_equal(
                np.sort(race.predicted), np.arange(1, len(race) + 1)
            )
            self.assertAlmostEqual(race.podium.sum(), 3, places=4)
        legacy = pd.read_csv(SOURCE.with_name("predictions.csv"))
        matched = rows.query("model=='forest'").merge(
            legacy[["date", "driver", "model"]].rename(columns={"model": "legacy"}),
            on=["date", "driver"],
            validate="1:1",
        )
        self.assertEqual(len(matched), 1464)
        np.testing.assert_array_equal(matched.predicted, matched.legacy)

    def test_gate(self):
        scores = pd.read_csv(OUT / "races.csv")
        metrics = pd.read_csv(OUT / "metrics.csv", index_col=0)
        scores.loc[scores.model.eq("ridge"), "mae"] = 0.0
        self.assertTrue(
            screen(scores, metrics).query("candidate=='ridge'").passes_contrast.all()
        )
        metrics.loc["ridge", "ece"] = 1.0
        self.assertFalse(screen(scores, metrics).passes_contrast.any())
        with self.assertRaises(ValueError):
            screen(scores.iloc[1:], metrics)
