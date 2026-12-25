import unittest

import numpy as np
import pandas as pd

from simulation.replay import OUT, archive, conditional, entries, race, scenarios


class JointReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = archive()
        cls.data = entries(cls.results)

    def test_exits_do_not_train_pace(self):
        history = self.data.query("year==2023").copy()
        test = self.data.query("year==2024 and round==1")
        altered = history[history.cause.eq("none")].copy()
        # Closing gaps in the source order must have no effect on conditional pace.
        altered["finish"] = altered.groupby("date").finish.rank()
        for before, after in zip(
            conditional(history, test), conditional(altered, test)
        ):
            np.testing.assert_allclose(before, after)

    def test_one_exit_and_distance_order(self):
        curve = np.array([[0] * 5, [1, 1, 1, 0, 0], [1] * 5, [1] * 5], dtype=float)
        random = (np.full((2, 4), 0.35), np.zeros((2, 4)), np.zeros(2, dtype=int))
        order, stage = scenarios(curve, np.zeros(4), 10, np.zeros((1, 101)), random)
        np.testing.assert_array_equal(stage, [[0, 3, 5, 5]] * 2)
        np.testing.assert_array_equal(order, [[4, 3, 1, 2]] * 2)
        curve[0, 1] = 1
        with self.assertRaises(ValueError):
            scenarios(curve, np.zeros(4), 10, np.zeros((1, 101)), random)

    def test_outcome_isolation(self):
        history = self.data.query("year<2025")
        test = self.data.query("year==2025 and round==1")
        prior = self.results.query("2020<=year<2025")
        changed = test.assign(cause="incident", status="Retired", finish=1)
        for a, b in zip(
            race(history, test, prior, n=100), race(history, changed, prior, n=100)
        ):
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        with self.assertRaises(ValueError):
            list(race(history, test, self.results, n=20))

    def test_probability_and_order(self):
        rows = pd.read_csv(OUT / "predictions.csv")
        self.assertEqual(len(rows), 3 * 1464)
        self.assertFalse(rows.isna().any().any())
        self.assertTrue(rows.query("model=='no_exits'").exit_share.eq(0).all())
        self.assertLess((rows.risk - rows.exit_share).abs().max(), 0.025)
        self.assertTrue(((rows.win <= rows.podium) & (rows.podium <= rows.top10)).all())
        for _, g in rows.groupby(["date", "model"]):
            np.testing.assert_array_equal(
                np.sort(g.predicted), np.arange(1, len(g) + 1)
            )
            np.testing.assert_allclose(g[["win", "podium", "top10"]].sum(), [1, 3, 10])
            self.assertAlmostEqual(g.expected.sum(), len(g) * (len(g) + 1) / 2)
