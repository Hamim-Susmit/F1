import unittest

import numpy as np
import pandas as pd

from reliability.models import CAUSES, OUT, SOURCE, archive, orders, risks, survival


class Replay(unittest.TestCase):
    def test_mass_and_coverage(self):
        ret = pd.read_csv(OUT / "retirements.csv")
        self.assertEqual(len(ret), 4323)
        self.assertTrue(
            ret.groupby(["year", "round", "driverId"]).model.nunique().eq(3).all()
        )
        curve = ret[["s20", "s40", "s60", "s80", "s100"]].to_numpy()
        self.assertTrue(((curve >= 0) & (curve <= 1)).all())
        self.assertTrue((np.diff(curve, axis=1) <= 0).all())
        np.testing.assert_allclose(ret.s100 + ret[CAUSES].sum(axis=1), 1, atol=2.1e-6)
        order = pd.read_csv(OUT / "orders.csv")
        self.assertEqual(len(order), 1464)
        for _, race in order.groupby("date"):
            np.testing.assert_array_equal(
                np.sort(race.crossed), np.arange(1, len(race) + 1)
            )

    def test_unseen_and_absorption(self):
        train = archive().query("year<2024").copy()
        new = train.iloc[:1].copy()
        for name in ["driverId", "constructorId", "engineManufacturerId"]:
            new[name] = "unknown"
        np.testing.assert_allclose(
            survival(train, new, True), survival(train, new, False)
        )
        train["stage"] = 0
        train["cause"] = "technical"
        output = survival(train, new, False)
        self.assertLess(output[0, 0], 0.001)
        self.assertGreater(output[0, 5], 0.99)

    def test_outcome_isolation(self):
        data = archive()
        altered = data.copy()
        altered.loc[altered.year >= 2024, ["stage", "cause"]] = [0, "incident"]
        for a, b in list(zip(risks(data), risks(altered)))[:2]:
            pd.testing.assert_frame_equal(
                a.iloc[:, -8:], b.iloc[:, -8:], check_exact=True
            )
        a = list(risks(data))[2]
        b = list(risks(altered))[2]
        pd.testing.assert_frame_equal(
            a[a["round"] == 1].iloc[:, -8:], b[b["round"] == 1].iloc[:, -8:]
        )
        self.assertFalse(a.s100.equals(b.s100))
        raw = pd.read_csv(SOURCE)
        changed = raw.copy()
        changed.loc[changed.year >= 2024, "finish"] = 1
        first, estimates = next(orders(raw))
        second, other = next(orders(changed))
        pd.testing.assert_frame_equal(
            first.drop(columns="finish"), second.drop(columns="finish")
        )
        pd.testing.assert_frame_equal(estimates, other)
        unseen = estimates[
            estimates.term.str.startswith("car_") & estimates.term.str.endswith("_2024")
        ]
        self.assertGreater(len(unseen), 0)
        self.assertTrue(unseen["mean"].eq(0).all())
        np.testing.assert_allclose(unseen.sd, 1.5)
