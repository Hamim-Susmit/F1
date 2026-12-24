import unittest

import pandas as pd

from intelligence.report import KEY, OUT, PAIR, compare, conditions


class Comparisons(unittest.TestCase):
    def test_pits_missing_and_threshold(self):
        entries = pd.DataFrame(
            [(2024, 1, "R", i, i, i, "t" + str(i // 2)) for i in range(1, 12)],
            columns=KEY + ["grid", "qualifying", "constructorId"],
        )
        laps = pd.DataFrame(
            [
                (2024, 1, "R", i, n, 90 + i / 10, i, 1 if (i, n) == (2, 3) else None)
                for i in range(1, 11)
                for n in range(1, 9)
            ],
            columns=KEY + ["lap", "seconds", "pos", "stop_id"],
        )
        result = compare(entries, laps).set_index("driver")
        self.assertEqual(result.loc[2, "paired_laps"], 5)
        self.assertAlmostEqual(result.loc[2, "mate_ms"], -100)
        self.assertTrue(pd.isna(result.loc[11, "start_gain"]))
        self.assertTrue(pd.isna(result.loc[1, "mate_ms"]))
        laps.loc[(laps.driver == 3) & (laps.lap == 7), "seconds"] = 130
        result = compare(entries, laps).set_index("driver")
        self.assertEqual(result.loc[2, "paired_laps"], 4)
        self.assertTrue(pd.isna(result.loc[2, "mate_ms"]))
        self.assertEqual(result.loc[2, "broad_paired_laps"], 5)
        with self.assertRaises(ValueError):
            compare(entries, pd.concat([laps, laps.iloc[:1]]))

    def test_weather(self):
        data = {"weather": [], "stints": [{"compound": "SOFT"}]}
        self.assertEqual(conditions(data), "unknown")
        data["weather"] = [{"rainfall": 1}]
        self.assertEqual(conditions(data), "rain-signal")
        data["stints"].append({"compound": "WET"})
        self.assertEqual(conditions(data), "wet-tyres")

    def test_archive(self):
        rows = pd.read_csv(OUT / "entries.csv")
        self.assertEqual(len(rows), 2397)
        self.assertFalse(rows.duplicated(KEY).any())
        self.assertTrue(rows.query("kind=='SR'").conditions.eq("unknown").all())
        self.assertTrue(rows.groupby(PAIR).mate_ms.sum().eq(0).all())
        self.assertEqual(rows.mate_ms.count(), 2096)
        gasly = rows.query("driver=='gasly'").set_index(["year", "round", "kind"])
        for key, expected in [
            ((2024, 1, "R"), ("dry", 3, 46, -294.5)),
            ((2024, 21, "R"), ("wet-tyres", 4, 55, 13)),
            ((2024, 21, "SR"), ("unknown", 0, 21, -538)),
            ((2023, 3, "R"), ("dry", 1, 44, -214)),
        ]:
            row = gasly.loc[key]
            self.assertEqual(
                (row.conditions, row.start_gain, row.paired_laps, row.mate_ms), expected
            )
        sparse = rows.query("year==2023 and kind=='SR' and round!=9")
        self.assertTrue(sparse[["mate_ms", "start_gain"]].isna().all().all())
        for name in ["drivers", "constructors"]:
            self.assertEqual(pd.read_csv(OUT / f"{name}.csv").entries.sum(), len(rows))
