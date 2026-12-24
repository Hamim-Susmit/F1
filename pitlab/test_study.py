import unittest
import pandas as pd

from .live import analyze
from .study import event_study,context


def laps():
    rows = []
    for car in (1,2,3,4):
        for lap in range(1,14):
            stop = car==2 and lap==7
            # All cars gain 1s from conditions. Car 2 gains another 2s after its out-lap.
            sec = 90 - int(lap>=9) - 2*int(car==2 and lap>=9) + 20*stop
            rows.append(dict(year=2027,session=9,team=car//2,driver=str(car),race="fixture",
                             race_date="2027-01-01",kind="R",round=1,pos=car,car=car,
                             visit=int(stop),status="Finished",finish=car,
                             lap=lap,seconds=sec,stop_id="test" if stop else None,
                             lane_s=23 if stop else None))
    return pd.DataFrame(rows)


class Tests(unittest.TestCase):
    def test_windows(self):
        r, = event_study(laps())
        self.assertEqual(r["raw_gain"],3)
        self.assertEqual(r["pace_gain"],2)
        self.assertEqual(r["cost_6"],12)
        self.assertEqual(r["teammate_gain"],2)

    def test_control_exclusions(self):
        data = laps()
        data.loc[(data.car!=2)&(data.lap==9),"seconds"] = None
        r, = event_study(data)
        self.assertEqual(r["quality"],"few peers")
        self.assertNotIn("pace_gain",r)
        data.loc[(data.car==2)&(data.lap==6),"stop_id"] = "second"
        self.assertTrue(all(r["quality"]=="another stop" for r in event_study(data)))

    def test_same_compound(self):
        stints = [dict(driver_number=2,lap_start=1,lap_end=7,stint_number=1,
                       tyre_age_at_start=2,compound="SOFT"),
                  dict(driver_number=2,lap_start=8,lap_end=13,stint_number=2,
                       tyre_age_at_start=0,compound="SOFT")]
        r = context({"stints":stints})(2,7,23)
        self.assertEqual((r["old_age"],r["new_age"]),(9,0))
        self.assertNotIn("new",context({"stints":stints})(2,6,23))
        self.assertNotIn("rain",r)

    def test_openf1(self):
        data = laps()
        event = dict(year=2027,session_key=11,circuit_short_name="test",session_name="Race",
                     date_start="2027-01-01T12:00:00Z")
        details = dict(drivers=[],laps=[dict(driver_number=r.car,lap_number=r.lap,
                       date_start=f"2027-01-01T12:{2*r.lap:02}:00Z",lap_duration=r.seconds)
                       for r in data.itertuples()],
                       pit=[dict(driver_number=2,lap_number=7,lane_duration=23,
                                 date="2027-01-01T12:15:00Z")])
        positions = [dict(driver_number=i,date=event["date_start"],position=i) for i in range(1,5)]
        r = analyze(event,details,positions,[])["visits"][0]
        self.assertEqual(r["pace_gain"],2)
        self.assertIsNone(r["finish"])

    def test_snapshot(self):
        r=pd.read_csv("pitlab/stops.csv.gz")
        self.assertEqual(len(r),13303)
        self.assertTrue(r.stop_id.is_unique)
        self.assertEqual(r.query("kind=='R' and quality=='matched'").shape[0],6792)
        self.assertTrue(r.loc[r.quality!='matched','pace_gain'].isna().all())
        self.assertTrue(r.loc[r.year<2023,'transition'].isna().all())
        self.assertFalse(r.loc[r.screened,'control_alert'].eq(True).any())
