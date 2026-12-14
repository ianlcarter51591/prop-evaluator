"""Anytime-TD support in the historical odds backtest: Yes/No parsing, estimated No, Yes-side grading."""
import unittest

import numpy as np
import pandas as pd

import odds_backtest as ob

LABELS = {"player_anytime_td": "ANYTIME TOUCHDOWN SCORER", "player_receptions": "RECEPTIONS"}


def payload() -> dict:
    td = lambda name, price, desc: {"name": name, "price": price, "description": desc}
    return {"data": {"bookmakers": [
        {"key": "draftkings", "markets": [
            {"key": "player_anytime_td", "outcomes": [td("Yes", 150, "A Back"), td("Yes", -120, "B Back")]},
            {"key": "player_receptions", "outcomes": [{"name": "Over", "price": -110, "point": 4.5, "description": "A Back"},
                                                      {"name": "Under", "price": -110, "point": 4.5, "description": "A Back"}]}]},
        {"key": "pinnacle", "markets": [
            {"key": "player_anytime_td", "outcomes": [td("Yes", 120, "A Back"), td("No", -140, "A Back")]}]},
    ]}}


class TestParse(unittest.TestCase):
    def test_yes_no_rows(self) -> None:
        o = ob.outcomes(payload(), LABELS)
        td = o[o["STAT"] == "ANYTIME TOUCHDOWN SCORER"]
        self.assertEqual(len(td[td["BOOK"] == "draftkings"]), 2)             # Yes-only DK rows kept (No estimated)
        self.assertTrue((td["LINE"] == 0.5).all())
        dk_a = td[(td["BOOK"] == "draftkings") & (td["PLAYER"] == "A Back")].iloc[0]
        self.assertEqual(dk_a["OVER"], 150)
        self.assertLess(dk_a["UNDER"], 0)                                      # 60% Yes-miss x 1.2 hold -> about -257
        pin_a = td[td["BOOK"] == "pinnacle"].iloc[0]
        self.assertEqual(pin_a["UNDER"], -140)                                 # real No price kept
        self.assertEqual(len(o[o["STAT"] == "RECEPTIONS"]), 1)

    def test_pair_gives_pinnacle_chance(self) -> None:
        m = ob.pair(ob.outcomes(payload(), LABELS))
        a = m[(m["PLAYER"] == "A Back") & (m["STAT"] == "ANYTIME TOUCHDOWN SCORER")].iloc[0]
        self.assertAlmostEqual(a["PIN_P_OVER"], 100 * (100 / 220) / (100 / 220 + 140 / 240), places=3)


class TestReport(unittest.TestCase):
    def props(self) -> pd.DataFrame:
        rows = [("A", 150, 45.0, 1), ("B", 150, 45.0, 0), ("C", 300, 20.0, 0), ("D", -120, None, 2)]
        d = pd.DataFrame([{"PROP_ID": n, "DAY": "2026-09-14", "EVENT_ID": "e", "GAME": "g", "PLAYER": n, "STAT": "ANYTIME TOUCHDOWN SCORER",
                           "LINE": 0.5, "OVER": o, "UNDER": -200, "PIN_P_OVER": p, "FAV_SIDE": "Over" if p else "", "GAP": 5.0 if p else np.nan,
                           "FAV_ODDS": o, "ACTUAL": a} for n, o, p, a in rows])
        return d.reindex(columns=ob.PROP_COLS)

    def test_td_tables(self) -> None:
        t = ob.report(self.props())
        allr = t["td_all"].iloc[0]
        self.assertEqual((allr["PICKS"], allr["W"], allr["L"]), (4, 2, 2))
        self.assertAlmostEqual(allr["UNITS"], 1.5 + 100 / 120 - 2, places=2)
        ev = t["td_ev"].set_index("TD_BUCKET")
        self.assertEqual(ev.loc["10%+ +EV", "PICKS"], 2)                       # 45% x 2.5 - 1 = +12.5%
        self.assertEqual(ev.loc["Pinnacle says -EV", "PICKS"], 1)              # 20% x 4.0 - 1 = -20%
        self.assertEqual(ev.loc["No Pinnacle price", "PICKS"], 1)
        self.assertTrue(t["gap"].empty or t["gap"]["PICKS"].sum() == 0)        # TD rows stay out of the Over/Under gap tables


class TestGradeTd(unittest.TestCase):
    def test_td_without_pinnacle_is_graded_and_errors_reported(self) -> None:
        props = pd.DataFrame([{"PROP_ID": "t1", "DAY": "2026-09-21", "PLAYER": "A", "STAT": "ANYTIME TOUCHDOWN SCORER", "FAV_SIDE": np.nan},
                              {"PROP_ID": "r1", "DAY": "2026-09-21", "PLAYER": "B", "STAT": "RECEPTIONS", "FAV_SIDE": ""},
                              {"PROP_ID": "r2", "DAY": "2026-09-21", "PLAYER": "C", "STAT": "RECEPTIONS", "FAV_SIDE": "Under"}]
                             ).reindex(columns=ob.PROP_COLS)
        store = ob.Store(pd.DataFrame(columns=ob.LOG_COLS), props)
        seen = []
        n = ob.grade(store, lambda part: (seen.extend(part["PROP_ID"]), pd.Series(1.0, index=part["PROP_ID"]))[1], "2026-12-13")
        self.assertEqual(sorted(seen), ["r2", "t1"])                           # no-Pinnacle receptions skipped, TD kept
        self.assertEqual(n, 2)
        errs = []
        store2 = ob.Store(pd.DataFrame(columns=ob.LOG_COLS), props.assign(ACTUAL=np.nan))
        self.assertEqual(ob.grade(store2, lambda part: 1 / 0, "2026-12-13", errors=errs), 0)
        self.assertIn("ZeroDivisionError", errs[0])


if __name__ == "__main__":
    unittest.main()
