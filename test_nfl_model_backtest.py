"""NFL model backtest: the real evaluate_prop with as_of_week sees only earlier weeks and skips season-wide tables."""
import sys
import types
import unittest
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.modules.setdefault("nflreadpy", types.ModuleType("nflreadpy"))      # nflverse client isn't needed for these tests
if "streamlit" not in sys.modules:                                        # minimal stand-in: cache decorators pass through
    _st = types.ModuleType("streamlit")
    _passthrough = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))
    _st.cache_data = _st.cache_resource = _passthrough
    _st.session_state = {}
    sys.modules["streamlit"] = _st
import multi_sport_engine as mse                                          # noqa: E402
import model_backtest as mb                                               # noqa: E402


def logs() -> pd.DataFrame:
    """Last season: 17 weeks of 4 catches. This season: weeks 1-4 at 4 catches, weeks 5-12 at 12 catches (the future)."""
    rows = [{"SEASON": 2025, "WEEK": w, "RECEPTIONS": 4.0} for w in range(1, 18)]
    rows += [{"SEASON": 2026, "WEEK": w, "RECEPTIONS": 4.0 if w <= 4 else 12.0} for w in range(1, 13)]
    d = pd.DataFrame(rows)
    d["PID"], d["TEAM"], d["POS"], d["OPP"] = "p1", "BUF", "WR", "MIA"
    d["SEASON_TAG"] = np.where(d["SEASON"] == 2026, "current", "prior")
    d["DATE"] = "Wk " + d["WEEK"].astype(str)
    d["OPPONENT"] = "vs MIA"
    d["WEEK_NUM"] = d["WEEK"]
    for c in ("RECEIVING YARDS", "PASSING YARDS", "RUSHING YARDS", "TARGETS", "RECEIVING TDS"):
        d[c] = 0.0
    return d


def no_tables(*a: Any, **k: Any) -> Any:
    raise AssertionError("a season-wide table was loaded in a backtest")



def setUpModule() -> None:          # these tests check the older Pinnacle rule (verdict.MODE = "pinnacle")
    import verdict as _v
    _v._SAVED_MODE, _v.MODE = _v.MODE, "pinnacle"


def tearDownModule() -> None:
    import verdict as _v
    _v.MODE = getattr(_v, "_SAVED_MODE", "cost")

class TestAsOfWeek(unittest.TestCase):
    def run_eval(self, week: Any) -> dict:
        with patch.object(mse, "fetch_nfl_player_logs", return_value=(logs(), None)), \
             patch.object(mse, "load_weekly", side_effect=no_tables if week is not None else (lambda *a, **k: pd.DataFrame())):
            return mse.evaluate_prop("Test WR", "RECEPTIONS", 5.5, -110, -110, season=2026, adj_cfg={"injuries": True, "vegas": True},
                                     as_of_week=week)

    def test_future_weeks_ignored(self) -> None:
        early = self.run_eval(5)
        self.assertNotIn("error", early)
        self.assertLess(early["mu"], 6.0)                         # only 4-catch games are visible before week 5
        late = self.run_eval(13)
        self.assertGreater(late["mu"], early["mu"] + 2.0)        # the 12-catch weeks count once they're in the past
        self.assertNotIn("six_point", early)
        self.assertIsNone(early["matchup"])
        self.assertIsNone(early["inj"])
        self.assertIn("Over", early["sides"])

    def test_no_games_before(self) -> None:
        with patch.object(mse, "fetch_nfl_player_logs", return_value=(logs()[logs()["SEASON"] == 2026], None)):
            r = mse.evaluate_prop("Test WR", "RECEPTIONS", 5.5, -110, -110, season=2026, as_of_week=1)
        self.assertIn("error", r)


class TestNflVerdicts(unittest.TestCase):
    def test_nfl_rule_used(self) -> None:
        props = pd.DataFrame({"PROP_ID": ["a"], "DAY": ["2026-09-14"], "GAME": ["X @ Y"], "PLAYER": ["P"], "STAT": ["RECEPTIONS"],
                              "LINE": [4.5], "OVER": [-110], "UNDER": [-110], "PIN_STATUS": ["Same line"], "GAP_OVER": [-2.0],
                              "FAV_SIDE": ["Under"], "ACTUAL": [3.0]})
        res = pd.DataFrame({"PROP_ID": ["a"], "SIDE": ["Under"], "ODDS": [-110], "P_MODEL": [60.0], "P_MARKET": [50.0], "EDGE": [10.0],
                            "EV_PCT": [5.0], "ERROR": [""]})
        d = mb.with_verdicts(res, props, "NFL")
        self.assertIn("LEAN", str(d["VERDICT"].iloc[0]))         # NFL never says STRONG/BET: its rule is LEAN


if __name__ == "__main__":
    unittest.main()
