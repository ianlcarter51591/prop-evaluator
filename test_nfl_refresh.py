"""The NFL Evaluate tab's refresh button: fresh price, queued re-evaluation, live and error messages."""
import unittest
from unittest.mock import patch

import pandas as pd

from test_nfl_integration import install, make_weekly
from test_live_refresh import EVENTS

BOARD = pd.DataFrame({"Player": ["P. Mahomes"] * 4, "Line": [250.5, 250.5, 252.5, 252.5], "Odds": [-120, -100, -110, -110],
                      "Side": ["Over", "Under", "Over", "Under"], "Bookmaker": ["draftkings", "draftkings", "pinnacle", "pinnacle"]})


class TestRefresh(unittest.TestCase):
    def setUp(self):
        self.app, _ = install(make_weekly(1.0))
        ss = self.app.st.session_state
        ss.clear()
        ss["last_ctx"] = {"stat": "Passing Yards", "line": 248.5, "over": -110, "under": -110}
        ss["last_res"] = {"player_name": "P. Mahomes", "team": "KC", "matchup": {"opponent": "BUF", "gameday": "2026-11-29"}}

    def run_refresh(self, now, board=BOARD):
        a = self.app
        import importlib.util, os
        spec = importlib.util.spec_from_file_location("real_odds_client", os.path.join(os.path.dirname(__file__), "odds_api_client.py"))
        real = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(real)
        with patch.object(a, "summarize_board", real.summarize_board), patch.object(a, "_secret", return_value="key"), patch.object(a, "list_events", return_value=(EVENTS, 400)), \
             patch.object(a, "fetch_prop_board", return_value=(board, 399)) as fb, \
             patch.object(a.live_refresh.pd.Timestamp, "now", return_value=now), \
             patch.object(a, "_queue_open", return_value="ok") as q:
            a.refresh_prop()
        return fb, q

    def test_pregame(self):
        fb, q = self.run_refresh(pd.Timestamp("2026-11-29T18:00:00Z"))
        self.assertEqual(fb.call_args[0][:3], ("NFL", "a", "Passing Yards"))
        self.assertEqual(q.call_args[0][:5], ("P. Mahomes", "Passing Yards", 250.5, -120.0, -100.0))
        lvl, msg = self.app.st.session_state["refresh_msg"]
        self.assertEqual(lvl, "success")
        self.assertIn("Line 248.5 → 250.5", msg)
        self.assertEqual(self.app.st.session_state["pin_stat"], "Passing Yards")

    def test_live_warning_and_missing_player(self):
        _, q = self.run_refresh(pd.Timestamp("2026-11-29T22:00:00Z"))
        self.assertIn("LIVE price", self.app.st.session_state["refresh_msg"][1])
        self.assertFalse(q.called)                                                       # live: not re-evaluated or re-snapshotted
        _, q = self.run_refresh(pd.Timestamp("2026-11-29T18:00:00Z"), BOARD.assign(Player="Someone Else"))
        self.assertFalse(q.called)
        self.assertIn("no longer lists", self.app.st.session_state["refresh_msg"][1])


if __name__ == "__main__":
    unittest.main()


class TestLiveGuard(unittest.TestCase):
    def test_live_now(self):
        app, _ = install(make_weekly(1.0))
        ss = app.st.session_state
        ss.clear()
        ss.update(board_game_label="Buffalo Bills @ Kansas City Chiefs (Sun 4:25 PM ET)",
                  board_commence=(pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=1)).isoformat())
        self.assertTrue(app.live_now({"team": "KC"}))
        self.assertFalse(app.live_now({"team": "DAL"}))                              # different game
        ss["board_commence"] = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=1)).isoformat()
        self.assertFalse(app.live_now({"team": "KC"}))                               # not started yet
