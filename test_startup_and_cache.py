"""Startup self-check (incl. a repro of the Streamlit ImportError) and the six-point cache / ESPN window.
Run: python -m unittest -v test_startup_and_cache"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import MagicMock, patch

HERE = os.path.dirname(os.path.abspath(__file__))


def run_in_folder(files: dict, code: str) -> str:
    """Run `code` in a temp folder that holds copies of the real files plus `files` overrides."""
    with tempfile.TemporaryDirectory() as d:
        for name in ("startup_check.py", "nfl_matchups.py", "nfl_adjust.py", "six_point_core.py", "odds_credits.py", "nfl_six_point.py", "multi_sport_engine.py", "nfl_headshots.py",
                     "cloud_store.py", "validation.py", "parlay.py", "vegas_env.py", "nfl_vegas.py", "nfl_snapshots.py",
                     "nfl_bet_log.py", "shared_ui.py", "pin_check.py", "favorites.py", "best_picks.py", "prop_review.py", "nfl_prior.py", "verdict.py", "live_refresh.py", "strong_track.py", "defense_tags.py", "consensus.py", "injury_watch.py", "theme.py", "bet_rules.py", "game_news.py", "odds_backtest.py", "model_backtest.py", "anchor.py", "stale_backtest.py"):
            if name not in files:
                open(os.path.join(d, name), "w").write(open(os.path.join(HERE, name)).read())
        for name, body in files.items():
            open(os.path.join(d, name), "w").write(body)
        if "streamlit.py" not in files:        # the sandbox has no streamlit; nfl_adjust only needs cache_data
            open(os.path.join(d, "streamlit.py"), "w").write(
                "def cache_data(*a, **k):\n    return a[0] if a and callable(a[0]) else (lambda f: f)\n")
        for name in ("sports_data", "odds_api_client", "live_game"):
            if f"{name}.py" not in files:
                open(os.path.join(d, f"{name}.py"), "w").write(STUBS[name])
        r = subprocess.run([sys.executable, "-c", code], cwd=d, capture_output=True, text=True)
        return r.stdout + r.stderr


STUBS = {
    "sports_data": textwrap.dedent("""
        NFL_TEAMS=[]
        def clean_name(n): return n
        def clean_series(s): return s
        def current_nfl_season(): return 2026
        def fetch_nfl_player_logs(*a): return None, "x"
        def load_schedule(*a): return None
        def load_weekly(*a): return None
        def next_game(*a): return None
    """),
    "odds_api_client": "MARKETS={}\nclass OddsApiError(Exception): pass\ndef fetch_prop_board(*a): pass\ndef list_events(*a): pass\ndef player_offers(*a): pass\ndef summarize_board(*a): pass\n",
    "live_game": "def scoreboard(*a): pass\ndef headshot_url(*a): pass\ndef evaluate_live(*a): pass\n",
}
GOOD_MATCHUPS = open(os.path.join(HERE, "nfl_matchups.py")).read()


class TestStartupCheck(unittest.TestCase):
    def test_complete_file_set_has_no_problems(self):
        self.assertEqual(run_in_folder({}, "import startup_check; print(startup_check.problems())").strip(), "[]")

    def test_reproduces_the_streamlit_importerror_and_names_the_culprit(self):
        broken = GOOD_MATCHUPS.replace("def matchup_table(", "def _renamed_matchup_table(")
        out = run_in_folder({"nfl_matchups.py": broken}, "import multi_sport_engine")
        self.assertIn("ImportError", out)                       # the crash the user saw
        self.assertIn("matchup_table", out)
        out = run_in_folder({"nfl_matchups.py": broken}, "import startup_check; print(startup_check.problems())")
        self.assertIn("nfl_matchups.py is an older or different version", out)
        self.assertIn("matchup_table", out)

    def test_old_engine_with_new_app_is_caught(self):
        eng = open(os.path.join(HERE, "multi_sport_engine.py")).read().replace("gameday: Optional[str] = None, six_point: bool = True", "")
        eng = eng.replace("adj_cfg: Optional[Dict[str, Any]] = None,\n", "adj_cfg: Optional[Dict[str, Any]] = None\n", 1)
        out = run_in_folder({"multi_sport_engine.py": eng}, "import startup_check; print(startup_check.problems())")
        self.assertIn("evaluate_prop() has no gameday, six_point", out)

    def test_missing_file_and_missing_package_are_named(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("startup_check.py",):
                open(os.path.join(d, name), "w").write(open(os.path.join(HERE, name)).read())
            out = subprocess.run([sys.executable, "-c", "import startup_check; print('\\n'.join(startup_check.problems()))"],
                                 cwd=d, capture_output=True, text=True).stdout
        self.assertIn("nfl_matchups.py is missing", out)
        out = run_in_folder({"sports_data.py": "import not_a_real_package_xyz\n"}, "import startup_check; print(startup_check.problems())")
        self.assertIn("not_a_real_package_xyz", out)
        self.assertIn("requirements.txt", out)

    def test_missing_shared_core_is_named_as_a_file_not_a_package(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("startup_check.py", "nfl_matchups.py", "nfl_adjust.py", "nfl_six_point.py"):
                open(os.path.join(d, name), "w").write(open(os.path.join(HERE, name)).read())
            open(os.path.join(d, "streamlit.py"), "w").write("def cache_data(*a, **k):\n    return a[0] if a and callable(a[0]) else (lambda f: f)\n")
            out = subprocess.run([sys.executable, "-c", "import startup_check; print('\\n'.join(startup_check.problems()))"],
                                 cwd=d, capture_output=True, text=True).stdout
        self.assertIn("six_point_core.py is missing from the app folder", out)
        self.assertNotIn("isn't installed", out.split("six_point_core")[0] if "six_point_core" in out else out)

    def test_a_syntax_error_is_reported_not_raised(self):
        out = run_in_folder({"nfl_adjust.py": "def broken(:\n"}, "import startup_check; print(startup_check.problems())")
        self.assertIn("nfl_adjust.py failed to import", out)
        self.assertIn("SyntaxError", out)

    def test_every_module_the_app_imports_is_checked(self):
        import re
        import startup_check
        checked = {m for m, _ in startup_check.REQUIRED}
        app = open(os.path.join(HERE, "app.py")).read()
        local = {"multi_sport_engine", "nfl_matchups", "nfl_six_point", "nfl_headshots", "odds_api_client", "sports_data", "live_game"}
        imported = set(re.findall(r"^(?:from|import) (\w+)", app, re.M)) & local
        self.assertTrue(imported <= checked, imported - checked)


class TestCacheAndWindow(unittest.TestCase):
    def test_ttl_cache_hits_expires_and_skips_errors(self):
        import nfl_six_point as sp
        calls = []
        def fn(x):
            calls.append(x)
            if x == "bad":
                raise RuntimeError("down")
            return x * 2
        c = sp._cached(60, fn)
        self.assertEqual((c("a"), c("a")), ("aa", "aa"))
        self.assertEqual(calls, ["a"])
        with patch.object(sp.time, "time", return_value=sp.time.time() + 120):
            c("a")
        self.assertEqual(calls, ["a", "a"])
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                c("bad")
        self.assertEqual(calls.count("bad"), 2)        # failures are retried, never cached

    def test_espn_window_is_gameday_plus_minus_one(self):
        import nfl_six_point as sp
        resp = MagicMock()
        resp.json.return_value = {"events": []}
        with patch("requests.get", return_value=resp) as g:
            sp.fetch_game_info("KC", "DEN", "2026-11-08")
            self.assertEqual(g.call_args.kwargs["params"]["dates"], "20261107-20261109")
            sp.fetch_game_info("KC", None, None)
            self.assertRegex(g.call_args.kwargs["params"]["dates"], r"^\d{8}-\d{8}$")


if __name__ == "__main__":
    unittest.main()


class TestNewModulesAreChecked(unittest.TestCase):
    def test_a_missing_new_file_is_named(self):
        """Uploading the new app.py without one of the new files must say which file, not crash with a hidden ImportError."""
        code = "import os; os.remove('parlay.py'); os.remove('nfl_bet_log.py'); import startup_check; print(startup_check.problems())"
        out = run_in_folder({}, code)
        self.assertIn("parlay.py is missing", out)
        self.assertIn("nfl_bet_log.py is missing", out)
