"""Integration test: real multi_sport_engine + nfl_matchups + nfl_adjust + nfl_six_point on synthetic league data.
Stubs only the modules not shipped here (sports_data, odds_api_client, live_game, plotly, streamlit).
Run: python -m unittest -v test_nfl_integration"""
from __future__ import annotations

import os
import re
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

os.environ.setdefault("SNAPSHOT_PATH", os.path.join(tempfile.mkdtemp(), "nfl_snapshots.csv"))   # tests never write into the app folder

TEAMS = ["ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX", "KC",
         "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS"]
STATS = ["PASSING YARDS", "PASS COMPLETIONS", "PASS ATTEMPTS", "PASSING TDS", "RUSHING YARDS", "RUSHING ATTEMPTS",
         "RECEIVING YARDS", "RECEPTIONS", "INTERCEPTIONS", "TARGETS"]
SEASON = 2026


def clean_name(n) -> str:
    return re.sub(r"[^a-z0-9]", "", str(n).lower())


def make_weekly(den_factor: float) -> pd.DataFrame:
    """32 teams x (2025 wk1-17, 2026 wk1-9). Opponent pairing by XOR so every game is symmetric."""
    rng = np.random.default_rng(7)
    roster = [("QB", 1), ("RB", 1), ("WR", 3), ("TE", 1)]
    base = {"QB": {"PASSING YARDS": 255, "PASS COMPLETIONS": 23, "PASS ATTEMPTS": 35, "PASSING TDS": 1.6, "RUSHING YARDS": 12,
                   "RUSHING ATTEMPTS": 3, "INTERCEPTIONS": 0.7},
            "RB": {"RUSHING YARDS": 62, "RUSHING ATTEMPTS": 14, "RECEIVING YARDS": 20, "RECEPTIONS": 2.5, "TARGETS": 3.2},
            "WR": {"RECEIVING YARDS": 58, "RECEPTIONS": 4.8, "TARGETS": 7.0},
            "TE": {"RECEIVING YARDS": 40, "RECEPTIONS": 3.8, "TARGETS": 5.0}}
    rows = []
    for season, weeks in ((SEASON - 1, 17), (SEASON, 9)):
        for wk in range(1, weeks + 1):
            k = (wk % 31) + 1
            for i, team in enumerate(TEAMS):
                opp = TEAMS[i ^ k]
                for pos, n in roster:
                    for j in range(n):
                        pid = f"{team}-{pos}{j}"
                        row = {"SEASON": season, "WEEK": wk, "TEAM": team, "OPP": opp, "PID": pid,
                               "NAME": f"{team} {pos}{j}", "CNAME": clean_name(f"{team} {pos}{j}"), "POS": pos,
                               **{s: 0.0 for s in STATS}}
                        for s, m in base[pos].items():
                            f = den_factor if (opp == "DEN" and s in ("PASSING YARDS", "PASS COMPLETIONS", "PASS ATTEMPTS")) else 1.0
                            row[s] = max(0.0, rng.normal(m * f * (1.0 - 0.12 * j), m * 0.18))
                        rows.append(row)
    return pd.DataFrame(rows)


class FakeSt(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.calls, self.session_state = [], {}

    def cache_data(self, *a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)

    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [MagicMock() for _ in range(n)]

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: self.calls.append((name, a, k))


def install(weekly: pd.DataFrame):
    """Install stub modules and import the app fresh."""
    qb = weekly[weekly["PID"] == "KC-QB0"].sort_values(["SEASON", "WEEK"])
    logs = qb.assign(SEASON_TAG=np.where(qb["SEASON"] == SEASON, "current", "prior"),
                     DATE=[f"{s}-{w:02d}" for s, w in zip(qb["SEASON"], qb["WEEK"])], OPPONENT=qb["OPP"])
    sd = types.ModuleType("sports_data")
    sd.NFL_TEAMS = TEAMS
    sd.clean_name = clean_name
    sd.clean_series = lambda s: s.map(clean_name)
    sd.current_nfl_season = lambda: SEASON
    sd.fetch_nfl_player_logs = lambda name, season: (logs, None)
    sd.load_schedule = lambda season: None
    sd.load_weekly = lambda season, back=1: weekly
    sd.next_game = lambda team, sched: {"opponent": "DEN", "week": 10, "home": False, "gameday": "2026-11-08", "rest": 7, "opp_rest": 7}
    sys.modules["sports_data"] = sd
    sys.modules["streamlit"] = FakeSt()
    for name in ("plotly", "plotly.graph_objects", "odds_api_client", "live_game"):
        sys.modules[name] = MagicMock()
    for name in ("app", "multi_sport_engine", "nfl_adjust", "nfl_six_point", "nfl_matchups", "startup_check"):
        sys.modules.pop(name, None)
    import app
    import nfl_adjust
    return app, nfl_adjust


GAME_KW = dict(home="DET", away="KC", kickoff_iso="2026-11-08T18:00Z", spread=4.5, neutral=False, indoor=None)


def calm_forecast(a, b):
    return {"hourly": {"time": pd.date_range("2026-11-08T12:00", periods=24, freq="h").strftime("%Y-%m-%dT%H:%M").tolist(),
                       "wind_speed_10m": [5.0] * 24, "wind_gusts_10m": [10.0] * 24, "precipitation": [0.0] * 24,
                       "snowfall": [0.0] * 24, "temperature_2m": [55.0] * 24}}


def stub_network(testcase):
    """No real ESPN / Open-Meteo calls: the engine's six-point step uses these."""
    import nfl_six_point as sp
    game = sp.GameInfo(**GAME_KW)
    for name, fn in (("cached_game_info", lambda *a: game), ("cached_forecast", calm_forecast)):
        p = patch.object(sp, name, fn)
        p.start()
        testcase.addCleanup(p.stop)


def feed(rows):
    return pd.DataFrame(rows, columns=["NAME", "STATUS", "P_OUT"]), True


class TestNflIntegration(unittest.TestCase):
    def evaluate(self, den_factor=1.35, injuries=None, adj=None, line=235.5, over=-120, under=100, feed_ok=True):
        weekly = make_weekly(den_factor)
        app, adj_mod = install(weekly)
        data = feed(injuries or []) if feed_ok else (pd.DataFrame(columns=["NAME", "STATUS", "P_OUT"]), False)
        p = patch.object(adj_mod, "load_injuries", return_value=data)
        p.start()
        self.addCleanup(p.stop)
        stub_network(self)
        import multi_sport_engine as eng
        res = eng.evaluate_prop("KC QB0", "Passing Yards", line, over, under, season=SEASON, opponent="AUTO",
                                adj_cfg=adj or {"injuries": True, "absorb_scale": 1.0, "manual_out": [], "manual_q": [], "manual_in": []})
        self.assertNotIn("error", res, res.get("error"))
        return app, weekly, res

    def assess(self, app, weekly, res, spread=4.5, home="DET", gust=10.0):
        import nfl_six_point as sp
        game = sp.GameInfo(home, "KC", "2026-11-08T18:00Z", spread, False, None)
        fc = lambda a, b: {"hourly": {"time": pd.date_range("2026-11-08T12:00", periods=24, freq="h").strftime("%Y-%m-%dT%H:%M").tolist(),
                                       "wind_speed_10m": [5.0] * 24, "wind_gusts_10m": [gust] * 24, "precipitation": [0.0] * 24,
                                       "snowfall": [0.0] * 24, "temperature_2m": [55.0] * 24}}
        return sp.assess(res, "Passing Yards", 235.5, weekly, SEASON, lambda *a: game, fc)

    def test_injury_layer_exposes_the_new_flags(self):
        app, weekly, res = self.evaluate()
        inj = res["inj"]
        for key in ("checked", "self_status", "qb_flag", "feed_ok", "listed"):
            self.assertIn(key, inj)
        self.assertTrue(inj["checked"])
        self.assertEqual((inj["self_status"], inj["qb_flag"]), ("", ""))

    def test_soft_defense_over_everything_clear_is_sharp(self):
        app, weekly, res = self.evaluate(den_factor=1.35)
        self.assertEqual(res["best_side"].split()[0], "Over")
        six = self.assess(app, weekly, res)
        by = {c["key"]: c for c in six["Over"]["checks"]}
        self.assertTrue(by["defensive_rank"]["passed"], by["defensive_rank"]["detail"])
        self.assertTrue(by["injury"]["passed"] and by["game_script"]["passed"] and by["baby_line"]["passed"])
        self.assertEqual(six["best"], "Over")
        self.assertIn(six["Over"]["tier"], {"SHARP", "LEAN"})     # edge / implied depend on the simulated sample
        self.assertEqual(len(six["Over"]["checks"]), 6)

    def test_player_himself_flagged_fails_injury_check(self):
        app, weekly, res = self.evaluate(injuries=[("KC QB0", "Questionable", 0.4)])
        self.assertIn("Questionable", res["inj"]["self_status"])
        six = self.assess(app, weekly, res)
        c = [c for c in six["Over"]["checks"] if c["key"] == "injury"][0]
        self.assertFalse(c["passed"])
        self.assertIn("the player", c["detail"])

    def test_listed_skill_teammate_fails_injury_check(self):
        app, weekly, res = self.evaluate(injuries=[("KC WR0", "Out", 1.0)])
        six = self.assess(app, weekly, res)
        c = [c for c in six["Over"]["checks"] if c["key"] == "injury"][0]
        self.assertFalse(c["passed"])
        self.assertIn("KC WR0", c["detail"])

    def test_manual_override_marks_the_player(self):
        adj = {"injuries": True, "absorb_scale": 1.0, "manual_out": [], "manual_q": ["KC QB0"], "manual_in": []}
        app, weekly, res = self.evaluate(adj=adj)
        self.assertIn("manual", res["inj"]["self_status"].lower())

    def test_injury_adjustment_off_or_feed_down_is_unverified(self):
        app, weekly, res = self.evaluate(adj={"injuries": False})
        six = self.assess(app, weekly, res)
        c = [c for c in six["Over"]["checks"] if c["key"] == "injury"][0]
        self.assertEqual((c["passed"], c["verified"]), (False, False))
        app, weekly, res = self.evaluate(feed_ok=False)
        six = self.assess(app, weekly, res)
        c = [c for c in six["Over"]["checks"] if c["key"] == "injury"][0]
        self.assertEqual((c["passed"], c["verified"]), (False, False))

    def test_tough_defense_fails_over_rank(self):
        app, weekly, res = self.evaluate(den_factor=0.65)
        six = self.assess(app, weekly, res)
        d = [c for c in six["Over"]["checks"] if c["key"] == "defensive_rank"][0]
        self.assertFalse(d["passed"])
        u = [c for c in six["Under"]["checks"] if c["key"] == "defensive_rank"][0]
        self.assertTrue(u["passed"], u["detail"])

    def test_blowout_and_wind_fail_game_script(self):
        app, weekly, res = self.evaluate()
        six = self.assess(app, weekly, res, spread=13.5)
        self.assertFalse([c for c in six["Over"]["checks"] if c["key"] == "game_script"][0]["passed"])
        six = self.assess(app, weekly, res, home="GB", gust=30.0)
        g = [c for c in six["Over"]["checks"] if c["key"] == "game_script"][0]
        self.assertFalse(g["passed"])
        self.assertIn("wind", g["detail"])

    def test_existing_engine_fields_untouched(self):
        app, weekly, res = self.evaluate()
        for k in ("verdict", "best_side", "ev_pct", "edge_pp", "p_market", "matchup", "inj", "tiers", "mu", "kelly_pct"):
            self.assertIn(k, res)

    def test_engine_returns_the_six_point_result_itself(self):
        app, weekly, res = self.evaluate()
        six = res["six_point"]
        self.assertEqual(set(six), {"Over", "Under", "best", "ev_side"})
        self.assertEqual(len(six[six["best"]]["checks"]), 6)
        self.assertEqual(set(res["sides"]), {"Over", "Under"})
        for side in ("Over", "Under"):
            self.assertEqual(set(res["sides"][side]), {"odds", "p_model", "p_market", "edge_pp", "ev_pct"})
        self.assertAlmostEqual(res["sides"]["Over"]["p_market"] + res["sides"]["Under"]["p_market"], 100.0, places=6)
        # the EV side's numbers match the legacy top-level keys
        ev = res["sides"][res["best_side"].split()[0]]
        self.assertAlmostEqual(ev["ev_pct"], res["ev_pct"], places=6)
        self.assertAlmostEqual(ev["p_market"], res["p_market"], places=6)

    def test_six_point_can_be_switched_off_and_never_breaks_the_evaluation(self):
        import nfl_six_point as sp
        import multi_sport_engine as eng
        app, weekly, res = self.evaluate()
        with patch.object(sp, "cached_game_info", side_effect=RuntimeError("espn down")):
            res = eng.evaluate_prop("KC QB0", "Passing Yards", 235.5, -120, 100, season=SEASON, opponent="AUTO")
        self.assertNotIn("error", res)
        self.assertIn("six_point", res)       # ESPN failure -> game checks unverified, rest still scored
        g = [c for c in res["six_point"]["Over"]["checks"] if c["key"] == "game_script"][0]
        self.assertFalse(g["verified"])
        res = eng.evaluate_prop("KC QB0", "Passing Yards", 235.5, -120, 100, season=SEASON, opponent="AUTO", six_point=False)
        self.assertNotIn("six_point", res)

    def test_tag_follows_the_better_side_even_when_it_is_not_the_ev_side(self):
        import nfl_six_point as sp
        app, weekly, res = self.evaluate(den_factor=1.35)
        res = {**res, "best_side": "Under 235.5", "sides": {
            "Over": {**res["sides"]["Over"], "p_market": 60.0}, "Under": {**res["sides"]["Under"], "p_market": 40.0}}}
        six = sp.assess(res, "Passing Yards", 235.5, weekly, SEASON)
        self.assertEqual(six["ev_side"], "Under")
        self.assertGreater(six["Over"]["score"], six["Under"]["score"])
        self.assertEqual(six["best"], "Over")
        res2 = {**res, "best_side": "Over 235.5"}
        sixes = sp.assess({**res2, "sides": {"Over": {"p_market": 50.0}, "Under": {"p_market": 50.0}}}, "Passing Yards", 235.5, weekly, SEASON)
        if sixes["Over"]["score"] == sixes["Under"]["score"]:
            self.assertEqual(sixes["best"], "Over")        # ties go to the EV side

    def test_render_final_assessment(self):
        app, weekly, res = self.evaluate()
        app.st.calls.clear()
        app.render_final_assessment(res)
        md = [c[1][0] for c in app.st.calls if c[0] == "markdown"]
        self.assertEqual(len([m for m in md if m[:1] in "✅❌⚪"]), 6)
        self.assertTrue(any("Final Assessment" in m for m in md))
        app.st.calls.clear()
        app.render_final_assessment({**res, "six_point": None, "six_point_error": "boom"})
        self.assertTrue(any("boom" in str(c) for c in app.st.calls))


class TestNflBoardScan(unittest.TestCase):
    """scan_board runs the real engine per player and tags only players in the selected game."""
    LABEL = "Kansas City Chiefs @ Denver Broncos (2026-11-08 18:00 UTC)"

    def setUp(self):
        weekly = make_weekly(1.35)
        self.weekly = weekly
        self.app, adj_mod = install(weekly)
        import multi_sport_engine as eng
        import nfl_six_point as sp
        self.sp = sp

        def logs_for(name, season):
            pid = name.replace(" ", "-")
            rows = weekly[weekly["PID"] == pid].sort_values(["SEASON", "WEEK"])
            if rows.empty:
                return None, f"No game logs found for '{name}'."
            return rows.assign(SEASON_TAG=np.where(rows["SEASON"] == SEASON, "current", "prior"),
                               DATE=[f"{s}-{w:02d}" for s, w in zip(rows["SEASON"], rows["WEEK"])], OPPONENT=rows["OPP"]), None

        nxt = {"KC": "DEN", "DEN": "KC", "MIA": "BUF"}
        game = sp.GameInfo("DET", "KC", "2026-11-08T18:00Z", 4.5, False, None)
        stub_network(self)
        for target, obj in ((eng, {"fetch_nfl_player_logs": logs_for,
                                   "next_game": lambda team, s: {"opponent": nxt.get(team, "KC"), "week": 10, "home": False,
                                                                 "gameday": "2026-11-08", "rest": 7, "opp_rest": 7}}),
                            (adj_mod, {"load_injuries": lambda: feed([])})):
            for name, fn in obj.items():
                p = patch.object(target, name, fn)
                p.start()
                self.addCleanup(p.stop)
        self.app.st.session_state.update({"adj_inj": True, "adj_absorb": 1.0, "adj_out": "", "adj_q": "", "adj_in": ""})

    def summary(self):
        return pd.DataFrame({"Player": ["KC QB0", "DEN QB0", "MIA QB0", "Nobody Here", "No Odds"],
                             "Line": [235.5] * 5, "Over": [-120] * 4 + [float("nan")], "Under": [100] * 5})

    def test_scores_players_in_the_selected_game_only(self):
        six = self.app.scan_board(self.summary(), "Passing Yards", self.LABEL)
        self.assertEqual(set(six), {"KC QB0", "DEN QB0", "MIA QB0", "Nobody Here", "No Odds"})
        for scored in ("KC QB0", "DEN QB0"):
            self.assertIsNotNone(six[scored], scored)
            self.assertEqual(len(six[scored][six[scored]["best"]]["checks"]), 6)
        reasons = {k: six[k] for k in ("MIA QB0", "Nobody Here", "No Odds")}
        for k, v in reasons.items():                                  # not scored: a reason string, never silent
            self.assertIsInstance(v, str, k)
        self.assertIn("isn't in this game", reasons["MIA QB0"])
        self.assertIn("No game logs", reasons["Nobody Here"])
        self.assertEqual(reasons["No Odds"], "incomplete odds")

    def test_kc_qb_against_a_soft_denver_defense_scores_well(self):
        six = self.app.scan_board(self.summary(), "Passing Yards", self.LABEL)
        best = six["KC QB0"][six["KC QB0"]["best"]]
        by = {c["key"]: c for c in best["checks"]}
        self.assertTrue(by["defensive_rank"]["passed"], by["defensive_rank"]["detail"])
        self.assertGreaterEqual(best["score"], 5)
        self.assertIn(best["tier"], {"SHARP", "LEAN"})

    def test_uses_the_form_settings(self):
        seen = []
        real = self.app.evaluate_prop
        def spy(**kw):
            seen.append(kw)
            return real(**kw)
        self.app.st.session_state.update({"input_source": "My mean", "adj_q": "KC WR0, KC WR1"})
        with patch.object(self.app, "evaluate_prop", side_effect=spy):
            self.app.scan_board(self.summary().head(1), "Passing Yards", self.LABEL)
        self.assertEqual(seen[0]["projection_source"], "My mean")
        self.assertEqual(seen[0]["opponent"], "AUTO")
        self.assertEqual(seen[0]["adj_cfg"]["manual_q"], ["KC WR0", "KC WR1"])

    def test_errors_and_progress(self):
        with patch.object(self.app, "evaluate_prop", side_effect=RuntimeError("boom")):
            six = self.app.scan_board(self.summary(), "Passing Yards", self.LABEL)
        self.assertTrue(all(isinstance(v, str) and v.startswith("error: boom") for v in six.values() if v != "incomplete odds"))
        bar = MagicMock()
        self.app.scan_board(self.summary(), "Passing Yards", self.LABEL, bar)
        self.assertEqual(bar.progress.call_args.args[0], 1.0)
        self.assertGreaterEqual(bar.progress.call_count, 3)

    def test_game_day_schedule_mismatch_falls_back_to_the_selected_games_opponent(self):
        """On game day the schedule's 'next game' can already be next week's; the scan must still score tonight's game."""
        import multi_sport_engine as eng
        real_next = eng.next_game
        opponents = []
        def next_week(team, sched):          # KC's "next game" is LV, but the selected game is KC vs DEN
            g = real_next(team, sched)
            return {**g, "opponent": "LV"} if team == "KC" else g
        seen = []
        real_eval = self.app.evaluate_prop
        def spy(**kw):
            seen.append(kw["opponent"])
            return real_eval(**kw)
        with patch.object(eng, "next_game", next_week), patch.object(self.app, "evaluate_prop", side_effect=spy):
            six = self.app.scan_board(self.summary().head(1), "Passing Yards", self.LABEL)
        self.assertEqual(seen, ["AUTO", "DEN"])                       # re-evaluated against the selected game's opponent
        best = six["KC QB0"][six["KC QB0"]["best"]]
        by = {c["key"]: c for c in best["checks"]}
        self.assertTrue(by["defensive_rank"]["verified"])
        self.assertIn("Spread 4.5", by["game_script"]["detail"])

    def test_gameday_from_the_label_reaches_the_espn_lookup(self):
        calls = []
        with patch.object(self.sp, "cached_game_info", side_effect=lambda t, o, d: calls.append((t, o, d)) or None):
            self.app.scan_board(self.summary().head(1), "Passing Yards", self.LABEL)
        self.assertEqual(calls[0][2], "2026-11-08")

    def test_photo_is_looked_up_on_the_players_own_team(self):
        roster = {"athletes": [{"items": [{"id": "3918298", "fullName": "Josh Allen", "position": {"abbreviation": "QB"}}]}]}
        asked = []
        with patch.object(self.app, "cached_roster", side_effect=lambda t: asked.append(t) or roster):
            url = self.app._player_photo({"player_name": "Josh Allen", "team": "BUF", "pos": "QB"})
        self.assertTrue(url.endswith("3918298.png"))
        self.assertEqual(asked, ["BUF"])
        with patch.object(self.app, "cached_roster", side_effect=RuntimeError("espn down")):
            self.assertIsNone(self.app._player_photo({"player_name": "Josh Allen", "team": "BUF", "pos": "QB"}))   # no wrong photo
        self.app.live_game.headshot_url.return_value = "legacy.png"
        self.assertEqual(self.app._player_photo({"player_name": "Josh Allen"}), "legacy.png")      # no team known: old behaviour

    def test_odds_table_number_equals_the_final_assessment_number(self):
        """Table tag (from the scan) and the Final Assessment (from the Evaluate button) show the same score."""
        scan = self.app.scan_board(self.summary(), "Passing Yards", self.LABEL)
        table = self.sp.add_six_point_column(self.summary(), scan)
        for name in ("KC QB0", "DEN QB0"):
            tag = table.loc[table["Player"] == name, self.sp.TAG_COL].iloc[0]
            res = self.app.run_evaluation(name, "Passing Yards", 235.5, -120, 100, "Model (EWMA mean)", "AUTO", self.LABEL)
            self.assertEqual(res["six_point"], scan[name], name)               # identical down to every check
            shown = []
            with patch.object(self.app, "_metric", side_effect=lambda col, label, value, tone="neutral": shown.append((label.split(" ·")[0], value))):
                self.app.render_final_assessment(res)
            met = dict(shown)
            self.assertIn(met[next(k for k in met if k.startswith("CRITERIA FOR"))], tag, name)
            self.assertEqual(met["TIER"], scan[name][scan[name]["best"]]["tier"], name)

    def test_manual_evaluate_without_a_game_still_matches_the_scan_for_the_same_matchup(self):
        scan = self.app.scan_board(self.summary().head(1), "Passing Yards", self.LABEL)["KC QB0"]
        res = self.app.run_evaluation("KC QB0", "Passing Yards", 235.5, -120, 100, "Model (EWMA mean)", "DEN", self.LABEL)
        self.assertEqual(res["six_point"]["Over"]["score"], scan["Over"]["score"])
        self.assertEqual(res["six_point"]["best"], scan["best"])

    def test_tagged_table(self):
        six = self.app.scan_board(self.summary(), "Passing Yards", self.LABEL)
        table = self.sp.add_six_point_column(self.summary(), six)
        self.assertTrue(table[self.sp.TAG_COL].iloc[-1].startswith("—"))
        self.assertTrue(any(t.startswith(("🔥", "⚡")) for t in table[self.sp.TAG_COL].iloc[:2]))


class StepFake:
    """Streamlit stand-in that lets render_live_panel run: chosen buttons 'click', checkbox value is configurable."""

    def __init__(self, clicks=(), refresh=False):
        import contextlib
        self.clicks, self.refresh, self.calls = set(clicks), refresh, []
        self.session_state = {"events": pd.DataFrame({"id": ["evt1"], "label": ["Kansas City Chiefs @ Denver Broncos (2026-11-08 8:20 PM EST)"]})}
        self._cm = contextlib.nullcontext

    def expander(self, *a, **k):
        return self._cm()

    def button(self, label, key=None, **k):
        return key in self.clicks

    def checkbox(self, *a, **k):
        return self.refresh

    def selectbox(self, label, options, key=None, **k):
        options = list(options)
        return 0 if key == "live_game" else (options[0] if options else None)

    def progress(self, *a, **k):
        return MagicMock()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: self.calls.append((name, a, k))

    def text(self, name):
        return " ".join(str(c[1]) for c in self.calls if c[0] == name)


class TestStepThreeCreditsAndCache(unittest.TestCase):
    """Step 3 reuses a board fetched in the last 10 minutes (0 credits), shows credits left, and explains quota errors."""

    def setUp(self):
        self.app, _ = install(make_weekly(1.0))
        import odds_credits
        self.oc = odds_credits
        self.oc.BOARDS.clear()
        self.oc.CREDITS.update({"remaining": None, "used": None, "last": None})
        self.board = pd.DataFrame({"Player": ["KC QB0"], "Side": ["Over"], "Line": [235.5], "Odds": [-115]})
        self.calls = []

        def fake_fetch(sport, event_id, market, books, key):
            self.calls.append((event_id, market))
            return self.board, 412 - len(self.calls)
        for target, value in (("fetch_prop_board", fake_fetch), ("_secret", lambda n: "KEY"),
                              ("summarize_board", lambda b: pd.DataFrame({"Player": ["KC QB0"], "Line": [235.5], "Over": [-115.0], "Under": [-105.0]})),
                              ("player_offers", lambda b, p: pd.DataFrame())):
            p = patch.object(self.app, target, value)
            p.start()
            self.addCleanup(p.stop)
        self.app.MARKETS = {"NFL": {"Passing Yards": "player_pass_yds"}}

    def press(self, refresh=False):
        fake = StepFake(clicks=("fetch_board",), refresh=refresh)
        with patch.object(self.app, "st", fake):
            self.app.render_live_panel()
        return fake

    def test_second_press_is_free_and_refresh_pays_again(self):
        first = self.press()
        self.assertEqual(len(self.calls), 1)
        self.assertIn("Fetched fresh odds", first.text("caption"))
        second = self.press()
        self.assertEqual(len(self.calls), 1)                                   # reused: no new Odds API call
        self.assertIn("no credit used", second.text("caption"))
        self.press(refresh=True)
        self.assertEqual(len(self.calls), 2)                                   # tick-box forces a fresh fetch

    def test_credits_left_are_shown_and_low_credits_warn(self):
        fake = self.press()
        self.assertIn("Odds API credits left: 411", fake.text("caption"))
        self.oc.record(9)
        fake = StepFake()
        with patch.object(self.app, "st", fake):
            self.app.render_live_panel()
        self.assertIn("credits left: 9", fake.text("warning"))

    def test_out_of_credits_gets_a_plain_message(self):
        class OddsApiError(Exception):          # the real client raises its own subclass of Exception
            pass

        def boom(*a, **k):
            raise OddsApiError('API Error (401): {"message":"Usage quota has been reached.","error_code":"OUT_OF_USAGE_CREDITS"}')
        with patch.object(self.app, "fetch_prop_board", boom), patch.object(self.app, "OddsApiError", OddsApiError):
            fake = self.press()
        self.assertIn("Out of Odds API credits", fake.text("error"))

    def test_a_failed_fetch_is_not_cached(self):
        calls = []
        def empty(*a, **k):
            calls.append(1)
            return pd.DataFrame(columns=["Player", "Side", "Line", "Odds"]), 400
        with patch.object(self.app, "fetch_prop_board", empty):
            self.press()
            self.press()
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()



class TestNflSnapshotsInApp(TestNflBoardScan):
    """Every evaluation / scan saves a snapshot automatically; grading works against weekly logs; failures never break an evaluation."""

    def setUp(self):
        super().setUp()
        import nfl_snapshots as sn
        self.sn = sn
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = patch.object(sn, "SNAP_PATH", os.path.join(self.tmp.name, "snaps.csv"))
        p.start()
        self.addCleanup(p.stop)
        self.app.st.session_state.pop("snapshots", None)

    def snaps(self):
        return self.app.st.session_state["snapshots"]

    def test_evaluate_saves_a_snapshot_with_the_model_view(self):
        res = self.app.run_evaluation("KC QB0", "Passing Yards", 235.5, -120, 100, "Model (EWMA mean)", "AUTO", self.LABEL)
        self.assertNotIn("error", res)
        s = self.snaps()
        self.assertEqual(len(s), 1)
        r = s.iloc[0]
        self.assertEqual((r["PLAYER"], r["STAT"], r["SOURCE"], r["STATUS"], r["SEASON"]), ("KC QB0", "PASSING YARDS", "evaluate", "Pending", SEASON))
        self.assertAlmostEqual(r["MU"], res["mu"])
        self.assertAlmostEqual(r["P_OVER"], res["sides"]["Over"]["p_model"])
        self.assertEqual(r["SHOWN_SIDE"], res["six_point"]["best"])
        self.assertTrue(r["TS_ET"])                                   # the ET timestamp helper works (datetime is imported)
        self.assertEqual(r["GAMEDAY"], "2026-11-08")

    def test_scan_saves_one_snapshot_per_scored_player(self):
        self.app.scan_board(self.summary(), "Passing Yards", self.LABEL)
        s = self.snaps()
        self.assertEqual(set(s["PLAYER"]), {"KC QB0", "DEN QB0"})     # other-game, unknown and no-odds players are not saved
        self.assertEqual(set(s["SOURCE"]), {"scan"})

    def test_scan_then_evaluate_replaces_instead_of_duplicating(self):
        self.app.scan_board(self.summary().head(1), "Passing Yards", self.LABEL)
        self.app.run_evaluation("KC QB0", "Passing Yards", 235.5, -120, 100, "Model (EWMA mean)", "AUTO", self.LABEL)
        s = self.snaps()
        self.assertEqual((len(s), s["SOURCE"].iloc[0]), (1, "evaluate"))

    def test_snapshot_is_written_to_disk(self):
        self.app.run_evaluation("KC QB0", "Passing Yards", 235.5, -120, 100, "Model (EWMA mean)", "AUTO", self.LABEL)
        self.assertEqual(len(self.sn.load()), 1)

    def test_a_snapshot_failure_never_breaks_the_evaluation(self):
        with patch.object(self.sn, "make_row", side_effect=RuntimeError("disk full")):
            res = self.app.run_evaluation("KC QB0", "Passing Yards", 235.5, -120, 100, "Model (EWMA mean)", "AUTO", self.LABEL)
        self.assertNotIn("error", res)

    def test_failed_evaluation_saves_nothing(self):
        res = self.app.run_evaluation("Nobody Here", "Passing Yards", 235.5, -120, 100, "Model (EWMA mean)", "AUTO", self.LABEL)
        self.assertIn("error", res)
        self.assertNotIn("snapshots", self.app.st.session_state)

    def test_grading_finds_the_week_10_game(self):
        self.app.run_evaluation("KC QB0", "Passing Yards", 235.5, -120, 100, "Model (EWMA mean)", "AUTO", self.LABEL)
        wk = self.weekly[self.weekly["PID"] == "KC-QB0"]
        played = pd.concat([wk, wk.iloc[[-1]].assign(WEEK=10, **{"PASSING YARDS": 301.0, "PASS ATTEMPTS": 40.0, "NAME": "KC QB0"})], ignore_index=True)
        played["PLAYER"] = "KC QB0"
        g, n, _ = self.sn.grade(self.snaps(), lambda name, season: (played, None))
        self.assertEqual((n, g["ACTUAL"].iloc[0], g["WEEK"].iloc[0], g["STATUS"].iloc[0]), (1, 301.0, 10.0, "Graded"))
        self.assertIn(g["SHOWN_RESULT"].iloc[0], ("Hit", "Miss"))

    def test_render_snapshots_runs_with_and_without_data(self):
        self.app.render_snapshots()
        self.app.run_evaluation("KC QB0", "Passing Yards", 235.5, -120, 100, "Model (EWMA mean)", "AUTO", self.LABEL)
        self.app.render_snapshots()

    def test_missing_module_warns_but_evaluation_still_works(self):
        import builtins
        real_import = builtins.__import__

        def fake(name, *a, **k):
            if name == "nfl_snapshots":
                raise ImportError("no module")
            return real_import(name, *a, **k)
        with patch.object(builtins, "__import__", side_effect=fake):
            res = self.app.run_evaluation("KC QB0", "Passing Yards", 235.5, -120, 100, "Model (EWMA mean)", "AUTO", self.LABEL)
        self.assertNotIn("error", res)
        self.assertTrue(self.app.st.session_state.get("snap_missing"))


def kc_den_lines(total=48.0, spread=-4.0):
    """KC scored 24 a game last season and this season; week 10 is KC at DEN (home dog by 4 by default -> KC implied 26)."""
    rows = [{"SEASON": s, "WEEK": w, "HOME": "KC", "AWAY": "BUF", "HOME_PTS": 24.0, "AWAY_PTS": 20.0, "SPREAD": 3.0, "TOTAL": 45.0}
            for s, weeks in ((SEASON - 1, range(1, 18)), (SEASON, range(1, 10))) for w in weeks]
    rows += [{"SEASON": s, "WEEK": w, "HOME": "DEN", "AWAY": "MIA", "HOME_PTS": 20.0, "AWAY_PTS": 20.0, "SPREAD": 0.0, "TOTAL": 40.0}
             for s, weeks in ((SEASON - 1, range(1, 18)), (SEASON, range(1, 10))) for w in weeks]
    rows.append({"SEASON": SEASON, "WEEK": 10, "HOME": "DEN", "AWAY": "KC", "HOME_PTS": np.nan, "AWAY_PTS": np.nan, "SPREAD": spread, "TOTAL": total})
    return pd.DataFrame(rows)


class TestNflNewFeatures(TestNflBoardScan):
    """Vegas environment in the engine, bet log, parlay tab and permanent-storage merge, on the real app code."""

    def setUp(self):
        super().setUp()
        import cloud_store
        import nfl_snapshots as sn
        import nfl_vegas
        self.sn, self.nv, self.cloud = sn, nfl_vegas, cloud_store
        cloud_store.configure("")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for obj, name, val in ((sn, "SNAP_PATH", os.path.join(self.tmp.name, "snaps.csv")),
                               (nfl_vegas, "load_lines", lambda season, back=1: kc_den_lines()),
                               (nfl_vegas, "fetch_live_lines", lambda *a: None)):
            p = patch.object(obj, name, val)
            p.start()
            self.addCleanup(p.stop)
        import nfl_bet_log
        p = patch.object(nfl_bet_log, "LOG_NAME", os.path.join(self.tmp.name, "bets.csv"))
        p.start()
        self.addCleanup(p.stop)
        self.app.st.session_state.pop("snapshots", None)

    def ev(self, vegas=True, name="KC QB0"):
        self.app.st.session_state["adj_vegas"] = vegas
        return self.app.run_evaluation(name, "Passing Yards", 235.5, -120, 100, "Model (EWMA mean)", "AUTO", self.LABEL)

    def test_vegas_multiplier_moves_the_projection_by_exactly_its_size(self):
        on, off = self.ev(True), self.ev(False)
        self.assertIsNone(off["vegas"])
        env = on["vegas"]
        self.assertAlmostEqual(env["implied"], 26.0)
        self.assertAlmostEqual(env["baseline"], 24.0)
        self.assertAlmostEqual(env["mult"], 1 + 0.30 * (26 / 24 - 1))
        self.assertAlmostEqual(on["mu"] / off["mu"], env["mult"], places=6)
        self.assertEqual(env["source"], "nflverse line")

    def test_scan_and_evaluate_still_agree_with_vegas_on(self):
        self.app.st.session_state["adj_vegas"] = True
        scan = self.app.scan_board(self.summary().head(1), "Passing Yards", self.LABEL)["KC QB0"]
        self.assertEqual(self.ev(True)["six_point"], scan)

    def test_vegas_failure_is_a_warning_not_an_error(self):
        with patch.object(self.nv, "load_lines", side_effect=RuntimeError("nflverse down")):
            res = self.ev(True)
        self.assertNotIn("error", res)
        self.assertIsNone(res["vegas"])
        self.assertTrue(any("Vegas environment unavailable" in w for w in res["warnings"]))

    def test_snapshot_records_the_environment_and_a_game_tag_shared_by_both_teams(self):
        self.app.st.session_state["adj_vegas"] = True
        self.app.scan_board(self.summary(), "Passing Yards", self.LABEL)
        s = self.app.st.session_state["snapshots"].set_index("PLAYER")
        self.assertEqual(s.loc["KC QB0", "GAME"], s.loc["DEN QB0", "GAME"])
        self.assertIn("DEN-KC", s.loc["KC QB0", "GAME"])
        self.assertGreater(s.loc["KC QB0", "ENV_MULT"], 1.0)
        self.assertTrue(np.isfinite(s.loc["KC QB0", "PM_OVER"]))

    def test_log_a_bet_then_grade_it(self):
        import nfl_bet_log as bl
        res = self.ev(False)
        row = bl.make_bet_row(res, "Passing Yards", 235.5, "Over", 1.0, SEASON)
        log, added = bl.add_bet(pd.DataFrame(), row)
        self.assertTrue(added)
        self.assertEqual((log["WEEK"].iloc[0], log["STAT"].iloc[0], log["OPPONENT"].iloc[0]), (10.0, "PASSING YARDS", "DEN"))
        wk = self.weekly[self.weekly["PID"] == "KC-QB0"]
        played = pd.concat([wk, wk.iloc[[-1]].assign(WEEK=10, **{"PASSING YARDS": 301.0})], ignore_index=True)
        g, n, _ = bl.auto_grade(self.app.save_bet_log(log), lambda name, season: (played, None))
        self.assertEqual((n, g["RESULT"].iloc[0], g["ACTUAL"].iloc[0]), (1, "Win", 301.0))
        self.assertEqual(len(self.app.load_bet_log()), 1)                    # written to disk and read back

    def test_storage_merges_a_saved_copy_it_never_loaded(self):
        self.ev(False)
        mine = self.app.st.session_state["snapshots"]
        other = mine.copy()
        other["PLAYER"], other["SNAP_ID"] = "Someone Else", "zzzz9999"
        calls = []

        def fake_save(name, text, path=None, force=False):
            calls.append(text)
            return other.to_csv(index=False) if len(calls) == 1 else None
        with patch.object(self.cloud, "save_text", side_effect=fake_save):
            merged = self.app.save_snapshots(mine)
        self.assertEqual(set(merged["PLAYER"]), {"KC QB0", "Someone Else"})
        self.assertEqual(len(calls), 2)                                       # merged copy was saved again

    def test_new_screens_render_without_error(self):
        res = self.ev(True)
        self.app.st.column_config = MagicMock()                              # the test stand-in for streamlit has no column_config
        self.app.st.spinner = self.app.st.expander = lambda *a, **k: MagicMock()   # ...and these are not context managers there
        self.app.render_log_form(res, "Passing Yards", 235.5)
        self.app.render_bet_log()
        self.app.render_vegas_backtest()
        self.app.render_snapshots()
        self.app.render_matchup(res, "Passing Yards")
        import shared_ui
        shared_ui.render_parlay(self.app.st, self.app.st.session_state["snapshots"])
        shared_ui.add_leg(self.app.st, "KC QB0 Over 235.5 PASSING YARDS", 0.6, -120.0, 0.52, "g")
        shared_ui.add_leg(self.app.st, "DEN QB0 Over 235.5 PASSING YARDS", 0.55, -120.0, 0.52, "g")
        self.assertFalse(shared_ui.add_leg(self.app.st, "KC QB0 Over 235.5 PASSING YARDS", 0.6, -120.0, 0.52, "g"))
        shared_ui.render_parlay(self.app.st, self.app.st.session_state["snapshots"])
        self.assertEqual(len(self.app.st.session_state["parlay_legs"]), 2)


class TestBestPicksCallbacks(TestNflNewFeatures):
    """The Best Picks tab's NFL callbacks run the same evaluation as the board scan and build a ranked row."""

    def test_fetch_then_evaluate_gives_a_row(self):
        import best_picks
        import odds_credits
        odds_credits.BOARDS.clear()
        raw = pd.DataFrame({"Player": ["KC QB0"] * 6, "Side": ["Over", "Under"] * 3, "Line": [235.5] * 6, "Odds": [-120, 100, -135, 115, -140, 110],
                            "Bookmaker": ["DraftKings", "DraftKings", "Pinnacle", "Pinnacle", "FanDuel", "FanDuel"]})
        calls = []
        for name, val in (("fetch_prop_board", lambda sport, ev, stat, books, key: (calls.append(books), (raw, 400))[1]), ("_secret", lambda n: "KEY"),
                          ("summarize_board", lambda b: b.pivot_table(index=["Player", "Line"], columns="Side", values="Odds").reset_index()[["Player", "Line", "Over", "Under"]]
                           if len(b) else pd.DataFrame())):   # odds_api_client is a stand-in here
            p = patch.object(self.app, name, val)
            p.start()
            self.addCleanup(p.stop)
        game = pd.Series({"id": "e1", "label": self.LABEL})
        summary = self.app._bp_fetch_board(game, "Passing Yards")
        import consensus
        self.assertEqual(calls, [consensus.CONSENSUS_BOOKS])                         # 10 books, one request, same credit
        self.assertEqual((list(summary["Player"]), float(summary.iloc[0]["Over"])), (["KC QB0"], -120.0))   # DraftKings only
        self.app._bp_fetch_board(game, "Passing Yards")
        self.assertEqual(len(calls), 1)                                              # cached: no second request
        row = self.app._bp_evaluate(game, "Passing Yards", "KC QB0", 235.5, -120, 100)
        self.assertEqual((row["PLAYER"], row["POS"]), ("KC QB0", "QB"))
        self.assertTrue(row["OPP_RANK"] is not None and row["N_TEAMS"])
        self.assertIn(row["PIN"], ("Agrees", "Disagrees", "Flat"))
        self.assertEqual((row["CONS"], row["CONS_N"]), ("Agrees", 2))               # Pinnacle + FanDuel both rate the Over above DraftKings
        self.assertIn("INJ_BASE", row)                                               # 🚑 injury watch ran (first scan = baseline)
        self.assertEqual(row["INJ_NEW"], "")
        self.assertEqual(len(best_picks.rank_picks([row], 0.6, -100.0)), 1)
        self.assertNotIn("ANYTIME TOUCHDOWN SCORER", [s.upper() for s in self.app.BP_STATS])
        ss = self.app.st.session_state
        ss["bp_games"] = pd.DataFrame([game])                                        # clicking a Best Picks row loads it into the Evaluate form
        ss["board_game_label"] = "something else"
        msg = self.app._bp_open({**row, "EVENT_ID": "e1"})
        self.assertEqual((ss["input_player"], ss["input_stat"], ss["input_line"], ss["input_over"], ss["input_under"]),
                         ("KC QB0", "Passing Yards", 235.5, -120, 100))
        self.assertEqual((ss["input_opp"], ss["board_game_label"]), (self.app.AUTO_OPP, self.LABEL))
        self.assertTrue(ss["pending_eval"])
        self.assertIn("Loaded KC QB0", msg)
        self.assertEqual(len(calls), 1)                                              # cached board: no extra credit

    def test_games_get_an_eastern_day(self):
        ev = pd.DataFrame({"id": ["a"], "commence_time": ["2026-11-23T01:20:00Z"], "label": ["X @ Y"]})
        with patch.object(self.app, "list_events", lambda s, k: (ev, 5)), patch.object(self.app, "_secret", lambda n: "KEY"):
            self.assertEqual(self.app._bp_games().iloc[0]["day"], "2026-11-22")      # 8:20 pm ET Sunday, not Monday UTC


    def test_blend_info_comes_from_saved_snapshots(self):
        import prop_review as cal
        from test_prop_review import snaps
        ss = self.app.st.session_state
        ss["snapshots"] = snaps(0.15)
        info = self.app._blend_info()
        self.assertEqual(info["n"], 800)
        self.assertLess(info["w"], cal.W_PRIOR)
        ss["snapshots"] = pd.DataFrame()
        self.assertEqual(self.app._blend_info()["w"], cal.W_PRIOR)


    def test_board_pull_records_the_close_of_saved_props(self):
        import nfl_snapshots as sn
        ss = self.app.st.session_state
        row = {"SNAP_ID": "s1", "TS_ET": "2000-01-01 00:00", "GAMEDAY": "2099-01-01", "PLAYER": "Some Player", "STAT": "PASSING YARDS", "LINE": 22.5,
               "STATUS": "Pending", "SHOWN_SIDE": "Over", "OVER_ODDS": -110, "UNDER_ODDS": -110, "PM_OVER": 50.0, "PM_UNDER": 50.0}
        ss["snapshots"] = sn.normalize(pd.DataFrame([row]))
        b = pd.DataFrame({"Player": ["Some Player"], "Line": [22.5], "Over": [-140.0], "Under": [115.0]})
        with patch.object(self.app, "save_snapshots", lambda df, force=True: df):
            self.app._record_close(b, "Passing Yards", "2099-01-01", "2099-01-01T23:00:00Z", 0)
            self.assertEqual(float(ss["snapshots"].iloc[0]["CLOSE_OVER"]), -140.0)
            self.assertIn("CLOSE_TS", sn.normalize(ss["snapshots"]).columns)          # survives a save/load round trip
            self.app._record_close(b, "Passing Yards", "2099-01-01", "2000-01-01T00:00:00Z", 0)   # game already started: ignored
        self.app._record_close(None, "Passing Yards", "x", "y", None)                         # bad input never raises


    def test_clicking_saved_or_board_rows_loads_the_form(self):
        ss = self.app.st.session_state
        msg = self.app._open_snapshot_row({"PLAYER": "KC QB0", "STAT": "PASSING YARDS", "LINE": 235.5, "OVER_ODDS": -120.0, "UNDER_ODDS": 100.0,
                                           "OPPONENT": "BUF"})
        self.assertIn("Loaded KC QB0 Passing Yards 235.5", msg)
        self.app._apply_open_request()
        self.assertEqual((ss["input_player"], ss["input_stat"], ss["input_line"], ss["input_over"], ss["input_under"], ss["input_opp"]),
                         ("KC QB0", "Passing Yards", 235.5, -120, 100, "BUF"))
        self.assertTrue(ss.pop("pending_eval"))
        ss["board_stat"] = "Rushing Yards"
        self.app._open_board_row({"Player": "KC RB0", "Line": 55.5, "Over": -110, "Under": -110})
        self.app._apply_open_request()
        self.assertEqual((ss["input_player"], ss["input_stat"], ss["input_opp"]), ("KC RB0", "Rushing Yards", self.app.AUTO_OPP))
        self.app._open_snapshot_row({"PLAYER": "KC QB0", "STAT": "PASSING YARDS", "LINE": 235.5, "OVER_ODDS": -120, "UNDER_ODDS": 100, "OPPONENT": ""})
        self.app._apply_open_request()
        self.assertEqual(ss["input_opp"], self.app.AUTO_OPP)                         # no saved opponent: Auto
        with self.assertRaises(RuntimeError):
            self.app._queue_open("x", "Free Throws", 1.5, -110, -110)


    def test_an_older_best_picks_file_warns_instead_of_crashing(self):
        got = {}

        def old_render(st, *, stats, list_games):              # an older best_picks.render without the newer options
            got.update(stats=stats)
        warned = []
        with patch.object(self.app.st, "warning", lambda msg, *a, **k: warned.append(msg)):
            self.app._call_supported(old_render, "best_picks.py", st=self.app.st, stats=["Points"], list_games=None, open_pick=print, blend_info=None)
        self.assertEqual(got["stats"], ["Points"])
        self.assertIn("blend_info, open_pick", warned[0])
        self.assertIn("best_picks.py", warned[0])
        warned.clear()
        with patch.object(self.app.st, "warning", lambda msg, *a, **k: warned.append(msg)):
            self.app._call_supported(lambda st, **k: got.update(k), "x.py", st=None, a=1)     # **kwargs: everything passes, no warning
        self.assertEqual((got.get("a"), warned), (1, []))


class TestNflGamelogDefense(unittest.TestCase):
    """Last-10 defensive ranks on the game log and this season's tier splits (same feature as the NBA app)."""
    M = {"opponent": "DEN", "pos": "QB", "rank": 32, "n_teams": 32,
         "board": pd.DataFrame({"TEAM": ["DEN", "BUF", "MIA"], "RANK": [32, 1, 16], "EST": [1.0, 2.0, 3.0]})}

    def setUp(self):
        self.app, _ = install(make_weekly(1.0))

    def test_ranks_labels_and_note(self):
        gl = pd.DataFrame({"stat_value": [180.0, 300.0, 250.0], "season": ["current"] * 3, "x_label": ["Wk 1<br>vs DEN", "Wk 2<br>vs BUF", "Wk 3<br>vs MIA"],
                           "date": ["Wk 1", "Wk 2", "Wk 3"], "matchup": ["vs DEN", "vs BUF", "vs MIA"], "opp": ["DEN", "BUF", "MIA"]})
        out, note = self.app.gamelog_defense(gl, self.M, 235.5)
        self.assertEqual(note, "")
        self.assertEqual(list(out["D_RANK"]), [1, 32, 17])                # internal 32 (stingiest) -> shown #1 toughest
        self.assertTrue(out["x_label"].iloc[0].endswith("<br>D #1"))
        self.assertEqual(list(out["VS_LINE"]), ["Under", "Over", "Over"])
        _, note2 = self.app.gamelog_defense(gl, None, 235.5)
        self.assertIn("need", note2)

    def test_tier_splits(self):
        log = [{"opp": "DEN", "stat": 180.0}, {"opp": "DEN", "stat": 240.0}, {"opp": "BUF", "stat": 300.0},
               {"opp": "BUF", "stat": 235.5}, {"opp": "MIA", "stat": 250.0}, {"opp": "XXX", "stat": 400.0}]
        t = self.app.tier_splits(log, self.M, 235.5).set_index("TIER")
        self.assertEqual(list(t.index), ["Top 10 D", "Middle", "Bottom 10 D", "All games"])
        self.assertEqual(t.loc["Top 10 D", "GAMES"], 2)
        self.assertEqual(t.loc["Top 10 D", "HIT_%"], 50)
        self.assertEqual(t.loc["Bottom 10 D", "HIT_%"], 100)          # one Over, one push (not counted)
        self.assertEqual(t.loc["All games", "GAMES"], 5)               # unranked team left out
        self.assertTrue(self.app.tier_splits([], self.M, 235.5).empty)
        self.assertTrue(self.app.tier_splits(log, None, 235.5).empty)

    def test_render_marks_tonight(self):
        gl = pd.DataFrame({"stat_value": [180.0], "season": ["current"], "x_label": ["Wk 1<br>vs DEN"],
                           "date": ["Wk 1"], "matchup": ["vs DEN"], "opp": ["DEN"]})
        out, note = self.app.gamelog_defense(gl, self.M, 235.5)
        self.app.st.calls.clear()
        self.app.render_gamelog_defense(out, note, {"matchup": self.M, "season_log": [{"opp": "DEN", "stat": 180.0}]}, 235.5, "Passing Yards")
        frames = [a[0] for nm, a, k in self.app.st.calls if nm == "dataframe"]
        self.assertEqual(len(frames), 2)
        self.assertIn("◀ DEN", list(frames[1]["TONIGHT"]))


class TestNflEngineSeasonLog(unittest.TestCase):
    evaluate = TestNflIntegration.evaluate

    def test_engine_ships_opponents_and_season_log(self):
        _, weekly, res = self.evaluate()
        g = res["gamelog_details"]
        self.assertTrue(all({"date", "matchup", "opp"} <= set(x) for x in g))
        self.assertEqual(len(res["season_log"]), 9)                    # all current-season games, not just the last 10
        app = sys.modules["app"]
        out, note = app.gamelog_defense(pd.DataFrame(g), res["matchup"], 235.5)
        self.assertEqual(note, "")
        self.assertTrue(out["D_RANK"].notna().all())
        self.assertFalse(app.tier_splits(res["season_log"], res["matchup"], 235.5).empty)
