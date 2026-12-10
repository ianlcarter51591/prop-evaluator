"""Tests for game_news: parsing, thesis rules, caching, assembly and failure handling (no network)."""
import unittest
from datetime import datetime, timezone
from typing import Any, Dict, List

import game_news as gn

NOW = datetime(2026, 12, 10, 21, 0, tzinfo=timezone.utc)


def _team(abbr: str, tid: str) -> Dict[str, Any]:
    return {"abbreviation": abbr, "id": tid}


def _event(eid: str, away: str, home: str, state: str = "pre", odds: List[Dict[str, Any]] | None = None,
           date: str = "2026-12-11T01:15Z", indoor: bool = False) -> Dict[str, Any]:
    return {
        "id": eid, "date": date, "status": {"type": {"state": state}},
        "competitions": [{
            "competitors": [{"homeAway": "away", "team": _team(away, f"{away}id")},
                            {"homeAway": "home", "team": _team(home, f"{home}id")}],
            "odds": odds or [], "venue": {"indoor": indoor},
        }],
    }


def _inj(name: str, pos: str, status: str, part: str = "Knee") -> Dict[str, Any]:
    return {"status": status, "athlete": {"displayName": name, "position": {"abbreviation": pos}},
            "details": {"type": part}}


def _art(title: str, desc: str = "", when: str = "2026-12-10T15:00Z", url: str = "https://espn.com/x") -> Dict[str, Any]:
    return {"headline": title, "description": desc, "published": when, "links": {"web": {"href": url}}}


SUMMARY_MIN_NE = {
    "pickcenter": [{"provider": {"name": "ESPN BET"}, "details": "NE -3.5", "overUnder": 40.5}],
    "gameInfo": {"venue": {"indoor": False},
                 "weather": {"displayValue": "Cloudy", "temperature": 22, "windSpeed": 18}},
    "injuries": [
        {"team": {"abbreviation": "NE"}, "injuries": [
            _inj("Drake Maye", "QB", "Out", "Shoulder"),
            _inj("Some Guard", "G", "Out"), _inj("Some Tackle", "OT", "Doubtful"),
            _inj("Old Injury", "WR", "Injured Reserve"),
            _inj("Maybe Guy", "TE", "Questionable"),
        ]},
        {"team": {"abbreviation": "MIN"}, "injuries": [
            _inj("Corner One", "CB", "Out"), _inj("Safety Two", "S", "Out", "Ankle"),
        ]},
    ],
    "news": {"articles": [
        _art("Patriots turn to DeVito", "Coach says the game plan leans on the run.", "2026-12-10T12:00Z"),
        _art("Old story", "", "2026-11-01T12:00Z"),
    ]},
}
TEAM_NEWS = {
    "MINid": {"articles": [_art("Vikings notebook", "", "2026-12-10T18:00Z"),
                           _art("Patriots turn to DeVito", "dupe", "2026-12-10T12:00Z")]},
    "NEid": {"articles": [_art("Maye ruled out Thursday", "", "2026-12-09T18:00Z")]},
}


class FakeESPN:
    """Routes URLs to fixtures and counts calls."""

    def __init__(self, events: List[Dict[str, Any]], summaries: Dict[str, Dict[str, Any]],
                 fail: set[str] | None = None) -> None:
        self.events, self.summaries, self.fail, self.calls = events, summaries, fail or set(), []

    def __call__(self, url: str) -> Dict[str, Any]:
        self.calls.append(url)
        if any(f in url for f in self.fail):
            raise RuntimeError("boom")
        if url.endswith("/scoreboard"):
            return {"events": self.events}
        if "summary?event=" in url:
            return self.summaries.get(url.split("event=")[1], {})
        if "/news?team=" in url:
            return TEAM_NEWS.get(url.split("team=")[1].split("&")[0], {})
        return {}


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self._orig = gn.FETCH
        gn.clear()

    def tearDown(self) -> None:
        gn.FETCH = self._orig
        gn.clear()


class TestParsing(Base):
    def test_line_from_details(self) -> None:
        ln = gn.parse_line([{"details": "NE -3.5", "overUnder": 40.5}], "MIN", "NE")
        self.assertEqual((ln.favorite, ln.spread, ln.total), ("NE", 3.5, 40.5))
        self.assertEqual(ln.implied("MIN", "NE"), (18.5, 22.0))

    def test_line_canon_and_pickem(self) -> None:
        self.assertEqual(gn.parse_line([{"details": "WSH -2", "overUnder": 44}], "HOU", "WAS").favorite, "WAS")
        pk = gn.parse_line([{"details": "EVEN", "overUnder": 47}], "A", "B")
        self.assertEqual((pk.favorite, pk.spread), ("", 0.0))
        self.assertIsNone(gn.parse_line([], "A", "B"))
        self.assertIsNone(gn.parse_line([{"details": "XYZ -3"}], "A", "B"))

    def test_injuries_filter_and_order(self) -> None:
        inj = gn.parse_injuries(SUMMARY_MIN_NE["injuries"])
        names = [r.name for r in inj["NE"]]
        self.assertEqual(names[0], "Drake Maye")
        self.assertNotIn("Old Injury", names)                      # IR dropped
        self.assertEqual(inj["NE"][0].label(), "QB Drake Maye (Out, shoulder)")

    def test_kickoff_in_eastern(self) -> None:
        self.assertEqual(gn.kickoff_label("2026-12-11T01:15Z"), "Thu 12/10 8:15 PM ET")
        self.assertEqual(gn.kickoff_label("2026-12-13T18:00:00Z"), "Sun 12/13 1:00 PM ET")
        self.assertEqual(gn.kickoff_label(""), "")

    def test_weather(self) -> None:
        self.assertEqual(gn.parse_weather({"temperature": 10}, indoor=True), ("Dome", False))
        text, bad = gn.parse_weather({"displayValue": "Snow", "temperature": 22, "windSpeed": 18}, False)
        self.assertTrue(bad)
        self.assertIn("22°F", text)
        self.assertFalse(gn.parse_weather({"temperature": 55, "windSpeed": 5}, False)[1])

    def test_headline_rank_dedupe_and_age(self) -> None:
        items = gn.parse_headlines([_art("A note", "", "2026-12-10T20:00Z"),
                                    _art("Coach says plan is set", "", "2026-12-08T20:00Z"),
                                    _art("a NOTE", "", "2026-12-10T19:00Z"),
                                    _art("Ancient", "", "2026-10-01T00:00Z")], "NE",
                                   since=datetime(2026, 12, 4, tzinfo=timezone.utc))
        ranked = gn.rank_headlines(items)
        self.assertEqual([h.title for h in ranked], ["Coach says plan is set", "A note"])


class TestThesis(Base):
    def test_rules_fire(self) -> None:
        inj = gn.parse_injuries(SUMMARY_MIN_NE["injuries"])
        th = gn.build_thesis("MIN", "NE", gn.Line("NE", 3.5, 40.5), inj, "Cloudy, 22°F", True)
        text = " | ".join(th)
        self.assertIn("NE −3.5, O/U 40.5 → implied MIN 18.5, NE 22.0", text)
        self.assertIn("Low total", text)
        self.assertIn("NE QB Drake Maye out", text)
        self.assertIn("NE O-line thin (2 out)", text)
        self.assertIn("MIN secondary banged up (2 out): NE passing Overs", text)
        self.assertIn("Weather", text)
        self.assertIn("Health edge: MIN", text)

    def test_big_spread_and_high_total(self) -> None:
        th = " | ".join(gn.build_thesis("NYG", "SEA", gn.Line("SEA", 9.5, 49.0), {}, "", False))
        self.assertIn("High total", th)
        self.assertIn("NYG likely trailing", th)
        self.assertNotIn("Health edge", th)

    def test_no_line(self) -> None:
        self.assertEqual(gn.build_thesis("A", "B", None, {}, "", False), [])

    def test_short_line(self) -> None:
        inj = gn.parse_injuries(SUMMARY_MIN_NE["injuries"])
        self.assertEqual(gn.short_line("MIN", "NE", gn.Line("NE", 3.5, 40.5), inj), "NE −3.5 · O/U 40.5 · 🚑 NE QB out")
        only_cb = {"MIN": [gn.Injury("MIN", "X", "CB", "Out", "")]}
        self.assertEqual(gn.short_line("MIN", "NE", None, only_cb), "🚑 1 key out")


class TestAssembly(Base):
    def test_game_notes_end_to_end(self) -> None:
        fake = FakeESPN([_event("1", "MIN", "NE"), _event("2", "KC", "CIN", state="post"),
                         _event("3", "LAR", "SF", odds=[{"details": "SF -2.5", "overUnder": 45.5}])],
                        {"1": SUMMARY_MIN_NE})
        gn.FETCH = fake
        notes = gn.game_notes(now=NOW)
        self.assertEqual(sorted(notes), ["LAR@SF", "MIN@NE"])          # final game skipped
        n = notes["MIN@NE"]
        self.assertEqual(n.kickoff_et, "Thu 12/10 8:15 PM ET")
        self.assertEqual(n.short, "NE −3.5 · O/U 40.5 · 🚑 NE QB out")
        titles = [h.title for h in n.headlines]
        self.assertEqual(titles[0], "Patriots turn to DeVito")          # coach/plan news first
        self.assertIn("Maye ruled out Thursday", titles)
        self.assertNotIn("Old story", titles)
        self.assertEqual(len(titles), len(set(t.lower() for t in titles)))
        self.assertEqual(notes["LAR@SF"].short, "SF −2.5 · O/U 45.5")     # scoreboard odds fallback

    def test_cache_avoids_refetch_and_clear_refetches(self) -> None:
        fake = FakeESPN([_event("1", "MIN", "NE")], {"1": SUMMARY_MIN_NE})
        gn.FETCH = fake
        gn.game_notes(now=NOW)
        first = len(fake.calls)
        gn.game_notes(now=NOW)
        self.assertEqual(len(fake.calls), first)
        gn.clear()
        gn.game_notes(now=NOW)
        self.assertEqual(len(fake.calls), 2 * first)

    def test_failures_degrade_gracefully(self) -> None:
        gn.FETCH = FakeESPN([_event("1", "MIN", "NE")], {"1": SUMMARY_MIN_NE}, fail={"summary", "news"})
        n = gn.game_notes(now=NOW)["MIN@NE"]
        self.assertIsNone(n.line)
        self.assertEqual(n.headlines, [])
        gn.clear()
        gn.FETCH = FakeESPN([], {}, fail={"scoreboard"})
        self.assertEqual(gn.game_notes(now=NOW), {})

    def test_failed_fetch_not_cached(self) -> None:
        fake = FakeESPN([_event("1", "MIN", "NE")], {"1": SUMMARY_MIN_NE}, fail={"summary"})
        gn.FETCH = fake
        gn.game_notes(now=NOW)
        fake.fail = set()
        self.assertIsNotNone(gn.game_notes(now=NOW)["MIN@NE"].line)


if __name__ == "__main__":
    unittest.main()
