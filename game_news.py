"""Pregame news notes for every NFL game (ESPN public endpoints: no API key, no Odds API credits).

Logic (all thresholds are named constants below):
  1. Line     : favorite F lays s points, total T  ->  implied F = (T + s) / 2,  implied dog = (T - s) / 2.
  2. Script   : T <= LOW_TOTAL -> slower, run-leaning game;  T >= HIGH_TOTAL -> shootout;
                s >= BIG_SPREAD -> dog trails, so dog dropbacks rise late and favorite carries rise late.
  3. Injuries : only Out / Doubtful / Questionable (IR is old news).  Team load = sum(POS_WEIGHT * STATUS_WEIGHT).
                A starting-caliber QB that is Out/Doubtful is always flagged.
  4. Weather  : outdoor game with wind >= WIND_MPH, temp <= COLD_F or precip >= RAIN_PCT -> passing/kicking Unders friendlier.
  5. Headlines: the game's own articles first, then each team's news from the last NEWS_DAYS days.
                Coach quotes / game-plan / starter news rank first (keyword match), then newest first.
"""
from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import requests

ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"
ET = ZoneInfo("America/New_York")
CACHE_TTL_S = 600.0       # news/injuries refetch at most every 10 minutes
MAX_WORKERS = 8
NEWS_DAYS = 6
MAX_HEADLINES = 4
MAX_INJURIES_PER_TEAM = 5

LOW_TOTAL = 40.5
HIGH_TOTAL = 48.5
BIG_SPREAD = 7.0
WIND_MPH = 15.0
COLD_F = 25.0
RAIN_PCT = 60.0
HEALTH_EDGE = 4.0         # injury-load gap that earns a "health edge" line

STATUS_WEIGHT: Dict[str, float] = {"out": 1.0, "doubtful": 0.8, "questionable": 0.4}
POS_WEIGHT: Dict[str, float] = {
    "QB": 5.0, "WR": 2.0, "TE": 1.5, "RB": 1.5, "FB": 0.5,
    "OT": 1.5, "T": 1.5, "G": 1.0, "OG": 1.0, "C": 1.0, "OL": 1.0,
    "DE": 1.5, "EDGE": 1.5, "DT": 1.0, "NT": 1.0, "DL": 1.0, "LB": 1.0, "OLB": 1.0, "ILB": 1.0, "MLB": 1.0,
    "CB": 1.5, "S": 1.0, "FS": 1.0, "SS": 1.0, "DB": 1.0, "K": 0.5, "P": 0.2, "LS": 0.1,
}
PASS_CATCHERS = {"WR", "TE"}
OLINE = {"OT", "T", "G", "OG", "C", "OL"}
SECONDARY = {"CB", "S", "FS", "SS", "DB"}
_ABBR = {"WSH": "WAS", "LA": "LAR", "JAC": "JAX", "ARZ": "ARI"}
_KEY_WORDS = re.compile(
    r"\b(coach|coordinator|said|says|plan|game ?plan|expects?|starter|start(s|ing)?|ruled out|"
    r"questionable|doubtful|return(s|ing)?|play-?calling|practice|inactive)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Injury:
    """One player on the injury report."""

    team: str
    name: str
    pos: str
    status: str       # Out | Doubtful | Questionable
    detail: str       # body part / reason, may be empty

    @property
    def weight(self) -> float:
        """Impact weight = position weight x status weight."""
        return POS_WEIGHT.get(self.pos, 0.5) * STATUS_WEIGHT.get(self.status.lower(), 0.0)

    def label(self) -> str:
        """'QB Drake Maye (Out, knee)'."""
        extra = f", {self.detail.lower()}" if self.detail else ""
        return f"{self.pos} {self.name} ({self.status}{extra})".strip()


@dataclass(frozen=True)
class Headline:
    """One news item."""

    title: str
    blurb: str
    url: str
    published: Optional[datetime]
    team: str         # '' = game article

    @property
    def is_key(self) -> bool:
        """Coach quote, game plan or starter news."""
        return bool(_KEY_WORDS.search(f"{self.title} {self.blurb}"))


@dataclass(frozen=True)
class Line:
    """Market line from ESPN's odds feed."""

    favorite: str     # '' when pick'em
    spread: float     # points the favorite lays (>= 0)
    total: Optional[float]

    def implied(self, away: str, home: str) -> Optional[Tuple[float, float]]:
        """(away, home) implied team totals; None without a total."""
        if self.total is None:
            return None
        hi, lo = (self.total + self.spread) / 2.0, (self.total - self.spread) / 2.0
        return (hi, lo) if self.favorite == away else (lo, hi)


@dataclass(frozen=True)
class GameNote:
    """Everything the scoreboard shows for one game."""

    event_id: str
    away: str
    home: str
    state: str
    kickoff_et: str
    line: Optional[Line]
    weather: str
    injuries: Dict[str, List[Injury]] = field(default_factory=dict)
    headlines: List[Headline] = field(default_factory=list)
    thesis: List[str] = field(default_factory=list)
    short: str = ""

    @property
    def key(self) -> str:
        """'MIN@NE'."""
        return f"{self.away}@{self.home}"


# --------------------------------------------------------------------------- fetching

_cache: Dict[str, Tuple[float, Any]] = {}
_lock = threading.Lock()


def _http_json(url: str) -> Dict[str, Any]:
    """Plain GET -> JSON."""
    r = requests.get(url, timeout=8, headers={"User-Agent": "prop-evaluator"})
    r.raise_for_status()
    return r.json()


FETCH: Callable[[str], Dict[str, Any]] = _http_json   # tests swap this out


def _get(url: str) -> Dict[str, Any]:
    """Cached GET; {} on any failure so one bad game never breaks the board."""
    now = time.monotonic()
    with _lock:
        hit = _cache.get(url)
        if hit and now - hit[0] < CACHE_TTL_S:
            return hit[1]
    try:
        data = FETCH(url) or {}
    except Exception:
        data = {}
    if data:
        with _lock:
            _cache[url] = (now, data)
    return data


def clear() -> None:
    """Drop cached news so the next render refetches."""
    with _lock:
        _cache.clear()


# --------------------------------------------------------------------------- parsing

def canon(abbr: str) -> str:
    """ESPN abbreviation -> app abbreviation."""
    a = str(abbr or "").upper()
    return _ABBR.get(a, a)


def _num(x: Any) -> Optional[float]:
    """Float or None."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _when(iso: Any) -> Optional[datetime]:
    """ESPN ISO timestamp ('2026-12-11T01:15Z') -> aware UTC datetime."""
    s = str(iso or "").strip()
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    if re.match(r".*T\d\d:\d\d\+", s):
        s = s.replace("+", ":00+", 1)
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def kickoff_label(iso: Any) -> str:
    """'Thu 12/10 8:15 PM ET'."""
    dt = _when(iso)
    if dt is None:
        return ""
    loc = dt.astimezone(ET)
    return f"{loc:%a} {loc.month}/{loc.day} {loc.strftime('%I:%M %p').lstrip('0')} ET"


def parse_line(odds: List[Dict[str, Any]], away: str, home: str) -> Optional[Line]:
    """First usable entry of ESPN 'odds'/'pickcenter': details like 'NE -3.5' or 'EVEN' plus overUnder."""
    for o in odds or []:
        details = str(o.get("details") or "").strip()
        total = _num(o.get("overUnder"))
        m = re.match(r"^([A-Za-z]{2,4})\s*([+-]?\d+(?:\.\d+)?)$", details)
        if m:
            team, pts = canon(m.group(1)), abs(float(m.group(2)))
            if team in (away, home):
                return Line(team, pts, total)
        if details.upper() in ("EVEN", "PK", "PICK"):
            return Line("", 0.0, total)
        if total is not None and not details:
            return Line("", 0.0, total)
    return None


def parse_injuries(blocks: List[Dict[str, Any]]) -> Dict[str, List[Injury]]:
    """ESPN summary 'injuries' -> {team: [Injury]} with only Out/Doubtful/Questionable, heaviest first."""
    out: Dict[str, List[Injury]] = {}
    for blk in blocks or []:
        team = canon((blk.get("team") or {}).get("abbreviation", ""))
        rows: List[Injury] = []
        for it in blk.get("injuries") or []:
            status = str(it.get("status") or (it.get("type") or {}).get("description") or "").strip().title()
            if status.lower() not in STATUS_WEIGHT:
                continue
            ath = it.get("athlete") or {}
            pos = str((ath.get("position") or {}).get("abbreviation") or "").upper()
            det = it.get("details") or {}
            detail = str(det.get("type") or det.get("detail") or "") if isinstance(det, dict) else ""
            name = str(ath.get("displayName") or ath.get("shortName") or "").strip()
            if name:
                rows.append(Injury(team, name, pos, status, detail))
        if team:
            out[team] = sorted(rows, key=lambda r: (-r.weight, r.name))
    return out


def parse_headlines(articles: List[Dict[str, Any]], team: str, since: Optional[datetime]) -> List[Headline]:
    """ESPN article list -> Headlines (optionally only those published after `since`)."""
    rows: List[Headline] = []
    for a in articles or []:
        title = str(a.get("headline") or a.get("title") or "").strip()
        if not title:
            continue
        pub = _when(a.get("published") or a.get("lastModified"))
        if since is not None and pub is not None and pub < since:
            continue
        url = str(((a.get("links") or {}).get("web") or {}).get("href") or "")
        rows.append(Headline(title, str(a.get("description") or "").strip(), url, pub, team))
    return rows


def rank_headlines(items: List[Headline], limit: int = MAX_HEADLINES) -> List[Headline]:
    """Dedupe by title; key news (coach/plan/starter) first, then newest."""
    seen: set[str] = set()
    uniq: List[Headline] = []
    for h in items:
        k = h.title.lower()
        if k not in seen:
            seen.add(k)
            uniq.append(h)
    floor = datetime(1970, 1, 1, tzinfo=timezone.utc)
    uniq.sort(key=lambda h: (not h.is_key, -(h.published or floor).timestamp()))
    return uniq[:limit]


def parse_weather(wx: Dict[str, Any], indoor: bool) -> Tuple[str, bool]:
    """(display text, is_bad_weather)."""
    if indoor:
        return "Dome", False
    if not wx:
        return "", False
    temp = _num(wx.get("temperature") if wx.get("temperature") is not None else wx.get("highTemperature"))
    wind = _num(wx.get("windSpeed") if wx.get("windSpeed") is not None else wx.get("gust"))
    rain = _num(wx.get("precipitation"))
    parts = [str(wx.get("displayValue") or wx.get("conditions") or "").strip()]
    if temp is not None:
        parts.append(f"{temp:.0f}°F")
    if wind is not None:
        parts.append(f"wind {wind:.0f} mph")
    if rain is not None and rain > 0:
        parts.append(f"{rain:.0f}% precip")
    bad = (wind is not None and wind >= WIND_MPH) or (temp is not None and temp <= COLD_F) or \
          (rain is not None and rain >= RAIN_PCT)
    return ", ".join(p for p in parts if p), bad


# --------------------------------------------------------------------------- thesis

def build_thesis(away: str, home: str, line: Optional[Line], inj: Dict[str, List[Injury]],
                 weather: str, bad_weather: bool) -> List[str]:
    """Short, rule-based game thesis: line -> script -> injuries -> weather -> health edge."""
    out: List[str] = []
    if line is not None:
        imp = line.implied(away, home)
        tot = f", O/U {line.total:g}" if line.total is not None else ""
        if line.favorite:
            head = f"{line.favorite} −{line.spread:g}{tot}"
        else:
            head = f"Pick'em{tot}"
        if imp is not None:
            head += f" → implied {away} {imp[0]:.1f}, {home} {imp[1]:.1f}"
        out.append(head + ".")
        if line.total is not None and line.total <= LOW_TOTAL:
            out.append("Low total: slower, run-leaning script. Passing-volume Unders fit.")
        elif line.total is not None and line.total >= HIGH_TOTAL:
            out.append("High total: shootout potential. Yardage and reception Overs fit.")
        if line.favorite and line.spread >= BIG_SPREAD:
            dog = home if line.favorite == away else away
            out.append(f"{dog} likely trailing: more {dog} dropbacks late, more {line.favorite} carries late.")
    for team, opp in ((away, home), (home, away)):
        rows = [r for r in inj.get(team, []) if r.status.lower() in ("out", "doubtful")]
        qbs = [r for r in rows if r.pos == "QB"]
        if qbs:
            q = qbs[0]
            out.append(f"{team} QB {q.name} {q.status.lower()}: backup QB. {team} passing props down, {opp} defense/Unders up.")
        catchers = sum(r.pos in PASS_CATCHERS for r in rows)
        if catchers >= 2:
            out.append(f"{team} missing {catchers} pass-catchers: targets concentrate on the healthy ones.")
        ol = sum(r.pos in OLINE for r in rows)
        if ol >= 2:
            out.append(f"{team} O-line thin ({ol} out): sack/pressure risk up, run efficiency down.")
        sec = sum(r.pos in SECONDARY for r in rows)
        if sec >= 2:
            out.append(f"{team} secondary banged up ({sec} out): {opp} passing Overs get a lift.")
    if bad_weather:
        out.append(f"Weather: {weather}. Passing and kicking Unders friendlier.")
    load = {t: sum(r.weight for r in inj.get(t, [])) for t in (away, home)}
    gap = load[away] - load[home]
    if abs(gap) >= HEALTH_EDGE:
        healthy = home if gap > 0 else away
        out.append(f"Health edge: {healthy} (injury load {load[away]:.1f} {away} vs {load[home]:.1f} {home}).")
    return out


def short_line(away: str, home: str, line: Optional[Line], inj: Dict[str, List[Injury]]) -> str:
    """One-line card caption: 'NE −3.5 · O/U 40.5 · 🚑 MIN QB out'."""
    parts: List[str] = []
    if line is not None:
        if line.favorite:
            parts.append(f"{line.favorite} −{line.spread:g}")
        elif line.total is not None:
            parts.append("Pick'em")
        if line.total is not None:
            parts.append(f"O/U {line.total:g}")
    qb_out = [t for t in (away, home) if any(r.pos == "QB" and r.status.lower() in ("out", "doubtful")
                                              for r in inj.get(t, []))]
    if qb_out:
        parts.append("🚑 " + ", ".join(f"{t} QB out" for t in qb_out))
    else:
        n = sum(r.status.lower() == "out" and r.weight >= 1.5 for t in (away, home) for r in inj.get(t, []))
        if n:
            parts.append(f"🚑 {n} key out")
    return " · ".join(parts)


# --------------------------------------------------------------------------- assembly

def _note_for(ev: Dict[str, Any], now: datetime) -> Optional[GameNote]:
    """Build one GameNote from a scoreboard event plus its summary and both teams' news."""
    comp = (ev.get("competitions") or [{}])[0]
    sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
    if "home" not in sides or "away" not in sides:
        return None
    away = canon(sides["away"]["team"].get("abbreviation", ""))
    home = canon(sides["home"]["team"].get("abbreviation", ""))
    ids = {away: str(sides["away"]["team"].get("id", "")), home: str(sides["home"]["team"].get("id", ""))}
    event_id = str(ev.get("id", ""))
    state = str(((ev.get("status") or {}).get("type") or {}).get("state", "pre"))
    summ = _get(f"{ESPN}/summary?event={event_id}") if event_id else {}

    line = parse_line(summ.get("pickcenter") or [], away, home) or parse_line(comp.get("odds") or [], away, home)
    info = summ.get("gameInfo") or {}
    venue = info.get("venue") or comp.get("venue") or {}
    indoor = bool(venue.get("indoor", False))
    wx_text, bad_wx = parse_weather(info.get("weather") or ev.get("weather") or comp.get("weather") or {}, indoor)
    inj = parse_injuries(summ.get("injuries") or [])
    for t in (away, home):
        inj[t] = inj.get(t, [])[:MAX_INJURIES_PER_TEAM * 2]

    since = now - timedelta(days=NEWS_DAYS)
    items = parse_headlines((summ.get("news") or {}).get("articles") or [], "", since)
    for t in (away, home):
        if ids[t]:
            items += parse_headlines(_get(f"{ESPN}/news?team={ids[t]}&limit=8").get("articles") or [], t, since)

    return GameNote(
        event_id=event_id, away=away, home=home, state=state, kickoff_et=kickoff_label(ev.get("date")),
        line=line, weather=wx_text,
        injuries={t: inj[t][:MAX_INJURIES_PER_TEAM] for t in (away, home)},
        headlines=rank_headlines(items),
        thesis=build_thesis(away, home, line, inj, wx_text, bad_wx),
        short=short_line(away, home, line, inj),
    )


def game_notes(include_final: bool = False, now: Optional[datetime] = None) -> Dict[str, GameNote]:
    """{'MIN@NE': GameNote} for every game on ESPN's current NFL scoreboard (requests run in parallel)."""
    events = _get(f"{ESPN}/scoreboard").get("events") or []
    if not include_final:
        events = [e for e in events if ((e.get("status") or {}).get("type") or {}).get("state") != "post"]
    if not events:
        return {}
    now = now or datetime.now(timezone.utc)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        notes = list(pool.map(lambda e: _note_for(e, now), events))
    return {n.key: n for n in notes if n is not None}
