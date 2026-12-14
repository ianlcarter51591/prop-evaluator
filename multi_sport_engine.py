"""NFL Monte Carlo prop engine: shrunk EWMA projection x real matchup, Gamma/Normal/NegBin sims, devigged edge, Kelly."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from nfl_matchups import DEFAULT_K, matchup_multiplier, matchup_table
from nfl_adjust import injury_layer, tier_splits
from nfl_six_point import assess as six_point_assess
try:
    import nfl_prior
except ImportError:                       # older repo without nfl_prior.py: fixed weight, no role override
    nfl_prior = None
from sports_data import current_nfl_season, fetch_nfl_player_logs, load_schedule, load_weekly, next_game

SOURCES: Tuple[str, ...] = ("Model (EWMA mean)", "My mean", "My median")
DEVIG_METHODS: Tuple[str, ...] = ("Multiplicative",)
DEFAULTS: Tuple[str, float] = ("Aaron Rodgers", 244.5)

STATS: List[str] = [
    "Passing Yards", "Pass Completions", "Pass Attempts", "Passing TDs", "Rushing Yards",
    "Rushing Attempts", "Receiving Yards", "Receptions", "Interceptions",
    "Kicking Points", "Field Goals Made", "Extra Points Made", "Anytime Touchdown Scorer",    # kicker props and anytime TD (line 0.5: Over = Yes)
]
WINDOW = 8             # recent current-season games feeding the EWMA
DECAY = 0.85           # EWMA decay per game of age
N_PRIOR = 4.0          # pseudo-games of last-season weight (roles change more in the NFL than the NBA)
N_CV_PRIOR = 4.0       # pseudo-games of weight on the stat's default spread
N_SIMS = 50_000
KELLY_FRACTION, KELLY_CAP = 0.25, 0.05
# Distribution family per stat: right-skewed yards -> Gamma; high-volume counts -> Normal; low counts -> NegBin/Poisson.
FAMILY: Dict[str, str] = {
    "PASSING YARDS": "gamma", "RUSHING YARDS": "gamma", "RECEIVING YARDS": "gamma",
    "PASS COMPLETIONS": "normal", "PASS ATTEMPTS": "normal", "RUSHING ATTEMPTS": "normal",
    "PASSING TDS": "count", "RECEPTIONS": "count", "INTERCEPTIONS": "count",
    # Kicker totals are under-dispersed next to a Poisson (kick volume is steady), so they use the rounded Normal; a TD scorer is a rare count.
    "KICKING POINTS": "normal", "FIELD GOALS MADE": "normal", "EXTRA POINTS MADE": "normal", "ANYTIME TOUCHDOWN SCORER": "count",
}
# Typical game-to-game coefficient of variation (assumptions used only to stabilize tiny samples).
DEFAULT_CV: Dict[str, float] = {
    "PASSING YARDS": 0.25, "PASS COMPLETIONS": 0.22, "PASS ATTEMPTS": 0.18, "PASSING TDS": 0.65, "RUSHING YARDS": 0.55,
    "RUSHING ATTEMPTS": 0.35, "RECEIVING YARDS": 0.65, "RECEPTIONS": 0.50, "INTERCEPTIONS": 1.00,
    "KICKING POINTS": 0.45, "FIELD GOALS MADE": 0.60, "EXTRA POINTS MADE": 0.55, "ANYTIME TOUCHDOWN SCORER": 1.30,
}


def stat_options() -> List[str]:
    """Stat labels shown in the UI."""
    return STATS


def default_season() -> int:
    """Current NFL season year."""
    return current_nfl_season()


@dataclass
class Projection:
    """Posterior per-game projection for one stat."""
    mu: float
    sigma: float
    n_current: int
    n_prior: int
    mult: float


def nfl_prior_clean(name: str) -> str:
    """Lower-case letters only, for matching names typed in the 'Role changed' box."""
    return "".join(ch for ch in str(name).lower() if ch.isalpha())


def ewma_weights(n: int, decay: float = DECAY) -> np.ndarray:
    """Normalized weights for n games ordered oldest -> newest (newest heaviest)."""
    w = decay ** np.arange(n)[::-1]
    return w / w.sum()


def _cv(x: np.ndarray) -> Optional[float]:
    """Coefficient of variation, or None if the sample is too small/degenerate."""
    if len(x) < 3 or float(np.mean(x)) <= 0:
        return None
    return float(np.std(x, ddof=1) / np.mean(x))


def build_projection(cur_x: np.ndarray, pri_x: np.ndarray, stat: str, mult: float = 1.0, n_prior: Optional[float] = None,
                     n_season: Optional[int] = None) -> Projection:
    """
    mu    = [ (n*EWMA_cur + n0*mean_prior) / (n + n0) ] * matchup_mult
    sigma = max(pooled CV, 0.6*default CV) * mu * sqrt(1 + 1/(n + n0)),
            pooled CV = weighted mean of current CV (weight n), prior CV (weight n0) and the stat's default CV.
    EWMA_cur uses the recent window (cur_x); n = ALL games played this season (n_season). Dec 14 fix: the window used to cap n
    at WINDOW, so last season kept a third of the weight all year.
    """
    n_win = len(cur_x)
    n = max(n_win, int(n_season or 0)) if n_win > 0 else 0
    n0 = (N_PRIOR if n_prior is None else float(n_prior)) if len(pri_x) > 0 else 0.0
    if n == 0 and len(pri_x) > 0:
        n0 = max(n0, 1.0)                 # nothing but last season to go on
    if n + n0 == 0:
        raise ValueError("No usable games (current or prior season).")
    parts: List[Tuple[float, float]] = []
    if n:
        parts.append((float(n), float(np.sum(ewma_weights(n_win) * cur_x))))
    if n0:
        parts.append((n0, float(np.mean(pri_x))))
    base = sum(w * v for w, v in parts) / sum(w for w, _ in parts)
    mu = max(base * mult, 0.05)
    cvs = [(w, c) for w, c in ((float(n), _cv(cur_x)), (n0, _cv(pri_x))) if c is not None and w > 0] + [(N_CV_PRIOR, DEFAULT_CV[stat])]
    cv = max(sum(w * c for w, c in cvs) / sum(w for w, _ in cvs), 0.6 * DEFAULT_CV[stat])
    return Projection(mu=mu, sigma=cv * mu * float(np.sqrt(1.0 + 1.0 / (n + n0))), n_current=n, n_prior=len(pri_x), mult=mult)


def simulate(mu: float, sigma: float, family: str, n_sims: int = N_SIMS, seed: int = 42) -> np.ndarray:
    """Vectorized seeded draws: Gamma (rounded), Normal (rounded, >=0), or NegBin/Poisson for low counts."""
    rng = np.random.default_rng(seed)
    var = sigma ** 2
    if family == "gamma":
        return np.rint(rng.gamma(mu ** 2 / var, var / mu, n_sims))
    if family == "count":
        if var > mu * 1.0001:
            return rng.negative_binomial(mu ** 2 / (var - mu), mu / var, n_sims).astype(float)
        return rng.poisson(mu, n_sims).astype(float)
    return np.maximum(np.rint(rng.normal(mu, sigma, n_sims)), 0.0)


def implied_prob(odds: float) -> float:
    """American odds -> implied probability (with vig)."""
    o = float(odds)
    return -o / (-o + 100.0) if o < 0 else 100.0 / (o + 100.0)


def payout(odds: float) -> float:
    """Profit per 1 unit staked at American odds."""
    o = float(odds)
    return 100.0 / abs(o) if o < 0 else o / 100.0


def devig(over_odds: float, under_odds: float) -> Tuple[float, float]:
    """Multiplicative devig of a two-way market."""
    po, pu = implied_prob(over_odds), implied_prob(under_odds)
    return po / (po + pu), pu / (po + pu)


def prob_to_american(p: float) -> int:
    """Probability -> American odds (clipped to [1%, 99%])."""
    p = float(np.clip(p, 0.01, 0.99))
    return int(round(-100.0 * p / (1.0 - p))) if p >= 0.5 else int(round(100.0 * (1.0 - p) / p))


def kelly_fraction(p_win: float, p_lose: float, odds: float) -> float:
    """Fractional Kelly stake (share of bankroll), capped; 0 when EV <= 0."""
    b = payout(odds)
    return float(np.clip((b * p_win - p_lose) / b * KELLY_FRACTION, 0.0, KELLY_CAP))


def _opp_abbr(logs: pd.DataFrame) -> pd.Series:
    """Opponent abbreviation per game: the OPP column when present, else OPPONENT with any 'vs ' / '@ ' prefix stripped."""
    if "OPP" in logs.columns:
        return logs["OPP"].astype(str).str.upper()
    return logs["OPPONENT"].astype(str).str.replace(r"^(vs\.?|@)\s*", "", regex=True).str.upper()


def resolve_matchup(team: str, pos: str, stat: str, season: int, opponent: Optional[str], weekly: pd.DataFrame,
                    k_map: Optional[Dict[str, float]]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Opponent ('AUTO' = next scheduled game) -> rank/allowed/index/multiplier vs the player's position group."""
    if not opponent or str(opponent).upper() == "NONE":
        return None, "No opponent selected: matchup adjustment skipped."
    info: Dict[str, Any] = {}
    note: Optional[str] = None
    try:
        nxt = next_game(team, load_schedule(season))
    except Exception as e:
        nxt, note = None, f"Schedule unavailable ({e})."
    if str(opponent).upper() == "AUTO":
        if nxt is None:
            return None, (note or f"No upcoming game found for {team}; pick an opponent manually.")
        opp, info = nxt["opponent"], nxt
    else:
        opp = str(opponent).upper()
        info = nxt if nxt and nxt["opponent"] == opp else {}
    table = matchup_table(weekly, stat, pos, season)
    if opp not in table.index:
        return None, f"No {pos} defense data for {opp}."
    row = table.loc[opp]
    k = (k_map or {}).get(stat, DEFAULT_K[stat])
    by_pos: List[Dict[str, Any]] = []              # the same opponent ranked against every position group for this stat
    for p in ("QB", "RB", "WR", "TE", "K"):
        try:
            t = table if p == pos else matchup_table(weekly, stat, p, season)
            if opp in t.index and float(t["LEAGUE"].iloc[0]) > 0:
                r = t.loc[opp]
                by_pos.append({"pos": p, "rank": int(r["RANK"]), "n_teams": int(len(t)), "allowed": float(r["EST"]), "index": float(r["INDEX"])})
        except Exception:
            continue
    return {
        "by_pos": by_pos,
        "opponent": opp, "pos": pos, "week": info.get("week"), "home": info.get("home"), "gameday": info.get("gameday"),
        "rest": info.get("rest"), "opp_rest": info.get("opp_rest"), "rank": int(row["RANK"]), "n_teams": int(len(table)),
        "allowed": float(row["EST"]), "current_allowed": float(row["CUR"]) if pd.notna(row["CUR"]) else None,
        "league": float(row["LEAGUE"]), "index": float(row["INDEX"]), "games": int(row["GAMES"]),
        "k": float(k), "calibrated": bool(k_map and stat in k_map), "mult": matchup_multiplier(float(row["INDEX"]), float(k)),
        "board": table.reset_index().rename(columns={"OPP": "TEAM"})[["RANK", "TEAM", "EST", "CUR", "INDEX", "GAMES"]],
    }, note


def evaluate_prop(player_name: str, stat_category: str, line: float, over_odds: float, under_odds: float,
                  projection_source: str = "Model (EWMA mean)", season: int = 2026, opponent: Optional[str] = None,
                  matchup_k: Optional[Dict[str, float]] = None, adj_cfg: Optional[Dict[str, Any]] = None,
                  gameday: Optional[str] = None, six_point: bool = True, as_of_week: Optional[int] = None) -> Dict[str, Any]:
    """Full evaluation: projection x matchup x injury/usage -> simulation -> devigged edge, EV, Kelly, hit rates,
    plus the six-point criteria (6/6 SHARP, 5/6 LEAN) for both sides under result["six_point"].
    `as_of_week` (backtests): keep only last season and THIS season's weeks before it, and skip the season-wide matchup,
    tier, injury, Vegas and six-point tables (they would include later weeks)."""
    try:
        for o in (over_odds, under_odds):
            if abs(float(o)) < 100:
                return {"error": f"Odds {o:g} aren't valid American odds (must be <= -100 or >= +100). "
                                 "If these came from the Odds API, request oddsFormat=american."}
        stat = stat_category.upper().strip()
        if stat not in FAMILY:
            return {"error": f"Unknown stat category '{stat_category}'."}
        logs, err = fetch_nfl_player_logs(player_name, season)
        if err or logs is None or logs.empty:
            return {"error": err or f"No game logs found for '{player_name}'."}
        if as_of_week is not None:
            yr, wk = pd.to_numeric(logs["SEASON"], errors="coerce"), pd.to_numeric(logs["WEEK"], errors="coerce")
            logs = logs[(yr < season) | ((yr == season) & (wk < int(as_of_week)))]
            if logs.empty:
                return {"error": f"No games for {player_name} before week {as_of_week}."}
            six_point = False
        n_season = int((logs["SEASON_TAG"] == "current").sum())       # every game this season counts toward last season's fade
        cur = logs[logs["SEASON_TAG"] == "current"].tail(WINDOW)
        pri = logs[logs["SEASON_TAG"] == "prior"]
        team, pos = str(logs["TEAM"].iloc[-1]), str(logs["POS"].mode().iloc[0])

        warnings: List[str] = []
        matchup: Optional[Dict[str, Any]] = None
        weekly: Optional[pd.DataFrame] = None
        try:
            if as_of_week is not None:
                raise RuntimeError("season-wide tables skipped in backtests")
            weekly = load_weekly(season, 1)
            matchup, note = resolve_matchup(team, pos, stat, season, opponent, weekly, matchup_k)
            if note:
                warnings.append(note)
        except Exception as e:
            if as_of_week is None:
                warnings.append(f"Matchup data unavailable ({e}); no adjustment applied.")
        mult = matchup["mult"] if matchup else 1.0

        # Last-season weight for this stat, cut when his role changed (new team, or volume moved a lot).
        n0_used, role_info, role_msg = N_PRIOR, None, ""
        if nfl_prior is not None:
            cfg0 = adj_cfg or {}
            n0_base = nfl_prior.prior_weight(stat, cfg0)
            manual = nfl_prior_clean(player_name) in {nfl_prior_clean(x) for x in cfg0.get("role_changed", [])}
            shift = nfl_prior.role_shift(logs, stat) if cfg0.get("role_auto", True) else None
            n0_used = nfl_prior.apply_role(n0_base, shift, manual)
            role_msg = nfl_prior.role_note(player_name, shift, manual, n0_base, n0_used)
            if role_msg:
                role_info = {"auto": shift, "manual": manual, "n0": n0_used}
                warnings.insert(0, role_msg)

        # Injury / opportunity redistribution (teammates out or returning) and defense-tier splits.
        pid = str(logs["PID"].iloc[-1])
        inj: Optional[Dict[str, Any]] = None
        tiers: Optional[Dict[str, Any]] = None
        if weekly is not None:
            try:
                tiers = tier_splits(weekly, pid, pos, stat)
            except Exception as e:
                warnings.append(f"Defense-tier splits unavailable ({e}).")
            if adj_cfg and adj_cfg.get("injuries"):
                try:
                    inj = injury_layer(player_name, pid, team, stat, weekly, season, {**adj_cfg, "n0": n0_used})
                    warnings.extend(inj["notes"])
                except Exception as e:
                    warnings.append(f"Injury adjustment unavailable ({e}); none applied.")
        usage_mult = inj["mult"] if inj else 1.0

        # Vegas environment: implied team points vs the team's usual (optional; on top of matchup and usage).
        env: Optional[Dict[str, Any]] = None
        if adj_cfg and adj_cfg.get("vegas") and matchup:
            try:
                from nfl_vegas import vegas_layer
                env = vegas_layer(team, matchup.get("opponent"), stat, season, matchup.get("week"),
                                  gameday or matchup.get("gameday"), adj_cfg.get("vegas_k"))
            except Exception as e:
                warnings.append(f"Vegas environment unavailable ({str(e)[:80]}); none applied.")
        env_mult = env["mult"] if env else 1.0
        total_mult = mult * usage_mult * env_mult

        proj = build_projection(cur[stat].to_numpy(float), pri[stat].to_numpy(float), stat, total_mult, n0_used, n_season=n_season)
        recent = logs.tail(10)
        vals = recent[stat].to_numpy(float)
        mu = proj.mu
        if projection_source == "My mean" and len(vals):
            mu = max(float(np.mean(vals)) * total_mult, 0.05)
        elif projection_source == "My median" and len(vals):
            mu = max(float(np.median(vals)) * total_mult, 0.05)
        if mu != proj.mu:
            proj = Projection(mu, proj.sigma * mu / proj.mu, proj.n_current, proj.n_prior, total_mult)
        sims = simulate(proj.mu, proj.sigma, FAMILY[stat])

        p_over, p_under = float(np.mean(sims > line)), float(np.mean(sims < line))
        decided = max(p_over + p_under, 1e-9)
        dv_over, dv_under = devig(over_odds, under_odds)
        ev_over, ev_under = p_over * payout(over_odds) - p_under, p_under * payout(under_odds) - p_over
        is_over = ev_over >= ev_under
        p_w, p_l = (p_over, p_under) if is_over else (p_under, p_over)
        odds_side, ev = (over_odds, ev_over) if is_over else (under_odds, ev_under)
        p_cond, dv_side = p_w / decided, (dv_over if is_over else dv_under)

        if proj.n_current < 6:
            warnings.append(f"Small sample: {proj.n_current} games this season; projection leans on last season ({proj.n_prior} games).")
        if proj.n_prior == 0:
            warnings.append("No prior-season games found; no shrinkage applied.")
        result: Dict[str, Any] = {
            "player_name": player_name, "team": team, "pos": pos, "mean": float(np.mean(sims)), "median": float(np.median(sims)),
            "verdict": "PLAY" if ev > 0 else "PASS", "best_side": f"{'Over' if is_over else 'Under'} {line:g}",
            "ev_pct": ev * 100.0, "edge_pp": (p_cond - dv_side) * 100.0, "p_model": p_cond * 100.0, "p_market": dv_side * 100.0,
            "fair_odds": prob_to_american(p_cond), "kelly_pct": kelly_fraction(p_w, p_l, odds_side) * 100.0,
            "raw_avg": float(np.mean(vals)) if len(vals) else 0.0, "mu": proj.mu,
            "hit10": int(np.sum(vals > line)), "n10": len(vals), "hit5": int(np.sum(vals[-5:] > line)), "n5": len(vals[-5:]),
            "n_current": proj.n_current, "n_prior": proj.n_prior, "matchup": matchup, "warnings": warnings,
            "prior_weight": n0_used, "role_shift": role_info,
            # Legacy aliases so an older app.py that reads the previous result keys keeps working.
            "projection_mean": float(np.mean(sims)), "projection_median": float(np.median(sims)), "edge_vs_market": (p_cond - dv_side) * 100.0,
            "adj_proj": proj.mu, "adjusted_projection": proj.mu, "matchup_mult": mult,
            "usage_mult": usage_mult, "inj": inj, "tiers": tiers, "vegas": env, "env_mult": env_mult,
            "base_proj": proj.mu / total_mult if total_mult else proj.mu, "projection_ewma": proj.mu / total_mult if total_mult else proj.mu,
            "kelly_pct_legacy": kelly_fraction(p_w, p_l, odds_side) * 100.0,
            "gamelog_details": [{"stat_value": float(v), "season": s, "x_label": f"{d}<br>{o}", "date": str(d), "matchup": str(o), "opp": str(a)}
                                for v, s, d, o, a in zip(vals, recent["SEASON_TAG"], recent["DATE"], recent["OPPONENT"], _opp_abbr(recent))],
            "season_log": [{"opp": str(a), "stat": float(v)}
                           for a, v in zip(_opp_abbr(logs[logs["SEASON_TAG"] == "current"]), logs.loc[logs["SEASON_TAG"] == "current", stat])],
        }
        result["sides"] = {
            "Over": {"odds": float(over_odds), "p_model": p_over / decided * 100.0, "p_market": dv_over * 100.0,
                     "edge_pp": (p_over / decided - dv_over) * 100.0, "ev_pct": ev_over * 100.0},
            "Under": {"odds": float(under_odds), "p_model": p_under / decided * 100.0, "p_market": dv_under * 100.0,
                      "edge_pp": (p_under / decided - dv_under) * 100.0, "ev_pct": ev_under * 100.0},
        }
        if six_point:
            try:
                result["six_point"] = six_point_assess(result, stat, float(line), weekly, season, gameday=gameday)
            except Exception as ex:   # the score is an add-on: never let it break the evaluation
                result["six_point_error"] = str(ex)
        return result
    except Exception as e:
        return {"error": f"Evaluation error: {e}"}
