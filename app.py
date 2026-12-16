"""NFL Prop Evaluator: real opponent-vs-position matchups, devigged edge, calibrated matchup weights."""
import io
import json
import os
import uuid
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import startup_check
    _STARTUP_PROBLEMS = startup_check.problems()
except ImportError:
    _STARTUP_PROBLEMS = []
if _STARTUP_PROBLEMS:
    st.set_page_config(page_title="NFL Prop Evaluator", page_icon="⚡", layout="wide")
    st.error("The app can't start: some files are missing or out of date.")
    for _p in _STARTUP_PROBLEMS:
        st.code(_p)
    st.caption("Upload the named file(s) to the same folder as app.py on GitHub, then reboot the app.")
    st.stop()

from multi_sport_engine import DEFAULTS, SOURCES, default_season, evaluate_prop, stat_options
from nfl_matchups import DEFAULT_K, run_backtests
import odds_credits
import odds_backtest
import model_backtest
import anchor
import stale_backtest
import recent_form
from six_point_core import LEGEND, assessment_summary
from nfl_six_point import (
    BLOWOUT_SPREAD, RECENT_GAMES, add_six_point_column, game_matches, label_gameday, opponent_from_label, style_tags,
)
from nfl_headshots import fetch_roster, player_photo
from odds_api_client import (
    MARKETS,
    OddsApiError,
    fetch_prop_board,
    list_events,
    player_offers,
    summarize_board,
)
from sports_data import NFL_TEAMS, clean_name, load_weekly
import cloud_store
import nfl_bet_log as bl
import nfl_snapshots as snaps_mod
import pin_check
import consensus
import injury_watch
import best_picks
import defense_tags
import prop_review

DATE_COL_CLV = "GAMEDAY"
import nfl_vegas
import shared_ui
import verdict
import live_refresh
verdict.SPORT = "NFL"                     # NFL rule: Pinnacle agrees = LEAN (unproven), disagrees = FADE (see verdict.RULES)
import live_game
import game_news
try:
    import nfl_prior
except ImportError:          # the startup check reports a missing file; the engine falls back to a fixed weight
    nfl_prior = None

st.set_page_config(
    page_title="NFL Prop Evaluator",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# High-Contrast Powder Blue UI Styling
import theme

theme.apply(st)          # clean rust + cobalt look (theme.py; same colors in .streamlit/config.toml)

AUTO_OPP = "Auto (next game)"
K_PATH = "matchup_k.json"


def _secret(name: str) -> str:
    """Read a secret from Streamlit secrets, falling back to environment variables."""
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return os.environ.get(name, "").strip()


def _to_american(x: float) -> int:
    """Coerce a price to American odds (decimal odds such as 1.91 are converted instead of truncated to 1 or 2)."""
    x = float(x)
    if abs(x) >= 100:
        return int(round(x))
    if x > 1.0:
        return int(round((x - 1.0) * 100.0)) if x >= 2.0 else int(round(-100.0 / (x - 1.0)))
    return -110


def load_k_file() -> Optional[Dict[str, float]]:
    """Saved calibrated matchup weights (best effort; ephemeral on Streamlit Cloud)."""
    try:
        if os.path.exists(K_PATH):
            with open(K_PATH) as fh:
                return json.load(fh)
    except Exception:
        pass
    return None


def save_k_file(k: Optional[Dict[str, float]]) -> None:
    """Persist (or clear) the calibrated weights."""
    try:
        if k is None:
            if os.path.exists(K_PATH):
                os.remove(K_PATH)
        else:
            with open(K_PATH, "w") as fh:
                json.dump(k, fh)
    except Exception:
        pass


def sync_populate_to_widgets(stat_category: str, player: str, line: float, over: float, under: float) -> None:
    """Directly update form widget state keys so inputs immediately reflect populated data."""
    ss = st.session_state
    ss["input_player"], ss["input_stat"], ss["input_line"] = player, stat_category, float(line)
    ss["input_over"], ss["input_under"] = _to_american(over), _to_american(under)
    ss["input_opp"] = AUTO_OPP
    ss["pending_eval"] = True


def _adj_cfg() -> Dict[str, Any]:
    """Injury settings from the 🩺 expander (shared by Evaluate and the board scan)."""
    ss = st.session_state
    split = lambda key: [x.strip() for x in str(ss[key]).split(",") if x.strip()]
    return {"injuries": ss["adj_inj"], "absorb_scale": float(ss["adj_absorb"]),
            "manual_out": split("adj_out"), "manual_q": split("adj_q"), "manual_in": split("adj_in"),
            "vegas": bool(ss.get("adj_vegas", True)), "vegas_k": ss.get("vegas_k"),
            "per_stat_prior": bool(ss.get("adj_per_stat", True)), "n0_by_stat": ss.get("n0_by_stat"),
            "role_auto": bool(ss.get("adj_role_auto", True)), "role_changed": split("adj_role") if "adj_role" in ss else []}


SNAP_NAME, VEGAS_K_NAME = "nfl_snapshots.csv", "nfl_vegas_k.json"
PRIOR_W_NAME = "nfl_prior_weights.json"


def load_prior_weights() -> Optional[Dict[str, float]]:
    """Per-stat last-season weights applied from the calibration (saved to the Gist, so they survive restarts)."""
    try:
        text = cloud_store.load_text(PRIOR_W_NAME, PRIOR_W_NAME)
        data = json.loads(text) if text and text.strip() else None
        return {str(k): float(v) for k, v in data.items()} if isinstance(data, dict) and data else None
    except Exception:
        return None


def save_prior_weights(w: Optional[Dict[str, float]]) -> None:
    """Persist (or clear) the per-stat last-season weights."""
    cloud_store.save_text(PRIOR_W_NAME, json.dumps(w or {}), PRIOR_W_NAME, True)


def _read_csv_text(text: Optional[str]) -> pd.DataFrame:
    """CSV text -> all-string frame (empty frame for no text)."""
    return pd.read_csv(io.StringIO(text), dtype=str) if text and text.strip() else pd.DataFrame()


def load_snapshots() -> pd.DataFrame:
    """Snapshots from permanent storage if configured, else the local file."""
    try:
        return snaps_mod.normalize(_read_csv_text(cloud_store.load_text(SNAP_NAME, snaps_mod.SNAP_PATH)))
    except Exception:
        return snaps_mod.load()


def save_snapshots(df: pd.DataFrame, force: bool = True) -> pd.DataFrame:
    """Save snapshots; if permanent storage hands back a saved copy we never loaded, merge it in and save again."""
    recovered = cloud_store.save_text(SNAP_NAME, df.to_csv(index=False), snaps_mod.SNAP_PATH, force)
    if recovered:
        try:
            df = snaps_mod.upsert(snaps_mod.normalize(_read_csv_text(recovered)), df.to_dict("records"))
            cloud_store.save_text(SNAP_NAME, df.to_csv(index=False), snaps_mod.SNAP_PATH, True)
        except Exception:
            pass
    return df


def load_bet_log() -> pd.DataFrame:
    """Bet log from permanent storage if configured, else the local file."""
    try:
        return bl.normalize_log(_read_csv_text(cloud_store.load_text(bl.LOG_NAME, bl.LOG_NAME)))
    except Exception:
        return bl.normalize_log(pd.DataFrame())


def save_bet_log(df: pd.DataFrame) -> pd.DataFrame:
    """Save the bet log (merging in a saved copy that was never loaded, if there is one)."""
    recovered = cloud_store.save_text(bl.LOG_NAME, df.to_csv(index=False), bl.LOG_NAME, True)
    if recovered:
        try:
            df = bl.merge_logs(_read_csv_text(recovered), df)
            cloud_store.save_text(bl.LOG_NAME, df.to_csv(index=False), bl.LOG_NAME, True)
        except Exception:
            pass
    return df


def load_vegas_k() -> Optional[Dict[str, float]]:
    """Backtested Vegas weights, if any were applied."""
    try:
        text = cloud_store.load_text(VEGAS_K_NAME, VEGAS_K_NAME)
        data = json.loads(text) if text and text.strip() else None
        return {str(k): float(v) for k, v in data.items()} if isinstance(data, dict) and data else None
    except Exception:
        return None


def save_vegas_k(k: Optional[Dict[str, float]]) -> None:
    """Persist (or clear) the Vegas weights."""
    cloud_store.save_text(VEGAS_K_NAME, json.dumps(k or {}), VEGAS_K_NAME, True)


def _now_et_text() -> str:
    """Current Eastern time as 'YYYY-MM-DD HH:MM' (UTC fallback if zoneinfo is unavailable)."""
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")


def remember_links(summary: pd.DataFrame, stat_label: str) -> None:
    """Keep each board row's DraftKings links so an evaluation of that prop can save them with its snapshot (read by record_snapshot)."""
    if summary is None or summary.empty or "OverLink" not in summary.columns:
        return
    store = st.session_state.setdefault("bet_links", {})
    for r in summary.itertuples():
        try:
            store[(str(r.Player).strip().lower(), str(stat_label).upper().strip(), round(float(r.Line), 2))] = (str(r.OverLink or ""), str(r.UnderLink or ""))
        except (TypeError, ValueError):
            continue


def links_for(name: str, stat_label: str, line: float) -> Tuple[str, str]:
    """(over link, under link) remembered for this prop, or empty strings."""
    try:
        return st.session_state.get("bet_links", {}).get((str(name).strip().lower(), str(stat_label).upper().strip(), round(float(line), 2)), ("", ""))
    except (TypeError, ValueError):
        return ("", "")


def _record_close(summary: pd.DataFrame, stat: str, game_date: str, commence: str, cached_age: Optional[float]) -> None:
    """Use a freshly pulled DraftKings board as the latest 'close' of matching saved props (see prop_review.py). Never breaks the screen."""
    try:
        from datetime import timedelta
        from zoneinfo import ZoneInfo as _Z
        seen = (datetime.now(_Z("America/New_York")) - timedelta(seconds=float(cached_age or 0))).strftime("%Y-%m-%d %H:%M")
        new, n = prop_review.record_close(_fav_snaps(), summary, stat, str(game_date), str(commence), seen, DATE_COL_CLV)
        if n:
            st.session_state["snapshots"] = save_snapshots(new, force=False)
    except Exception:
        pass


def _blend_info() -> Dict[str, Any]:
    """Market-blend weight fitted from the graded snapshots (see prop_review.py)."""
    try:
        return prop_review.fit_blend(_fav_snaps())
    except Exception:
        return prop_review.fit_blend(None)      # never let the blend break the screen: fall back to the starting assumption


def _fav_save(df: pd.DataFrame) -> pd.DataFrame:
    """Save snapshots after a star change (used by the favorite controls)."""
    return save_snapshots(df, force=True)


def _fav_snaps() -> pd.DataFrame:
    """The saved snapshots (loaded on first use) that favorites live in."""
    ss = st.session_state
    if "snapshots" not in ss:
        ss["snapshots"] = load_snapshots()
    return ss["snapshots"]


def pin_assessment(res: Dict[str, Any], stat_category: str, line: float, over: float, under: float) -> Dict[str, Any]:
    """Pinnacle cross-check for the side the app shows ({} when no Pinnacle board was fetched for this stat, or for Yes-only markets)."""
    ss = st.session_state
    if str(ss.get("pin_stat", "")).upper() != str(stat_category).upper() or "ANYTIME" in str(stat_category).upper():
        return {}
    side = (res.get("six_point") or {}).get("best") or res.get("best_side") or "Over"
    return pin_check.for_player(ss.get("pin_summary"), str(res.get("player_name", "")), float(line), float(over), float(under), str(side), stat=stat_category)


def cons_assessment(res: Dict[str, Any], stat_category: str, line: float, over: float, under: float) -> Dict[str, Any]:
    """Consensus fair price (Pinnacle + up to 8 other books) for the side the app shows ({} when no books were fetched for this stat)."""
    ss = st.session_state
    if str(ss.get("pin_stat", "")).upper() != str(stat_category).upper() or "ANYTIME" in str(stat_category).upper():
        return {}
    side = (res.get("six_point") or {}).get("best") or res.get("best_side") or "Over"
    return consensus.for_player(ss.get("cons_summary"), str(res.get("player_name", "")), float(line), float(over), float(under), str(side),
                                stat=stat_category)


def refresh_prop() -> None:
    """Button callback: pull this prop's current DraftKings + Pinnacle price (one market, about 1 credit) and re-evaluate on it."""
    ss = st.session_state
    ctx, res = ss.get("last_ctx") or {}, ss.get("last_res") or {}
    stat, player = str(ctx.get("stat", "")), str(res.get("player_name", ""))
    m = res.get("matchup") or {}
    api_key = _secret("ODDS_API_KEY")
    try:
        if not api_key:
            raise RuntimeError("the Odds API key is missing")
        events, remaining = list_events("NFL", api_key)          # the game list costs no credits
        odds_credits.record(remaining)
        day = str(m.get("gameday") or "")[:10] or None
        ev = live_refresh.find_event(events, [res.get("team"), m.get("opponent")], day)
        if ev is None:
            raise RuntimeError("couldn't find this player's game in the Odds API list")

        def fresh() -> Any:
            board_, remaining_ = fetch_prop_board("NFL", ev["id"], stat, consensus.CONSENSUS_BOOKS, api_key)
            odds_credits.record(remaining_)
            return board_, remaining_

        (board, _), _ = odds_credits.fetch_cached(("NFL", ev["id"], stat, True), fresh, lambda v: not v[0].empty, refresh=True)
        dk, pin_board = pin_check.split(board, "Bookmaker")
        ss["pin_summary"], ss["pin_stat"] = (summarize_board(pin_board) if not pin_board.empty else pd.DataFrame()), stat
        ss["cons_summary"] = consensus.summarize(board, "Bookmaker", "Side", "Odds")
        row = live_refresh.find_row(summarize_board(dk) if not dk.empty else pd.DataFrame(), player)
        if row is None:
            ss["refresh_msg"] = ("warning", f"DraftKings no longer lists {player} {stat}: the prop may be pulled or locked.")
            return
        moved = live_refresh.movement(ctx, row)
        if ev["started"]:                         # live price: show it, but don't re-evaluate (or overwrite the pregame snapshot)
            ss["refresh_msg"] = ("warning", f"⚠️ The game has started, so this is a LIVE price: {moved}. Not re-evaluated: the model and "
                                            "the verdict are built for pregame bets, and your pregame snapshot is kept for grading.")
            return
        _queue_open(player, stat, row["Line"], row["Over"], row["Under"], m.get("opponent"))
        ss["refresh_msg"] = ("success", f"🔄 Fresh DraftKings price: {moved}. Re-evaluated below.")
    except OddsApiError as e:
        ss["refresh_msg"] = ("error", f"Couldn't refresh: {odds_credits.friendly_error(e)}")
    except Exception as e:
        ss["refresh_msg"] = ("error", f"Couldn't refresh: {str(e)[:160]}")


def render_refresh() -> None:
    """The refresh button and the result of the last refresh."""
    msg = st.session_state.pop("refresh_msg", None)
    if msg:
        getattr(st, msg[0])(msg[1])
    st.button("🔄 Refresh this prop's line (about 1 credit)", key="refresh_prop", on_click=refresh_prop,
              help="Pulls DraftKings' and Pinnacle's current price for just this prop and re-runs the evaluation and the verdict.")


def render_verdict(res: Dict[str, Any], stat: str, line: float, over: float, under: float) -> None:
    """The plain BET / STRONG BET / FADE / PASS box at the top of an evaluation (rule and evidence in verdict.py)."""
    if live_now(res):
        st.warning("⏸️ **Game in progress: no verdict.** This line is live, and the model and verdicts are built for pregame bets. "
                   "This evaluation wasn't saved as a snapshot, so your pregame prediction stays the one that gets graded.")
        return
    side = (res.get("six_point") or {}).get("best") or res.get("best_side") or "Over"
    a = pin_assessment(res, stat, line, over, under) or {}
    try:
        ev = (prop_review.blend_sides(res, float(_blend_info()["w"])).get(side) or {}).get("ev_blend")
    except Exception:
        ev = None
    s = (res.get("sides") or {}).get(side) or {}
    try:
        edge = float(s.get("p_model")) - float(s.get("p_market"))
    except (TypeError, ValueError):
        edge = None
    verdict.render(st, verdict.verdict(side, over if side in ("Over", "Yes") else under, a.get("FLAG"), a.get("GAP_PP"), ev, stat,
                                       model_edge=edge))
    render_v2(res, stat, line, over, under)


def render_v2(res: Dict[str, Any], stat: str, line: float, over: float, under: float) -> None:
    """🧪 v2 gates for this prop (tracking line under the verdict; skipped if v2_verdict.py isn't uploaded)."""
    try:
        import v2_verdict
        c = cons_assessment(res, stat, line, over, under) or {}
        inp = v2_verdict.inputs_from_result(res)
        r = v2_verdict.one(float(line), float(over), float(under), c.get("CONS_P_OVER"), c.get("CONS_N"), stat, inp["V2_MED"], inp["V2_FLAGS"])
        v2_verdict.render(st, r, inp["V2_MED"], float(line))
    except Exception:
        pass


def render_pin_panel(res: Dict[str, Any], stat_category: str, line: float) -> None:
    """One line under the Evaluate button: does Pinnacle agree with the side shown?"""
    ctx = st.session_state.get("last_ctx") or {}
    a = pin_assessment(res, stat_category, line, ctx.get("over", -110), ctx.get("under", -110))
    if not a:
        return
    side = (res.get("six_point") or {}).get("best") or res.get("best_side") or ""
    {"Agrees": st.success, "Disagrees": st.warning}.get(a["FLAG"], st.info)(f"**Pinnacle cross-check ({side}): {a['FLAG']}.** {a['TEXT']}")
    c = cons_assessment(res, stat_category, line, ctx.get("over", -110), ctx.get("under", -110))
    if c and c.get("CONS_N"):
        gap = "" if c.get("CONS_GAP") is None else f", {c['CONS_GAP']:+.1f} pts vs DraftKings"
        ev = "" if c.get("CONS_EV") is None else f"; worth {c['CONS_EV']:+.1f}% at DraftKings' price if the market is right"
        st.caption(f"📊 Market consensus ({side}): **{c['FLAG']}**, {c['CONS_P_SIDE']:.1f}% from {c['CONS_N']} book(s){gap}{ev}. "
                   f"Books: {c['CONS_BOOKS']}. Tracking only: it doesn't change the verdict yet.")


def live_now(res: Mapping[str, Any]) -> bool:
    """True when this player's game is the loaded board game and it has already kicked off (its lines are live)."""
    ss = st.session_state
    tok = live_refresh.team_token(res.get("team"))
    label = str(ss.get("board_game_label", "")).lower()
    kick = pd.to_datetime(ss.get("board_commence") or None, utc=True, errors="coerce")
    return bool(tok and tok in label and pd.notna(kick) and kick <= pd.Timestamp.now(tz="UTC"))


def record_snapshot(res: Dict[str, Any], stat_category: str, line: float, over: float, under: float, game_label: str,
                    snap_source: str) -> None:
    """Save what the model believed for this prop (projection, probabilities, six-point) so it can be graded later.

    Never raises: a snapshot problem must not break an evaluation. If nfl_snapshots.py isn't uploaded yet it is skipped
    and main() shows a warning.
    """
    ss = st.session_state
    if live_now(res):                       # a live evaluation must not replace (or pose as) the pregame prediction
        return
    try:
        import nfl_snapshots as sn
    except ImportError:
        ss["snap_missing"] = True
        return
    try:
        if "snapshots" not in ss:
            ss["snapshots"] = load_snapshots()
        row = sn.make_row(res, stat_category, float(line), float(over), float(under), snap_source, _now_et_text(),
                          int(default_season()), (label_gameday(game_label) if game_label else "") or "",
                          links_for(res.get("player_name", ""), stat_category, line), pin_assessment(res, stat_category, line, over, under),
                          cons=cons_assessment(res, stat_category, line, over, under))
        ss["snapshots"] = save_snapshots(sn.upsert(ss["snapshots"], [row]), force=snap_source != "scan")
    except Exception:
        pass


def run_evaluation(name: str, stat_category: str, line: float, over: float, under: float, source: str,
                   opponent: Optional[str], game_label: str = "", strict: bool = False,
                   snap_source: str = "evaluate") -> Dict[str, Any]:
    """Run one evaluation and save it as a prediction snapshot (see record_snapshot). `source` is the projection model."""
    res = _run_evaluation(name, stat_category, line, over, under, source, opponent, game_label, strict)
    if "error" not in res:
        record_snapshot(res, stat_category, line, over, under, game_label, snap_source)
    return res


def _run_evaluation(name: str, stat_category: str, line: float, over: float, under: float, source: str,
                    opponent: Optional[str], game_label: str = "", strict: bool = False) -> Dict[str, Any]:
    """One evaluation, six-point score included (the engine does both, so Evaluate and the board scan always agree).

    With a game selected in Step 2 the six-point spread/weather lookup is pinned to that game's date. If AUTO picks an
    opponent who isn't in the selected game (e.g. on game day the schedule has already moved on), the player is
    re-evaluated against the other team in that game.
    """
    ss = st.session_state
    gameday = label_gameday(game_label) if game_label else None

    def run(opp: Optional[str]) -> Dict[str, Any]:
        return evaluate_prop(player_name=name, stat_category=stat_category, line=float(line), over_odds=float(over),
                             under_odds=float(under), projection_source=source, season=default_season(), opponent=opp,
                             matchup_k=ss.get("matchup_k"), adj_cfg=_adj_cfg(), gameday=gameday)

    res = run(opponent)
    if game_label and opponent == "AUTO" and "error" not in res:
        if not game_matches(game_label, res.get("team"), (res.get("matchup") or {}).get("opponent")):
            opp = opponent_from_label(game_label, res.get("team"))
            if opp is None:
                if strict:      # board scan: the player must belong to the selected game
                    return {"error": f"{res.get('team')} isn't in this game"}
                return res      # manual Evaluate of someone from another game: keep the normal result
            res = run(opp)
    return res


def _bp_tag(rows: pd.DataFrame) -> None:
    """Save the Best Picks list just scanned (rank, side, ✓) on the props' snapshots, so Daily results can grade it."""
    import favorites as fv
    st.session_state["snapshots"] = _fav_save(fv.tag_best_picks(_fav_snaps(), rows))


def _bp_track(rows: pd.DataFrame) -> None:
    """STRONG tracker: record every scanned prop's verdict on its snapshots (saved by the Best Picks tag that runs right after)."""
    import strong_track
    snaps = strong_track.update(_fav_snaps(), rows, _now_et_text())
    try:
        snaps = injury_watch.tag(snaps, rows)          # 🚑 baseline / newly-out teammates, graded later in Daily results
    except Exception:
        pass
    st.session_state["snapshots"] = snaps


def _bp_track_labels(rows: pd.DataFrame) -> pd.Series:
    """TRACK text for Best Picks rows ('⭐ since 7:05 AM · 3/3 scans')."""
    import strong_track
    return strong_track.labels(_fav_snaps(), rows)


def _bp_star(rows: pd.DataFrame) -> int:
    """Favorite the given Best Picks rows (they were saved as snapshots by the scan); returns how many were starred."""
    import favorites as fv
    new, n = fv.star_many(_fav_snaps(), rows)
    if n:
        st.session_state["snapshots"] = _fav_save(new)
    return n


BP_DEFAULT_STATS = ["Passing Yards", "Rushing Yards", "Receiving Yards", "Receptions"]
BP_KEEP_KEYS = ("pin_summary", "pin_stat", "board_game_label", "cons_summary")
BP_STATS = [s for s in MARKETS["NFL"] if "ANYTIME" not in s.upper()]        # Yes-only markets have no two-way price to rank


def _bp_games() -> pd.DataFrame:
    """Upcoming NFL games for the Best Picks tab: id, label, day (ET date)."""
    events, remaining = list_events("NFL", _secret("ODDS_API_KEY"))
    odds_credits.record(remaining)
    if events.empty:
        return pd.DataFrame(columns=["id", "label", "day"])
    day = pd.to_datetime(events["commence_time"], utc=True, errors="coerce").dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d").fillna("")
    return events.assign(day=day)


def _bp_fetch_board(game: Any, stat: str) -> pd.DataFrame:
    """One game's DraftKings board for a stat (10-min cache shared with the Evaluate tab); sets the context the evaluation reads."""
    ss = st.session_state
    api_key, ev_id = _secret("ODDS_API_KEY"), str(game["id"])

    def fresh() -> Any:
        board_, remaining_ = fetch_prop_board("NFL", ev_id, stat, consensus.CONSENSUS_BOOKS, api_key)
        odds_credits.record(remaining_)
        return board_, remaining_

    try:
        (board, _), age = odds_credits.fetch_cached(("NFL", ev_id, stat, True), fresh, lambda v: not v[0].empty)
    except OddsApiError as exc:
        raise RuntimeError(odds_credits.friendly_error(exc))
    dk, pin_board = pin_check.split(board, "Bookmaker")
    ss["pin_summary"], ss["pin_stat"] = (summarize_board(pin_board) if not pin_board.empty else pd.DataFrame()), stat
    ss["cons_summary"] = consensus.summarize(board, "Bookmaker", "Side", "Odds")
    ss["board_game_label"] = str(game["label"])
    ss["board_commence"] = str(game.get("commence_time", ""))
    summary = summarize_board(dk) if not dk.empty else pd.DataFrame()
    remember_links(summary, stat)
    if not summary.empty:
        _record_close(summary, stat, str(game.get("day", "")), str(game.get("commence_time", "")), age)
    return summary


def _bp_injury_fields(name: str, res: Mapping[str, Any]) -> Dict[str, Any]:
    """🚑 injury watch fields for a Best Picks row: teammates newly out since this game day's first scan (baseline kept on the snapshots)."""
    ss = st.session_state
    day = str((res.get("matchup") or {}).get("gameday") or "")[:10] or _now_et_text()[:10]
    mem = ss.setdefault("inj_seen", {})
    seeded = ss.setdefault("inj_seeded", set())
    if day not in seeded:
        injury_watch.seed(mem, _fav_snaps(), day)
        seeded.add(day)
    try:
        return injury_watch.row_fields(mem, day, name, res)
    except Exception:
        return {}


def _bp_evaluate(game: Any, stat: str, name: str, line: float, over: float, under: float) -> Optional[Dict[str, Any]]:
    """Evaluate one prop in its game (same path as the board scan) and return its Best Picks row."""
    ss = st.session_state
    label = str(game["label"])
    res = run_evaluation(name, stat, line, over, under, ss.get("input_source", SOURCES[0]), "AUTO", label, strict=True, snap_source="scan")
    if "error" in res:
        return None
    m = res.get("matchup") or {}
    row = best_picks.make_row(res, stat, line, label.split(" (")[0], m.get("pos") or position_of(name) or "", m.get("opponent"), m.get("rank"), m.get("n_teams"))
    if row:
        a = pin_check.for_player(ss.get("pin_summary"), name, line, over, under, row["SIDE"], stat=stat)
        row.update(PIN=a["FLAG"], PIN_GAP=a.get("GAP_PP"), PIN_LINE=a.get("PIN_LINE"), PIN_EV=a.get("PIN_EV"))
        c = consensus.for_player(ss.get("cons_summary"), name, line, over, under, row["SIDE"], stat=stat)
        row.update(CONS=c["FLAG"], CONS_GAP=c.get("CONS_GAP"), CONS_EV=c.get("CONS_EV"), CONS_N=c.get("CONS_N"), CONS_P_OVER=c.get("CONS_P_OVER"))
        row.update(_bp_injury_fields(name, res))
    return row


def _queue_open(player: str, stat: str, line: Any, over: Any, under: Any, opponent: Optional[str] = None) -> str:
    """Queue a prop for the Evaluate form (applied at the top of the next run, before the form is drawn) and say what was loaded."""
    nums = pd.to_numeric(pd.Series([line, over, under]), errors="coerce")
    if nums.isna().any():
        raise RuntimeError("that row has no line or prices saved.")
    label = next((s for s in stat_options() if s.upper() == str(stat).strip().upper()), None)
    if label is None:
        raise RuntimeError(f"'{stat}' isn't one of the Evaluate tab's stats.")
    opp = str(opponent).strip().upper() if opponent else ""
    st.session_state["open_request"] = {"player": str(player), "stat": label, "line": float(nums[0]), "over": float(nums[1]),
                                        "under": float(nums[2]), "opponent": opp if opp in NFL_TEAMS else None}
    return f"Loaded {player} {label} {float(nums[0]):g} into the ⚡ Evaluate tab."


def _apply_open_request() -> None:
    """Move a queued prop into the Evaluate form widgets (before they are drawn) and evaluate it this run."""
    ss = st.session_state
    req = ss.pop("open_request", None)
    if not req:
        return
    sync_populate_to_widgets(req["stat"], req["player"], req["line"], req["over"], req["under"])
    if req["opponent"]:
        ss["input_opp"] = req["opponent"]


def _open_snapshot_row(row: Mapping[str, Any]) -> str:
    """Click handler for saved-prediction rows (Snapshots and Parlay tabs): the saved line, prices and opponent."""
    return _queue_open(row["PLAYER"], row["STAT"], row["LINE"], row["OVER_ODDS"], row["UNDER_ODDS"], row.get("OPPONENT"))


def _open_board_row(row: Mapping[str, Any]) -> str:
    """Click handler for the Step 3 board: that player's DraftKings line and prices; the opponent comes from the selected game."""
    ss = st.session_state
    return _queue_open(row["Player"], ss.get("board_stat") or ss.get("input_stat"), row["Line"], row["Over"], row["Under"])


def _bp_board_row(row: Mapping[str, Any]) -> Tuple[Any, pd.Series]:
    """(game, current DraftKings board row) for a Best Picks row; raises with a plain reason if either is gone."""
    games = st.session_state.get("bp_games")
    hit = games[games["id"].astype(str) == str(row.get("EVENT_ID", ""))] if games is not None and "id" in games else pd.DataFrame()
    if hit.empty:
        raise RuntimeError("that game is no longer in the game list. Press Load and Refresh now.")
    game = hit.iloc[0]
    summary = _bp_fetch_board(game, str(row["STAT"]))          # the board pulled by the scan (free if under 10 minutes old); sets the game context
    m = summary[summary["Player"].map(pin_check.norm) == pin_check.norm(row["PLAYER"])] if not summary.empty else summary
    if m.empty:
        raise RuntimeError(f"{row['PLAYER']} is no longer on DraftKings' {row['STAT']} board.")
    return game, m.iloc[0]


def _bp_open_note(row: Mapping[str, Any], r: pd.Series) -> str:
    moved = abs(float(r["Line"]) - float(row["LINE"])) > 1e-9
    return (f"Loaded {row['PLAYER']} {row['STAT']} {float(r['Line']):g} into the ⚡ Evaluate tab"
            + (f" (the line has moved from {float(row['LINE']):g})" if moved else "") + ". Open that tab to see the full evaluation.")


def _bp_open(row: Mapping[str, Any]) -> str:
    """Load a clicked Best Picks row into the Evaluate form (current line and prices); it is evaluated when that tab renders."""
    _game, r = _bp_board_row(row)
    sync_populate_to_widgets(str(row["STAT"]), str(row["PLAYER"]), float(r["Line"]), float(r["Over"]), float(r["Under"]))
    return _bp_open_note(row, r)


def _call_supported(fn: Any, what: str, **kwargs: Any) -> Any:
    """Call `fn` with only the keyword options it accepts. If an older copy of a helper file is in the repo, the app keeps working
    and says which file to re-upload instead of crashing."""
    import inspect
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return fn(**kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(**kwargs)
    dropped = sorted(k for k in kwargs if k not in params)
    if dropped:
        st.warning(f"{what} in your GitHub repo is an older version than app.py, so these features are off: {', '.join(dropped)}. "
                   f"Upload the new {what} and reboot.")
    return fn(**{k: v for k, v in kwargs.items() if k in params})


def render_best_picks() -> None:
    """🏆 Best Picks tab."""
    if not _secret("ODDS_API_KEY"):
        st.warning("Please configure `ODDS_API_KEY` in Streamlit Secrets.")
        return
    try:
        from nfl_adjust import load_injuries as _nfl_injuries
        if injury_watch.refresh_cache(st.session_state, _nfl_injuries()[0]):
            st.caption("🚑 The injury report changed since the last scan: every prop will be re-evaluated on the next scan.")
    except Exception:
        pass
    _call_supported(best_picks.render, "best_picks.py", st=st, stats=BP_STATS, default_stats=BP_DEFAULT_STATS, list_games=_bp_games, fetch_board=_bp_fetch_board,
                      evaluate=_bp_evaluate, keep_keys=BP_KEEP_KEYS, after_scan=cloud_store.flush, star=_bp_star,
                      credits_note=lambda: odds_credits.credits_status()[0] or "", blend_info=_blend_info, open_pick=_bp_open, tag=_bp_tag,
                      track=_bp_track, track_labels=_bp_track_labels)


def scan_board(summary: pd.DataFrame, stat_category: str, game_label: str, progress: Any = None) -> Dict[str, Any]:
    """Evaluate every player on the odds board; map each to his six-point result or to the reason he wasn't scored."""
    ss = st.session_state
    out: Dict[str, Any] = {}
    n = len(summary)
    for k, (_, r) in enumerate(summary.iterrows()):
        name = str(r["Player"])
        if r[["Line", "Over", "Under"]].isna().any():
            out[name] = "incomplete odds"
            continue
        if progress is not None:
            progress.progress(k / max(n, 1), text=f"Scanning {with_pos(name)} ({k + 1}/{n})")
        try:
            res = run_evaluation(name, stat_category, r["Line"], r["Over"], r["Under"],
                                 ss.get("input_source", SOURCES[0]), "AUTO", game_label, strict=True, snap_source="scan")
            if "error" in res:
                out[name] = str(res["error"])[:70]
            elif res.get("six_point"):
                out[name] = res["six_point"]
            else:
                out[name] = f"not scored: {res.get('six_point_error', 'no data')}"[:70]
        except Exception as e:
            out[name] = f"error: {str(e)[:60]}"
    if progress is not None:
        progress.progress(1.0, text="Scan complete")
    cloud_store.flush()                      # the scan saved many snapshots in a row: send the last ones now
    return out


def render_live_panel() -> None:
    """Odds API loader (unchanged flow): games -> board -> populate the form."""
    ss = st.session_state
    api_key = _secret("ODDS_API_KEY")
    with st.expander("📡 Fetch Live DraftKings Lines (The Odds API)", expanded=True):
        if not api_key:
            st.warning("Please configure `ODDS_API_KEY` in Streamlit Secrets.")
            return
        live_stat = st.selectbox("Select Prop Market", list(MARKETS["NFL"].keys()), key="live_stat")
        if st.button("Step 1: Load Upcoming Games", key="load_games"):
            try:
                events, remaining = list_events("NFL", api_key)
                odds_credits.record(remaining)
                ss["events"] = events
            except OddsApiError as exc:
                st.error(odds_credits.friendly_error(exc))
        events = ss.get("events")
        if events is not None and not events.empty:
            game_idx = st.selectbox("Step 2: Select Game", range(len(events)), format_func=lambda i: str(events.loc[i, "label"]), key="live_game")
            refresh = st.checkbox("Refresh odds (costs credits; otherwise a board fetched in the last 10 min is reused for free)",
                                  key="refresh_odds")
            use_pin = st.checkbox("Also pull Pinnacle to cross-check DraftKings (one request for both books; shown as information only)", value=True, key="use_pin")
            if st.button(f"Step 3: Fetch {live_stat} Odds", key="fetch_board"):
                ev_id = str(events.loc[game_idx, "id"])

                def fresh() -> Any:
                    board_, remaining_ = fetch_prop_board("NFL", ev_id, live_stat, consensus.CONSENSUS_BOOKS if use_pin else ("draftkings",), api_key)
                    odds_credits.record(remaining_)
                    return board_, remaining_

                try:
                    (board, _), cached_age = odds_credits.fetch_cached(("NFL", ev_id, live_stat, bool(use_pin)), fresh, lambda v: not v[0].empty, refresh)
                    st.caption(odds_credits.cache_note(cached_age))
                    ss["cons_summary"] = consensus.summarize(board, "Bookmaker", "Side", "Odds") if use_pin else pd.DataFrame()
                    board, pin_board = pin_check.split(board, "Bookmaker")
                    ss["pin_summary"] = summarize_board(pin_board) if use_pin and not pin_board.empty else pd.DataFrame()
                    ss["pin_stat"] = live_stat if use_pin else ""
                    ss["board"], ss["board_scan"], ss["board_token"] = board, None, uuid.uuid4().hex
                    _commence = str(events.loc[game_idx].get("commence_time", ""))
                    _record_close(summarize_board(board), live_stat, label_gameday(str(events.loc[game_idx, "label"])) or "", _commence, cached_age)
                    ss["board_game_label"] = str(events.loc[game_idx, "label"])
                    ss["board_commence"] = _commence
                    ss["board_stat"] = live_stat
                except OddsApiError as exc:
                    st.error(odds_credits.friendly_error(exc))
        _credit_text, _credit_level = odds_credits.credits_status()
        if _credit_level in ("low", "out"):
            st.warning(_credit_text)
        elif _credit_text:
            st.caption(_credit_text)
        board = ss.get("board")
        if board is not None and not board.empty:
            summary = summarize_board(board)
            remember_links(summary, ss.get("board_stat", live_stat))
            summary = summary.drop(columns=["OverLink", "UnderLink"], errors="ignore")      # links are used by Place Bet and the parlay slip, not shown here
            shown = summary
            scan = ss.get("board_scan")
            if scan is not None and scan["token"] == ss.get("board_token"):
                shown = add_six_point_column(summary, scan["six"])
            _why = positions_problem()
            if _why:
                st.warning(f"Player positions couldn't be loaded: {_why}. Reload the page to retry.")
            shown_pos = shown.copy()
            shown_pos.insert(1, "Pos", shown_pos["Player"].map(lambda n: position_of(n) or "—"))
            if ss.get("pin_stat") and "ANYTIME" not in str(ss.get("pin_stat")).upper():
                shown_pos = pin_check.table(shown_pos, ss.get("pin_summary"), ss.get("pin_stat"))
                st.caption("Pin columns: Pinnacle's line, its no-vig Over %, and what a DraftKings Over / Under is worth if Pinnacle's price is right (same line only; — = Pinnacle has no price).")
            shared_ui.clickable_table(st, style_tags(shown_pos) if "Six-Point" in shown_pos else shown_pos,
                                      shown_pos[["Player", "Line", "Over", "Under"]].reset_index(drop=True), _open_board_row, "board_table",
                                      "👆 Click a row (the box at its left edge) to evaluate that player below.", use_container_width=True)
            shared_ui.render_favorites(st, _fav_snaps(), _fav_save, stat=ss.get("board_stat") or live_stat,
                                       title=f"⭐ Favorite {ss.get('board_stat') or live_stat} props (scan the board first to list every player)")
            st.caption(LEGEND)
            if "Six-Point" in shown:
                tags = shown["Six-Point"].astype(str)
                scored = int((~tags.str.startswith("—")).sum())
                st.caption(f"Last scan: {int(tags.str.startswith('🔥').sum())} SHARP · {int(tags.str.startswith('⚡').sum())} LEAN · "
                           f"{scored} of {len(tags)} props scored.")
            if st.button("🔎 Scan board for 5/6 & 6/6 props", key="scan_board_btn"):
                bar = st.progress(0.0, text="Starting scan...")
                ss["board_scan"] = {"token": ss.get("board_token"), "six": scan_board(summary, live_stat, ss.get("board_game_label", ""), bar)}
                st.rerun()
            player_pick = st.selectbox("Step 4: Choose Player to Evaluate", shown["Player"].tolist(), key="pick_player", format_func=with_pos)
            offers = player_offers(board, player_pick)
            if not offers.empty:
                row = offers.iloc[0]
                if st.button(f"⚡ Populate {with_pos(player_pick)} ({row['Line']} | Over {row['Over']} / Under {row['Under']})", key="populate_btn"):
                    sync_populate_to_widgets(live_stat, player_pick, row["Line"], row["Over"], row["Under"])
                    st.rerun()


@st.cache_data(ttl=21600, show_spinner=False)
def cached_roster(team: str) -> Dict[str, Any]:
    """ESPN team roster (cached 6 hours) for team-aware headshots."""
    return fetch_roster(team)


def _player_photo(res: Dict[str, Any]) -> Optional[str]:
    """Headshot of the evaluated player on HIS team (a name-only search shows the wrong 'Josh Allen')."""
    if not res.get("team"):
        return live_game.headshot_url(res["player_name"])
    try:
        return player_photo(res["player_name"], res["team"], res.get("pos"), cached_roster)
    except Exception:
        return None


def _metric(col: Any, label: str, value: str, tone: str = "neutral") -> None:
    """Render one metric card; tone in {'neutral','good','bad'}."""
    color = {"neutral": "#1D4ED8", "good": "#15803d", "bad": "#b91c1c"}[tone]
    col.markdown(
        f'<div class="metric-box"><div class="metric-label">{label}</div>'
        f'<div class="metric-value" style="color:{color} !important;">{value}</div></div>',
        unsafe_allow_html=True,
    )


def _tone(x: float) -> str:
    """Metric tone from sign."""
    return "good" if x > 0 else "bad"


def render_final_assessment(res: Dict[str, Any]) -> None:
    """Final assessment: six-point criteria for the better-scoring side (6/6 SHARP, 5/6 LEAN). Same result the odds table tags."""
    err = res.get("six_point_error")
    info = assessment_summary(res)
    if info is None:
        if err:
            st.caption(f"⚠️ Six-point assessment unavailable ({err}).")
        return
    best, other = info["best"], info["other"]
    tone = {"SHARP": "good", "LEAN": "neutral", "PASS": "bad"}[best["tier"]]
    st.markdown("### 🏁 Final Assessment: 6-Point Check")
    a, b, c = st.columns([1, 1, 2])
    _metric(a, f"TIER · {best['side'].upper()}", best["tier"], tone)
    _metric(b, f"CRITERIA FOR {best['side'].upper()}", f"{best['score']}/6", tone)
    c.caption(f"**{best['score']}/6 criteria support the {best['side']}** (6/6 = SHARP · 5/6 = LEAN · 4 or fewer = PASS). "
              f"The {other['side']} meets {other['score']}/6 ({other['tier']}). A check that can't be verified counts as failed.")
    if info["side_differs"]:
        st.info(f"The model's highest-EV side is {info['ev_side']}, but {best['side']} meets more of the six criteria.")
    if best["tier"] != "PASS" and info["side_ev_pct"] <= 0:
        st.warning(f"⚠️ {best['side']} meets the criteria but the model's EV at this price is {info['side_ev_pct']:+.1f}%. "
                   "Check the price before betting.")
    for ck in best["checks"]:
        icon = "✅" if ck["passed"] else ("⚪" if not ck["verified"] else "❌")
        st.markdown(f"{icon} **{ck['label']}**: {ck['detail']}")
    st.caption(f"Defensive ranks use what each defense allows this position group (season-long, and its last {RECENT_GAMES} games). "
               f"Spread comes from the ESPN scoreboard (blowout = {BLOWOUT_SPREAD:g}+); weather is the Open-Meteo forecast for kickoff at outdoor stadiums. "
               "Thresholds live at the top of nfl_six_point.py.")


@st.cache_data(ttl=3600, show_spinner=False)
def _name_positions(season: int) -> Dict[str, str]:
    """{normalized player name -> position group (QB/RB/WR/TE/K)} from the nflverse weekly data the app already loads (latest row wins)."""
    w = load_weekly(season, back=1).sort_values(["SEASON", "WEEK"])
    last = w.drop_duplicates("CNAME", keep="last")
    return dict(zip(last["CNAME"], last["POS"]))


def position_of(name: Any) -> Optional[str]:
    """Position group of a player (QB, RB, WR, TE, K), or None when nflverse doesn't list him."""
    try:
        return _name_positions(int(default_season())).get(clean_name(str(name)))
    except Exception:
        return None


def positions_problem() -> str:
    """Why positions can't be shown right now ('' when they load fine). Failures are never cached, so a reload retries."""
    try:
        _name_positions(int(default_season()))
        return ""
    except Exception as e:
        return str(e)


def with_pos(name: Any) -> str:
    """'Patrick Mahomes (QB)' for display; the plain name when the position is unknown."""
    p = position_of(name)
    return f"{name} ({p})" if p else str(name)


def render_matchup(res: Dict[str, Any], stat_category: str) -> None:
    """Real opponent-vs-position panel (replaces the old hash-generated placeholders)."""
    m = res.get("matchup")
    st.markdown("### 🛡️ Opponent vs this stat by position (real nflverse data)")
    if not m:
        st.info("No matchup adjustment applied. Pick an opponent (or use Auto) to see rank vs position.")
        return
    venue = "" if m["home"] is None else ("vs " if m["home"] else "@ ")
    wk = f" · Wk {m['week']}" if m.get("week") else ""
    c = st.columns(5)
    _metric(c[0], "OPPONENT", f"{venue}{m['opponent']}{wk}")
    _metric(c[1], f"RANK VS {m['pos']} (1 = TOUGHEST)", f"#{defense_tags.one(m['rank'], m['n_teams'])} of {m['n_teams']}",
            "good" if m["rank"] <= 10 else "bad" if m["rank"] >= m["n_teams"] - 9 else "neutral")
    _metric(c[2], f"{stat_category.upper()} ALLOWED / GM", f"{m['allowed']:.1f}")
    _metric(c[3], "LEAGUE AVG / INDEX", f"{m['league']:.1f} · {m['index']:.2f}x")
    _metric(c[4], "MATCHUP ADJ", f"x{m['mult']:.3f}", "good" if m["mult"] > 1.0005 else "bad" if m["mult"] < 0.9995 else "neutral")
    src = "backtested" if m["calibrated"] else "default assumption; calibrate in the Matchup Backtest tab"
    notes = [f"Allowed to {m['pos']}s per game, shrunk toward last season ({m['games']} games this season). Weight k = {m['k']:.2f} ({src})."]
    if m.get("rest") is not None and m.get("opp_rest") is not None:
        flag = lambda d: " (short week)" if d <= 6 else " (post-bye)" if d >= 13 else ""
        notes.append(f"Rest days: you {m['rest']}{flag(m['rest'])}, opponent {m['opp_rest']}{flag(m['opp_rest'])}. Informational only; no adjustment.")
    env = res.get("vegas")
    if env:
        src = "backtested weight" if env.get("calibrated") else "default weight; calibrate in the Matchup Backtest tab"
        notes.append(f"💰 {env['note']} (k = {env['k']:.2f}, {src}).")
    shown_side = ((res.get("six_point") or {}).get("best")) or ""
    tag = defense_tags.tag_one(shown_side or "Over", m["rank"], m["n_teams"], stat_category)
    if tag:
        notes.insert(0, f"Matchup tag: {tag if shown_side else tag.lstrip('✅⚠️ ')}" + (f" (for the {shown_side})" if shown_side and tag[:1] in "✅⚠" else "")
                     + ". 🛡️ = top-10 defense, 🎯 = bottom-10; ✅ fits the side, ⚠️ works against it.")
    for n in notes:
        st.caption(n)
    if m.get("by_pos"):
        st.caption(f"{res['player_name']} is a **{m['pos']}**, so the rank above is against {m['pos']}s. The same defense against every position for {stat_category}:")
        bp_ = pd.DataFrame(m["by_pos"])
        if {"rank", "n_teams"} <= set(bp_.columns):
            bp_["rank"] = pd.to_numeric(bp_["n_teams"], errors="coerce") + 1 - pd.to_numeric(bp_["rank"], errors="coerce")
        st.dataframe(bp_.rename(columns={"pos": "POSITION", "rank": "RANK (1 = TOUGHEST)", "n_teams": "OF", "allowed": "ALLOWED / GM",
                                         "index": "INDEX"}).round(2), use_container_width=True, hide_index=True)
    with st.expander(f"All 32 defenses vs {m['pos']} ({stat_category}), 1 = toughest"):
        board = defense_tags.flip_table(m["board"], n=int(m["n_teams"])).rename(columns={"EST": "ALLOWED (SHRUNK)", "CUR": "THIS SEASON"}).round(2)
        st.dataframe(board, use_container_width=True, hide_index=True)


def _scoreboard_body() -> None:
    """Grid of score cards for every NFL game; green = live; star = the evaluated player's game."""
    rows = live_game.scoreboard()
    if not rows:
        st.caption("Live scoreboard unavailable right now.")
        return
    focus = live_game.canon((st.session_state.get("last_res") or {}).get("team", ""))
    notes = _game_notes()
    for i in range(0, len(rows), 4):
        cols = st.columns(4)
        for col, r in zip(cols, rows[i:i + 4]):
            star = "⭐ " if focus in (r["away"], r["home"]) else ""
            live = r["state"] == "in"
            score = f"{r['away']} {r['away_score']} – {r['home_score']} {r['home']}" if r["state"] != "pre" else f"{r['away']} @ {r['home']}"
            _metric(col, f"{star}{'🔴 LIVE · ' if live else ''}{r['detail']}", score, "good" if live else "neutral")
            note = notes.get(f"{r['away']}@{r['home']}")
            if note is not None and note.short:
                col.caption(note.short)
    st.caption("Auto-refreshes every 20 seconds while any game is live. Game notes refresh every 10 minutes.")


def _game_notes() -> Dict[str, "game_news.GameNote"]:
    """ESPN news/injury notes per game ({} on failure so the scoreboard still renders)."""
    try:
        return game_news.game_notes()
    except Exception:
        return {}


def _md_safe(text: str) -> str:
    """Escape characters that break Streamlit markdown links/emphasis."""
    return text.replace("[", "(").replace("]", ")").replace("*", "").replace("_", " ").replace("$", "\\$")


def render_game_notes() -> None:
    """📰 Game Notes: line, script thesis, injury report and key headlines for one chosen game."""
    notes = _game_notes()
    st.markdown("#### 📰 Game Notes")
    if not notes:
        st.caption("Game notes unavailable right now (ESPN didn't answer). Try 🔄 in a minute.")
        if st.button("🔄 Refresh notes", key="gn_refresh_empty"):
            game_news.clear()
            st.rerun()
        return
    keys = list(notes)
    focus = live_game.canon((st.session_state.get("last_res") or {}).get("team", ""))
    start = next((i for i, k in enumerate(keys) if focus and focus in k.split("@")), 0)
    c1, c2 = st.columns([4, 1])
    pick = c1.selectbox(
        "Game", keys, index=start, key="gn_game",
        format_func=lambda k: f"{notes[k].away} @ {notes[k].home} · {notes[k].kickoff_et}",
    )
    if c2.button("🔄 Refresh notes", key="gn_refresh"):
        game_news.clear()
        st.rerun()
    n = notes[pick]
    meta = " · ".join(x for x in (n.kickoff_et, n.weather) if x)
    if meta:
        st.caption(meta)
    st.markdown("**Thesis**")
    st.markdown("\n".join(f"- {_md_safe(t)}" for t in n.thesis) if n.thesis else "- No line or injury news posted yet.")
    st.markdown("**Injury report** (Out / Doubtful / Questionable)")
    cols = st.columns(2)
    for col, team in zip(cols, (n.away, n.home)):
        rows = n.injuries.get(team, [])
        body = "\n".join(f"- {_md_safe(r.label())}" for r in rows) if rows else "- Nothing listed"
        col.markdown(f"**{team}**\n\n{body}")
    st.markdown("**Key news** (coach comments, game plan, starters first)")
    if n.headlines:
        lines = []
        for h in n.headlines:
            tag = f"{h.team}: " if h.team else ""
            title = f"[{_md_safe(h.title)}]({h.url})" if h.url else _md_safe(h.title)
            blurb = f" — {_md_safe(h.blurb)}" if h.blurb else ""
            lines.append(f"- {tag}{title}{blurb}")
        st.markdown("\n".join(lines))
    else:
        st.caption("No recent headlines for this game.")
    st.caption("Source: ESPN (free; uses no Odds API credits). The thesis is rule-based context: "
               "it never changes a verdict, so keep betting the app's side.")


def render_live_scoreboard() -> None:
    """Scoreboard expander; self-refreshing fragment when a game is live (needs Streamlit >= 1.37)."""
    any_live = any(r["state"] == "in" for r in live_game.scoreboard())
    with st.expander("📺 Live NFL Scoreboard", expanded=True):
        if hasattr(st, "fragment"):
            st.fragment(run_every=20 if any_live else None)(_scoreboard_body)()
        else:
            _scoreboard_body()
        render_game_notes()


def render_live_script(res: Dict[str, Any], stat_category: str) -> None:
    """Live score + clock + box score -> game-script-adjusted verdict (pregame: shows status only)."""
    ctx = st.session_state.get("last_ctx", {})
    st.markdown("### 🏈 Live Game Script")
    spec = live_game.spec_for(stat_category)
    if spec is None:
        st.caption("No live game-script model for this stat (combos, INTs and longest-play props are skipped).")
        return
    game = live_game.find_game(res["team"])
    if game is None:
        st.caption(f"No {res['team']} game found on the current ESPN NFL scoreboard.")
        return
    if game.state == "pre":
        st.caption(f"Pregame ({game.detail}). The live adjustment switches on at kickoff.")
        return
    if st.button("🔄 Refresh live score", key="live_refresh"):
        live_game.refresh()
        st.rerun()
    st.markdown(
        f'<div style="text-align:center;font-size:2.4rem;font-weight:800;color:#0f172a;">'
        f'{game.team} {game.team_score} – {game.opp_score} {game.opp}</div>'
        f'<div style="text-align:center;font-weight:700;color:#B4471B;margin-bottom:12px;">🔴 {game.detail}</div>',
        unsafe_allow_html=True,
    )
    spread = st.number_input(
        f"Pregame spread for {game.team} (negative = favorite, 0 = ignore)", value=0.0, step=0.5, key="live_spread",
        help="Removes the script the market already expected, so only the deviation from it moves the projection.",
    )
    auto = live_game.fetch_player_stat(game.event_id, res["player_name"], spec)
    if auto is None:
        st.caption("No box-score entry found yet; assuming 0 so far. Edit below if that is wrong.")
    current = st.number_input(
        f"{stat_category} so far (auto-filled from the box score; edit to override)", value=float(auto or 0.0),
        step=1.0, key=f"live_cur_{res['player_name']}_{stat_category}_{auto}",
    )
    out = live_game.evaluate_live(res["mu"], spec, game, float(spread), float(current), float(ctx["line"]),
                                  float(ctx["over"]), float(ctx["under"]))
    word = "Trailing" if out["lean"] < -0.05 else "Leading" if out["lean"] > 0.05 else "Even"
    flow = "pass-heavy" if out["lean"] < -0.05 else "run-heavy" if out["lean"] > 0.05 else "neutral"
    c = st.columns(6)
    _metric(c[0], f"{game.team} vs {game.opp}", f"{game.team_score}-{game.opp_score} · {game.detail}")
    _metric(c[1], "GAME SCRIPT", f"{word} · {flow}", "good" if out["lean"] > 0.05 else "bad" if out["lean"] < -0.05 else "neutral")
    _metric(c[2], "SO FAR", f"{current:.1f}")
    _metric(c[3], "LIVE FINAL PROJ", f"{out['final_proj']:.1f}", _tone(out["final_proj"] - ctx["line"]))
    _metric(c[4], "LIVE VERDICT" if out["verdict"] == "PLAY" else "LIVE LEAN (PASS)", f"{out['side']} {ctx['line']}", _tone(out["ev_pct"]))
    _metric(c[5], "LIVE EV / EDGE", f"{out['ev_pct']:+.1f}% / {out['edge_pp']:+.1f}pp", _tone(out["ev_pct"]))
    d = st.columns(4)
    _metric(d[0], "P(OVER) / P(UNDER)", f"{out['p_over'] * 100:.1f}% / {out['p_under'] * 100:.1f}%")
    _metric(d[1], "REMAINING PROJ", f"{out['mu_rem']:.1f}")
    _metric(d[2], "PACE MULT (REST OF GAME)", f"x{out['mult']:.3f}", _tone(out["mult"] - 1))
    _metric(d[3], "LIVE KELLY (¼)", f"{out['kelly_pct']:.1f}% BR")
    st.caption(
        f"Game-script sensitivities are default assumptions (beta = {spec.beta:+.2f} on remaining volume). "
        "Compare against a fresh live line: a stale pregame price will overstate the edge."
    )


def render_contextual_reality_check() -> None:
    """Render a pre-flight contextual checklist to manually verify usage, schedule, and line movement."""
    with st.expander("🔍 Step 3: Contextual Reality Check (Pre-Flight Filter)", expanded=False):
        st.markdown(
            "Before locking in your bet, pass the model output through these real-world filters:"
        )
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.checkbox("1. Secure Volume & Usage", value=True, help="Does the player command high snap/touch/shot volume?")
        with col2:
            st.checkbox("2. Clean Schedule Spot", value=True, help="No unmanaged fatigue, rest disadvantages, or blowout risk.")
        with col3:
            st.checkbox("3. Sharp Line Movement", value=True, help="Line movement supports the side or aligns with sharp money.")
            
        st.caption("💡 *Note: High-volume players insulate you from single-game variance, while back-to-backs lean toward Unders due to tired legs.*")


def render_injury_usage(res: Dict[str, Any]) -> None:
    """Injury / opportunity-redistribution panel (teammates out -> target or carry share moves)."""
    inj = res.get("inj")
    if not inj:
        return
    st.markdown("### 🩺 Injuries & Usage")
    grp = inj.get("group")
    share_lbl = {"rec": "TARGET SHARE", "rush": "CARRY SHARE"}.get(grp)
    c = st.columns(4)
    _metric(c[0], share_lbl or "ROLE", f"{inj['share']:.1f}%" if share_lbl and inj.get("share") is not None else "Passing game")
    _metric(c[1], "USAGE ADJ", f"x{inj['mult']:.3f}", "good" if inj["mult"] > 1.0005 else "bad" if inj["mult"] < 0.9995 else "neutral")
    um = float(res.get("usage_mult", inj["mult"])) or 1.0
    _metric(c[2], "PROJ BEFORE USAGE", f"{res['mu'] / um:.2f}")
    _metric(c[3], "PROJ AFTER USAGE", f"{res['mu']:.2f}", "good" if um > 1.0005 else "bad" if um < 0.9995 else "neutral")
    if inj.get("listed"):
        st.caption("🩺 Injury report for " + str(res.get("team", "this team")) + ": " + " · ".join(f"{x['name']} ({x['status']})" for x in inj["listed"]))
    elif inj.get("feed_ok", True):
        st.caption("🩺 The injury feed lists no relevant teammates for this team.")
    if inj["table"]:
        st.dataframe(pd.DataFrame(inj["table"]), use_container_width=True, hide_index=True)
        st.caption("Weight = P(misses) minus the share of his recent games already missed (no double counting; a returning teammate pulls usage back down). "
                   "Absorption rates are assumptions; scale them in the injury settings.")
    else:
        st.caption("No injured or returning teammates move this projection. Add names in the injury settings if the feed is stale.")
    st.caption("The projection, simulation, edge, EV and verdict above already include this usage adjustment.")


def render_tiers(res: Dict[str, Any], stat_category: str) -> None:
    """Player's average vs the softest / toughest defenses for this stat (context only)."""
    t = res.get("tiers")
    if not t:
        return
    st.markdown("### 🎯 Player vs Defense Tiers")
    fmt = lambda x: "n/a" if x["avg"] is None else f"{x['avg']:.1f} ({x['n']} g)"
    c = st.columns(5)
    for col, lab, key in zip(c, ["ALL GAMES", "VS 5 SOFTEST", "VS 10 SOFTEST", "VS 10 TOUGHEST", "VS 5 TOUGHEST"], ["overall", "soft5", "soft10", "tough10", "tough5"]):
        _metric(col, lab, fmt(t[key]))
    st.caption(f"Each defense is ranked per season by what it allowed {res.get('pos', 'this position')}s in {stat_category} (softest = allows the most). Small samples: context, not an adjustment.")


def render_results(res: Dict[str, Any], stat_category: str, line_val: float) -> None:
    """Metric cards, matchup panel, notes, and the game-log chart."""
    photo_col, title_col = st.columns([1, 6])
    photo = _player_photo(res)
    if photo:
        photo_col.image(photo, width=120)
    title_col.markdown(f"## {res['player_name']} ({res['pos']}) | {stat_category}")
    title_col.caption(f"{res['team']} · {res['pos']} · {res['n_current']} games this season, {res['n_prior']} last season")
    c = st.columns(6)
    _metric(c[0], "ADJ PROJ", f"{res['mu']:.2f}")
    _metric(c[1], "EWMA (PRE-MATCHUP)", f"{res['base_proj']:.2f}")
    _metric(c[2], "BEST SIDE (BY EV)", res["best_side"], _tone(res["ev_pct"]))
    _metric(c[3], "FAIR ODDS", f"{res['fair_odds']:+d}")
    _metric(c[4], "EDGE VS DEVIG", f"{res['edge_pp']:+.1f} pp", _tone(res["edge_pp"]))
    _metric(c[5], "EV", f"{res['ev_pct']:+.1f}%", _tone(res["ev_pct"]))
    st.markdown("---")
    render_final_assessment(res)
    try:
        info_ = assessment_summary(res)
        ctx_ = st.session_state.get("last_ctx") or {}
        _call_supported(shared_ui.render_place_bet, "shared_ui.py", st=st, player=res["player_name"], stat=stat_category, line=float(line_val),
                        odds={"Over": ctx_.get("over"), "Under": ctx_.get("under")}, links=links_for(res["player_name"], stat_category, line_val),
                        best_side=info_["best"]["side"] if info_ else "", snaps=_fav_snaps(), save=_fav_save)
    except Exception:
        pass       # the bet buttons are a convenience: never break the result screen
    try:
        shared_ui.render_star_button(st, _fav_snaps(), res["player_name"], stat_category, float(line_val), _fav_save)
    except Exception:
        pass       # the star is a convenience: never break the result screen
    st.markdown("---")
    render_matchup(res, stat_category)
    render_injury_usage(res)
    render_tiers(res, stat_category)
    render_live_script(res, stat_category)
    st.markdown("### 📈 Hit Rate & Sizing")
    h = st.columns(5)
    _metric(h[0], "OVER HIT L5 / L10", f"{res['hit5']}/{res['n5']} · {res['hit10']}/{res['n10']}")
    _metric(h[1], "RAW L10 AVG / MEDIAN", f"{res['raw_avg']:.1f} / {res['median']:.1f}")
    _metric(h[2], "MODEL vs MARKET", f"{res['p_model']:.1f}% / {res['p_market']:.1f}%")
    _metric(h[3], "KELLY SIZING (¼)", f"{res['kelly_pct']:.1f}% BR")
    _metric(h[4], "SIM MEAN", f"{res['mean']:.2f}")
    for w in res["warnings"]:
        st.caption(f"⚠️ {w}")
    render_log_form(res, stat_category, line_val)
    st.markdown("---")
    
    # Contextual Reality Check Card
    render_contextual_reality_check()
    
    st.markdown("### 📊 Game Log Performance")
    st.caption("Last 10 games (faded bars = last season). Dashed blue = line, dotted orange = model projection.")
    gl = pd.DataFrame(res["gamelog_details"])
    if gl.empty:
        return
    gl, def_note = gamelog_defense(gl, res.get("matchup"), float(line_val))
    colors = np.where(gl["stat_value"] > line_val, "#22c55e", np.where(gl["stat_value"] < line_val, "#ef4444", "#94a3b8"))
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=gl["x_label"], y=gl["stat_value"], marker_color=colors, marker_opacity=np.where(gl["season"] == "current", 1.0, 0.5),
        text=[f"{v:.1f}" if v % 1 else f"{int(v)}" for v in gl["stat_value"]],
        textposition="outside", textfont=dict(color="#0f172a", size=12, family="sans-serif"),
    ))
    fig.add_shape(type="line", x0=-0.5, x1=len(gl) - 0.5, y0=line_val, y1=line_val, line=dict(color="#2563eb", width=2, dash="dash"))
    fig.add_shape(type="line", x0=-0.5, x1=len(gl) - 0.5, y0=res["mu"], y1=res["mu"], line=dict(color="#f97316", width=2, dash="dot"))
    fig.update_layout(
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(color="#0f172a"), height=380,
        margin=dict(l=20, r=20, t=30, b=40), showlegend=False,
        xaxis=dict(showgrid=False, tickfont=dict(color="#0f172a")),
        yaxis=dict(showgrid=True, gridcolor="#e2e8f0", tickfont=dict(color="#0f172a")),
    )
    st.plotly_chart(fig, use_container_width=True)
    render_gamelog_defense(gl, def_note, res, float(line_val), stat_category)


def _rank_board(m: Optional[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """The matchup's league table as [{TEAM, RANK}] (internal rank, 1 = softest), or None when no matchup is loaded."""
    b = (m or {}).get("board") if isinstance(m, dict) else None
    if b is None:
        return None
    b = pd.DataFrame(b)
    return b[["TEAM", "RANK"]].to_dict("records") if {"TEAM", "RANK"} <= set(b.columns) and len(b) else None


def gamelog_defense(gl: pd.DataFrame, m: Optional[Dict[str, Any]], line: float) -> Tuple[pd.DataFrame, str]:
    """Adds each past opponent's defensive rank vs this player's position for this stat (1 = toughest, this season's
    shrunk table), its tier and the result vs the line; puts 'D #n' under each bar label. (frame, note: '' when ranked)."""
    board = _rank_board(m)
    if not board or "opp" not in gl.columns:
        return gl.assign(D_RANK=np.nan, TIER=""), "Defensive ranks need an opponent (pick one or use Auto) so the league table loads."
    n = int(m["n_teams"])
    t = defense_tags.ranks_for(gl["opp"], board, n)
    out = gl.assign(D_RANK=t, TIER=defense_tags.tier(t, pd.Series(n, index=gl.index)), N_TEAMS=n,
                    VS_LINE=np.where(gl["stat_value"] > line, "Over", np.where(gl["stat_value"] < line, "Under", "Push")))
    out["x_label"] = out["x_label"] + np.where(t.notna(), "<br>D #" + t.fillna(0).astype(int).astype(str), "")
    return out, ""


TIER_ORDER: List[str] = ["Top 10 D", "Middle", "Bottom 10 D"]
SMALL_TIER: int = 3          # NFL tiers hold ~3-5 games a season; fewer than this is a hint, not a pattern


def tier_band(rank: pd.Series, n_teams: int) -> pd.Series:
    """'Top 10 D' (shown rank 1-10, 1 = toughest), 'Bottom 10 D' (the 10 softest) or 'Middle'; '' where unranked."""
    r = pd.to_numeric(rank, errors="coerce")
    out = np.select([r <= 10, r > n_teams - 10], ["Top 10 D", "Bottom 10 D"], "Middle")
    return pd.Series(np.where(r.notna(), out, ""), index=rank.index, dtype=object)


def tier_splits(season_log: Optional[List[Dict[str, Any]]], m: Optional[Dict[str, Any]], line: float) -> pd.DataFrame:
    """
    This season's games split by the opponent's defensive tier against this player's position for this stat.
    Per tier: GAMES, AVG, MEDIAN, OVER = games above tonight's line, HIT_% = OVER / (games that weren't a push),
    plus an 'All games' baseline row. (NFL has no minutes column, so there is no per-36 rate.)
    """
    cols = ["TIER", "GAMES", "AVG", "MEDIAN", "OVER", "HIT_%"]
    board = _rank_board(m)
    if not season_log or not board:
        return pd.DataFrame(columns=cols)
    g = pd.DataFrame(season_log)
    n = int(m["n_teams"])
    g["TIER"] = tier_band(defense_tags.ranks_for(g["opp"], board, n), n)
    g = g[g["TIER"] != ""]
    if g.empty:
        return pd.DataFrame(columns=cols)
    g = g.assign(OVER=(g["stat"] > line).astype(int), DECIDED=(g["stat"] != line).astype(int))
    both = pd.concat([g, g.assign(TIER="All games")], ignore_index=True)
    t = both.groupby("TIER").agg(GAMES=("stat", "size"), AVG=("stat", "mean"), MEDIAN=("stat", "median"),
                                 OVER=("OVER", "sum"), DECIDED=("DECIDED", "sum"))
    t["HIT_%"] = 100.0 * t["OVER"] / t["DECIDED"].where(t["DECIDED"] > 0)
    t = t.reindex([x for x in TIER_ORDER + ["All games"] if x in t.index])
    return t.reset_index()[cols].round({"AVG": 1, "MEDIAN": 1, "HIT_%": 0})


def render_gamelog_defense(gl: pd.DataFrame, note: str, res: Optional[Dict[str, Any]] = None, line: Optional[float] = None,
                           stat_category: str = "") -> None:
    """Last-10 opponents with their defensive rank, then this season's splits by defensive tier (avg, median, hit rate vs
    tonight's line), with tonight's opponent's tier marked."""
    if note:
        st.caption(note)
        return
    n = int(gl["N_TEAMS"].iloc[0])
    table = pd.DataFrame({
        "WEEK": gl["date"], "GAME": gl["matchup"], "STAT": gl["stat_value"], "VS LINE": gl["VS_LINE"],
        f"D RANK (1 = TOUGHEST, OF {n})": gl["D_RANK"].astype("Int64"), "TIER": gl["TIER"],
        "SEASON": np.where(gl["season"] == "current", "this", "last")}).iloc[::-1].reset_index(drop=True)
    st.dataframe(table, use_container_width=True, hide_index=True)
    if res is None or line is None:
        return
    m = res.get("matchup") or {}
    splits = tier_splits(res.get("season_log"), m, float(line))
    st.markdown("#### 🛡️ Tier splits (this season)")
    if splits.empty:
        st.caption("No ranked games this season yet.")
        return
    tonight = tier_band(pd.Series([defense_tags.one(m["rank"], m["n_teams"])], dtype=float), int(m["n_teams"])).iloc[0]
    shown = splits.assign(**{"TONIGHT": np.where(splits["TIER"] == tonight, f"◀ {m.get('opponent', 'tonight')}", "")})
    shown = shown.rename(columns={"OVER": f"OVER {float(line):g}", "HIT_%": "OVER HIT %"})
    st.dataframe(shown, use_container_width=True, hide_index=True)
    small = splits[(splits["TIER"] != "All games") & (splits["GAMES"] < SMALL_TIER)]["TIER"].tolist()
    who = f"{m.get('pos')}s" if m.get("pos") else "this position"
    st.caption(f"Top 10 D = the 10 toughest defenses against {who} for {stat_category or 'this stat'} (this season's table, shrunk toward "
               "last season), Bottom 10 D = the 10 softest. MEDIAN next to AVG shows when one big game is carrying the average. "
               "OVER HIT % is against tonight's line. An NFL season gives only a few games per tier, so read this as a lean, not proof."
               + (f" Fewer than {SMALL_TIER} games in: {', '.join(small)}." if small else ""))


def render_snapshots() -> None:
    """Every evaluation and board scan, saved automatically; grade them against real results and see why picks missed."""
    ss = st.session_state
    try:
        import nfl_snapshots as sn
    except ImportError:
        st.warning("nfl_snapshots.py is not uploaded to the app's GitHub repo yet.")
        return
    if "snapshots" not in ss:
        ss["snapshots"] = load_snapshots()
    snaps = ss["snapshots"]
    st.caption("Saved automatically each time you press Evaluate or scan a board (latest snapshot per player, stat, line and game).")
    shared_ui.render_storage_status(st)

    def _auto_grade() -> pd.DataFrame:
        from sports_data import fetch_nfl_player_logs
        graded, _n, notes = sn.grade(ss["snapshots"], fetch_nfl_player_logs)
        ss["snapshots"] = save_snapshots(graded)
        ss["snap_notes"] = notes[:5]
        return ss["snapshots"]

    try:
        prop_review.render_daily(st, snaps, "GAMEDAY", _now_et_text()[:10], _auto_grade)
    except Exception as e:
        st.caption(f"Daily results unavailable ({str(e)[:80]}).")
    snaps = ss["snapshots"]
    a, b = st.columns(2)
    if a.button("🏁 Grade finished games", key="grade_snaps"):
        from sports_data import fetch_nfl_player_logs
        graded, n, notes = sn.grade(snaps, fetch_nfl_player_logs)
        ss["snapshots"] = save_snapshots(graded)
        ss["snap_notes"] = notes[:5]
        st.toast(f"Graded {n} snapshot(s)")
        st.rerun()
    b.download_button("⬇️ Download snapshots (CSV)", data=snaps.to_csv(index=False).encode("utf-8"),
                      file_name="nfl_snapshots.csv", mime="text/csv", key="dl_snaps")
    for note in ss.pop("snap_notes", []):
        st.warning(note)
    up = st.file_uploader("Import saved snapshots (CSV)", type="csv", key="snap_upload")
    if up is not None:
        uid = getattr(up, "file_id", f"{up.name}-{up.size}")
        if ss.get("snap_upload_done") != uid:
            try:
                ss["snapshots"] = save_snapshots(sn.upsert(snaps, sn.normalize(pd.read_csv(up, dtype=str)).to_dict("records")))
                ss["snap_upload_done"] = uid
                st.rerun()
            except Exception as e:
                st.error(f"Could not read that file: {e}")
    snaps = ss["snapshots"]
    if snaps.empty:
        st.info("No snapshots yet. Evaluate a prop or scan a board and they will appear here.")
        return
    tiers = sn.by_tier(snaps)
    pins = sn.by_pin(snaps)
    if not pins.empty:
        st.markdown("**Graded results by Pinnacle cross-check** (does agreeing with Pinnacle predict winning? Wait for 100+ graded picks before trusting this.)")
        st.dataframe(pins.round(1), use_container_width=True, hide_index=True)
    try:
        prop_review.render_calibration(st, snaps)
    except Exception as e:
        st.caption(f"Calibration report unavailable ({str(e)[:80]}).")
    try:
        prop_review.render_clv(st, snaps, DATE_COL_CLV, _now_et_text()[:10])
    except Exception as e:
        st.caption(f"Closing-line report unavailable ({str(e)[:80]}).")
    if not tiers.empty:
        st.markdown("**Graded results by tier shown**")
        st.dataframe(tiers.round(1), use_container_width=True, hide_index=True)
    shared_ui.render_validation(st, snaps)
    st.markdown("### 📋 Every saved prediction")
    show = st.radio("Show", ["All", "Pending", "Graded", "Misses"], horizontal=True, key="snap_filter")
    view = snaps
    if show == "Pending":
        view = snaps[snaps["STATUS"] == "Pending"]
    elif show == "Graded":
        view = snaps[snaps["STATUS"] == "Graded"]
    elif show == "Misses":
        view = snaps[snaps["SHOWN_RESULT"] == "Miss"]
    cols = ["SEASON", "WEEK", "PLAYER", "STAT", "LINE", "SHOWN_SIDE", "TIER_SHOWN", "SIX_OVER", "SIX_UNDER", "MU", "ACTUAL", "Z",
            "VOL_EXP", "VOL_ACT", "SHOWN_RESULT", "WHY", "P_OVER", "P_UNDER", "FAILED_OVER", "FAILED_UNDER", "OPPONENT", "SOURCE", "TS_ET"]
    ordered = view.sort_values(["SEASON", "WEEK", "PLAYER"], ascending=[False, False, True]).reset_index(drop=True)
    shared_ui.clickable_table(st, ordered[cols].round(2), ordered, _open_snapshot_row, "snap_table", shared_ui.CLICK_HINT,
                              use_container_width=True, hide_index=True)
    st.caption("WHY is a heuristic: volume (attempts or receptions) 25% or more off his normal is a usage miss; a result more than 1 sd "
               "(his last-10 spread) against the pick is an outlier; otherwise normal variance. Z = (actual - projection) / sd. "
               "A player with no stats for a week that later weeks logged is voided (did not play).")


def render_log_form(res: Dict[str, Any], stat_category: str, line_val: float) -> None:
    """'Log this bet' under an evaluation: saves the side you took with the model and market numbers at that moment."""
    ss = st.session_state
    if "sides" not in res:
        return
    st.markdown("### 📝 Log this bet")
    c1, c2, c3 = st.columns(3)
    default_side = 0 if str(res.get("best_side", "")).startswith("Over") else 1
    side = c1.selectbox("Side", ["Over", "Under"], index=default_side, key=f"log_side_{res.get('player_name')}_{stat_category}_{line_val}")
    stake = c2.number_input("Stake (units)", min_value=0.01, value=1.0, step=0.25, key="log_stake")
    c3.write("")
    if c3.button("Log bet", key="log_btn"):
        row = bl.make_bet_row(res, stat_category, float(line_val), side if side in ("Over", "Under") else "Over", float(stake or 1.0), int(default_season()))
        ss["bet_log"], added = bl.add_bet(ss.get("bet_log", bl.normalize_log(pd.DataFrame())), row)
        if added:
            ss["bet_log"] = save_bet_log(ss["bet_log"])
            ss["editor_ver"] = ss.get("editor_ver", 0) + 1
            st.toast(f"Logged {row['SIDE']} {float(line_val):g} — {res['player_name']}")
        else:
            st.warning("That exact bet (player, stat, side, line, game) is already in your log.")


def _fmt(x: Optional[float], spec: str = ".1f", suffix: str = "") -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:{spec}}{suffix}"


def render_bet_log() -> None:
    """Bets you placed: closing lines, auto-grading by week, units, ROI, closing-line value and calibration."""
    ss = st.session_state
    if "bet_log" not in ss:
        ss["bet_log"] = load_bet_log()
    ss.setdefault("editor_ver", 0)
    shared_ui.render_storage_status(st)
    a, b, c = st.columns(3)
    if a.button("🏁 Auto-grade finished games", key="grade_btn"):
        from sports_data import fetch_nfl_player_logs
        graded, n, notes = bl.auto_grade(ss["bet_log"], fetch_nfl_player_logs)
        ss["bet_log"] = save_bet_log(graded)
        ss["editor_ver"] += 1
        ss["grade_notes"] = notes[:5]
        st.toast(f"Graded {n} bet(s)")
        st.rerun()
    board = ss.get("board")
    if b.button("📸 Use current board as closing lines", key="close_btn"):
        if board is None or board.empty or not ss.get("board_stat"):
            st.warning("Fetch a prop board first (Evaluate tab, Step 3), ideally right before kickoff.")
        else:
            updated, n = bl.apply_board_as_closing(ss["bet_log"], summarize_board(board), ss["board_stat"])
            ss["bet_log"] = save_bet_log(updated)
            ss["editor_ver"] += 1
            st.toast(f"Closing lines applied to {n} pending bet(s) ({ss['board_stat']} market)")
            st.rerun()
    c.download_button("⬇️ Download log (CSV)", data=ss["bet_log"].to_csv(index=False).encode("utf-8"),
                      file_name=bl.LOG_NAME, mime="text/csv", key="dl_log")
    for note in ss.pop("grade_notes", []):
        st.warning(note)
    up = st.file_uploader("Import a saved bet log (CSV)", type="csv", key="log_upload")
    if up is not None:
        uid = getattr(up, "file_id", f"{up.name}-{up.size}")
        if ss.get("_up_id") != uid:
            try:
                ss["bet_log"] = save_bet_log(bl.merge_logs(ss["bet_log"], pd.read_csv(up, dtype=str)))
                ss["_up_id"] = uid
                ss["editor_ver"] += 1
                st.rerun()
            except Exception as e:
                st.error(f"Could not import that file: {e}")
    log: pd.DataFrame = ss["bet_log"]
    if log.empty:
        st.info("No bets logged yet. Evaluate a prop, then use “Log this bet” under the results.")
        return
    cols = [c_ for c_ in bl.LOG_COLS if c_ not in ("ID", "LAST_WEEK_SEEN")] + ["LAST_WEEK_SEEN", "ID"]
    key = f"bet_editor_{ss['editor_ver']}"
    fmt = lambda label: st.column_config.NumberColumn(label, format="%.1f")
    edited = st.data_editor(
        log[cols], key=key, num_rows="dynamic", hide_index=True, use_container_width=True,
        disabled=[c_ for c_ in cols if c_ not in bl.EDITABLE_COLS],
        column_config={
            "ID": None, "TS": None, "LAST_WEEK_SEEN": None,
            "RESULT": st.column_config.SelectboxColumn("RESULT", options=bl.RESULT_OPTIONS, required=True),
            "P_MODEL": fmt("P_MODEL %"), "P_MARKET": fmt("P_MKT %"), "EDGE_PP": fmt("EDGE pp"), "EV_PCT": fmt("EV %"),
            "LINE_MOVE": fmt("LINE MOVE"), "CLV_PP": fmt("CLV pp"), "PROFIT": st.column_config.NumberColumn("PROFIT (u)", format="%.2f"),
        },
    )
    state = ss.get(key) or {}
    if isinstance(edited, pd.DataFrame) and (state.get("edited_rows") or state.get("added_rows") or state.get("deleted_rows")):
        ss["bet_log"] = save_bet_log(bl.normalize_log(edited))
        ss["editor_ver"] += 1
        st.rerun()
    stats, by_stat, calib = bl.summarize_log(ss["bet_log"])
    st.markdown("### 📈 Performance")
    m = st.columns(6)
    _metric(m[0], "BETS / GRADED", f"{int(stats['bets'])} / {int(stats['graded'])}")
    _metric(m[1], "WIN %", _fmt(stats["win_pct"], ".1f", "%"))
    _metric(m[2], "UNITS", _fmt(stats["units"], "+.2f"), _tone(stats["units"]) if np.isfinite(stats["units"]) else "neutral")
    _metric(m[3], "ROI", _fmt(stats["roi"], "+.1f", "%"), _tone(stats["roi"]) if np.isfinite(stats["roi"]) else "neutral")
    _metric(m[4], "AVG CLV", _fmt(stats["avg_clv"], "+.2f", " pp"), _tone(stats["avg_clv"]) if np.isfinite(stats["avg_clv"]) else "neutral")
    _metric(m[5], "+CLV RATE", _fmt(stats["pos_clv"], ".0f", "%"))
    st.caption(
        f"CLV is measured on {int(stats['n_clv'])} bet(s) with closing odds at the same line. "
        f"Brier (lower is better): model {_fmt(stats['brier_model'], '.4f')} vs market {_fmt(stats['brier_market'], '.4f')}. "
        "Treat everything as noise until you have 50+ graded bets; CLV converges much faster than win/loss. "
        "To record closing lines, fetch the board right before kickoff and press the closing-lines button, or type them into the table."
    )
    st.markdown("**By stat category**")
    st.dataframe(by_stat, use_container_width=True, hide_index=True)
    st.markdown("**Calibration (graded bets)**")
    st.dataframe(calib, use_container_width=True, hide_index=True)


def render_vegas_backtest() -> None:
    """Calibrate how much of the market's implied team points should reach each stat (closing lines, no look-ahead)."""
    ss = st.session_state
    st.markdown("---")
    st.subheader("Vegas implied points")
    st.markdown(
        "Estimates **k** in `stat ÷ player's season average = 1 + k × (implied team points ÷ team's usual points − 1)`, using each "
        "game's closing total and spread, a points baseline built only from earlier games, and the opponent index in the same "
        "regression, so k is what Vegas adds **on top of** the matchup factor. Results are shrunk toward the default before use."
    )
    c1, c2 = st.columns(2)
    n_seasons = c1.slider("Seasons to backtest", 1, 4, 3, key="vbt_seasons")
    c2.write("")
    if c2.button("🔬 Run Vegas backtest", key="run_vbt"):
        cur = default_season()
        with st.spinner("Loading nflverse seasons and closing lines…"):
            try:
                n = int(n_seasons or 3)
                ss["vbt_table"] = nfl_vegas.run_backtests(load_weekly(cur, back=n), nfl_vegas.load_lines(cur, n), cur - n + 1)
            except Exception as e:
                ss["vbt_table"] = None
                st.error(f"Backtest failed: {e}")
    table = ss.get("vbt_table")
    if table is not None and not table.empty:
        st.dataframe(table.round(3), use_container_width=True, hide_index=True)
        st.caption("K_V is the raw estimate, K_EFF is what the model will use. SIGNIFICANT = |K_V| ≥ 2 × SE_V. "
                   "An estimated points baseline dilutes K_V somewhat, so it tends to read low rather than high.")
        a, b = st.columns(2)
        if a.button("✅ Apply to model", key="apply_vbt"):
            ss["vegas_k"] = {r.STAT: float(r.K_EFF) for r in table.itertuples()}
            save_vegas_k(ss["vegas_k"])
            st.toast("Calibrated Vegas weights applied")
        if b.button("↩️ Reset to defaults", key="reset_vbt"):
            ss["vegas_k"] = None
            save_vegas_k(None)
            st.toast("Back to default Vegas weights")
    elif table is not None:
        st.warning("Not enough player-games for any stat. Try more seasons.")
    active = ss.get("vegas_k")
    st.markdown("**Active Vegas weights**" + (" (backtested)" if active else " (default assumptions)"))
    st.dataframe(pd.DataFrame({"STAT": list(nfl_vegas.DEFAULT_K),
                               "k": [round((active or nfl_vegas.DEFAULT_K).get(s_, nfl_vegas.DEFAULT_K[s_]), 3) for s_ in nfl_vegas.DEFAULT_K]}),
                 use_container_width=True, hide_index=True)


NFL_ODDS_BACKTEST = odds_backtest.Sport(
    name="NFL", sport_key="americanfootball_nfl", markets={k.upper(): v for k, v in MARKETS["NFL"].items()},
    default_markets=("RECEPTIONS", "RECEIVING YARDS", "PASSING YARDS", "ANYTIME TOUCHDOWN SCORER"),
    default_start=date(2026, 9, 10), default_end=date(2026, 9, 28), default_cap=2000,
)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _week_by_gameday(season: int) -> Dict[str, int]:
    """'YYYY-MM-DD' -> regular-season week, from the nflverse schedule."""
    from sports_data import load_schedule
    sched = load_schedule(season)
    return {str(d)[:10]: int(w) for d, w in zip(sched["gameday"], sched["week"])}


def _odds_backtest_grade(part: pd.DataFrame) -> pd.Series:
    """ACTUAL per PROP_ID from the same weekly-log grader the Snapshots tab uses (week looked up from the game date)."""
    from sports_data import fetch_nfl_player_logs
    day = pd.to_datetime(part["DAY"].astype(str).str[:10], errors="coerce")
    part, day = part[day.notna().to_numpy()], day[day.notna()]
    if part.empty:
        return pd.Series(dtype=float)
    season = np.where(day.dt.month >= 8, day.dt.year, day.dt.year - 1).astype(int)
    weeks = {int(y): _week_by_gameday(int(y)) for y in set(season.tolist())}
    wk = [weeks[int(y)].get(d.strftime("%Y-%m-%d")) for y, d in zip(season, day)]
    rows = pd.DataFrame({"SNAP_ID": part["PROP_ID"].astype(str).to_numpy(), "PLAYER": part["PLAYER"].to_numpy(),
                         "STAT": part["STAT"].to_numpy(), "SEASON": season, "WEEK": wk, "STATUS": "Pending"})
    rows = rows[rows["WEEK"].notna()]
    if rows.empty:
        return pd.Series(dtype=float)
    graded, _n, _notes = snaps_mod.grade(rows, fetch_nfl_player_logs)
    g = graded[graded["STATUS"].astype(str) == "Graded"]
    return pd.Series(pd.to_numeric(g["ACTUAL"], errors="coerce").to_numpy(), index=g["SNAP_ID"].astype(str))


def _model_backtest_eval(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Core NFL model on one saved historical prop: logs before that week only; matchup / injuries / Vegas / six-point off."""
    day = pd.Timestamp(str(row["DAY"])[:10])
    season = int(day.year if day.month >= 8 else day.year - 1)
    week = _week_by_gameday(season).get(day.strftime("%Y-%m-%d"))
    if week is None:
        return {"error": f"no regular-season week for {day.date()}"}
    cfg = {**_adj_cfg(), "injuries": False, "vegas": False, "manual_out": [], "manual_q": [], "manual_in": []}
    return evaluate_prop(str(row["PLAYER"]), str(row["STAT"]), float(row["LINE"]), float(row["OVER"]), float(row["UNDER"]),
                         projection_source=SOURCES[0], season=season, opponent=None, matchup_k=None, adj_cfg=cfg,
                         gameday=day.strftime("%Y-%m-%d"), six_point=False, as_of_week=int(week))


def _anchor_signals(player: str, stat_label: str, line: float, season: int, before_week: Optional[int]) -> Tuple[Dict[str, float], Optional[float]]:
    """🧭 signals from last season + this season's weeks before `before_week` (None = every game so far) and the recent spread."""
    from sports_data import fetch_nfl_player_logs
    stat = str(stat_label).upper()
    logs, err = fetch_nfl_player_logs(str(player), int(season))
    if err or logs is None or logs.empty or stat not in logs:
        return {k: np.nan for k in anchor.SIGNALS} | {"OVER_LEAN": 1.0}, None
    if before_week is not None:
        yr, wk = pd.to_numeric(logs["SEASON"], errors="coerce"), pd.to_numeric(logs["WEEK"], errors="coerce")
        logs = logs[(yr < int(season)) | ((yr == int(season)) & (wk < int(before_week)))]
    usage = snaps_mod.VOLUME_COL.get(stat) or stat
    f = anchor.features(logs, stat, usage, float(line), None, cur_col="SEASON_TAG", cur_value="current", date_col=None)
    return f, anchor.recent_sd(logs, stat)


def _anchor_backtest_signals(row: Mapping[str, Any]) -> Dict[str, float]:
    day = pd.Timestamp(str(row["DAY"])[:10])
    season = int(day.year if day.month >= 8 else day.year - 1)
    week = _week_by_gameday(season).get(day.strftime("%Y-%m-%d"))
    if week is None:
        return {k: np.nan for k in anchor.SIGNALS} | {"OVER_LEAN": 1.0}
    return _anchor_signals(str(row["PLAYER"]), str(row["STAT"]), float(row["LINE"]), season, int(week))[0]


def _anchor_fit() -> Optional[anchor.AnchorFit]:
    """The saved 🧭 fit (session first, then the cloud copy)."""
    ss = st.session_state
    if "anchor_fit_NFL" not in ss:
        ss["anchor_fit_NFL"] = anchor.AnchorFit.from_json(cloud_store.load_text("anchor_fit_nfl.json", "anchor_fit_nfl.json"))
    return ss["anchor_fit_NFL"]


def render_recent_form(res: Dict[str, Any], ctx: Mapping[str, Any]) -> None:
    """📏 Last-5 median / mean and Under (or Over) count for this line, this season's games only. Context, not a verdict input."""
    try:
        from sports_data import fetch_nfl_player_logs
        stat = str(ctx.get("stat", "")).upper()
        logs, err = fetch_nfl_player_logs(str(res.get("player_name") or ctx.get("player", "")), int(default_season()))
        if err or logs is None or logs.empty or stat not in logs:
            return
        cur = logs[logs["SEASON_TAG"] == "current"]
        side = (res.get("six_point") or {}).get("best") or res.get("best_side") or "Under"
        recent_form.render(st, cur[stat].to_numpy(float), float(ctx.get("line", 0.0)), str(side))
    except Exception:
        return


def render_books_panel(res: Dict[str, Any], ctx: Mapping[str, Any]) -> None:
    """📊 Every other book's line and price for this prop plus the consensus fair odds (from the last board fetch: 0 credits)."""
    ss = st.session_state
    try:
        stat = str(ctx.get("stat", ""))
        if str(ss.get("pin_stat", "")).upper() != stat.upper():
            return
        consensus.render_books(st, ss.get("cons_summary"), str(res.get("player_name") or ctx.get("player", "")), float(ctx.get("line", 0.0)),
                               float(ctx.get("over", -110)), float(ctx.get("under", -110)), stat=stat)
    except Exception as e:  # the panel is extra: never break Evaluate
        st.caption(f"📊 Other books unavailable ({e}).")


def render_anchor_live(res: Dict[str, Any], ctx: Mapping[str, Any]) -> None:
    """🧭 Market-anchored line under the verdict: market chance (Pinnacle, else DraftKings) moved only by tested signals."""
    try:
        stat, line = str(ctx.get("stat", "")), float(ctx.get("line", 0.0))
        over, under = float(ctx.get("over", -110)), float(ctx.get("under", -110))
        if "ANYTIME" in stat.upper():
            return
        a = pin_assessment(res, stat, line, over, under) or {}
        side = (res.get("six_point") or {}).get("best") or res.get("best_side") or "Over"
        p_side = pd.to_numeric(a.get("PIN_P_SIDE"), errors="coerce")
        p_mkt = (p_side / 100.0 if side in ("Over", "Yes") else 1.0 - p_side / 100.0) if pd.notna(p_side) else float(anchor.novig_over(over, under)[0])
        feats, sd = _anchor_signals(str(res.get("player_name") or ctx.get("player", "")), stat, line, int(default_season()), None)
        anchor.render_live(st, anchor.anchored_view(_anchor_fit(), feats, p_mkt, over, under, line, sd))
    except Exception as e:  # the panel is extra: never break Evaluate
        st.caption(f"🧭 Market-anchored view unavailable ({e}).")


def render_odds_backtest() -> None:
    """💰 Historical odds backtest (paid Odds API key), then 🧠 the model backtest on the same props (0 credits)."""
    odds_backtest.render(
        st, NFL_ODDS_BACKTEST, _secret("ODDS_API_KEY"), _odds_backtest_grade, _now_et_text()[:10],
        load_text=lambda name: cloud_store.load_text(name, name),
        save_text=lambda name, text, force: cloud_store.save_text(name, text, name, force),
        on_headers=odds_credits.record_headers, credits_left=odds_credits.CREDITS.get("remaining"),
    )
    store = st.session_state.get(f"obt_{NFL_ODDS_BACKTEST.name}")
    model_backtest.render(
        st, store.props if store is not None else pd.DataFrame(), {"Core model": _model_backtest_eval},
        load_text=lambda name: cloud_store.load_text(name, name),
        save_text=lambda name, text, force: cloud_store.save_text(name, text, name, force),
        name="model_backtest_nfl.csv", sport="NFL",
    )
    stale_backtest.render(st, NFL_ODDS_BACKTEST, _secret("ODDS_API_KEY"), ("RECEPTIONS", "RECEIVING YARDS"),
                          load_text=lambda name: cloud_store.load_text(name, name),
                          save_text=lambda name, text, force: cloud_store.save_text(name, text, name, force),
                          on_headers=odds_credits.record_headers, credits_left=odds_credits.CREDITS.get("remaining"))
    anchor.render_fit(st, "NFL", store.props if store is not None else pd.DataFrame(), _anchor_backtest_signals,
                      load_text=lambda name: cloud_store.load_text(name, name),
                      save_text=lambda name, text, force: cloud_store.save_text(name, text, name, force),
                      stamp=_now_et_text()[:10])


def render_matchup_backtest() -> None:
    """Calibrate how much weight the opponent index deserves, using only information available before each game."""
    ss = st.session_state
    st.markdown(
        "Estimates **k** in `stat ÷ player's season average = 1 + k × (opponent index − 1)`, with the opponent index built "
        "only from games played *before* each matchup (no look-ahead), clustered by player. k = 0.35 means a defense "
        "allowing 10% more than average lifts a projection 3.5%. Results are shrunk toward the default before use."
    )
    c1, c2 = st.columns(2)
    n_seasons = c1.slider("Seasons to backtest", 1, 4, 3)
    c2.write("")
    if c2.button("🔬 Run matchup backtest", key="run_mbt"):
        cur = default_season()
        with st.spinner("Loading nflverse seasons and running the backtest…"):
            try:
                first = cur - n_seasons + 1
                weekly = load_weekly(cur, back=n_seasons)
                ss["mbt_table"] = run_backtests(weekly, first)
            except Exception as e:
                ss["mbt_table"] = None
                st.error(f"Backtest failed: {e}")
    table = ss.get("mbt_table")
    if table is not None and not table.empty:
        st.dataframe(table.round(3), use_container_width=True, hide_index=True)
        st.caption("K_HAT is the raw estimate, K_EFF is what the model will use. SIGNIFICANT = |K_HAT| ≥ 2 × SE. "
                   "Stats where it's 'no' are still dominated by noise; K_EFF stays close to the default.")
        a, b = st.columns(2)
        if a.button("✅ Apply to model", key="apply_mbt"):
            ss["matchup_k"] = {r.STAT: float(r.K_EFF) for r in table.itertuples()}
            save_k_file(ss["matchup_k"])
            st.toast("Calibrated matchup weights applied")
        if b.button("↩️ Reset to defaults", key="reset_mbt"):
            ss["matchup_k"] = None
            save_k_file(None)
            st.toast("Back to default weights")
    elif table is not None:
        st.warning("Not enough player-games for any stat. Try more seasons.")
    active = ss.get("matchup_k")
    st.markdown("**Active matchup weights**" + (" (backtested)" if active else " (default assumptions)"))
    st.dataframe(pd.DataFrame({"STAT": list(DEFAULT_K), "k": [round((active or DEFAULT_K).get(s, DEFAULT_K[s]), 3) for s in DEFAULT_K]}),
                 use_container_width=True, hide_index=True)
    if active:
        st.caption("To make these permanent, paste into DEFAULT_K in nfl_matchups.py:")
        st.code("DEFAULT_K = " + json.dumps({k: round(v, 3) for k, v in active.items()}, indent=4), language="python")


def render_prior_calibration() -> None:
    """Per-stat last-season weight: which weight best predicted each player's first 10 games of past seasons."""
    ss = st.session_state
    st.markdown("---")
    st.markdown("### ⚖️ Last-season weight calibration")
    if nfl_prior is None:
        st.warning("nfl_prior.py is missing from the repo: upload it to use this.")
        return
    st.markdown("For each player's first 10 games of past seasons, finds the last-season weight (in pseudo-games) that predicted "
                "the next game best, separately for each stat. Higher = lean on last season more.")
    c1, c2 = st.columns(2)
    n_seasons = c1.slider("Seasons to score", 1, 4, 3, key="pw_seasons")
    c2.write("")
    if c2.button("⚖️ Calibrate last-season weight", key="run_pw"):
        cur = default_season()
        with st.spinner("Loading nflverse seasons and scoring predictions…"):
            try:
                weekly = load_weekly(cur, back=n_seasons)
                ss["pw_table"] = nfl_prior.estimate(weekly, cur - n_seasons + 1, current=ss.get("n0_by_stat"))
            except Exception as e:
                ss["pw_table"] = None
                st.error(f"Calibration failed: {e}")
    pw = ss.get("pw_table")
    if pw is not None and not pw.empty:
        st.dataframe(pw.round(4), use_container_width=True, hide_index=True)
        st.caption("N0_BEST = best weight; N0_RANGE = every weight within 1% of the best (wide = the choice barely matters); "
                   "GAIN_VS_CURRENT_% = how much better N0_BEST predicted than the weight in use now.")
        a, b = st.columns(2)
        if a.button("✅ Apply each stat's weight", key="apply_pw"):
            ss["n0_by_stat"] = {str(r.STAT): float(r.N0_BEST) for r in pw.itertuples()}
            save_prior_weights(ss["n0_by_stat"])
            st.toast("Per-stat last-season weights applied and saved")
        if b.button("↩️ Reset to 4 for every stat", key="reset_pw"):
            ss["n0_by_stat"] = None
            save_prior_weights(None)
            st.toast("Back to the default weight")
    elif pw is not None:
        st.warning("Not enough player-seasons to score. Try more seasons.")
    if ss.get("n0_by_stat"):
        st.caption("Applied weights are saved to your Gist and reload on restart. Optional: paste this into nfl_prior.py to make them built-in:")
        st.code("N_PRIOR_BY_STAT: Dict[str, float] = " + json.dumps(ss["n0_by_stat"]), language="python")


# Recommended model settings: applied at the start of every session, and restorable with one tap if a box or slider was
# changed by accident (easy on a phone while scrolling).
RECOMMENDED_SETTINGS: Dict[str, Any] = {"adj_inj": True, "adj_absorb": 1.0, "adj_vegas": True, "adj_per_stat": True, "adj_role_auto": True}
SETTING_LABELS: Dict[str, str] = {"adj_inj": "Injured / returning teammates", "adj_absorb": "Absorption strength",
                                  "adj_vegas": "Vegas implied team points", "adj_per_stat": "Per-stat calibrated weights",
                                  "adj_role_auto": "Detect role changes"}


def restore_settings() -> None:
    """Put every model setting back to RECOMMENDED_SETTINGS (a button callback: runs before the widgets are drawn)."""
    st.session_state.update(RECOMMENDED_SETTINGS)


def settings_off(ss: Mapping[str, Any]) -> List[str]:
    """Plain-English list of settings that differ from the recommended ones."""
    def fmt(v: Any) -> str:
        return ("on" if v else "off") if isinstance(v, bool) else f"{v:g}"
    def same(a: Any, b: Any) -> bool:
        return a == b if isinstance(b, bool) else abs(float(a or 0) - float(b)) < 1e-9
    return [f"{SETTING_LABELS[k]}: {fmt(ss.get(k))} (recommended {fmt(v)})" for k, v in RECOMMENDED_SETTINGS.items()
            if k in ss and not same(ss.get(k), v)]


def main() -> None:
    """Streamlit entry point."""
    st.markdown(
        """
        <div class="vision-header" style="padding: 20px;">
            <div class="vision-title">⚡ NFL Prop Evaluator</div>
            <div class="vision-sub">Quantitative Monte Carlo Player Prop Analytics Platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    ss = st.session_state
    def_player, def_line = DEFAULTS
    cloud_store.configure(_secret("GITHUB_GIST_TOKEN"))
    verdict.render_mode_switch(st)                 # 👀 Observe (default) / 🛡️ Strict: sets the rule for every verdict below
    if "matchup_k" not in ss:
        ss["matchup_k"] = load_k_file()
    if "vegas_k" not in ss:
        ss["vegas_k"] = load_vegas_k()
    if "n0_by_stat" not in ss:
        ss["n0_by_stat"] = load_prior_weights()
    if "bet_log" not in ss:
        ss["bet_log"] = load_bet_log()
    ss.setdefault("editor_ver", 0)
    for key, default in (("input_player", def_player), ("input_stat", stat_options()[0]), ("input_line", float(def_line)),
                         ("input_over", -110), ("input_under", -110), ("input_opp", AUTO_OPP), ("input_source", SOURCES[0]),
                         ("adj_inj", True), ("adj_absorb", 1.0), ("adj_out", ""), ("adj_q", ""), ("adj_in", ""),
                         ("adj_vegas", True), ("adj_per_stat", True), ("adj_role_auto", True), ("adj_role", "")):
        ss.setdefault(key, default)
    if not ss.get("settings_ready"):                 # new session: every model setting starts at the recommended value
        restore_settings()
        ss["settings_ready"] = True
    _apply_open_request()

    if ss.get("snap_missing"):
        st.warning("nfl_snapshots.py is not uploaded to the app's GitHub repo, so predictions are NOT being saved. Upload it (it is in the zip).")
    tab_eval, tab_best, tab_log, tab_snap, tab_parlay, tab_bt = st.tabs(["⚡ Evaluate", "🏆 Best Picks", "📒 Bet Log", "📸 Snapshots", "🎟️ Parlay", "🔬 Matchup Backtest"])
    with tab_best:
        render_best_picks()
    with tab_eval:
        off = settings_off(ss)
        if off:
            st.warning("⚠️ Model settings differ from the recommended ones: " + "; ".join(off) + ".")
            st.button("↩️ Restore recommended settings", key="restore_settings", on_click=restore_settings)
        render_live_scoreboard()
        render_live_panel()
        with st.expander("🩺 Injuries & usage settings", expanded=False):
            st.checkbox("Adjust for injured / returning teammates (target and carry share redistribution)", key="adj_inj")
            st.slider("Absorption strength (scales how much of an absent player's share teammates pick up)", 0.5, 1.0, key="adj_absorb", step=0.05)
            st.text_input("Teammates OUT (comma-separated; adds to the ESPN feed)", key="adj_out")
            st.text_input("Teammates QUESTIONABLE (counted as 50%)", key="adj_q")
            st.text_input("Teammates ACTIVE (overrides a stale injury feed)", key="adj_in")
            st.caption("Applies when you press Evaluate. Check the team's report close to kickoff: the feed can lag.")
            st.checkbox("Use Vegas implied team points (total and spread) in the projection", key="adj_vegas")
            st.markdown("**Last-season weight**")
            st.checkbox("Use each stat's own calibrated weight", key="adj_per_stat",
                        help="Set by the calibration in the Matchup Backtest tab. Untick to use 4 pseudo-games for every stat.")
            if nfl_prior is not None:
                active = {**nfl_prior.N_PRIOR_BY_STAT, **(ss.get("n0_by_stat") or {})}
                st.caption(("Weights in use: " + ", ".join(f"{k.title()} {v:g}" for k, v in active.items()) + "; other stats "
                            f"{nfl_prior.N_PRIOR:g}.") if active else
                           f"Every stat uses {nfl_prior.N_PRIOR:g} pseudo-games until you calibrate (Matchup Backtest tab).")
            st.checkbox("Detect role changes automatically (new team, or targets / carries / attempts moved 30%+)", key="adj_role_auto",
                        help="When it fires, last season counts a quarter as much, because it describes a different job.")
            st.text_input("Role changed (comma-separated players: new starter, depth-chart change, returning from injury)", key="adj_role")
        with st.form("evaluation_form"):
            c1, c2, c3 = st.columns([2, 1, 1])
            player_name = c1.text_input("Player Name", key="input_player")
            stat_category = c2.selectbox("Stat Category", stat_options(), key="input_stat")
            line_val = c3.number_input("Line", step=0.5, key="input_line")
            c4, c5, c6, c7 = st.columns(4)
            over_odds = c4.number_input("Over Odds", key="input_over")
            under_odds = c5.number_input("Under Odds", key="input_under")
            opp_choice = c6.selectbox("Opponent", [AUTO_OPP, "None"] + NFL_TEAMS, key="input_opp")
            proj_source = c7.selectbox("Projection Model", SOURCES, key="input_source")
            submitted = st.form_submit_button("⚡ Evaluate Prop")

        if submitted or ss.pop("pending_eval", False):
            opponent = "AUTO" if opp_choice == AUTO_OPP else None if opp_choice == "None" else opp_choice
            res = run_evaluation(player_name, stat_category, line_val, over_odds, under_odds, proj_source, opponent,
                                 ss.get("board_game_label", "") if opponent == "AUTO" else "")
            ss["last_res"] = res
            ss["last_ctx"] = {"stat": stat_category, "line": float(line_val), "over": float(over_odds), "under": float(under_odds)}
        res = ss.get("last_res")
        if res:
            if "error" in res:
                st.error(res["error"])
            else:
                render_refresh()
                render_verdict(res, ss["last_ctx"]["stat"], ss["last_ctx"]["line"], ss["last_ctx"]["over"], ss["last_ctx"]["under"])
                render_pin_panel(res, ss["last_ctx"]["stat"], ss["last_ctx"]["line"])
                render_anchor_live(res, ss["last_ctx"])
                render_recent_form(res, ss["last_ctx"])
                render_books_panel(res, ss["last_ctx"])
                prop_review.render_blend_banner(st, res, _blend_info())
                render_results(res, ss["last_ctx"]["stat"], ss["last_ctx"]["line"])

        with st.expander("ℹ️ How the model works"):
            st.markdown(
                "- **Projection Model**: *Model* = shrunk EWMA × matchup; *My mean* / *My median* = raw mean / median of the last 10 games × matchup.\n"
                "- **Projection** = (EWMA of this season's last 8 games blended with last season's average, ~4 pseudo-games of prior weight) × matchup multiplier.\n"
                "- **Matchup** = what the opponent allows per game to your player's position group (QB/RB/WR/TE) for this exact stat, "
                "shrunk toward last season, ranked 1-32 (1 = allows the most). Multiplier = 1 + k × (index − 1), clipped to ±15%.\n"
                "- **Distribution**: Gamma for yardage, Normal for completions/attempts/carries, Negative Binomial (Poisson if under-dispersed) for TDs, receptions, INTs. 50,000 seeded draws.\n"
                "- **Market**: two-way multiplicative devig. Edge = model % − devigged market %. EV uses the model probability at the offered price (pushes refunded).\n"
                "- **Final assessment (6-point check)**: baby line, AI edge, implied chance, defensive rank (season + last 4 games), injury flags, game script (spread under 10, no bad weather). "
                "6/6 = SHARP, 5/6 = LEAN; checks that can't be verified count as failed. Thresholds are in nfl_six_point.py.\n"
                "- **Kelly**: ¼ Kelly capped at 5% of bankroll; 0 when EV ≤ 0.\n"
                "- **Vegas implied points**: implied team points = total ÷ 2 ± spread ÷ 2, compared with the team's usual points (earlier games this season, shrunk to last season). "
                "Multiplier = 1 + k × (ratio − 1), capped ±8%, applied on top of matchup and usage. k is a default assumption until you run the Vegas backtest.\n"
                "- **Injuries & usage**: injured teammates' target share (receiving) or carry share (rushing) is redistributed to the others in proportion to their own share "
                "(same-position teammates weighted 1.5x), net of what the player's recent games already reflect, so a returning teammate pulls usage back down. "
                "Passing props lose a little efficiency when top targets are out, and receivers lose a little when the QB is out. The projection is shifted and the verdict re-priced; absorption rates are assumptions."
            )
    with tab_log:
        render_bet_log()
    with tab_snap:
        render_snapshots()
    with tab_parlay:
        if "snapshots" not in ss:
            ss["snapshots"] = load_snapshots()
        shared_ui.render_parlay(st, ss["snapshots"], _fav_save, _open_snapshot_row)
    with tab_bt:
        render_odds_backtest()
        render_matchup_backtest()
        render_prior_calibration()
        render_vegas_backtest()


if __name__ == "__main__":
    main()
