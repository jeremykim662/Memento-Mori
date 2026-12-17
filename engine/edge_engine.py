"""
edge_engine.py — multi-sport betting edge scanner for NBA, NFL and soccer.

It reads a JSON slate (games, odds, injuries, team ratings, defensive profiles,
qualitative factors, player props, Underdog lines), simulates every game, and
reports:

  * DraftKings singles (moneyline, spread, total, props) with positive EV,
  * DraftKings cross-game parlays built only from +EV legs,
  * same-game pairs with their fair price, to compare with DraftKings' SGP quote,
  * Underdog pick'em entries (California Champions, standard or flex payouts).

It raises an ALERT only when an opportunity clears the configured thresholds.

Usage
-----
    python3 edge_engine.py slate.json [--out results.json] [--sims 50000]
    python3 edge_engine.py --example > slate.json     # template slate
    python3 edge_engine.py --priors nfl               # qualitative-factor priors

Modelling, in order
-------------------
1. MARKET      De-vig every two- or three-way market (power method).
2. TEAMS       If team ratings are supplied (offense and defense vs league
               average, opponent-adjusted), the model builds its own expected
               margin/total (or goal rates) from them. Otherwise it starts from
               the market and only adds what the market hasn't priced.
3. DEFENSE     Player projection = baseline x opponent defense-vs-position
               factor (shrunk toward 1, because these splits are noisy)
               x qualitative player factors + teammate-injury usage boosts.
4. QUALITATIVE Every non-numeric factor (rest, travel, weather, motivation,
               coaching, chemistry, rotation, scheme matchups...) is an explicit
               input with an effect size, a confidence that it applies, and the
               share the market already priced. Each one is *sampled* in every
               simulation, so an uncertain factor widens outcomes instead of
               quietly shifting them.
5. INJURIES    Availability is sampled from report status; an absence moves the
               team margin/total (or goal rates) and boosts teammates. Props of
               a player who sits are void, as on DraftKings and Underdog.
6. SIMULATE    NBA/NFL: correlated Normal margin and total; props correlated
               with game script (QB passing rises when trailing, RB rushing when
               leading); stars' stats trimmed in blowouts.
               Soccer: Poisson goals with a shared tempo factor; team rates
               fitted to the 1X2 + total market; scorers by thinning team goals.
7. BLEND       Model and market are combined in logit space. The model's vote
               shrinks as information quality falls (more unexplained variance
               means less trust in the model).
8. SEARCH      Singles, parlays, same-game pairs and Underdog entries are scored
               on expected value, with fractional-Kelly stakes.

Units
-----
  NBA/NFL  ratings "off"/"def": points per game scored/allowed vs league average
           (negative "def" = better defense). Factor "effect": points of margin
           for `team`; "total_effect": points of game total.
  Soccer   ratings "att"/"def": multiplicative xG strength (1.0 = average;
           "def" below 1 = better defense). Factor "effect": goal supremacy for
           `team`; "total_effect": goals. Injury "impact": goals per match.
  Defense  defense[team][KEY] = what that defense allows vs league average,
           e.g. {"QB_PASS_YDS": 1.08} = allows 8% more passing yards.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
import unicodedata
from dataclasses import dataclass, field, fields, replace
from datetime import date, datetime, timezone
from functools import cached_property
from statistics import NormalDist
from typing import Dict, List, Optional, Tuple

import numpy as np

N = NormalDist()

# ============================================================================
# Odds and probability utilities
# ============================================================================


def dec(american: float) -> float:
    a = float(american)
    if a >= 100:
        return 1 + a / 100
    if a <= -100:
        return 1 + 100 / abs(a)
    raise ValueError(f"American odds must be <= -100 or >= +100, got {american}")


def to_american(decimal: float) -> int:
    return round((decimal - 1) * 100) if decimal >= 2 else round(-100 / (decimal - 1))


def devig(decimals: List[float]) -> List[float]:
    """Power-method de-vig for two- or three-way markets."""
    implied = [1 / d for d in decimals]
    lo, hi = 0.2, 5.0
    for _ in range(100):
        k = (lo + hi) / 2
        if sum(q ** k for q in implied) > 1:
            lo = k
        else:
            hi = k
    p = [q ** ((lo + hi) / 2) for q in implied]
    s = sum(p)
    return [x / s for x in p]


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


GAP_HALF = 0.08   # the model's say halves when it disagrees with the market by this much


def blend(p_model: float, p_market: Optional[float], w: float) -> float:
    """Logit-space blend; with no market, shrink the model toward 50%. The bigger the
    model's disagreement with the market, the more likely the model is the one that's
    wrong (stale input, unseen news), so its say shrinks smoothly with the gap: full
    near agreement, half at 8 points, about a quarter at 14."""
    if p_market is None:
        return sigmoid(w * logit(p_model))
    gap = abs(p_model - p_market)
    w = w / (1.0 + (gap / GAP_HALF) ** 2)
    return sigmoid(w * logit(p_model) + (1 - w) * logit(p_market))


# Calibration from graded results (cache "calibration", passed as slate "calibration":
# {"factors": {"nba|PROP": 0.8, "nfl|*": 1.1, "*|TOTAL": 0.9}}): multiplies the model's
# say for that sport and market. Set per run by simulate_all.
_CAL: Dict[str, float] = {}


def cal_w(sport: str, market: str) -> float:
    for k in (f"{sport}|{market}", f"{family(sport)}|{market}", f"{sport}|*", f"{family(sport)}|*", f"*|{market}"):
        if k in _CAL:
            return max(0.2, min(1.5, float(_CAL[k])))
    return 1.0


# Selection correction (Oct 2026 review). Each scan searches thousands of candidate bets
# and keeps the ones where the model disagrees most with the market, so the model's part
# of the stated edge is inflated (winner's curse): on the first two weeks' bets the book's
# own price forecast results slightly better than the model. Until closing-line value
# shows the model's view adds something, only part of its disagreement with the sharp
# market is kept: final = market + trust x (blend - market). The sharp market's own view
# (DraftKings vs Pinnacle and the other books) is kept in full. Calibration can set
# slate "calibration": {"trust": {"game": x, "prop": y}} once the evidence is in.
MODEL_TRUST = {"game": 0.0, "prop": 0.0}   # Oct 30, 2026: set to 0 (model added nothing out of sample)
_TRUST: Dict[str, float] = {}


def trusted(p_blend: float, p_market: Optional[float], market: str) -> float:
    kind = "prop" if market == "PROP" else "game"
    t = max(0.0, min(1.0, float(_TRUST.get(kind, MODEL_TRUST[kind]))))
    anchor = p_market if p_market is not None else 0.5
    return anchor + t * (p_blend - anchor)


# Early-season team ratings are mostly last season plus a handful of games, and spread
# teams about twice as far apart as the market does (moneyline board, Oct 2026). A team's
# strength starts at the market's read of the game and moves to the ratings' read as games
# accumulate: weight = games / (games + K). Games played come from the rating ("gp") or,
# when missing, from the days since the season began.
RATING_K = {"nba": 20.0, "wnba": 12.0, "ncaab": 8.0, "nfl": 6.0, "ncaaf": 5.0, "nhl": 25.0, "soccer": 10.0}
SEASON = {"nba": ((10, 20), 0.5), "wnba": ((5, 15), 0.4), "ncaab": ((11, 3), 0.25), "nfl": ((9, 9), 1 / 7), "ncaaf": ((8, 28), 1 / 7),
          "nhl": ((10, 6), 0.48), "soccer": ((8, 14), 0.2)}


PRESEASON_DAYS = 75   # a game this close before the usual start date belongs to the new season


# Soccer leagues whose seasons don't start in August (keyed by the odds feed's sport_key).
SOCCER_SEASON = {"soccer_usa_mls": ((2, 21), 0.14), "soccer_mexico_ligamx": ((7, 10), 0.17)}


def _games_played(rating: dict, sport: str, start: Optional[str], sport_key: Optional[str] = None) -> float:
    gp = rating.get("gp") if isinstance(rating, dict) else None
    if isinstance(gp, str):
        try:
            gp = float(gp)
        except ValueError:
            gp = None
    if isinstance(gp, (int, float)) and not isinstance(gp, bool) and gp >= 0:
        return float(gp)
    md, rate = SOCCER_SEASON.get(str(sport_key or ""), SEASON.get(sport, SEASON.get(family(sport), ((1, 1), 0.0))))
    try:
        day = datetime.fromisoformat(str(start).replace("Z", "+00:00")).date()
    except (TypeError, ValueError):
        day = datetime.now(timezone.utc).date()
    s = date(day.year, *md)
    if day < s:
        if (s - day).days <= PRESEASON_DAYS:
            return 0.0      # opening week / preseason just before the usual start date: no games yet
        s = date(day.year - 1, *md)
    return max(0.0, (day - s).days * rate)


def rating_weight(ratings: dict, home: str, away: str, sport: str, start: Optional[str],
                  sport_key: Optional[str] = None) -> float:
    k = RATING_K.get(sport, RATING_K.get(family(sport), 10.0))
    gp = min(_games_played(ratings.get(home) or {}, sport, start, sport_key),
             _games_played(ratings.get(away) or {}, sport, start, sport_key))
    return gp / (gp + k)


# Doubt about the inputs themselves (a team's true strength, a player's true average),
# pregame: (margin pts, total pts, player-average spread as a fraction). Each simulation
# draws its own version, so confident calls built on uncertain inputs get pulled in.
INPUT_SD = {"nba": (4.0, 5.0, 0.08), "nfl": (3.0, 3.5, 0.12), "ncaaf": (5.0, 5.0, 0.12), "nhl": (0.10, None, 0.10),
            "soccer": (0.10, None, 0.10)}
# How many games' worth the season baseline counts against a player's last few games
# (prop "recent": {"n": 3, "mean": x}): NBA last 3 get 3/(8+3) = 27% of the say.
RECENT_PRIOR = {"nba": 8.0, "nfl": 4.0, "ncaaf": 4.0, "soccer": 6.0, "nhl": 8.0}


# ============================================================================
# Sport constants, injury-status priors, prop defaults
# ============================================================================

SPORT = {
    "nba": {"margin_sd": 12.0, "total_sd": 17.0, "hfa": 2.0, "league_total": 228.0,
            "blowout": 18.0, "trim": 0.88, "poss": 0.6, "late_sd": 3.0},
    "nfl": {"margin_sd": 13.5, "total_sd": 10.5, "hfa": 1.5, "league_total": 45.0,
            "blowout": 21.0, "trim": 0.85, "poss": 2.0, "late_sd": 4.0},
    "soccer": {"tempo_sd": 0.12, "home_goals": 1.50, "away_goals": 1.20},
    # WNBA: 40-minute games, lower totals; same structure as the NBA.
    "wnba": {"margin_sd": 11.0, "total_sd": 14.5, "hfa": 2.0, "league_total": 164.0,
             "blowout": 16.0, "trim": 0.88, "poss": 0.6, "late_sd": 3.0},
    # College football: wider margins and totals than the NFL.
    "ncaaf": {"margin_sd": 16.0, "total_sd": 13.0, "hfa": 2.5, "league_total": 54.0,
              "blowout": 24.0, "trim": 0.82, "poss": 2.0, "late_sd": 4.5},
    # NHL: goals are rare and Poisson-like, as in soccer, but there is no draw: a game tied
    # after regulation goes to 3-on-3 overtime then a shootout, and the winner is credited
    # one goal (moneyline, puck line and total all settle including it). home/away_goals
    # are league-average goals per team per regulation game; ot_edge is how much of the
    # teams' strength gap carries into overtime/shootout (mostly a coin flip).
    "nhl": {"tempo_sd": 0.10, "home_goals": 3.10, "away_goals": 2.90, "ot_edge": 0.35},
    # College basketball (Dec 3, 2026): 40-minute games, wider talent gaps and bigger home edge
    # than the NBA. Priced off the market like everything else; the shape matters for props.
    "ncaab": {"margin_sd": 11.5, "total_sd": 15.0, "hfa": 3.2, "league_total": 145.0,
              "blowout": 20.0, "trim": 0.85, "poss": 0.6, "late_sd": 3.0},
}
# Sports that share another sport's player-stat model and injury priors.
SPORT_FAMILY = {"wnba": "nba", "ncaaf": "nfl", "ncaab": "nba"}
SPORT_NAMES = {"nba": "NBA", "wnba": "WNBA", "nfl": "NFL", "ncaaf": "College football", "ncaab": "College basketball",
               "soccer": "Soccer", "tennis": "Tennis", "nhl": "NHL"}

PLAY_PROB = {
    "nba": {"out": 0.0, "doubtful": 0.15, "questionable": 0.50, "game-time decision": 0.55,
            "day-to-day": 0.65, "probable": 0.85, "available": 1.0},
    "nfl": {"out": 0.0, "ir": 0.0, "doubtful": 0.08, "questionable": 0.70,
            "limited": 0.85, "full": 0.97, "available": 1.0},
    "soccer": {"out": 0.0, "suspended": 0.0, "doubtful": 0.25, "doubt": 0.50,
               "late fitness test": 0.55, "available": 1.0},
    "nhl": {"out": 0.0, "ir": 0.0, "ltir": 0.0, "suspended": 0.0, "doubtful": 0.15, "questionable": 0.50,
            "game-time decision": 0.55, "day-to-day": 0.60, "probable": 0.85, "available": 1.0},
}

# stat -> (distribution, correlation with own team's margin, with game total)
DEFAULTS = {
    "nba": {"PTS": ("normal", 0.15, 0.35), "REB": ("normal", 0.10, 0.15),
            "AST": ("normal", 0.15, 0.30), "3PM": ("poisson", 0.10, 0.25),
            "PRA": ("normal", 0.15, 0.35),
            # Nov 19, 2026: the other stats the books and the pick'em apps post. Field goals made
            # follow the scoring night (and so the game total); free throws made, steals, blocks
            # and turnovers are small counts with more spread than a plain Poisson; the two-stat
            # combos sit between their parts.
            "FGM": ("normal", 0.12, 0.33), "FTM": ("poisson", 0.10, 0.20),
            "PR": ("normal", 0.15, 0.32), "PA": ("normal", 0.15, 0.35), "RA": ("normal", 0.12, 0.22),
            "STL": ("poisson", 0.05, 0.10), "BLK": ("poisson", 0.05, 0.05), "STL_BLK": ("poisson", 0.05, 0.10),
            "TO": ("poisson", -0.05, 0.15)},
    "nfl": {"PASS_YDS": ("normal", -0.15, 0.45), "PASS_TD": ("poisson", 0.10, 0.45),
            "PASS_ATT": ("normal", -0.30, 0.20), "COMP": ("normal", -0.20, 0.30),
            "INT": ("poisson", -0.20, 0.00), "RUSH_YDS": ("normal", 0.25, 0.20),
            "RUSH_ATT": ("normal", 0.35, 0.10), "REC": ("poisson", -0.05, 0.30),
            "REC_YDS": ("normal", -0.05, 0.40), "ANY_TD": ("poisson", 0.10, 0.45),
            # Kickers (Nov 19, 2026): field goals made come from drives that stall in range, so they
            # rise only a little with scoring; extra points and kicking points follow the team's
            # touchdowns (the total, and a lead). Yardage combos sit between their parts.
            "FGM": ("poisson", 0.10, 0.15), "PAT": ("poisson", 0.25, 0.45), "KICK_PTS": ("normal", 0.20, 0.35),
            "RUSH_REC_YDS": ("normal", 0.15, 0.30), "PASS_RUSH_YDS": ("normal", -0.10, 0.45)},
    "soccer": {"GOALS": ("thin", 0.0, 0.0), "ASSISTS": ("thin", 0.0, 0.0),
               "SOT": ("poisson", 0.10, 0.30), "SHOTS": ("poisson", 0.05, 0.30)},
    # NHL: goals/assists/points are a share of the team's simulated goals ("thin"); shots on
    # goal rise with pace (total) and a little when trailing (chasing); a goalie's saves rise
    # when his team is outshot (negative with own margin) and with pace.
    "nhl": {"GOALS": ("thin", 0.0, 0.0), "AST": ("thin", 0.0, 0.0), "PTS": ("thin", 0.0, 0.0),
            "SOG": ("poisson", -0.05, 0.30), "BLOCKS": ("poisson", -0.15, 0.10),
            "SAVES": ("normal", -0.30, 0.35)},
}


# Teammate links beyond the game script: a QB and his receivers share one passing night
# (volume, protection, the defense's coverage), his backs share the rushing night, and
# NBA teammates share a team's shooting/flow night. Each stat loads on a team-level
# channel drawn once per team per simulation, so a QB's yards and his WR1's yards move
# together in the simulations, and a stack or same-game parlay is priced from that joint
# chance. Singles are unchanged: the channel is folded into the player's own noise, so
# every prop's marginal distribution (and its probability) stays exactly as before.
# stat -> (channel, loading)
TEAM_CHANNEL = {
    "nfl": {"PASS_YDS": ("pass", 0.45), "PASS_TD": ("pass", 0.35), "PASS_ATT": ("pass", 0.30),
            "COMP": ("pass", 0.40), "INT": ("pass", -0.10), "REC": ("pass", 0.30), "REC_YDS": ("pass", 0.35),
            "ANY_TD": ("pass", 0.15), "RUSH_YDS": ("rush", 0.35), "RUSH_ATT": ("rush", 0.35),
            "RUSH_REC_YDS": ("rush", 0.20), "PASS_RUSH_YDS": ("pass", 0.45)},
    "nba": {"PTS": ("offense", 0.18), "AST": ("offense", 0.25), "3PM": ("offense", 0.22),
            "PRA": ("offense", 0.18), "REB": ("offense", 0.0),    # WNBA uses these too
            "FGM": ("offense", 0.18), "FTM": ("offense", 0.10), "PR": ("offense", 0.15),
            "PA": ("offense", 0.20), "RA": ("offense", 0.10)},
    "soccer": {"SOT": ("attack", 0.20), "SHOTS": ("attack", 0.20), "GOALS": ("attack", 0.20)},
    # NHL: linemates share a line's night (a center's assists and his winger's goals).
    "nhl": {"SOG": ("offense", 0.20), "GOALS": ("offense", 0.0), "AST": ("offense", 0.0), "PTS": ("offense", 0.0)},
}


# Stats added Nov 19, 2026 whose simulated shape has no graded record behind it yet. The Nov 7
# review found that the largest claimed pick'em edges came from stretching a sportsbook price to
# a different app line with the simulation's shape, and that those entries lost. So for these
# stats a pick'em line is only given a market chance when a sportsbook prices that exact line
# (its main line, or a two-way alternate line): no stretching. Config.unproven_same_line turns
# the rule off for a backtest; take a stat out of here once its leg records show the shape holds.
UNPROVEN_STATS = {
    "nba": {"FGM", "FTM", "PR", "PA", "RA", "STL", "BLK", "STL_BLK", "TO"},
    "nfl": {"FGM", "PAT", "KICK_PTS", "RUSH_REC_YDS", "PASS_RUSH_YDS"},
}


def _team_channel(ctx: dict, team: Optional[str], chan: str) -> np.ndarray:
    """One standard-normal draw per (team, channel) per game, shared by its players."""
    store = ctx.setdefault("chan", {})
    key = (team, chan)
    if key not in store:
        store[key] = ctx["rng"].standard_normal(ctx["n"])
    return store[key]


def default_sd(sport: str, stat: str, mean: float) -> float:
    sport = SPORT_FAMILY.get(sport, sport)
    table = {
        ("nba", "PTS"): max(5.0, 0.27 * mean), ("nba", "REB"): 0.30 * mean + 1.0,
        ("nba", "AST"): 0.33 * mean + 0.8, ("nba", "PRA"): max(6.0, 0.22 * mean),
        ("nba", "FGM"): 0.27 * mean + 0.9, ("nba", "PR"): max(5.5, 0.24 * mean),
        ("nba", "PA"): max(5.5, 0.25 * mean), ("nba", "RA"): 0.28 * mean + 1.2,
        ("nfl", "KICK_PTS"): 0.35 * mean + 1.0, ("nfl", "RUSH_REC_YDS"): 0.42 * mean + 8,
        ("nfl", "PASS_RUSH_YDS"): 0.21 * mean + 16,
        ("nfl", "PASS_YDS"): 0.22 * mean + 15, ("nfl", "PASS_ATT"): 0.15 * mean + 2,
        ("nfl", "COMP"): 0.15 * mean + 1.5, ("nfl", "RUSH_YDS"): 0.40 * mean + 8,
        ("nfl", "RUSH_ATT"): 0.25 * mean + 1, ("nfl", "REC_YDS"): 0.55 * mean + 6,
        ("nhl", "SAVES"): 0.22 * mean + 3.0, ("nhl", "SOG"): 0.45 * mean + 0.8,
    }
    return table.get((sport, stat), 0.30 * mean + 1.0)


# Starting priors for qualitative factors: (category, situation, effect, total_effect).
# NBA/NFL in points, soccer in goals. Tune from your own results over time.
QUALITATIVE_PRIORS = {
    "nba": [
        ("rest", "Second night of a back-to-back", -1.5, -1.0),
        ("rest", "Third game in four nights", -1.0, -1.0),
        ("travel", "Long trip across 3 time zones", -0.5, 0.0),
        ("altitude", "Visiting Denver or Utah on short rest", -0.5, 0.0),
        ("motivation", "Tanking or eliminated late in the season", -2.0, 0.0),
        ("motivation", "Seeding locked, stars likely to rest", -2.5, 0.0),
        ("schedule", "Letdown after emotional win / lookahead spot", -0.5, 0.0),
        ("coaching", "New head coach or system (use sd=2, effect 0)", 0.0, 0.0),
        ("chemistry", "Several new starters integrating (use sd)", 0.0, 0.0),
    ],
    "nfl": [
        ("qb", "Backup QB starting", -5.0, -2.5),
        ("rest", "Coming off a bye", 0.75, 0.0),
        ("rest", "Road team on a Thursday short week", -0.75, 0.0),
        ("travel", "West-coast team in a 1 p.m. ET kickoff", -1.0, 0.0),
        ("weather", "Sustained wind 15+ mph (also cut passing ~8%)", 0.0, -3.0),
        ("weather", "Heavy rain or snow", 0.0, -2.0),
        ("oline", "Two or more starting offensive linemen out", -1.5, -1.0),
        ("coaching", "Interim head coach or new play-caller (use sd=2)", 0.0, 0.0),
        ("motivation", "Eliminated / resting starters in Weeks 17-18", -3.0, 0.0),
        ("divisional", "Divisional rematch (familiarity)", 0.0, -1.0),
    ],
    "soccer": [
        ("rotation", "Heavy rotation expected (cup or European midweek)", -0.20, -0.10),
        ("rest", "3 or fewer days' rest vs opponent with 5+", -0.10, 0.0),
        ("motivation", "Relegation six-pointer or title-race urgency", 0.10, 0.0),
        ("motivation", "Nothing to play for late in the season", -0.10, 0.10),
        ("manager", "New-manager bounce (first three matches)", 0.10, 0.0),
        ("derby", "Derby or rivalry (use sd=0.2)", 0.0, -0.15),
        ("weather", "Heavy rain or strong wind", 0.0, -0.15),
        ("travel", "Long midweek European away trip", -0.08, 0.0),
    ],
}

QUALITATIVE_PRIORS["wnba"] = [
    ("rest", "Second game in two days / short playoff turnaround", -1.0, -1.0),
    ("travel", "Cross-country flight between playoff games", -0.5, 0.0),
    ("motivation", "Elimination game for one team", 1.0, 0.0),
    ("series", "Home team after a lopsided loss in the series (adjustment game)", 0.5, 0.0),
    ("rotation", "Star playing through a listed injury (use sd=2)", -1.0, -0.5),
]
QUALITATIVE_PRIORS["ncaaf"] = [
    ("qb", "Backup QB starting", -7.0, -3.0),
    ("motivation", "Rivalry game (wider outcomes, use sd=3)", 0.0, 0.0),
    ("schedule", "Lookahead spot before a big rival", -1.5, 0.0),
    ("travel", "Long road trip / early kickoff for a West-coast team", -1.0, 0.0),
    ("weather", "Sustained wind 15+ mph", 0.0, -4.0),
    ("motivation", "Coach fired midseason (use sd=3)", 0.0, 0.0),
]
for _s, _fam in SPORT_FAMILY.items():
    PLAY_PROB.setdefault(_s, PLAY_PROB[_fam])
    DEFAULTS.setdefault(_s, DEFAULTS[_fam])


def family(sport: str) -> str:
    return SPORT_FAMILY.get(sport, sport)


# Pick'em payout tables: platform -> entry type -> picks -> {losses: multiplier}.
# These change; verify in each app and override with the slate's "payouts" key.
PICKEM_PAYOUTS = {
    "Underdog": {
        "champions_ca": {2: {0: 3.0}, 3: {0: 6.0}, 4: {0: 10.0}, 5: {0: 20.0}, 6: {0: 35.0}},
        "standard": {2: {0: 3.5}, 3: {0: 6.5}, 4: {0: 12.0}, 5: {0: 20.0}, 6: {0: 35.0}},
        "flex": {3: {0: 3.25, 1: 1.09}, 4: {0: 6.0, 1: 1.4}, 5: {0: 10.0, 1: 2.5},
                 6: {0: 25.0, 1: 2.6, 2: 0.25}},
    },
    "PrizePicks": {
        "power": {2: {0: 3.0}, 3: {0: 6.0}, 4: {0: 10.0}, 5: {0: 20.0}, 6: {0: 37.5}},
        "flex": {3: {0: 3.0, 1: 1.0}, 4: {0: 6.0, 1: 1.5}, 5: {0: 10.0, 1: 2.0, 2: 0.4},
                 6: {0: 25.0, 1: 2.0, 2: 0.4}},
    },
}

# Promo types the engine prices (see evaluate_promos):
#   DraftKings  profit_boost  value = % added to winnings, max_stake, applies, min_legs, min_odds
#               bonus_bet     value = $ amount; stake is not returned on a win
#   Underdog /  entry_boost   value = % added to winnings on a winning entry, max_stake
#   PrizePicks  free_entry    value = $ amount; stake is not returned
#               loss_refund   losses refunded as bonus entries (PrizePicks Flex Friday);
#                             value = $ cap (0 = no cap), max_stake
# Discounted lines and "free picks" (Taco Tuesday, free squares, Underdog discounts)
# are just better lines: enter them as ud_line / pp_line with "ud_promo"/"pp_promo": true.


# ============================================================================
# Configuration and result types
# ============================================================================


@dataclass
class Config:
    sims: int = 50_000
    seed: int = 7
    model_weight: float = 0.35
    nomarket_weight: float = 0.50
    def_shrink: float = 0.5           # defense factor exponent (1 = take at face value)
    one_sided_vig: float = 0.07       # assumed margin on one-sided markets (anytime TD/scorer)
    stale_sd_per_12h: float = 1.0     # points per 12h of report age (soccer: x0.04 log-rate)
    opening_sd: float = 1.5           # extra margin SD on opening night / week 1
    kelly_fraction: float = 0.25
    max_stake_pct: float = 0.02
    max_parlay_legs: int = 2          # Oct 2026 review: each extra leg compounds DraftKings' margin (2 legs ~8%, 3 ~12%)
    # Oct 30, 2026 (user's choice: more picks, more risk): bars lowered from +3% / +5% / +8%
    # and the pick'em buffer from +2 points to -1.5. On last week's 31 scans this gave about
    # 1.4 picks a day instead of none. Closing-line value tells whether it pays.
    single_min_ev: float = 0.02   # Oct 30 review: market-only edge of at least +2% (with trust 0, ev = market edge)
    parlay_min_ev: float = 0.03
    ud_min_ev: float = 0.03           # pick'em entries: market-only entry EV (see find_pickem_entries)
    pick_min_p: float = 0.0           # pick'em: only picks at least this likely (Pocket Rockets uses 0.62)
    min_info: float = 0.80
    profile: str = "core"
    min_single_decimal: float = 1.0   # risky profile: only longer prices
    min_parlay_decimal: float = 1.0
    parlay_leg_min_ev: float = 0.0    # every parlay leg must beat this on its own
    parlay_legs_per_game: int = 4
    parlay_max_games: int = 16
    pickem_pool: int = 20             # best picks considered for pick'em entries
    live_model_weight: float = 0.45   # in-game: score + clock + pregame strength is a strong model
    live_max_odds_age_s: float = 120  # live prices older than this are never alerted
    live_cons_max_age_s: float = 90   # other books' live prices older than this don't count as a check
    live_cons_slack_s: float = 20     # ...or older than DraftKings' own price by more than this
    live_max_ml_per_game: int = 1     # one live moneyline/spread/total ticket per game per scan
    singles_checked_only: bool = False  # a single needs fresh other-book prices to alert (live profile)
    live_props_only: bool = False     # live profile: alert player props only (game lines are priced, never alerted)
    max_gap_live: float = 0.10
    max_parlay_alerts: int = 3        # best few only, so near-duplicate tickets don't flood alerts
    max_entry_alerts: int = 3         # per pick'em app
    # A model that disagrees with a liquid market by more than this is far more
    # likely to have bad inputs (or the market has news you haven't seen) than a
    # real edge. Such legs are flagged CHECK INPUTS and never alerted.
    max_gap_game: float = 0.10
    max_gap_prop: float = 0.15
    # Dec 16, 2026 red flags on player props (Quentin Grimes PRA): a prop whose line is more
    # than 30% (and 2 units) away from the player's own baseline, or one with no sharp price
    # and no player stats, is held as "check inputs" and never alerted.
    flag_line_rel: float = 0.30
    flag_line_abs: float = 2.0
    ud_payouts: str = "champions_ca"
    pp_payouts: Tuple[str, ...] = ("power", "flex")
    ud_max_per_game: int = 2
    # The user's rule: only moneylines are recommended as single bets. Any other edge
    # (spread, total, player prop) is only alerted combined into a parlay, a same-game
    # parlay or an entry, with every leg listed.
    singles_ml_only: bool = True
    # ...and game totals (over/under the game's total points or goals): the user asked for
    # them as straight bets too (Oct 30, 2026). Same bars and sharp-market veto as moneylines.
    single_markets: Tuple[str, ...] = ("ML", "DRAW", "TOTAL")
    max_per_game_alerts: int = 2      # tickets touching one game, per model
    # Leg filters (used by the "safe" profile; defaults switch them off)
    leg_min_p: float = 0.0            # every parlay leg at least this likely
    max_parlay_decimal: float = 1e9   # parlay payout cap
    legs_checked_only: bool = False   # every leg must have other books' price to check against
    pregame_only: bool = False
    max_combo_alerts: int = 3         # parlays built from the picks, per model
    max_promo_picks: int = 1          # apps allow one discounted pick per entry
    # Chance per game that a player leaves early (injury, ejection, foul trouble) and ends
    # well short of his usual line. Matters most for near-free lines like "0.5 points".
    early_exit: Tuple[Tuple[str, float], ...] = (("nba", 0.012), ("wnba", 0.012), ("ncaab", 0.015), ("nfl", 0.02),
                                                 ("ncaaf", 0.02), ("soccer", 0.02))
    # Profitability rules (Oct 2026 review: long-shot 5-6 pick entries went 0-10 while
    # likelier singles carried the profit). Every alerted ticket must have a real chance
    # to cash; big entries only as Flex (pays with a miss).
    ud_sizes: Tuple[int, ...] = (2, 3)          # Power / Champions entry sizes
    flex_sizes: Tuple[int, ...] = ()            # Flex entry sizes (none: 3-pick Flex needs 57.7% a pick, 5+ picks went 0-16)
    min_hit_dk: float = 0.30          # DraftKings single/parlay/SGP: chance it wins
    min_paid_pickem: float = 0.10     # pick'em entry: chance it pays at least the stake back (0.18 blocked +4-9% 3-picks; review 3)
    promo_min_ev: float = 0.02        # promo use must be at least +2% on the stake
    promo_max_legs: int = 3
    bonus_credit_value: float = 0.7   # cash value of $1 in bonus/site credit
    # Pick'em is priced against the sharp market (Oct 2026 review): every pick in an entry
    # must clear that entry's break-even chance per pick (2-pick 3x: 57.7%, 3-pick 6x: 55.0%)
    # on the market's chance alone, give or take the buffer (since Oct 30 a pick may sit up
    # to 1.5 points under break-even when the model's read lifts the entry over the EV bar).
    pick_buffer: float = 0.0          # unused since the whole-entry gate (kept for old slate configs)
    pick_unchecked_extra: float = 0.015   # a pick priced from DraftKings alone counts 1.5 points lower
    pick_min_mkt: float = 0.50        # every pick at least a coin flip on the market's numbers
    # Nov 27, 2026: player overs (Over / More / Higher) hit 50.7% against 57.6% priced over 217
    # graded legs, and the ones the sharp market priced under 58% hit about 47%. A player over
    # now qualifies only when the sharp market itself prices it at this chance or better
    # (unders keep the bars above). 0 turns the rule off. Re-check at the Dec 24 review.
    over_min_p: float = 0.58
    max_shared_picks: int = 1         # two alerted entries share at most one pick
    low_line_max: float = 1.5         # app lines this low (0.5, 1.5) are only priced with a sharp quote at that line
    unproven_same_line: bool = True   # UNPROVEN_STATS: a pick'em line is priced only where a sportsbook prices that line
    # Exposure across the whole book, counting tickets still open from earlier scans
    # (slate "open_tickets"): one misread game or player costs a few stakes, not a pile.
    max_open_per_game: int = 3
    # Dec 5, 2026 (user, after Tejada/Queta/Ausar each sank two tickets and two games that ran
    # 15-22 points over their totals sank several): one open ticket per player, and at most 3
    # legs from any one game across the whole open book.
    max_open_per_player: int = 1
    max_legs_per_game: int = 3
    # No two unders (Under / Less / Lower) from the same game inside one entry or parlay: a game
    # that runs hot sinks both together.
    no_same_game_unders: bool = True
    # College player props are priced from DraftKings alone (no sharp book, no injury list, no
    # player stats): off until a second book prices them. College game lines stay on.
    prop_skip_sports: Tuple[str, ...] = ("ncaab", "ncaaf")
    # Dec 3, 2026 (user): Underdog and PrizePicks come first, DraftKings second. Pick'em entries
    # are ordered ahead of DraftKings tickets (so they get the exposure caps first), each scan
    # adds at most max_dk_alerts new DraftKings tickets, and at most max_open_dk of the open
    # book is DraftKings. The bars themselves are unchanged. Promos are exempt.
    pickem_first: bool = True
    max_dk_alerts: int = 1
    max_open_dk: int = 4
    max_open_total: int = 10
    # Dec 3, 2026 (user's request): hockey is turned off (29 hockey-only tickets -1.0 unit, 153
    # tickets with a hockey leg -12 units). Games of these sports are skipped, not simulated.
    skip_sports: Tuple[str, ...] = ("nhl",)
    # Pricing inside one book (Dec 3, 2026): DraftKings' alternate prop lines. A rung other books
    # also price at the same number ("direct") is checked against them; a rung priced only by
    # stretching the main line with the simulated shape needs a bigger edge.
    alt_extra_direct: float = 0.01
    alt_extra_stretched: float = 0.04
    # Dec 3, 2026: a "stretched" rung (no other book prices that number; extended from the main
    # line) is listed in alt_edges only, never put in a parlay or same-game parlay: it is the
    # least reliable price, it made 1.6x parlays out of -350 favorites, and it slipped past the
    # overs bar. Rungs another book prices ("direct") can still go in tickets.
    alt_stretched_in_tickets: bool = False
    alt_max_stretch_sd: float = 1.0   # rungs further than this many SDs from the main line are left out
    # Arbitrage (Dec 3, 2026): both sides of one market at different books/exchanges for a
    # guaranteed profit. Exchanges charge a fee on winnings that the feed's prices don't show.
    arb_min_margin: float = 0.005
    exchange_fee: float = 0.02
    user_books: Tuple[str, ...] = ("draftkings",)
    # Middles (Dec 3, 2026): an open DraftKings single whose line has since moved, so the other
    # side at the new number leaves a window where both bets win.
    middle_min_window: float = 0.06
    middle_min_hedge_ev: float = -0.05
    # Correlated pick'em (Dec 3, 2026): picks in the same game are priced jointly with the
    # correlations measured from ESPN box scores (CORR_TABLE) instead of as independent.
    use_corr: bool = True
    corr_draws: int = 40_000


# The riskier "Royal Flush" model: same simulations and safety checks, lower EV bars,
# longer prices, bigger parlays and pick'em entries, and more room for live dislocations.
PROFILES = {
    "core": {},
    # Retired Oct 30, 2026 (one book): kept dormant so they can be brought back. run() no
    # longer runs them; replace(cfg, **PROFILES["risky"]) still works for a backtest.
    # model_weight 0.55 (vs 0.35): the model gets about half the say against the market
    # instead of about a third, so its own read moves prices more. Singles any price down
    # to -200 (favorites allowed); parlays still need 4x.
    "risky": dict(profile="risky", single_min_ev=0.025, parlay_min_ev=0.025, ud_min_ev=0.03,
                  promo_min_ev=0.01, min_single_decimal=1.45, min_parlay_decimal=2.5,
                  model_weight=0.55, live_model_weight=0.60,
                  max_parlay_legs=3, parlay_leg_min_ev=0.0, parlay_legs_per_game=2,
                  parlay_max_games=14, ud_sizes=(2, 3), flex_sizes=(3,), max_gap_live=0.15,
                  min_hit_dk=0.25, min_paid_pickem=0.15),
    # "Pocket Rockets" (profile "safe"): the most conservative model. Two legs paying about 2x-3x,
    # from two different games, each leg at least 62% to hit with the model and the market in
    # range, pregame only. Two forms: a 2-leg DraftKings parlay (1.8x-2.4x) from any market
    # (moneylines, props, totals) where DraftKings' price carries an edge, and a 2-pick
    # Underdog/PrizePicks entry at 3x (two 62% picks = 38% x 3 = +15%). The first week's
    # version wanted two DraftKings favorites that both the model and the sharp books priced
    # above DraftKings: across 10 slates and 58 heavy favorites that never happened once,
    # because favorites are the lines books price tightest. The safe product has to be
    # built from the lines the apps misprice. Even so, these lose more often than not.
    "safe": dict(profile="safe", single_min_ev=9.0, min_single_decimal=99.0, parlay_min_ev=0.02,
                 parlay_leg_min_ev=0.0, max_parlay_legs=2, min_parlay_decimal=1.8, max_parlay_decimal=2.4,
                 leg_min_p=0.62, legs_checked_only=True, pregame_only=True, min_hit_dk=0.38,
                 parlay_legs_per_game=3, parlay_max_games=20, max_parlay_alerts=3,
                 ud_sizes=(2,), flex_sizes=(), ud_min_ev=0.05, pick_min_p=0.62, min_paid_pickem=0.36,
                 singles_ml_only=True),
    # The in-game model (Live tab): only games in progress. Same simulation and blend as
    # the other models, with live strength from the score, clock, possession, red cards
    # and pregame prices. 20,000 simulations per game keeps a full live board to about a
    # second (probabilities within about +/-0.4 points). Pick'em apps don't take live
    # entries, so it prices DraftKings live singles and small live parlays only.
    # Oct 2026 review: early live picks leaned on pregame strength and ignored what was
    # happening in the game (favorites trailing stayed "underpriced", fast-paced games got
    # unders). Now the model updates on the game so far, gets less say against the live
    # market (more without other books to check against), and needs a bigger edge.
    "live": dict(profile="live", sims=20_000, single_min_ev=0.04, parlay_min_ev=0.07,
                 max_parlay_legs=2, parlay_leg_min_ev=0.02, parlay_legs_per_game=2,
                 parlay_max_games=10, max_parlay_alerts=2, ud_sizes=(), flex_sizes=(), max_gap_live=0.08,
                 max_gap_prop=0.10, live_model_weight=0.30, singles_checked_only=True, live_props_only=True,
                 singles_ml_only=False),   # live: props are the bet, on their own
}


@dataclass
class Leg:
    game_id: str
    sport: str
    market: str
    group: str
    label: str
    odds: Optional[float]
    p_market: Optional[float]
    p_model: float
    p_final: float
    hits: np.ndarray = field(repr=False)
    info: float = 1.0
    verified: bool = True
    underdog: bool = False
    live: bool = False
    checked: bool = True     # other books' price available to check DraftKings against
    # Chance the bet pushes (whole-number line on a discrete score: stake returned). The
    # probabilities above are then conditional on no push, like the de-vigged market.
    push: float = 0.0
    team: Optional[str] = None   # player props: the player's team (for documented correlations)
    alt: str = ""                # DraftKings alternate rung: "direct" (other books price it) or "stretched"
    main_line: Optional[float] = None
    flag: str = ""               # red flag (Dec 16, 2026): held as check inputs, never alerted

    @cached_property
    def decimal(self) -> Optional[float]:
        return dec(self.odds) if self.odds is not None else None

    @property
    def ev(self) -> Optional[float]:
        if self.odds is None:
            return None
        return (1 - self.push) * (self.p_final * self.decimal - 1)


@dataclass
class Pick:
    game_id: str
    sport: str
    label: str
    group: str
    p: float
    hits: np.ndarray = field(repr=False)
    mult: float = 1.0
    suspect: bool = False
    platform: str = "Underdog"
    info: float = 1.0
    promo: bool = False                 # discounted / free-square line
    max_stake: Optional[float] = None   # the app's stake cap on this promo line
    team: Optional[str] = None          # the player's team (entries need 2+ teams)
    player: Optional[str] = None        # the apps allow each player once per entry
    # The sharp market's own chance for this pick at the app's line (no model): the
    # market-only distribution translated from the sportsbook line to the app's line.
    p_mkt: Optional[float] = None
    mkt_checked: bool = False           # that market had other books (not DraftKings alone)
    p_model: Optional[float] = None     # the model's own chance at the app's line (recorded, not used)
    flag: str = ""                      # red flag (Dec 16, 2026): held as check inputs


def _rate(hits: np.ndarray) -> float:
    v = hits[hits >= 0]
    return float(v.mean()) if v.size else 0.0


def _anchor_shift(vals: np.ndarray, line: float, p_target: float) -> float:
    """Shift that makes P(vals + shift > line) equal p_target."""
    if vals.size == 0:
        return 0.0
    p_target = min(max(p_target, 0.001), 0.999)
    return float(line - np.quantile(vals, 1 - p_target))


def _extra_var(g: dict, cfg: Config, unit: float = 1.0) -> float:
    v = (cfg.stale_sd_per_12h * unit * float(g.get("report_age_hours", 0)) / 12) ** 2
    v += sum(float(s) ** 2 for s in (g.get("roster_churn") or {}).values())
    if g.get("opening"):
        v += (cfg.opening_sd * unit) ** 2
    return v


def _sample_injuries(g: dict, sport: str, n: int, rng) -> list:
    out = []
    for inj in g.get("injuries", []):
        p = PLAY_PROB[sport].get(str(inj.get("status", "questionable")).lower(), 0.6)
        out.append((inj, p, rng.random(n) >= p))
    return out


def _sample_factors(g: dict, n: int, rng) -> list:
    out = []
    for f in g.get("factors", []):
        c = float(f.get("confidence", 0.6))
        out.append((f, c, rng.random(n) < c))
    return out


def _sitting(inj_samples: list, n: int) -> Dict[str, np.ndarray]:
    m: Dict[str, np.ndarray] = {}
    for inj, _, sits in inj_samples:
        m[inj["player"]] = m.get(inj["player"], np.zeros(n, bool)) | sits
    return m


def _has_prices(m, *keys) -> bool:
    """A market dict that actually carries every price named (not just its line)."""
    return isinstance(m, dict) and all(m.get(k) is not None for k in keys)


def _ratings_ok(ratings: dict, teams, keys) -> bool:
    return all(isinstance(ratings.get(t), dict) and all(ratings[t].get(k) is not None for k in keys) for t in teams)


def _live_consensus(g: dict, cfg: Config, live) -> dict:
    """Other books' prices. In-game, other books' prices are only a check on DraftKings when
    they are at least as fresh as DraftKings' own: a stale "consensus" makes a current
    DraftKings price look like a lag (the live scan's worst losses came from exactly that).
    Too old: ignore it, and the market reference is DraftKings' own de-vigged price."""
    cons = dict(g.get("consensus") or {})
    if live and cons.get("ml"):
        dk_age = float(live.get("odds_age_s") or g.get("odds_age_s") or 0)
        c_age = cons.get("ml_age_s")
        if c_age is None or float(c_age) > max(cfg.live_cons_max_age_s, dk_age + cfg.live_cons_slack_s):
            cons.pop("ml", None)
    return cons


def _prices_fresh(g: dict, cfg: Config, live) -> bool:
    """Alertable at all: pregame, or live with fresh odds and a clock. No DraftKings price
    for this game (feed "verified": false), or a live game without its clock: price it for
    reference but never alert it."""
    fresh = not live or float(live.get("odds_age_s") or 0) <= cfg.live_max_odds_age_s
    return fresh and bool(g.get("verified", True)) and (not live or "remaining_frac" in live)


def game_finished(g: dict) -> bool:
    """A game that is over (Final clock / state, or no time left): nothing left to price."""
    live = g.get("live")
    if not isinstance(live, dict) or not live:
        return False
    txt = " ".join(str(live.get(k) or "") for k in ("clock", "state", "detail", "status")).lower()
    if re.search(r"\bfinal\b|\bpost\b|\bfull[ -]time\b|\bft\b|\bended\b", txt) or live.get("completed"):
        return True
    rf = live.get("remaining_frac")
    return rf is not None and float(rf) <= 0.001


def _goal_inputs(g: dict, cfg: Config, rng, sport: str, n: int, lh, la, home: str, away: str,
                 mkt_share: float):
    """Soccer and NHL: injuries, qualitative factors and stale-input doubt applied to the
    two teams' goal rates (shared by both sports; same draw order as before). mkt_share is
    how much of the teams' strength came from the market's price, which already reflects
    news it has seen (its priced_in share); the ratings' share reflects none of it."""
    def sgn(t):
        return 1.0 if t == home else (-1.0 if t == away else 0.0)

    inj = _sample_injuries(g, sport, n, rng)
    for i, p, sits in inj:
        priced = float(i.get("priced_in", 0.5)) * mkt_share
        delta = sits.astype(float) - (1 - p) * priced  # > 0 when absent
        imp = float(i.get("impact", 0.0))
        team = i.get("team")
        if team not in (home, away):
            continue                # unknown team: its teammates' boosts still apply, no rate shift
        is_home = team == home
        if i.get("side", "attack") == "attack":
            if is_home:
                lh -= imp * delta
            else:
                la -= imp * delta
        else:  # defender or keeper out: the opponent scores more
            if is_home:
                la += imp * delta
            else:
                lh += imp * delta
    for f, c, applies in _sample_factors(g, n, rng):
        priced = float(f.get("priced_in", 0.5)) * mkt_share
        delta = applies.astype(float) - c * priced
        eff, teff, s = float(f.get("effect", 0.0)), float(f.get("total_effect", 0.0)), sgn(f.get("team"))
        lh += (s * eff / 2 + teff / 2) * delta
        la += (-s * eff / 2 + teff / 2) * delta
        if f.get("sd"):
            noise = applies * rng.normal(0, float(f["sd"]), n)
            lh += noise / 2
            la -= noise / 2
    sd_x = math.sqrt(_extra_var(g, cfg, unit=0.04))
    if sd_x > 0:
        lh = lh * np.exp(rng.normal(0, sd_x, n) - sd_x ** 2 / 2)
        la = la * np.exp(rng.normal(0, sd_x, n) - sd_x ** 2 / 2)
    return lh, la, inj


def _push_hits(win: np.ndarray, push: np.ndarray) -> np.ndarray:
    """Hit array with pushes marked void (-1): the stake comes back, like a void."""
    return np.where(push, -1, win).astype(np.int8)


# ============================================================================
# Game simulations
# ============================================================================


# How much pregame strength counts against what has happened in the game so far, in
# "games' worth" of evidence: (margin, total). At halftime the game's own scoring rate
# gets e/(k+e) of the say, e.g. NBA margin 0.5/3.5 = 14%, NBA pace 0.5/1.5 = 33%.
LIVE_PRIOR = {"nba": (3.0, 1.0), "nfl": (2.0, 1.0), "ncaaf": (1.5, 0.8)}
LIVE_PROP_PRIOR = 1.5     # same for a player's stat rate tonight vs his baseline


def simulate_points(g: dict, sport: str, cfg: Config, rng) -> Tuple[List[Leg], List[Pick], dict]:
    """NBA or NFL game."""
    S, n = SPORT[sport], cfg.sims
    home, away = g["home"], g["away"]

    def sgn(t):
        return 1.0 if t == home else (-1.0 if t == away else 0.0)

    # Market inconsistency: when other books' prices are supplied ("consensus"), the fair
    # probability comes from them while DraftKings' own odds set the payout. A DraftKings
    # price that lags the market then shows up as positive EV.
    live = g.get("live")
    cons = _live_consensus(g, cfg, live)
    ml_ref = cons["ml"] if _has_prices(cons.get("ml"), "home", "away") else g["ml"]
    p_home_mkt, p_away_mkt = devig([dec(ml_ref["home"]), dec(ml_ref["away"])])
    mu_mkt = N.inv_cdf(p_home_mkt) * S["margin_sd"]
    tot = g.get("total") or {}
    T_mkt = float(tot.get("line", S["league_total"]))
    p_over_mkt = None
    c_t = _has_prices(cons.get("total"), "over", "under") and cons["total"].get("line") == tot.get("line")
    if _has_prices(tot, "over", "under"):
        tref = cons["total"] if c_t else tot
        p_over_mkt = devig([dec(tref["over"]), dec(tref["under"])])[0]
        T_mkt = float(tot["line"]) + N.inv_cdf(p_over_mkt) * S["total_sd"]

    ratings = g.get("ratings") or {}
    from_market = not _ratings_ok(ratings, (home, away), ("off", "def"))
    mkt_share = 1.0   # share of the teams\' strength taken from the market\'s price
    if from_market:
        mu0, T0 = mu_mkt, T_mkt
    else:
        rh, ra = ratings[home], ratings[away]
        mu_r = (rh["off"] + ra["def"]) - (ra["off"] + rh["def"]) + float(g.get("hfa", S["hfa"]))
        T_r = float(g.get("league_total", S["league_total"])) + rh["off"] + ra["def"] + ra["off"] + rh["def"]
        # Early season the ratings get only part of the say against the market's read.
        rw = rating_weight(ratings, home, away, sport, g.get("start"))
        mkt_share = 1.0 - rw
        mu0 = mu_mkt + rw * (mu_r - mu_mkt)
        T0 = T_mkt + rw * (T_r - T_mkt)

    # In-game: final margin = current lead + pregame strength scaled to the time left
    # + possession, with uncertainty shrinking as the clock runs. Built from the score and
    # pregame prices, not the live price, so an overreacting live line shows as an edge.
    f_rem = 1.0
    pre_m_ok = pre_t_ok = True   # in-game: do we know the pregame strength / total?
    if live:
        f_rem = min(1.0, max(0.002, float(live.get("remaining_frac", 1.0))))
        sc = live.get("score") or {}
        pre_m_ok = bool(g.get("pre_ml")) or not from_market
        pre_t_ok = g.get("pre_total") is not None or not from_market
        lead = float(sc.get(home, 0)) - float(sc.get(away, 0))
        pts_now = float(sc.get(home, 0)) + float(sc.get(away, 0))
        if from_market:
            pre = g.get("pre_ml")
            mu_pre = N.inv_cdf(devig([dec(pre["home"]), dec(pre["away"])])[0]) * S["margin_sd"] if pre else 0.0
            pt = g.get("pre_total")
            pt = pt.get("line") if isinstance(pt, dict) else pt
            T_pre = float(pt) if pt is not None else S["league_total"]
        else:
            mu_pre, T_pre = mu0, T0
        poss = live.get("possession")
        bump = S.get("poss", 0.0) * (1.0 if poss == home else -1.0 if poss == away else 0.0)
        # Update on the game so far: the rest of the game is a blend of the pregame
        # expectation and the rate the teams are actually playing at, with the game's own
        # evidence counting more as time passes (margin is less persistent than pace).
        e = 1.0 - f_rem
        km, kt = LIVE_PRIOR.get(family(sport), (2.5, 1.0))
        mu_rate = (km * mu_pre + lead) / (km + e)
        T_rate = (kt * T_pre + pts_now) / (kt + e)
        mu0 = lead + mu_rate * f_rem + bump
        T0 = pts_now + T_rate * f_rem
        from_market = False
        mkt_share = 0.0

    m_shift, t_shift = np.zeros(n), np.zeros(n)
    inj = _sample_injuries(g, sport, n, rng)
    for i, p, sits in inj:
        priced = float(i.get("priced_in", 0.5)) * mkt_share
        delta = -sits.astype(float) + (1 - p) * priced
        m_shift += sgn(i.get("team")) * float(i.get("impact", 0.0)) * delta
        t_shift += float(i.get("total_impact", 0.0)) * delta
    for f, c, applies in _sample_factors(g, n, rng):
        priced = float(f.get("priced_in", 0.5)) * mkt_share
        delta = applies.astype(float) - c * priced
        m_shift += sgn(f.get("team")) * float(f.get("effect", 0.0)) * delta
        t_shift += float(f.get("total_effect", 0.0)) * delta
        if f.get("sd"):
            m_shift += applies * rng.normal(0, float(f["sd"]), n)

    m_shift *= f_rem
    t_shift *= f_rem
    # Late in close games, fouling, threes and one-score swings keep outcomes wider than the
    # clock alone implies, so live margins get an uncertainty floor.
    base_var = S["margin_sd"] ** 2 * f_rem + (S.get("late_sd", 0.0) ** 2 if live else 0.0)
    # In-game, add doubt about the teams' true strength for the rest of the game (an
    # injury or foul trouble the model can't see), so it isn't overconfident early on.
    s_var = (0.25 * S["margin_sd"] * f_rem) ** 2 if live else 0.0
    t_var = (0.20 * S["total_sd"] * f_rem) ** 2 if live else 0.0
    msd = math.sqrt(base_var + s_var + _extra_var(g, cfg) * f_rem)
    z_m, z_t = rng.standard_normal(n), rng.standard_normal(n)
    margin = mu0 + m_shift + z_m * msd
    total = T0 + t_shift + z_t * math.sqrt(S["total_sd"] ** 2 * f_rem + t_var)
    if not live and not from_market:
        ims, its, _ = INPUT_SD.get(family(sport), (2.5, 3.5, 0.1))
        margin = margin + rng.normal(0, ims, n)
        total = total + rng.normal(0, its, n)
    m_var = float(margin.var())
    info = min(1.0, (base_var + (s_var if live else 0.0)) / m_var) if m_var > 0 else 1.0
    w = (cfg.live_model_weight if live else cfg.model_weight) * info
    fresh = _prices_fresh(g, cfg, live)

    legs: List[Leg] = []

    def add(market, group, label, odds, p_mkt, hit, underdog=False, checked=True):
        h = hit.astype(np.int8)
        pm = _rate(h)
        # Live without the pregame line for this market: the model has no anchor, never alert.
        ok = fresh and (pre_t_ok if market == "TOTAL" else pre_m_ok)
        # Live without other books' (fresh) price on this market: only DraftKings' own line
        # to check against, so the model gets half the say, and the leg is never alerted on
        # its own (cfg.legs_checked_only for the live profile).
        ww = w * (0.5 if live and not checked else 1.0) * cal_w(sport, market)
        legs.append(Leg(g["id"], sport, market, group, ("LIVE " if live else "") + label, odds, p_mkt, pm,
                        trusted(blend(pm, p_mkt, ww), p_mkt, market), h, info, ok, underdog, bool(live), checked))

    c_ml = bool(cons.get("ml")) and _sharp_src(cons, "ml")
    add("ML", "ML", f"{home} ML", g["ml"]["home"], p_home_mkt, margin > 0, p_home_mkt < 0.5, c_ml)
    add("ML", "ML", f"{away} ML", g["ml"]["away"], p_away_mkt, margin < 0, p_away_mkt < 0.5, c_ml)
    sp = g.get("spread")
    if sp:
        L = float(sp["home_line"])
        c_sp = (_has_prices(cons.get("spread"), "home", "away")
                and cons["spread"].get("home_line") == sp["home_line"])
        sref = cons["spread"] if c_sp else sp
        ph, pa = devig([dec(sref["home"]), dec(sref["away"])])
        ck_sp = c_sp and _sharp_src(cons, "spread")
        add("SPREAD", "SPREAD", f"{home} {L:+g}", sp["home"], ph, margin + L > 0, checked=ck_sp)
        add("SPREAD", "SPREAD", f"{away} {-L:+g}", sp["away"], pa, margin + L < 0, checked=ck_sp)
    if p_over_mkt is not None:
        ck_t = c_t and _sharp_src(cons, "total")
        add("TOTAL", "TOTAL", f"Over {tot['line']:g}", tot["over"], p_over_mkt, total > tot["line"], checked=ck_t)
        add("TOTAL", "TOTAL", f"Under {tot['line']:g}", tot["under"], 1 - p_over_mkt, total < tot["line"], checked=ck_t)

    ctx = dict(sport=sport, n=n, rng=rng, cfg=cfg, home=home, away=away, z_m=z_m, z_t=z_t,
               margin=margin, info=info, inj=inj, sit=_sitting(inj, n), opening=g.get("opening", False))
    prop_legs, picks = (_live_props(g, ctx, f_rem, fresh), []) if live else _props(g, ctx)
    diag = {"game": g["id"], "sport": sport, "start": g.get("start"), "from_market": from_market,
            "live": bool(live), "market_source": "consensus" if cons else "draftkings",
            "info": info, "home_win_model": _rate((margin > 0).astype(np.int8)),
            "home_win_market": p_home_mkt, "margin_model": float(margin.mean()),
            "margin_market": mu_mkt, "total_model": float(total.mean()), "total_market": T_mkt}
    return legs + prop_legs, picks, diag


_K = np.arange(0, 11)
_LGK = np.array([math.lgamma(k + 1) for k in _K])


def _pmf(lams) -> np.ndarray:
    lams = np.asarray(lams, dtype=float)[:, None]
    return np.exp(-lams + _K[None, :] * np.log(lams) - _LGK[None, :])


def fit_goal_rates(p_h: float, p_d: float, p_a: float, p_over: Optional[float] = None,
                   line: float = 2.5) -> Tuple[float, float]:
    """Poisson goal rates that best reproduce the 1X2 (and total) market."""
    grid = np.arange(0.15, 3.6, 0.025)
    P = _pmf(grid)
    J = P[:, None, :, None] * P[None, :, None, :]
    i, j = _K[:, None], _K[None, :]
    err = ((J * (i > j)).sum(axis=(2, 3)) - p_h) ** 2
    err += ((J * (i == j)).sum(axis=(2, 3)) - p_d) ** 2
    err += ((J * (i < j)).sum(axis=(2, 3)) - p_a) ** 2
    if p_over is not None:
        over = (J * ((i + j) > line)).sum(axis=(2, 3))
        if line == int(line):   # whole line: the market's over price is conditional on no push
            over = over / np.maximum(1 - (J * ((i + j) == line)).sum(axis=(2, 3)), 1e-9)
        err += (over - p_over) ** 2
    a, b = np.unravel_index(np.argmin(err), err.shape)
    return float(grid[a]), float(grid[b])


# ---------------------------------------------------------------------------
# Team names. Odds feeds say "Bayern Munich", "Atlético San Luis" or "Inter Milan"; the
# stats cache may say "BAY", "Atletico San Luis" or "Inter". A game's ratings, defense,
# injuries and factors only count when they're keyed to the game's own team names, so
# a mismatch silently turned the model off and left the game priced from the market
# alone (no edge possible). This lines them up first.
_NAME_STOP = {"fc", "cf", "sc", "ac", "as", "sk", "fk", "rc", "cd", "ud", "sd", "afc", "club", "de", "the",
              "cp", "sv", "vfb", "vfl", "1", "rb"}


def _name_tokens(x: str) -> set:
    t = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower()
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return {w for w in t.split() if w not in _NAME_STOP and len(w) > 1}


def _team_alias(g: dict, extra_names: Optional[dict] = None) -> Dict[str, str]:
    """Map every team key used in the game's stats to the game's own home/away name."""
    return {k: side for k, (side, _) in _team_alias_scored(g, extra_names).items()}


def _team_alias_scored(g: dict, extra_names: Optional[dict] = None) -> Dict[str, Tuple[str, int]]:
    """As _team_alias, with how well each key matched its side."""
    home, away = g["home"], g["away"]
    names = dict(extra_names or {})
    names.update(g.get("team_names") or {})
    keys = set()
    for blk in ("ratings", "defense"):
        keys |= set((g.get(blk) or {}).keys())
    for lst in ("injuries", "factors", "props"):
        keys |= {x.get("team") for x in g.get(lst) or [] if x.get("team")}
    out = {}
    keys = sorted(keys, key=str)     # a fixed order (set order changes from run to run)
    side_tok = {home: _name_tokens(home), away: _name_tokens(away)}
    for k in keys:
        if k in (home, away):
            continue
        r = (g.get("ratings") or {}).get(k)
        cands = [k] + [v for v in [names.get(k), r.get("name") if isinstance(r, dict) else None] if v]
        scores = {}
        for side, st in side_tok.items():
            best = 0
            for c in cands:
                ct = _name_tokens(c)
                if ct and (ct == st or ct <= st or st <= ct):
                    best = max(best, 10 + len(ct & st))
                else:
                    best = max(best, len(ct & st))
            best = max(best, _abbr_matches(k, side))
            scores[side] = best
        top = max(scores.values())
        if top > 0 and list(scores.values()).count(top) == 1:
            out[k] = (max(scores, key=scores.get), top)
    return out


def _abbr_matches(abbr: str, full: str) -> int:
    """How well an abbreviation fits a full name: 7 for initials ('NYK' ~ New York Knicks), 6 for
    a word prefix ('PHI' ~ Philadelphia 76ers), 5 for letters in order within one word
    ('BKN' ~ Brooklyn), 4 for letters in order across the name ('OKC' ~ Oklahoma City
    Thunder), 0 for no fit."""
    a = str(abbr).strip()
    if not (2 <= len(a) <= 4 and a.replace(".", "").isalpha() and a.upper() == a):
        return 0
    a = a.lower()
    words = [w for w in re.sub(r"[^a-z0-9 ]", " ", unicodedata.normalize("NFKD", full).encode("ascii", "ignore")
                                .decode().lower()).split() if w]
    if not words:
        return 0
    if "".join(w[0] for w in words).startswith(a):
        return 7            # initials ("NO" ~ New Orleans Pelicans) beat a word prefix ("ORL")
    if any(w.startswith(a) for w in words):
        return 6

    def subseq(x):
        it = iter(x)
        return all(ch in it for ch in a)
    if any(w[0] == a[0] and subseq(w) for w in words):
        return 5
    joined = "".join(words)
    if joined[0] == a[0] and subseq(joined):
        return 4
    return 0


def align_teams(g: dict, extra_names: Optional[dict] = None) -> dict:
    if "home" not in g or "away" not in g:
        return g
    scored = _team_alias_scored(g, extra_names)
    if not scored:
        return g
    alias = {k: side for k, (side, _) in scored.items()}
    g = dict(g)
    for blk in ("ratings", "defense"):
        if g.get(blk):
            d = dict(g[blk])
            # Several keys can point at one side ("NO" and "ORL" both fit New Orleans):
            # the best match wins, ties by key, so the result never depends on set order.
            best: Dict[str, str] = {}
            for k in sorted((k for k in scored if k in d), key=lambda k: (-scored[k][1], str(k))):
                best.setdefault(scored[k][0], k)
            for side, k in best.items():
                if side not in d:
                    d[side] = d[k]
            g[blk] = d
    for lst in ("injuries", "factors", "props"):
        if g.get(lst):
            g[lst] = [dict(x, team=alias.get(x.get("team"), x.get("team"))) for x in g[lst]]
    return g


# Club strength by domestic league, as a goal-rate multiplier (top leagues ~1). Soccer
# ratings are relative to each club's own league, so in European cups a Norwegian
# side's "1.2x attack" is not Real Madrid's. Ratings can carry "league" (these codes,
# or a feed sport key) to put both clubs on one scale.
LEAGUE_STRENGTH = {"ENG": 1.00, "ESP": 0.96, "GER": 0.94, "ITA": 0.94, "FRA": 0.88, "POR": 0.82,
                   "NED": 0.80, "BEL": 0.76, "TUR": 0.76, "ENG2": 0.72, "SCO": 0.70, "AUT": 0.72,
                   "SUI": 0.70, "DEN": 0.70, "CZE": 0.70, "GRE": 0.70, "UKR": 0.70, "NOR": 0.68,
                   "SWE": 0.66, "CRO": 0.66, "SRB": 0.65, "POL": 0.66, "ISR": 0.62, "CYP": 0.62,
                   "SVK": 0.60, "HUN": 0.62, "ROU": 0.62, "BUL": 0.58, "AZE": 0.55, "KAZ": 0.55,
                   "MEX": 0.75, "USA": 0.72}
_LEAGUE_KEYS = {"soccer_epl": "ENG", "soccer_efl_champ": "ENG2", "soccer_spain_la_liga": "ESP",
                "soccer_italy_serie_a": "ITA", "soccer_germany_bundesliga": "GER",
                "soccer_france_ligue_one": "FRA", "soccer_netherlands_eredivisie": "NED",
                "soccer_portugal_primeira_liga": "POR", "soccer_usa_mls": "USA", "soccer_mexico_ligamx": "MEX"}
_CONTINENTAL = ("uefa", "champs", "champions", "europa", "conference", "ucl", "uel", "uecl", "concacaf")


def _league_strength(r) -> Optional[float]:
    lg = r.get("league") if isinstance(r, dict) else None
    if not lg:
        return None
    lg = _LEAGUE_KEYS.get(str(lg), str(lg).upper())
    return LEAGUE_STRENGTH.get(lg)


def simulate_soccer(g: dict, cfg: Config, rng) -> Tuple[List[Leg], List[Pick], dict]:
    S, n = SPORT["soccer"], cfg.sims
    home, away = g["home"], g["away"]
    ml = g["ml"]
    if not _has_prices(ml, "home", "draw", "away"):
        raise ValueError("soccer moneyline needs home, draw and away prices")
    live = g.get("live")
    cons = _live_consensus(g, cfg, live)
    mref = cons["ml"] if _has_prices(cons.get("ml"), "home", "draw", "away") else ml
    p_h, p_d, p_a = devig([dec(mref["home"]), dec(mref["draw"]), dec(mref["away"])])
    tot = g.get("total") or {}
    line = float(tot.get("line", 2.5))
    c_tot = _has_prices(cons.get("total"), "over", "under") and cons["total"].get("line") == tot.get("line")
    tref = cons["total"] if c_tot else tot
    p_over_mkt = devig([dec(tref["over"]), dec(tref["under"])])[0] if _has_prices(tot, "over", "under") else None
    lh_m, la_m = fit_goal_rates(p_h, p_d, p_a, p_over_mkt, line)

    ratings = g.get("ratings") or {}
    from_market = not _ratings_ok(ratings, (home, away), ("att", "def"))
    mkt_share = 1.0   # share of the teams\' strength taken from the market\'s price
    # In-game without pregame odds the strength would come from live prices that already
    # reflect the score (double counting), so such a game is priced but never alerted.
    pre_ok = (not live) or (not from_market) or bool(g.get("pre_ml"))
    if from_market:
        lh0, la0 = lh_m, la_m
        if live and g.get("pre_ml"):  # in-game: strength comes from the pregame prices
            pm = g["pre_ml"]
            ph0, pd0, pa0 = devig([dec(pm["home"]), dec(pm["draw"]), dec(pm["away"])])
            pt = g.get("pre_total") or {}
            if not isinstance(pt, dict):
                pt = {"line": pt}       # a bare line, as for the other sports
            po0 = devig([dec(pt["over"]), dec(pt["under"])])[0] if _has_prices(pt, "over", "under") else None
            lh0, la0 = fit_goal_rates(ph0, pd0, pa0, po0, float(pt.get("line", 2.5)))
    else:
        rh, ra = ratings[home], ratings[away]
        lh0 = float(g.get("league_home_goals", S["home_goals"])) * rh["att"] * ra["def"]
        la0 = float(g.get("league_away_goals", S["away_goals"])) * ra["att"] * rh["def"]
        sh, sa = _league_strength(rh), _league_strength(ra)
        if sh and sa and sh != sa:
            lh0 *= sh / sa          # both clubs on one scale
            la0 *= sa / sh
        # Early season the ratings get only part of the say against the market's read
        # (in log-rate space, so the shrink keeps rates positive).
        rw = rating_weight(ratings, home, away, "soccer", g.get("start"), g.get("sport_key"))
        mkt_share = 1.0 - rw
        lh0 = math.exp(math.log(lh_m) + rw * (math.log(max(lh0, 1e-3)) - math.log(lh_m)))
        la0 = math.exp(math.log(la_m) + rw * (math.log(max(la0, 1e-3)) - math.log(la_m)))
    f_rem, now_h, now_a = 1.0, 0, 0
    if live:
        f_rem = min(1.0, max(0.002, float(live.get("remaining_frac", 1.0))))
        sc = live.get("score") or {}
        now_h, now_a = int(sc.get(home, 0)), int(sc.get(away, 0))
        reds = live.get("red_cards") or {}
        rh_, ra_ = int(reds.get(home, 0)), int(reds.get(away, 0))
        # Update the scoring rates a little on the goals so far (goals are rare, so the
        # pregame rates keep most of the say: 3 games' worth).
        e = 1.0 - f_rem
        lh0 = (3.0 * lh0 + now_h) / (3.0 + e)
        la0 = (3.0 * la0 + now_a) / (3.0 + e)
        lh0 *= f_rem * (0.7 ** rh_) * (1.2 ** ra_)
        la0 *= f_rem * (0.7 ** ra_) * (1.2 ** rh_)
        from_market = False
        mkt_share = 0.0

    lh, la = np.full(n, lh0), np.full(n, la0)
    if not live and not from_market:
        sdr = INPUT_SD["soccer"][0]
        lh = lh * np.exp(rng.normal(0, sdr, n) - sdr ** 2 / 2)
        la = la * np.exp(rng.normal(0, sdr, n) - sdr ** 2 / 2)
    lh, la, inj = _goal_inputs(g, cfg, rng, "soccer", n, lh, la, home, away, mkt_share)
    z_t = rng.standard_normal(n)
    tempo = np.exp(S["tempo_sd"] * z_t - S["tempo_sd"] ** 2 / 2)
    lh, la = np.maximum(lh, 0.05) * tempo, np.maximum(la, 0.05) * tempo
    gh, ga = now_h + rng.poisson(lh), now_a + rng.poisson(la)
    base = max(lh0 + la0, 0.05)
    info = min(1.0, base / (base + float(np.var(lh - la))))
    w = (cfg.live_model_weight if live else cfg.model_weight) * info
    # European cup game whose clubs' ratings don't say which league they come from: the
    # two ratings aren't on one scale, so the model gets much less say.
    comp = " ".join(str(g.get(k) or "") for k in ("sport_key", "league", "competition")).lower()
    cross_unknown = (not from_market and any(c in comp for c in _CONTINENTAL)
                     and not (_league_strength(ratings.get(home)) and _league_strength(ratings.get(away))))
    if cross_unknown:
        w *= 0.35
    fresh = _prices_fresh(g, cfg, live)

    legs: List[Leg] = []

    c_ml = bool(cons.get("ml"))

    def add(market, group, label, odds, p_mkt, hit, underdog=False, push=None):
        h = hit.astype(np.int8) if push is None else _push_hits(hit, push)
        pm = _rate(h)
        checked = ((c_tot and _sharp_src(cons, "total")) if market == "TOTAL"
                   else ((c_ml and _sharp_src(cons, "ml")) if market in ("ML", "DRAW") else False))
        legs.append(Leg(g["id"], "soccer", market, group, ("LIVE " if live else "") + label, odds, p_mkt, pm,
                        trusted(blend(pm, p_mkt, w * cal_w("soccer", market)), p_mkt, market), h, info,
                        fresh and pre_ok, underdog,
                        bool(live), checked, float(push.mean()) if push is not None else 0.0))

    add("ML", "1X2", f"{home} win", ml["home"], p_h, gh > ga, p_h < p_a)
    add("DRAW", "1X2", f"{home}-{away} draw", ml["draw"], p_d, gh == ga)
    add("ML", "1X2", f"{away} win", ml["away"], p_a, ga > gh, p_a < p_h)
    if p_over_mkt is not None:
        # A whole-number total (3.0) pushes on exactly that many goals: stake back.
        tpush = (gh + ga == line) if line == int(line) else None
        add("TOTAL", "TOTAL", f"Over {line:g}", tot["over"], p_over_mkt, gh + ga > line, push=tpush)
        add("TOTAL", "TOTAL", f"Under {line:g}", tot["under"], 1 - p_over_mkt, gh + ga < line, push=tpush)
    bt = g.get("btts")
    if bt:
        py, pn = devig([dec(bt["yes"]), dec(bt["no"])])
        add("BTTS", "BTTS", "Both teams score", bt["yes"], py, (gh > 0) & (ga > 0))
        add("BTTS", "BTTS", "Both teams don't score", bt["no"], pn, (gh == 0) | (ga == 0))

    sup = lh - la
    z_m = (sup - sup.mean()) / (sup.std() + 1e-9)
    ctx = dict(sport="soccer", n=n, rng=rng, cfg=cfg, home=home, away=away, z_m=z_m, z_t=z_t,
               margin=(gh - ga).astype(float), info=info, inj=inj, sit=_sitting(inj, n),
               opening=g.get("opening", False), goals={home: gh, away: ga}, lam0={home: lh0, away: la0})
    prop_legs, picks = ([], []) if live else _props(g, ctx)
    diag = {"game": g["id"], "sport": "soccer", "start": g.get("start"), "from_market": from_market,
            "live": bool(live), "market_source": "consensus" if cons else "draftkings",
            "info": info, "home_win_model": _rate((gh > ga).astype(np.int8)), "home_win_market": p_h,
            "goal_rates_model": [float(lh.mean()), float(la.mean())], "goal_rates_market": [lh_m, la_m]}
    return legs + prop_legs, picks, diag


def fit_hockey_rates(p_home: float, p_over: Optional[float], line: float, ot_edge: float) -> Tuple[float, float]:
    """Poisson regulation goal rates that best reproduce the 2-way moneyline (overtime and
    shootout included, the winner credited one goal) and the total."""
    grid = np.arange(1.2, 5.0, 0.025)
    P = _pmf(grid)
    J = P[:, None, :, None] * P[None, :, None, :]
    i, j = _K[:, None], _K[None, :]
    tie = (J * (i == j)).sum(axis=(2, 3))
    gh, ga = grid[:, None], grid[None, :]
    p_ot = 0.5 + ot_edge * (gh - ga) / (gh + ga)
    ph = (J * (i > j)).sum(axis=(2, 3)) + tie * p_ot
    err = (ph - p_home) ** 2
    if p_over is not None:
        # total including the overtime/shootout goal: a tie at k-k ends k+1 to k
        T = np.where(i == j, 2 * i + 1, i + j)
        over = (J * (T > line)).sum(axis=(2, 3))
        if line == int(line):   # whole line: the market's over price is conditional on no push
            over = over / np.maximum(1 - (J * (T == line)).sum(axis=(2, 3)), 1e-9)
        err += (over - p_over) ** 2
    a, b = np.unravel_index(np.argmin(err), err.shape)
    return float(grid[a]), float(grid[b])


def simulate_hockey(g: dict, cfg: Config, rng) -> Tuple[List[Leg], List[Pick], dict]:
    """NHL: Poisson regulation goals from team attack/defense ratings (multipliers of the
    league's goals per game, as in soccer), overtime and shootout as a near coin flip tilted
    by the strength gap, the winner credited one goal. Prices the moneyline, puck line and
    total, then player props (shots, goals, assists, points, saves) off the same runs."""
    S, n = SPORT["nhl"], cfg.sims
    home, away = g["home"], g["away"]
    ml = g["ml"]
    live = g.get("live")
    cons = _live_consensus(g, cfg, live)
    mref = cons["ml"] if _has_prices(cons.get("ml"), "home", "away") else ml
    p_h_mkt, p_a_mkt = devig([dec(mref["home"]), dec(mref["away"])])
    tot = g.get("total") or {}
    line = float(tot.get("line", 6.5))
    c_tot = _has_prices(cons.get("total"), "over", "under") and cons["total"].get("line") == tot.get("line")
    tref = cons["total"] if c_tot else tot
    p_over_mkt = devig([dec(tref["over"]), dec(tref["under"])])[0] if _has_prices(tot, "over", "under") else None
    lh_m, la_m = fit_hockey_rates(p_h_mkt, p_over_mkt, line, S["ot_edge"])

    ratings = g.get("ratings") or {}
    from_market = not _ratings_ok(ratings, (home, away), ("att", "def"))
    mkt_share = 1.0   # share of the teams\' strength taken from the market\'s price
    pre_ok = (not live) or (not from_market) or bool(g.get("pre_ml"))
    if from_market:
        lh0, la0 = lh_m, la_m
        if live and g.get("pre_ml"):
            pm = g["pre_ml"]
            ph0 = devig([dec(pm["home"]), dec(pm["away"])])[0]
            pt = g.get("pre_total")
            pt = pt.get("line") if isinstance(pt, dict) else pt
            lh0, la0 = fit_hockey_rates(ph0, None, float(pt) if isinstance(pt, (int, float)) else line, S["ot_edge"])
    else:
        rh, ra = ratings[home], ratings[away]
        lh0 = float(g.get("league_home_goals", S["home_goals"])) * float(rh["att"]) * float(ra["def"])
        la0 = float(g.get("league_away_goals", S["away_goals"])) * float(ra["att"]) * float(rh["def"])
        # A goalie rating ("gsax" per game, goals saved above expected) adjusts the opponent's rate.
        la0 = max(0.3, la0 - float(rh.get("goalie", 0.0)))
        lh0 = max(0.3, lh0 - float(ra.get("goalie", 0.0)))
        rw = rating_weight(ratings, home, away, "nhl", g.get("start"))
        mkt_share = 1.0 - rw
        lh0 = math.exp(math.log(lh_m) + rw * (math.log(lh0) - math.log(lh_m)))
        la0 = math.exp(math.log(la_m) + rw * (math.log(la0) - math.log(la_m)))
    f_rem, now_h, now_a = 1.0, 0, 0
    if live:
        f_rem = min(1.0, max(0.002, float(live.get("remaining_frac", 1.0))))
        sc = live.get("score") or {}
        now_h, now_a = int(sc.get(home, 0)), int(sc.get(away, 0))
        e = 1.0 - f_rem
        lh0 = (3.0 * lh0 + now_h) / (3.0 + e)
        la0 = (3.0 * la0 + now_a) / (3.0 + e)
        lh0 *= f_rem
        la0 *= f_rem
        from_market = False
        mkt_share = 0.0

    lh, la = np.full(n, lh0), np.full(n, la0)
    if not live and not from_market:
        sdr = INPUT_SD["nhl"][0]
        lh = lh * np.exp(rng.normal(0, sdr, n) - sdr ** 2 / 2)
        la = la * np.exp(rng.normal(0, sdr, n) - sdr ** 2 / 2)
    # Injury "impact": goals per game the absence costs (a goalie: adds to the opponent).
    lh, la, inj = _goal_inputs(g, cfg, rng, "nhl", n, lh, la, home, away, mkt_share)
    z_t = rng.standard_normal(n)
    tempo = np.exp(S["tempo_sd"] * z_t - S["tempo_sd"] ** 2 / 2)
    lh, la = np.maximum(lh, 0.3) * tempo, np.maximum(la, 0.3) * tempo
    gh, ga = now_h + rng.poisson(lh), now_a + rng.poisson(la)
    # Overtime / shootout: a near coin flip tilted by the strength gap; the winner gets a goal.
    tied = gh == ga
    p_ot = 0.5 + S["ot_edge"] * (lh - la) / (lh + la)
    home_ot = tied & (rng.random(n) < p_ot)
    away_ot = tied & ~home_ot
    gh = gh + home_ot.astype(int)
    ga = ga + away_ot.astype(int)
    reg_h, reg_a = gh - home_ot.astype(int), ga - away_ot.astype(int)
    base = max(lh0 + la0, 0.3)
    info = min(1.0, base / (base + float(np.var(lh - la))))
    w = (cfg.live_model_weight if live else cfg.model_weight) * info
    fresh = _prices_fresh(g, cfg, live)

    legs: List[Leg] = []
    c_ml = bool(cons.get("ml"))

    def add(market, group, label, odds, p_mkt, hit, underdog=False, checked=True, push=None):
        h = hit.astype(np.int8) if push is None else _push_hits(hit, push)
        pm = _rate(h)
        ww = w * (0.5 if live and not checked else 1.0) * cal_w("nhl", market)
        legs.append(Leg(g["id"], "nhl", market, group, ("LIVE " if live else "") + label, odds, p_mkt, pm,
                        trusted(blend(pm, p_mkt, ww), p_mkt, market), h, info, fresh and pre_ok, underdog,
                        bool(live), checked,
                        float(push.mean()) if push is not None else 0.0))

    add("ML", "ML", f"{home} ML", ml["home"], p_h_mkt, gh > ga, p_h_mkt < 0.5, c_ml)
    add("ML", "ML", f"{away} ML", ml["away"], p_a_mkt, ga > gh, p_a_mkt < 0.5, c_ml)
    sp = g.get("spread")
    if sp and sp.get("home_line") is not None:
        L = float(sp["home_line"])
        c_sp = (_has_prices(cons.get("spread"), "home", "away")
                and cons["spread"].get("home_line") == sp["home_line"])
        sref = cons["spread"] if c_sp else sp
        ph, pa = devig([dec(sref["home"]), dec(sref["away"])])
        # Whole-number lines push on a margin / total of exactly that: stake back.
        spush = ((gh - ga) + L == 0) if L == int(L) else None
        add("SPREAD", "SPREAD", f"{home} {L:+g}", sp["home"], ph, (gh - ga) + L > 0, checked=c_sp, push=spush)
        add("SPREAD", "SPREAD", f"{away} {-L:+g}", sp["away"], pa, (gh - ga) + L < 0, checked=c_sp, push=spush)
    if p_over_mkt is not None:
        tpush = (gh + ga == line) if line == int(line) else None
        add("TOTAL", "TOTAL", f"Over {line:g}", tot["over"], p_over_mkt, gh + ga > line, checked=c_tot, push=tpush)
        add("TOTAL", "TOTAL", f"Under {line:g}", tot["under"], 1 - p_over_mkt, gh + ga < line, checked=c_tot,
            push=tpush)
    # Regulation-time 3-way (home / tie / away) when DraftKings posts it.
    reg = g.get("ml_regulation")
    if reg and all(k in reg for k in ("home", "draw", "away")):
        p3h, p3d, p3a = devig([dec(reg["home"]), dec(reg["draw"]), dec(reg["away"])])
        add("ML", "REG", f"{home} in regulation", reg["home"], p3h, reg_h > reg_a, checked=False)
        add("DRAW", "REG", f"{home}-{away} tie in regulation", reg["draw"], p3d, reg_h == reg_a, checked=False)
        add("ML", "REG", f"{away} in regulation", reg["away"], p3a, reg_a > reg_h, checked=False)

    sup = lh - la
    z_m = (sup - sup.mean()) / (sup.std() + 1e-9)
    ctx = dict(sport="nhl", n=n, rng=rng, cfg=cfg, home=home, away=away, z_m=z_m, z_t=z_t,
               margin=(gh - ga).astype(float), info=info, inj=inj, sit=_sitting(inj, n),
               opening=g.get("opening", False), goals={home: reg_h, away: reg_a}, lam0={home: lh0, away: la0})
    if live:
        prop_legs, picks = _live_props(g, ctx, f_rem, fresh and pre_ok), []
    else:
        prop_legs, picks = _props(g, ctx)
    diag = {"game": g["id"], "sport": "nhl", "start": g.get("start"), "from_market": from_market,
            "live": bool(live), "market_source": "consensus" if cons else "draftkings",
            "info": info, "home_win_model": _rate((gh > ga).astype(np.int8)), "home_win_market": p_h_mkt,
            "goal_rates_model": [float(lh.mean()), float(la.mean())], "goal_rates_market": [lh_m, la_m]}
    return legs + prop_legs, picks, diag



def _draw(sport, dist, stat, mu_i, latent, pr, ctx) -> np.ndarray:
    n, rng = ctx["n"], ctx["rng"]
    if dist == "poisson":
        beta = float(pr.get("overdispersion", 0.30))
        rate = mu_i * np.exp(beta * latent - beta * beta / 2)
        return rng.poisson(rate).astype(float) + rng.uniform(-0.5, 0.5, n)
    if dist == "thin":  # soccer goals/assists: player's share of team goals
        team = pr["team"]
        share = np.clip(mu_i / max(ctx["lam0"][team], 0.05), 0.0, 0.95)
        return rng.binomial(ctx["goals"][team], share).astype(float) + rng.uniform(-0.5, 0.5, n)
    sd = float(pr.get("sd") or default_sd(sport, stat, float(np.mean(mu_i))))
    if ctx["opening"]:
        sd *= 1.10
    return np.maximum(mu_i + latent * sd, 0.0)


def _live_props(g: dict, ctx: dict, f_rem: float, fresh: bool) -> List[Leg]:
    """In-game player props (DraftKings live): final stat = what the player has now +
    the rest of the game. The rest scales with the time left (mean by f_rem, spread by
    sqrt(f_rem)), moves with the game's simulated pace, and is trimmed when the game
    simulates as a blowout (stars sit). Needs the player's current stat ("current") and a
    full-game baseline; without them the prop is priced from the market only and never
    alerted. Pick'em apps don't take live entries, so these are DraftKings legs only."""
    sport, n, rng, cfg = ctx["sport"], ctx["n"], ctx["rng"], ctx["cfg"]
    legs: List[Leg] = []
    S = SPORT.get(sport, {})
    for pr in g.get("props", []):
        if pr.get("over") is None or pr.get("under") is None or pr.get("line") is None:
            continue
        player, stat, line = pr["player"], pr["stat"].upper(), float(pr["line"])
        cur, base = pr.get("current"), pr.get("baseline")
        cons = pr.get("consensus") or {}
        if cons.get("over") is not None and cons.get("under") is not None:
            p_over_mkt = devig([dec(cons["over"]), dec(cons["under"])])[0]
        else:
            p_over_mkt = devig([dec(pr["over"]), dec(pr["under"])])[0]
        has_view = cur is not None and base is not None and pr.get("status", "in") != "out"
        if has_view:
            cur, base = float(cur), float(base)
            # Rest of his game: blend his usual rate with tonight's (minutes, role and
            # matchup show up in what he's done so far), tonight counting more as time passes.
            e = 1.0 - f_rem
            rate = (LIVE_PROP_PRIOR * base + cur) / (LIVE_PROP_PRIOR + e)
            mu = max(rate * f_rem, 0.0)
            sd = default_sd(sport, stat, max(base, 0.5)) * math.sqrt(f_rem)
            dist0, _, b0 = DEFAULTS.get(sport, {}).get(stat, ("normal", 0.10, 0.30))
            b = float(pr.get("corr_total", b0))
            latent = b * ctx["z_t"] + math.sqrt(max(0.0, 1 - b * b)) * rng.standard_normal(n)
            if dist0 == "poisson":
                lam = np.maximum(mu * np.exp(0.25 * latent - 0.03), 1e-6)
                rest = rng.poisson(lam).astype(float)
            else:
                rest = np.maximum(mu + latent * sd, 0.0)
            if family(sport) in ("nba", "nfl") and S.get("blowout"):
                rest = np.where(np.abs(ctx["margin"]) > S["blowout"], rest * S.get("trim", 1.0), rest)
            final = cur + rest
            p_over_model = float((final > line).mean())
            checked = cons.get("over") is not None and cons.get("under") is not None
            p_final = trusted(blend(p_over_model, p_over_mkt,
                                    cfg.live_model_weight * ctx["info"] * (1.0 if checked else 0.5) * cal_w(sport, "PROP")),
                              p_over_mkt, "PROP")
            adj = final + _anchor_shift(final, line, p_final)
        else:
            p_over_model = p_final = p_over_mkt
            adj = np.where(rng.random(n) < p_over_mkt, line + 1.0, line - 1.0)
        ok = (fresh and has_view and bool(pr.get("verified", True))
              and float(pr.get("odds_age_s") or 0) <= cfg.live_max_odds_age_s)
        gid, lbl = g["id"], f"{player} {stat}"
        chk = (cons.get("over") is not None and cons.get("under") is not None
               and pr.get("consensus_book") != "median")
        legs.append(Leg(gid, sport, "PROP", lbl, f"LIVE {lbl} Over {line:g}", pr["over"], p_over_mkt,
                        p_over_model, p_final, (adj > line).astype(np.int8), ctx["info"], ok, False, True, chk))
        legs.append(Leg(gid, sport, "PROP", lbl, f"LIVE {lbl} Under {line:g}", pr["under"], 1 - p_over_mkt,
                        1 - p_over_model, 1 - p_final, (adj < line).astype(np.int8), ctx["info"], ok, False, True, chk))
    return legs


def _alt_quote(acons: dict, line: float) -> Optional[dict]:
    """Another book's two-way price at this exact alternate number, or None."""
    for k in (f"{line:g}", str(float(line)), str(line)):
        q = acons.get(k)
        if q and q.get("over") is not None and q.get("under") is not None:
            return q
    return None


def _props(g: dict, ctx: dict) -> Tuple[List[Leg], List[Pick]]:
    sport, n, rng, cfg = ctx["sport"], ctx["n"], ctx["rng"], ctx["cfg"]
    defense = g.get("defense") or {}
    legs: List[Leg] = []
    picks: List[Pick] = []
    flags: Dict[tuple, str] = {}
    if sport in cfg.prop_skip_sports:
        return legs, picks
    for pr in g.get("props", []):
        player, team, stat = pr["player"], pr.get("team"), pr["stat"].upper()
        # Team unknown (e.g. straight from the odds feed): no game-script sign, no matchup factor.
        opp = ctx["away"] if team == ctx["home"] else ctx["home"] if team == ctx["away"] else None
        s = 1.0 if team == ctx["home"] else -1.0 if team == ctx["away"] else 0.0
        dist0, a0, b0 = DEFAULTS.get(sport, {}).get(stat, ("normal", 0.10, 0.30))
        dist = pr.get("dist", dist0)
        if dist == "thin" and team not in (ctx.get("lam0") or {}):
            dist = "poisson"    # team unknown: can't take a share of a team's goals; count model instead
        a, b = float(pr.get("corr_margin", a0)), float(pr.get("corr_total", b0))
        line = float(pr["line"])
        has_view = pr.get("baseline") is not None
        base = float(pr["baseline"]) if has_view else line
        # His last few games: blended in by how many there are, so a hot or cold stretch
        # moves the number without one big night taking it over.
        rc = pr.get("recent") or {}
        if has_view and rc.get("mean") is not None and rc.get("n"):
            k = RECENT_PRIOR.get(family(sport), 6.0)
            nn = min(float(rc["n"]), 10.0)
            base = (k * base + nn * float(rc["mean"])) / (k + nn)

        dkey, dmult = pr.get("def_key"), 1.0
        if dkey and opp and dkey in defense.get(opp, {}):
            dmult = float(defense[opp][dkey]) ** cfg.def_shrink
        pmult = np.ones(n)
        for pf in g.get("player_factors", []):
            if pf["player"] == player and str(pf.get("stat", "*")).upper() in ("*", stat):
                c = float(pf.get("confidence", 0.6))
                pmult = pmult * np.where(rng.random(n) < c, float(pf["mult"]), 1.0)
        boost = np.zeros(n)
        key = f"{player}|{stat}"
        for i, _, sits in ctx["inj"]:
            bv = (i.get("boosts") or {}).get(key)
            if bv:
                boost += float(bv) * sits
        # Tonight's role: projected minutes vs the minutes his baseline was built on
        # (injuries around him, a minutes limit, a new starter). Shrunk a little because
        # projections miss too.
        mmult = 1.0
        if pr.get("proj_minutes") and pr.get("minutes"):
            ratio = float(pr["proj_minutes"]) / max(float(pr["minutes"]), 1.0)
            mmult = min(1.6, max(0.3, 1.0 + 0.85 * (ratio - 1.0)))
        # Pace: possessions tonight vs his own team's usual pace (NBA/WNBA ratings "pace").
        rt = g.get("ratings") or {}
        if family(sport) == "nba" and team and opp and all(isinstance(rt.get(x), dict) and rt[x].get("pace")
                                                            for x in (team, opp)):
            own, other = float(rt[team]["pace"]), float(rt[opp]["pace"])
            mmult *= (((own + other) / 2) / own) ** 0.8
        mu_i = np.maximum(base * dmult * pmult * mmult + boost, 0.01)
        if has_view:
            cv = INPUT_SD.get(family(sport), (0, 0, 0.1))[2]
            mu_i = mu_i * np.exp(rng.normal(0, cv, n) - cv ** 2 / 2)

        e = rng.standard_normal(n)
        chan, c = TEAM_CHANNEL.get(family(sport), {}).get(stat, (None, 0.0))
        c = float(pr.get("corr_team", c))
        if chan and c and team:
            # Keep the latent standard normal: shrink the team loading if the three
            # loadings together would pass unit variance.
            room = max(0.0, 0.95 - a * a - b * b)
            c = math.copysign(min(abs(c), math.sqrt(room)), c)
            z_team = _team_channel(ctx, team, chan)
        else:
            c, z_team = 0.0, 0.0
        latent = (a * s * ctx["z_m"] + b * ctx["z_t"] + c * z_team
                  + math.sqrt(max(0.0, 1 - a * a - b * b - c * c)) * e)
        vals = _draw(sport, dist, stat, mu_i, latent, pr, ctx)
        if family(sport) in ("nba", "nfl") and pr.get("star", True):
            S = SPORT[sport]
            vals = np.where(np.abs(ctx["margin"]) > S["blowout"], vals * S["trim"], vals)
        void = ctx["sit"].get(player, np.zeros(n, bool))
        # Early exit: shared by all of this player's props in this game.
        exits = ctx.setdefault("exits", {})
        if player not in exits:
            q = dict(cfg.early_exit).get(sport, 0.015)
            exits[player] = (rng.random(n) < q, rng.uniform(0.0, 0.25, n))
        ex, frac = exits[player]
        vals = np.where(ex, vals * frac, vals)

        over, under = pr.get("over"), pr.get("under")
        cons = pr.get("consensus") or {}
        if cons.get("over") is not None and cons.get("under") is not None:
            # Other books at the same line: a sharper fair price than DraftKings alone.
            p_over_mkt = devig([dec(cons["over"]), dec(cons["under"])])[0]
        elif over is not None and under is not None:
            p_over_mkt = devig([dec(over), dec(under)])[0]
        elif over is not None:
            p_over_mkt = min(0.97, (1 / dec(over)) / (1 + cfg.one_sided_vig))
        else:
            p_over_mkt = None
        played = vals[~void]
        if has_view and played.size:
            p_over_model = float((played > line).mean())
            wp = (cfg.model_weight if p_over_mkt is not None else cfg.nomarket_weight) * ctx["info"] * cal_w(sport, "PROP")
            p_over_final = trusted(blend(p_over_model, p_over_mkt, wp), p_over_mkt, "PROP")
        else:
            p_over_model = p_over_mkt if p_over_mkt is not None else 0.5
            p_over_final = p_over_model
        # Anchor to the blended probability; an early exit keeps its low value unshifted.
        adj = np.where(ex, vals, vals + _anchor_shift(played, line, p_over_final))
        # The same distribution anchored to the market alone: what the sharp books' price
        # says about a pick'em line that differs from the sportsbook line.
        adj_m = (np.where(ex, vals, vals + _anchor_shift(played, line, p_over_mkt))
                 if p_over_mkt is not None and played.size else None)
        h_over = np.where(void, -1, adj > line).astype(np.int8)
        h_under = np.where(void, -1, adj < line).astype(np.int8)

        gid, lbl, ver = g["id"], f"{player} {stat}", bool(pr.get("verified", True))
        chk = (cons.get("over") is not None and cons.get("under") is not None
               and pr.get("consensus_book") != "median")
        if over is not None:
            legs.append(Leg(gid, sport, "PROP", lbl, f"{lbl} Over {line:g}", over, p_over_mkt,
                            p_over_model, p_over_final, h_over, ctx["info"], ver, checked=chk, team=team))
        if under is not None:
            legs.append(Leg(gid, sport, "PROP", lbl, f"{lbl} Under {line:g}", under,
                            1 - p_over_mkt, 1 - p_over_model, 1 - p_over_final, h_under, ctx["info"], ver,
                            checked=chk, team=team))
        # Pricing inside one book (Dec 3, 2026): DraftKings' alternate rungs for this prop. A rung
        # another book also prices at the same number is valued on that book's de-vigged price
        # ("direct"); otherwise the market-anchored distribution is read at the rung ("stretched",
        # a bigger bar in _extra_bar). Rungs far from the main line are left out.
        acons = pr.get("alt_consensus") or {}
        if adj_m is not None and played.size and pr.get("alt_lines"):
            sd_m = float(np.std(adj_m[~void])) or 1.0
            for alt in pr["alt_lines"]:
                if alt.get("line") is None:
                    continue
                L = float(alt["line"])
                if L == line or L == int(L) or abs(L - line) > cfg.alt_max_stretch_sd * sd_m:
                    continue
                q = _alt_quote(acons, L)
                if q is not None:
                    po = devig([dec(q["over"]), dec(q["under"])])[0]
                    ad, kind = np.where(ex, vals, vals + _anchor_shift(played, L, po)), "direct"
                else:
                    ad, kind = adj_m, "stretched"
                    po = float((ad[~void] > L).mean())
                for side, price, hit, ps in (("Over", alt.get("over"), ad > L, po),
                                             ("Under", alt.get("under"), ad < L, 1.0 - po)):
                    if price is None or not (0.0 < ps < 1.0):
                        continue
                    legs.append(Leg(gid, sport, "PROP", lbl, f"{lbl} {side} {L:g}", price, ps, ps, ps,
                                    np.where(void, -1, hit).astype(np.int8), ctx["info"], ver,
                                    checked=bool(chk or kind == "direct"), team=team, alt=kind, main_line=line))
        sus = p_over_mkt is not None and abs(p_over_model - p_over_mkt) > cfg.max_gap_prop
        flag = _prop_flag(pr, line, has_view, chk, cfg)
        if flag:
            flags[(gid, lbl)] = flag
            sus = True
        for key, plat, up, down in (("ud", "Underdog", "Higher", "Lower"), ("pp", "PrizePicks", "More", "Less")):
            if pr.get(f"{key}_line") is None:
                continue
            # A line the app pays at a non-standard multiplier (goblin/demon, boosted or
            # reduced payout) is only priced when the multiplier is given.
            if pr.get(f"{key}_nonstandard") and pr.get(f"{key}_mult_higher") is None \
                    and pr.get(f"{key}_mult_lower") is None:
                continue
            pl = float(pr[f"{key}_line"])
            promo = bool(pr.get(f"{key}_promo"))
            tag = " (promo line)" if promo else ""
            cap = pr.get(f"{key}_promo_max_stake")
            cap = float(cap) if cap is not None else None
            # A discounted line is only offered (and only worth taking) on its cheap side.
            side = str(pr.get(f"{key}_promo_side") or ("higher" if pl <= line else "lower")).lower()
            def _sides(a):
                if pl == int(pl):
                    # Whole-number line: the stat lands exactly on it some nights. The apps void
                    # that pick (the entry drops a size or refunds), so it counts as a void here.
                    st = np.rint(a)
                    push = void | (st == pl)
                    return (np.where(push, -1, st > pl).astype(np.int8),
                            np.where(push, -1, st < pl).astype(np.int8))
                return (np.where(void, -1, a > pl).astype(np.int8),
                        np.where(void, -1, a < pl).astype(np.int8))
            hi, lo = _sides(adj)
            hm, lm = _sides(adj_m) if adj_m is not None else (None, None)
            # A very low app line (0.5, 1.5) on a lumpy stat (QB rushing yards, TDs, assists,
            # threes) sits where the simulated shape is least reliable: translate the market to it
            # only when it is the sportsbook's own line (promo lines are exempt: their value is
            # the discount).
            if pl <= cfg.low_line_max and pl != line and not promo:
                hm = lm = None
            # A newly added stat: no stretching the book's price to a different app line. A
            # two-way alternate line the sportsbook posts at the app's number prices it directly.
            if (cfg.unproven_same_line and pl != line and not promo
                    and stat in UNPROVEN_STATS.get(family(sport), ())):
                hm = lm = None
                alt = next((x for x in pr.get("alt_lines") or [] if x.get("line") is not None
                            and float(x["line"]) == pl and x.get("over") is not None
                            and x.get("under") is not None), None)
                if alt is not None and played.size:
                    p_alt = devig([dec(alt["over"]), dec(alt["under"])])[0]
                    hm, lm = _sides(np.where(ex, vals, vals + _anchor_shift(played, pl, p_alt)))
            # Another book prices the app's exact number as an alternate line: use that price
            # instead of stretching the main line (Dec 3, 2026).
            pick_chk = chk
            qa = _alt_quote(acons, pl) if pl != line else None
            if qa is not None and played.size and not promo:
                p_qa = devig([dec(qa["over"]), dec(qa["under"])])[0]
                hm, lm = _sides(np.where(ex, vals, vals + _anchor_shift(played, pl, p_qa)))
                pick_chk = True
            hmod, lmod = _sides(vals) if has_view else (None, None)   # the model alone, for the records
            if not promo or side == "higher":
                picks.append(Pick(gid, sport, f"{player} {up} {pl:g} {stat}{tag}", lbl, _rate(hi), hi,
                                  float(pr.get(f"{key}_mult_higher") or 1.0), sus, plat, ctx["info"],
                                  promo, cap, team, player, _rate(hm) if hm is not None else None, pick_chk,
                                  _rate(hmod) if hmod is not None else None))
            if not promo or side == "lower":
                picks.append(Pick(gid, sport, f"{player} {down} {pl:g} {stat}{tag}", lbl, _rate(lo), lo,
                                  float(pr.get(f"{key}_mult_lower") or 1.0), sus, plat, ctx["info"],
                                  promo, cap, team, player, _rate(lm) if lm is not None else None, pick_chk,
                                  _rate(lmod) if lmod is not None else None))
    for x in legs + picks:
        x.flag = flags.get((x.game_id, x.group), "")
    return legs, picks


def _prop_flag(pr: dict, line: float, has_view: bool, checked: bool, cfg: Config) -> str:
    """Red flags on a player prop (Dec 16, 2026). Quentin Grimes Less 14.5 PRA was priced only
    from the middle of the retail books, he had no stats on file, and his last 10 games
    averaged 20.3: nothing in the engine could confirm the line. A prop with neither a sharp
    price nor player stats, or whose line sits far from the player's own baseline (a role
    change the engine can't see), is held as "check inputs" instead of alerted."""
    if not has_view and not checked:
        return "no sharp book and no player stats"
    bl = pr.get("baseline")
    if has_view and bl is not None:
        bl = float(bl)
        if abs(line - bl) > max(cfg.flag_line_abs, cfg.flag_line_rel * abs(bl)):
            return f"line {line:g} is far from his average {bl:.1f}"
    return ""


# ============================================================================
# Searches
# ============================================================================


def kelly(p: float, d: float, cfg: Config) -> float:
    b = d - 1
    f = (p * d - 1) / b
    return max(0.0, min(f * cfg.kelly_fraction, cfg.max_stake_pct))


def find_singles(legs: List[Leg], cfg: Config) -> List[dict]:
    out = []
    for l in legs:
        if l.odds is None:
            continue
        gap = abs(l.p_model - l.p_market) if l.p_market is not None else 0.0
        out.append({"type": "single", "game": l.game_id, "sport": l.sport, "label": l.label, "market": l.market,
                    "odds": l.odds, "p_market": l.p_market, "p_model": l.p_model, "p": l.p_final,
                    "ev": l.ev, "stake_pct": kelly(l.p_final, l.decimal, cfg), "info": l.info,
                    "verified": l.verified, "underdog": l.underdog, "gap": gap,
                    "suspect": _suspect(l, cfg), "live": l.live, "decimal": l.decimal,
                    "model_agrees": _model_agrees(l), "extra_bar": _extra_bar(l), "over_ok": _over_ok(l, cfg),
                    "ev_market": _ev_market(l), "checked": bool(l.checked and l.p_market is not None),
                    # worst price still worth taking: where EV falls to this model's bar
                    "worst_odds": to_american((1 + cfg.single_min_ev) / l.p_final) if l.p_final > 0 else None})
    out.sort(key=lambda x: x["ev"], reverse=True)
    return out


def _suspect(l: Leg, cfg: Config) -> bool:
    if l.flag:
        return True
    if l.p_market is None:
        return False
    if l.market == "PROP":
        cap = cfg.max_gap_prop
    else:
        cap = cfg.max_gap_live if l.live else cfg.max_gap_game
    return abs(l.p_model - l.p_market) > cap


def _balanced(keys: List[str], sport_of: Dict[str, str], score: Dict[str, float], limit: int) -> List[str]:
    """Take the best `limit` keys round-robin across sports, so every sport with an edge
    gets into the pool and the search can mix sports instead of stacking one league."""
    by_sport: Dict[str, List[str]] = {}
    for k in sorted(keys, key=lambda k: score[k], reverse=True):
        by_sport.setdefault(sport_of[k], []).append(k)
    out: List[str] = []
    queues = sorted(by_sport.values(), key=lambda q: score[q[0]], reverse=True)
    while len(out) < limit and any(queues):
        for q in queues:
            if q and len(out) < limit:
                out.append(q.pop(0))
    return out


UNCHECKED_EXTRA_EV = 0.02   # one source only (no other books to compare): a higher bar


AGREE_MARKET_SLACK = 0.015  # the sharp books' fair price may be at most this far against the bet


def _sharp_src(cons: dict, key: str) -> bool:
    """True when the other-books price for `key` came from a named book. Dec 16, 2026: the
    odds feed falls back to the median of retail books when no sharp book quotes both
    sides, and retail books copy each other, so that median is not a sharp check: those
    legs are treated like DraftKings-only prices (the unchecked extra bar and pick cut)."""
    return (cons.get("books") or {}).get(key) != "median"


def _model_agrees(l: Leg) -> bool:
    """The sharp market's veto: when other books' prices exist, their fair price must not
    be clearly against the bet. (Until Oct 2026 the raw simulation also had to beat
    DraftKings by 4%; early-season simulations were the noisiest input, so that rule picked
    legs where the model was most wrong. Selection now runs on the final, market-anchored
    chance only.)"""
    if l.odds is None:
        return False
    if l.checked and l.p_market is not None and l.p_market * l.decimal < 1.0 - AGREE_MARKET_SLACK:
        return False
    return True


def _ev_market(l: Leg) -> Optional[float]:
    """The edge on the sharp market's price alone (no model): DraftKings' price against the
    other books' fair price. None without other books to compare."""
    if l.odds is None or not l.checked or l.p_market is None:
        return None
    return (1 - l.push) * (l.p_market * l.decimal - 1)


_OVER_RE = re.compile(r"\b(Over|More|Higher)\b")


def _is_player_over(label: str, market: str = "PROP") -> bool:
    """A player line on the over side. Game totals ("Over 220.5", market TOTAL) are not covered."""
    return market in ("PROP", "PICK") and bool(_OVER_RE.search(label or ""))


def _over_ok(l: Leg, cfg: Config) -> bool:
    """Config.over_min_p: a player over needs the sharp market's own chance at that level
    (the final chance when no other book priced it, which then also carries the unchecked bar)."""
    if not cfg.over_min_p or not _is_player_over(l.label, l.market):
        return True
    p = l.p_market if l.p_market is not None else l.p_final
    return p >= cfg.over_min_p


def _extra_bar(l: Leg) -> float:
    base = 0.0 if (l.checked and l.p_market is not None) else UNCHECKED_EXTRA_EV
    if l.alt == "direct":
        return base + _ALT_BARS[0]
    if l.alt == "stretched":
        return base + _ALT_BARS[1]
    return base


_ALT_BARS = [0.01, 0.04]   # set from Config each run (alt_extra_direct, alt_extra_stretched)


def find_parlays(legs: List[Leg], cfg: Config) -> List[dict]:
    pos: Dict[str, List[Leg]] = {}
    for l in legs:
        if (l.odds is not None and l.ev > cfg.parlay_leg_min_ev + _extra_bar(l) and not _suspect(l, cfg)
                and _model_agrees(l) and _over_ok(l, cfg) and l.p_final >= cfg.leg_min_p
                and (not cfg.legs_checked_only or (l.checked and l.p_market is not None))
                and (not cfg.pregame_only or not l.live)
                and (l.alt != "stretched" or cfg.alt_stretched_in_tickets)):
            pos.setdefault(l.game_id, []).append(l)
    for gid in pos:
        # One leg per player/stat (or game market) per game: alternate rungs of the same prop are
        # the same bet at different prices, so only the best one is considered.
        best_g: Dict[str, Leg] = {}
        for l in sorted(pos[gid], key=lambda l: l.ev, reverse=True):
            best_g.setdefault(l.group + ("" if l.market == "PROP" else "|" + l.label), l)
        pos[gid] = list(best_g.values())[:cfg.parlay_legs_per_game]
    games = _balanced(list(pos), {g: pos[g][0].sport for g in pos}, {g: pos[g][0].ev for g in pos},
                      cfg.parlay_max_games)
    out = []
    for k in range(2, min(cfg.max_parlay_legs, len(games)) + 1):
        for gs in itertools.combinations(games, k):
            for combo in itertools.product(*(pos[gid] for gid in gs)):
                d = math.prod(l.decimal for l in combo)
                if d < cfg.min_parlay_decimal or d > cfg.max_parlay_decimal:
                    continue
                if any(l.push for l in combo):
                    # A pushed leg drops out (DraftKings reprices the ticket without it).
                    p = math.prod(l.p_final * (1 - l.push) for l in combo)
                    ev = math.prod(l.p_final * (1 - l.push) * l.decimal + l.push for l in combo) - 1
                else:
                    p = math.prod(l.p_final for l in combo)
                    ev = p * d - 1
                sports = sorted({l.sport for l in combo})
                out.append({"type": "parlay", "legs": [l.label for l in combo],
                            "leg_odds": [l.odds for l in combo],
                            "leg_p": [round(l.p_final, 4) for l in combo],   # per-leg chance, for leg-level grading
                            "leg_p_mkt": [None if l.p_market is None else round(l.p_market, 4) for l in combo],
                            "leg_p_model": [round(l.p_model, 4) for l in combo],
                            "ev_market": (math.prod(l.p_market * (1 - l.push) * l.decimal + l.push for l in combo) - 1
                                          if all(l.checked and l.p_market is not None for l in combo) else None),
                            "sport": sports[0] if len(sports) == 1 else "multi", "sports": sports,
                            "games": list(gs), "p": p, "decimal": d, "american": to_american(d),
                            "ev": ev, "stake_pct": kelly(p, d, cfg),
                            "worst_odds": to_american((1 + cfg.parlay_min_ev) / p) if p > 0 else None,
                            "info": min(l.info for l in combo),
                            "verified": all(l.verified for l in combo)})
    out.sort(key=lambda x: x["ev"], reverse=True)
    return out


def _lift(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    ok = (a >= 0) & (b >= 0)
    if not ok.any():
        return None
    x, y = a[ok], b[ok]
    pa, pb = x.mean(), y.mean()
    return float((x & y).mean() / (pa * pb)) if pa * pb > 0 else None


def _pair_lifts(ls: List) -> np.ndarray:
    """_lift for every pair at once: joint hit rate over both rates, among the simulations
    where neither is void. Three matrix products instead of one pass per pair."""
    H = np.stack([l.hits for l in ls])
    X = (H == 1).astype(np.float32)
    V = (H >= 0).astype(np.float32)
    # Counts are exact in float32 (< 2**24 runs); divide in float64.
    both = (V @ V.T).astype(np.float64)     # runs where both are valid
    joint = (X @ X.T).astype(np.float64)    # runs where both hit (a hit is always valid)
    a_hit = (X @ V.T).astype(np.float64)    # runs where row hits and column is valid
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = joint * both / (a_hit * a_hit.T)
    lift[~np.isfinite(lift)] = np.nan   # no valid runs, or a leg that never hits: no lift
    return lift


def _documented(ls) -> bool:
    """Correlations the results support (Oct 2026 review): the same player's stats, and a
    quarterback's passing yards with his own receiver's catches or yards. Teammates in
    general (NBA same-team overs hit together at a lift of about 1.03, indistinguishable from
    opponents) and game-script links are priced as independent until data shows otherwise."""
    if any(getattr(l, "market", "PROP") not in ("PROP", "PICK") for l in ls):
        return False
    def who(l):
        g = getattr(l, "group", "") or ""
        return g.rsplit(" ", 1) if " " in g else (g, "")
    players = {who(l)[0] for l in ls}
    if len(players) == 1:
        return True
    if len(ls) == 2:
        (_, s1), (_, s2) = who(ls[0]), who(ls[1])
        t1, t2 = getattr(ls[0], "team", None), getattr(ls[1], "team", None)
        pair = {s1, s2}
        if t1 and t1 == t2 and "PASS_YDS" in pair and pair & {"REC", "REC_YDS"}:
            return True
    return False


def find_sgp_pairs(legs: List[Leg], cfg: Config) -> List[dict]:
    by_game: Dict[str, List[Leg]] = {}
    for l in legs:
        if l.odds is not None and (l.alt != "stretched" or cfg.alt_stretched_in_tickets):
            by_game.setdefault(l.game_id, []).append(l)
    out = []
    for gid, ls in by_game.items():
        if len(ls) < 2 or not any(l.market == "PROP" for l in ls):
            continue
        L = _pair_lifts(ls)
        for ia, ib in itertools.combinations(range(len(ls)), 2):
            a, b = ls[ia], ls[ib]
            # Skip same-market pairs and game-level pairs (ML + spread, total + BTTS):
            # books price those links heavily. Pairs involving a prop are where
            # SGP pricing is loosest.
            if a.group == b.group or (a.market != "PROP" and b.market != "PROP"):
                continue
            if cfg.no_same_game_unders and _same_game_unders([(gid, a.label), (gid, b.label)]):
                continue
            lift = float(L[ia, ib]) if _documented((a, b)) else 1.0
            if not lift >= 1.05:
                continue
            p = a.p_final * b.p_final * lift
            fair = 1 / p
            out.append({"type": "sgp", "game": gid, "legs": [a.label, b.label], "p": p,
                        "lift": lift, "fair_american": to_american(fair),
                        "bet_if_dk_pays_at_least": to_american(fair * (1 + cfg.parlay_min_ev)),
                        "product_american": to_american(a.decimal * b.decimal),
                        "ev_at_product": p * a.decimal * b.decimal - 1})
    out.sort(key=lambda x: x["ev_at_product"], reverse=True)
    return out


def _game_loss_dist(ps: Tuple[Pick, ...]) -> Tuple[np.ndarray, float]:
    m = np.stack([p.hits for p in ps])
    valid = (m >= 0).all(axis=0)
    losses = (m[:, valid] == 0).sum(axis=0)
    return np.bincount(losses, minlength=len(ps) + 1) / max(valid.sum(), 1), float(valid.mean())


def _loss_dist(picks: Tuple[Pick, ...], memo: Optional[dict] = None, with_valid: bool = False):
    """Distribution of the number of losing picks (picks may span games). Picks in the
    same game are handled jointly from the simulations; games are independent, so their
    distributions convolve. `memo` caches each game's distribution across combinations."""
    by_game: Dict[str, List[Pick]] = {}
    for p in picks:
        by_game.setdefault(p.game_id, []).append(p)
    dist, p_valid = np.array([1.0]), 1.0
    for ps in by_game.values():
        key = tuple(id(p) for p in ps)
        got = memo.get(key) if memo is not None else None
        if got is None:
            got = _game_loss_dist(tuple(ps))
            if memo is not None:
                memo[key] = got
        dist = np.convolve(dist, got[0])
        p_valid *= got[1]
    if with_valid:
        return dist, p_valid
    return dist


_ENTRY_KEEP = 300   # longest EV-ranked prefix any consumer reads (evaluate_promos)


# Correlated pick'em (Dec 3, 2026). Latent correlation between two players' stats in the same
# game, by relation (teammate "team" / opponent "opp") and stat pair, measured from ESPN box
# scores (NBA 2025-26 and 2026-27 to Dec 2: 1,557 games; NFL 2025 and 2026 to week 13: 451
# games): each regular's stat standardized against his own season, pairs pooled, shrunk by
# n / (n + 300), pairs under 0.02 dropped. Out of sample (last season's numbers on this season's
# games, lines at each player's median) the joint chance of two overs came out: QB passing yards
# with his receiver's yards 26.3% actual, 21.5% if independent, 25.6% from this table; NBA
# teammate assists + points 34.7% actual, 33.7% independent, 35.0% here. Built by corr_build.py.
# Applies to the stat's family: WNBA and college basketball use "nba", college football "nfl".
CORR_TABLE = {
    "nba": {
        "opp|AST|PA": 0.023, "opp|AST|PTS": 0.022, "opp|BLK|REB": 0.023, "opp|PA|PA": 0.045,
        "opp|PA|PR": 0.037, "opp|PA|PRA": 0.039, "opp|PA|PTS": 0.042, "opp|PRA|PRA": 0.038,
        "opp|PRA|PTS": 0.037, "opp|PR|PR": 0.034, "opp|PR|PRA": 0.036, "opp|PR|PTS": 0.035,
        "opp|PTS|PTS": 0.039, "opp|REB|REB": 0.027, "team|3PM|AST": 0.062, "team|3PM|RA": 0.036,
        "team|AST|PA": 0.073, "team|AST|PR": 0.07, "team|AST|PRA": 0.066, "team|AST|PTS": 0.079,
        "team|BLK|PA": 0.021, "team|BLK|PR": 0.029, "team|BLK|PRA": 0.028, "team|BLK|PTS": 0.021,
        "team|BLK|RA": 0.026, "team|BLK|REB": 0.031, "team|PA|PA": 0.042, "team|PA|PR": 0.029,
        "team|PA|PRA": 0.045, "team|PA|PTS": 0.023, "team|PA|RA": 0.062, "team|PA|REB": 0.027,
        "team|PA|STL": 0.023, "team|PRA|PRA": 0.047, "team|PRA|PTS": 0.028, "team|PRA|RA": 0.057,
        "team|PRA|REB": 0.026, "team|PRA|STL": 0.02, "team|PR|PRA": 0.033, "team|PR|RA": 0.06,
        "team|PR|REB": 0.026, "team|PTS|RA": 0.065, "team|PTS|REB": 0.027,
    },
    "nfl": {
        "opp|PASS_YDS|PASS_YDS": 0.054, "opp|PASS_YDS|REC": 0.026, "opp|PASS_YDS|REC_YDS": 0.032, "opp|RUSH_YDS|RUSH_YDS": -0.047,
        "team|PASS_YDS|REC": 0.213, "team|PASS_YDS|REC_YDS": 0.252, "team|PASS_YDS|RUSH_YDS": -0.058, "team|REC|REC": 0.037,
        "team|RUSH_YDS|RUSH_YDS": 0.025,
    },
}

_PICK_RX = re.compile(r"^(?P<player>.+?) (?P<side>More|Less|Higher|Lower) (?P<line>[\d.]+) (?P<stat>[A-Z0-9_]+)")
_ZCACHE: Dict[tuple, np.ndarray] = {}


def pick_rho(a: "Pick", b: "Pick") -> float:
    """Latent correlation between two picks in the same game (0 when unknown): the table's value
    for the relation and stats, signed by the picks' sides (an over with an under flips it)."""
    if a.team is None or b.team is None or a.player == b.player:
        return 0.0
    ma, mb = _PICK_RX.match(a.label), _PICK_RX.match(b.label)
    if not ma or not mb:
        return 0.0
    tab = CORR_TABLE.get(family(a.sport)) or {}
    rel = "team" if a.team == b.team else "opp"
    sa, sb = sorted((ma.group("stat"), mb.group("stat")))
    rho = tab.get(f"{rel}|{sa}|{sb}", 0.0)
    up = lambda m: m.group("side") in ("More", "Higher")
    return rho if up(ma) == up(mb) else -rho


def _corr_game_dist(ps: Tuple["Pick", ...], pes: Tuple[float, ...], cfg: Config) -> Optional[np.ndarray]:
    """Distribution of the number of misses among picks from ONE game, priced jointly with a
    Gaussian copula on the market's chances (None when no pair has a known correlation)."""
    k = len(ps)
    R = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            R[i, j] = R[j, i] = pick_rho(ps[i], ps[j])
    if not np.any(R - np.eye(k)):
        return None
    try:
        Lc = np.linalg.cholesky(R)
    except np.linalg.LinAlgError:
        return None
    key = (k, cfg.corr_draws, cfg.seed)
    if key not in _ZCACHE:
        _ZCACHE[key] = np.random.default_rng(cfg.seed + 101 * k).standard_normal((cfg.corr_draws, k))
    z = _ZCACHE[key] @ Lc.T
    from statistics import NormalDist
    th = np.array([NormalDist().inv_cdf(min(max(pe, 1e-6), 1 - 1e-6)) for pe in pes])
    misses = (z >= th).sum(axis=1)
    return np.bincount(misses, minlength=k + 1) / z.shape[0]


def _p_eff(p: "Pick", cfg: Config) -> Optional[float]:
    """The market's chance for a pick, 1.5 points lower when only DraftKings priced it."""
    if p.p_mkt is None:
        return None
    return p.p_mkt - (0.0 if p.mkt_checked else cfg.pick_unchecked_extra)


def find_pickem_entries(picks: List[Pick], platform: str, payouts: str, cfg: Config,
                        top: Optional[int] = None) -> List[dict]:
    """Pick'em entries valued on the sharp market's numbers (Oct 30, 2026 review).

    Every pick needs a market chance (other books' price translated to the app's line by the
    simulation) of at least pick_min_mkt, and the ENTRY's value is computed from those chances
    alone: payout table x chance of each number of misses. Picks from different games are
    independent; since Dec 3, 2026 picks from the SAME game are priced jointly with the measured
    correlations (CORR_TABLE, e.g. a quarterback and his own receiver), and each entry also
    reports its independent value ("ev_independent") and the difference ("corr_lift"). One
    player per entry. So a strong pick can
    carry a weaker one: going from 2 picks at 3x to 3 picks at 6x adds value whenever the
    third pick is better than 50%. The EV bar (cfg.ud_min_ev) is applied in select().
    A pick whose player may sit counts as void (the app shrinks or refunds the entry): that
    share is taken from the simulation and counted as break-even."""
    top = top or cfg.pickem_pool
    table = PICKEM_PAYOUTS[platform][payouts]
    best: Dict[Tuple[str, str], Pick] = {}
    for p in picks:
        pe = _p_eff(p, cfg)
        if p.suspect or p.platform != platform or pe is None or pe < cfg.pick_min_mkt:
            continue
        if cfg.over_min_p and not p.promo and _is_player_over(p.label) and pe < cfg.over_min_p:
            continue                                       # player overs need a stronger market price
        k = (p.game_id, p.group)
        if k not in best or pe > _p_eff(best[k], cfg):
            best[k] = p
    keyed = {f"{p.game_id}|{p.group}": p for p in best.values()}
    pool = [keyed[k] for k in _balanced(list(keyed), {k: v.sport for k, v in keyed.items()},
                                        {k: _p_eff(v, cfg) for k, v in keyed.items()}, top)]
    valid_share = {id(p): float((p.hits >= 0).mean()) for p in pool}
    corr_memo: Dict[tuple, Optional[np.ndarray]] = {}
    rows = []
    for size in (cfg.flex_sizes if payouts == "flex" else cfg.ud_sizes):
        if size not in table:
            continue
        for combo in itertools.combinations(pool, size):
            named = [p.player for p in combo if p.player]
            if len(set(named)) < len(named):
                continue                                   # the apps take each player once
            counts: Dict[str, int] = {}
            for p in combo:
                counts[p.game_id] = counts.get(p.game_id, 0) + 1
            if max(counts.values()) > cfg.ud_max_per_game:
                continue
            if cfg.no_same_game_unders and _same_game_unders([(p.game_id, p.label) for p in combo]):
                continue
            if len(counts) == 1 and combo[0].sport != "tennis":
                tm = {p.team for p in combo}
                if None in tm or len(tm) < 2:
                    continue                               # one game needs both teams
            n_promo = sum(p.promo for p in combo)
            if n_promo > cfg.max_promo_picks:
                continue
            mult = math.prod(p.mult for p in combo)
            dist = np.array([1.0])
            for p in combo:
                pe = _p_eff(p, cfg)
                dist = np.convolve(dist, [pe, 1.0 - pe])  # index = number of misses
            p_valid = math.prod(valid_share[id(p)] for p in combo)
            ev_ind = sum(dist[l] * m for l, m in table[size].items() if l < len(dist)) * mult - 1
            # Correlated picks (Dec 3, 2026): picks sharing a game are priced jointly.
            pairs = []
            if cfg.use_corr and len(counts) < size:
                cdist = np.array([1.0])
                for gid_ in counts:
                    gp = tuple(p for p in combo if p.game_id == gid_)
                    pes = tuple(_p_eff(p, cfg) for p in gp)
                    gd = None
                    if len(gp) > 1:
                        ck = tuple(id(p) for p in gp)
                        gd = corr_memo.get(ck, False)
                        if gd is False:
                            gd = corr_memo[ck] = _corr_game_dist(gp, pes, cfg)
                        if gd is not None:
                            pairs += [[gp[i].label, gp[j].label, round(pick_rho(gp[i], gp[j]), 3)]
                                      for i in range(len(gp)) for j in range(i + 1, len(gp))
                                      if pick_rho(gp[i], gp[j])]
                    if gd is None:
                        gd = np.array([1.0])
                        for pe in pes:
                            gd = np.convolve(gd, [pe, 1.0 - pe])
                    cdist = np.convolve(cdist, gd)
                if pairs:
                    dist = cdist
            ev_played = sum(dist[l] * m for l, m in table[size].items() if l < len(dist)) * mult - 1
            rows.append((float(p_valid * ev_played), size, combo, dist, p_valid, mult, n_promo,
                         float(p_valid * ev_ind), pairs))
    rows.sort(key=lambda r: r[0], reverse=True)
    out = []
    for rank, (ev, size, combo, dist, p_valid, mult, n_promo, ev_ind, pairs) in enumerate(rows):
        if rank >= _ENTRY_KEEP and ev < cfg.ud_min_ev:
            break
        caps = [p.max_stake for p in combo if p.max_stake]
        sports = {p.sport for p in combo}
        p_paid = sum(dist[l] for l, m in table[size].items() if l < len(dist) and m * mult >= 1.0) * p_valid
        be = (table[size][0] * mult) ** (-1.0 / size)
        out.append({"type": "pickem", "platform": platform, "payouts": payouts, "size": size,
                    "picks": [p.label for p in combo], "p_all_hit": float(dist[0] * p_valid),
                    "p_paid": float(p_paid), "games": sorted({p.game_id for p in combo}),
                    "ev": float(ev), "ev_market": float(ev), "p_void": round(1 - p_valid, 4),
                    "promo_picks": n_promo, "max_stake": min(caps) if caps else None,
                    "pick_probs": [round(_p_eff(p, cfg), 3) for p in combo],
                    "pick_p_mkt": [round(p.p_mkt, 3) for p in combo],
                    "pick_p_model": [None if p.p_model is None else round(p.p_model, 3) for p in combo],
                    "break_even_pick": round(be, 4),
                    "dist": [float(x) for x in dist], "mult": mult, "multiplier": table[size][0] * mult,
                    "info": min(p.info for p in combo),
                    "ev_independent": round(ev_ind, 4), "corr_lift": round(ev - ev_ind, 4),
                    "corr_pairs": pairs,
                    "sport": sports.pop() if len(sports) == 1 else "multi"})
    return out


# ============================================================================
# Promotions: which ticket each boost, bonus bet or free entry is worth most on
# ============================================================================


def _dk_candidates(legs: List[Leg], cfg: Config) -> List[dict]:
    # Legs that can push are left out: boosts and bonus bets settle a push by their own rules.
    usable = [l for l in legs if l.odds is not None and l.verified and not _suspect(l, cfg) and not l.push]
    cands = [{"kind": "single", "legs": [l.label], "games": [l.game_id], "p": l.p_final,
              "decimal": l.decimal, "sport": l.sport} for l in usable]
    by_game: Dict[str, List[Leg]] = {}
    for l in usable:
        by_game.setdefault(l.game_id, []).append(l)
    for gid in by_game:  # best three legs per game by expected return
        by_game[gid] = sorted(by_game[gid], key=lambda l: l.p_final * l.decimal, reverse=True)[:3]
    games = list(by_game)
    for k in range(2, min(cfg.promo_max_legs, len(games)) + 1):
        for gs in itertools.combinations(games, k):
            for combo in itertools.product(*(by_game[g] for g in gs)):
                sports = {l.sport for l in combo}
                cands.append({"kind": "parlay", "legs": [l.label for l in combo], "games": list(gs),
                              "p": math.prod(l.p_final for l in combo),
                              "decimal": math.prod(l.decimal for l in combo),
                              "sport": sports.pop() if len(sports) == 1 else "multi"})
    return cands


def _promo_label(pr: dict) -> str:
    try:
        v = float(pr.get("value") or 0)
    except (TypeError, ValueError):
        v = 0.0
    names = {"profit_boost": f"{v:g}% profit boost", "bonus_bet": f"${v:g} bonus bet",
             "entry_boost": f"{v:g}% entry boost", "free_entry": f"${v:g} free entry",
             "loss_refund": "loss refund (bonus entries)"}
    return f"{pr.get('platform', 'DraftKings')} {names.get(pr.get('type'), pr.get('type'))}"


def evaluate_promos(promos: List[dict], legs: List[Leg], entries: Dict[str, List[dict]],
                    cfg: Config) -> List[dict]:
    """For each active promo, find the ticket where it adds the most expected profit.

    A promo can turn a slightly -EV ticket into a +EV one, so candidates are not
    limited to +EV legs. Bonus bets keep no stake, so they favour longer odds;
    profit boosts favour the highest-probability ticket whose price, once boosted,
    beats its true odds.
    """
    recs = []
    dk = None
    for pr in promos or []:
        if pr.get("status", "active") != "active":
            continue
        plat, typ = pr.get("platform", "DraftKings"), pr.get("type")
        try:
            val = float(pr.get("value") or 0)
        except (TypeError, ValueError):
            val = 0.0
        best = None
        if plat == "DraftKings":
            dk = dk if dk is not None else _dk_candidates(legs, cfg)
            for c in dk:
                if c["kind"] not in pr.get("applies", ["single", "parlay"]):
                    continue
                if len(c["legs"]) < int(pr.get("min_legs", 1)):
                    continue
                if pr.get("min_odds") is not None and c["decimal"] < dec(pr["min_odds"]):
                    continue
                p, d = c["p"], c["decimal"]
                if typ == "profit_boost":
                    stake = float(pr.get("max_stake") or 10)
                    d_eff = 1 + (d - 1) * (1 + val / 100)
                    ev_usd = stake * (p * d_eff - 1)
                elif typ == "bonus_bet":
                    if val <= 0:
                        continue            # a $0 bonus bet: nothing to place
                    stake, d_eff = val, d
                    ev_usd = stake * p * (d - 1)
                else:
                    continue
                if best is None or ev_usd > best["ev_usd"]:
                    best = {"kind": c["kind"], "use_on": c["legs"], "sport": c["sport"], "p": p,
                            "decimal": d_eff, "odds": to_american(d_eff), "base_odds": to_american(d),
                            "stake": stake, "ev_usd": ev_usd, "ev": ev_usd / stake,
                            "base_ev": p * d - 1}
        else:
            for e in entries.get(plat, [])[:300]:
                if e["size"] < int(pr.get("min_picks", 2)):
                    continue
                if pr.get("entry_type") and e["payouts"] != pr["entry_type"]:
                    continue
                table = PICKEM_PAYOUTS[plat][e["payouts"]][e["size"]]
                dist = e["dist"]
                pay = {l: m * e["mult"] for l, m in table.items()}
                base = sum(dist[l] * m for l, m in pay.items() if l < len(dist)) - 1
                if typ == "entry_boost":
                    stake = float(pr.get("max_stake") or 10)
                    pay2 = {l: (m + (m - 1) * val / 100 if m > 1 else m) for l, m in pay.items()}
                    ev_usd = stake * (sum(dist[l] * m for l, m in pay2.items() if l < len(dist)) - 1)
                    top_mult = max(pay2.values())
                elif typ == "free_entry":
                    stake = val
                    ev_usd = stake * sum(dist[l] * max(m - 1, 0) for l, m in pay.items() if l < len(dist))
                    top_mult = max(pay.values())
                elif typ == "loss_refund":
                    stake = float(pr.get("max_stake") or 10)
                    exp_loss = stake * sum(dist[l] * max(0.0, 1 - pay.get(l, 0.0)) for l in range(len(dist)))
                    refund = min(exp_loss, val) if val > 0 else exp_loss
                    ev_usd = stake * base + cfg.bonus_credit_value * refund
                    top_mult = max(pay.values())
                else:
                    continue
                if best is None or ev_usd > best["ev_usd"]:
                    best = {"kind": "pickem", "payouts": e["payouts"], "size": e["size"],
                            "use_on": e["picks"], "sport": e["sport"], "p": e["p_all_hit"],
                            "decimal": top_mult, "stake": stake, "ev_usd": ev_usd,
                            "ev": ev_usd / stake if stake else 0.0, "base_ev": base}
        if best is None:
            recs.append({"type": "promo", "promo_id": pr.get("id"), "promo": _promo_label(pr),
                         "platform": plat, "action": "hold", "why": "No eligible ticket on this slate."})
            continue
        hours = pr.get("expires_hours")
        expiring = hours is not None and float(hours) <= 24
        if best["ev_usd"] > 0 and best["ev"] >= cfg.promo_min_ev:
            action = "use now"
        elif expiring and best["ev_usd"] > 0:
            action = "use now (expires soon)"
        else:
            action = "hold"
        best.update({"type": "promo", "promo_id": pr.get("id"), "promo": _promo_label(pr),
                     "platform": plat, "action": action})
        recs.append(best)
    return recs


# ============================================================================
# Driver
# ============================================================================


def _alert_key(a: dict) -> tuple:
    """Identity of a ticket. Game-line labels ("Over 2.5", "Both teams score") repeat across
    games, so the game(s) are part of the key; a promo's id is too (two promos can point at
    the same ticket)."""
    games = a.get("games") or ([a["game"]] if a.get("game") else [])
    return (a.get("type"), a.get("platform"), a.get("promo_id"), tuple(str(g) for g in games),
            tuple(a.get("legs") or a.get("picks") or a.get("use_on") or [a.get("label")]))


def _leg_keys(t: dict) -> set:
    """(game, label) of every DraftKings leg in a ticket."""
    if t.get("legs"):
        gids = t.get("games") if t.get("type") == "parlay" and t.get("games") else [t.get("game")] * len(t["legs"])
        return set(zip(gids, t["legs"]))
    if t.get("label") is not None:
        return {(t.get("game"), t["label"])}
    return set()


_PLAYER_RX = (
    re.compile(r"^(?:LIVE )?(.+?) [A-Z0-9_]+ (?:Over|Under) -?[\d.]+$"),             # DraftKings prop label
    re.compile(r"^(?:LIVE )?(.+?) (?:More|Less|Higher|Lower|Over|Under) -?[\d.]+\b"),  # pick'em / worded leg
    re.compile(r"^(?:LIVE )?([^:]+): "),                                            # "Player: Over 6.5 points"
)


def _norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _players_of(names) -> set:
    """Players named in a ticket's legs (game lines name none)."""
    out = set()
    for nm in names or []:
        nm = re.sub(r"^LIVE ", "", str(nm).replace(" (promo line)", ""))
        for rx in _PLAYER_RX:
            m = rx.match(nm)
            if m:
                out.add(_norm_name(m.group(1)))
                break
    return out


def _ticket_names(a: dict) -> list:
    return list(a.get("legs") or a.get("picks") or a.get("use_on") or ([a["label"]] if a.get("label") else []))


def _ticket_games(a: dict) -> set:
    return {str(g) for g in (a.get("games") or ([a["game"]] if a.get("game") else []))}


_UNDER_WORD = re.compile(r"\b(under|less|lower)\b", re.I)


def _same_game_unders(items) -> bool:
    """True when two (game, label) items are unders from the same game."""
    seen = set()
    for g, lab in items:                      # player unders and game-total unders alike
        if _UNDER_WORD.search(str(lab)):
            if g in seen:
                return True
            seen.add(g)
    return False


def _ticket_leg_games(a: dict) -> Dict[str, int]:
    """Legs per game in a ticket (from legs_detail; else one per listed game)."""
    out: Dict[str, int] = {}
    ld = a.get("legs_detail") or []
    gl = [str(l.get("game")) for l in ld if l.get("game")] if ld else [str(g) for g in (a.get("games") or ([a["game"]] if a.get("game") else []))]
    for g in gl:
        out[g] = out.get(g, 0) + 1
    return out


_PICKEM_WORD = re.compile(r"\b(more|less|higher|lower)\b", re.I)


def _is_pickem_ticket(a: dict) -> bool:
    return a.get("type") == "pickem" or a.get("platform") in ("Underdog", "PrizePicks")


def _is_pickem_names(names) -> bool:
    """An open ticket from an earlier scan, known only by its leg names: pick'em picks read
    More/Less (PrizePicks) or Higher/Lower (Underdog); DraftKings legs read Over/Under/ML."""
    return any(_PICKEM_WORD.search(str(n)) for n in names)


def apply_exposure(alerts: List[dict], open_tickets: list, cfg: Config) -> Tuple[List[dict], dict]:
    """Caps across the whole book, counting tickets still open from earlier scans: per game,
    per player and in total. A ticket that is itself already open (same legs) is kept and not
    counted twice. Promos are exempt (they are free value on a stake already planned)."""
    per_game: Dict[str, int] = {}
    per_player: Dict[str, int] = {}
    open_keys = set()
    dk_keys = set()
    legs_game: Dict[str, int] = {}     # legs per game across the open book
    for ot in open_tickets or []:
        if not isinstance(ot, dict):
            continue
        names = [n.get("name") if isinstance(n, dict) else n for n in (ot.get("legs") or [])]
        key = frozenset(_norm_name(n) for n in names if n)
        if not key or key in open_keys:
            continue        # the same ticket listed twice (or no legs) counts once / not at all
        open_keys.add(key)
        if not _is_pickem_names(names):
            dk_keys.add(key)
        for gm in {str(x) for x in (ot.get("games") or [])}:
            per_game[gm] = per_game.get(gm, 0) + 1
        for gm in [str(x) for x in (ot.get("games") or [])]:
            legs_game[gm] = legs_game.get(gm, 0) + 1
        for pl in _players_of(names):
            per_player[pl] = per_player.get(pl, 0) + 1
    n_open = len(open_keys)
    dk_open = len(dk_keys)
    dk_new = 0
    kept, blocked = [], []
    for a in alerts:
        if a.get("type") == "promo":
            kept.append(a)
            continue
        names = _ticket_names(a)
        if frozenset(_norm_name(n) for n in names) in open_keys:
            kept.append(a)          # already on the book: the scan just refreshes it
            continue
        gs, pls = _ticket_games(a), _players_of(names)
        reason = None
        if n_open >= cfg.max_open_total:
            reason = f"{n_open} tickets already open (cap {cfg.max_open_total})"
        elif any(per_game.get(g, 0) >= cfg.max_open_per_game for g in gs):
            reason = f"game already in {cfg.max_open_per_game} open tickets"
        elif any(per_player.get(pl, 0) >= cfg.max_open_per_player for pl in pls):
            reason = f"player already in {cfg.max_open_per_player} open ticket(s)"
        elif any(legs_game.get(g, 0) + n >= cfg.max_legs_per_game + 1 for g, n in _ticket_leg_games(a).items()):
            reason = f"game would have more than {cfg.max_legs_per_game} legs across open tickets"
        elif not _is_pickem_ticket(a) and dk_new >= cfg.max_dk_alerts:
            reason = f"DraftKings limited to {cfg.max_dk_alerts} new ticket(s) a scan (pick'em first)"
        elif not _is_pickem_ticket(a) and dk_open + dk_new >= cfg.max_open_dk:
            reason = f"DraftKings already has {dk_open + dk_new} open tickets (cap {cfg.max_open_dk})"
        if reason:
            blocked.append({"ticket": names, "reason": reason})
            continue
        n_open += 1
        dk_new += 0 if _is_pickem_ticket(a) else 1
        for g in gs:
            per_game[g] = per_game.get(g, 0) + 1
        for g, n in _ticket_leg_games(a).items():
            legs_game[g] = legs_game.get(g, 0) + n
        for pl in pls:
            per_player[pl] = per_player.get(pl, 0) + 1
        kept.append(a)
    return kept, {"open": len(open_keys), "blocked": blocked}


def ref_books(slate: dict) -> Dict[tuple, str]:
    """Which book each player line's fair price came from: {(game id, "Player STAT"): book}.
    "pinnacle", "betonlineag", "fanduel"... or "median" when the feed fell back to the middle of
    the other books; "draftkings" when no other book quoted the line. Stored on every alerted leg
    (Nov 25, 2026 review: the record could not say which reference prices held up)."""
    out: Dict[tuple, str] = {}
    for sl in slate.get("slates") or []:
        for g in sl.get("games") or []:
            for pr in g.get("props") or []:
                try:
                    key = (str(g.get("id")), f"{pr['player']} {str(pr['stat']).upper()}")
                except (KeyError, TypeError):
                    continue
                out[key] = (pr.get("consensus_book") or "other") if pr.get("consensus") else "draftkings"
    return out


def _legs_detail(a: dict, leg_by: Dict[tuple, "Leg"], pick_by: Dict[str, List["Pick"]],
                 ginfo: Dict[str, dict], refs: Optional[Dict[tuple, str]] = None) -> List[dict]:
    """Every leg of a ticket with its own chances, for the scan to store as-is: the engine
    label (name), the game id, DraftKings' price, the final chance (p), the sharp market's
    chance (p_mkt) and the model's own (p_model). Leg-level grading and closing-line value
    are computed from these."""
    out = []
    if a.get("type") == "pickem":
        gset = set(a.get("games") or [])
        for nm in a.get("picks") or []:
            pk = next((x for x in pick_by.get(nm, []) if x.game_id in gset), None)
            d = {"name": nm, "game": pk.game_id if pk else None, "market": "PICK",
                 "platform": a.get("platform"), "p": round(pk.p, 4) if pk else None,
                 "p_mkt": None if pk is None or pk.p_mkt is None else round(pk.p_mkt, 4),
                 "checked": bool(pk and pk.mkt_checked)}
            d["display"] = describe_leg(nm, d["game"], pk, ginfo)["name"]
            _leg_extras(d, pk, ginfo, refs)
            out.append(d)
        return out
    names = _ticket_names(a)
    if a.get("type") == "parlay" and a.get("games") and len(a["games"]) == len(names):
        gids = [str(g) for g in a["games"]]
    else:
        gids = [str(a.get("game"))] * len(names) if a.get("game") is not None else [None] * len(names)
    for nm, gid in zip(names, gids):
        l = leg_by.get((gid, nm))
        d = {"name": nm, "game": gid, "market": l.market if l else None,
             "odds": l.odds if l else None, "p": round(l.p_final, 4) if l else None,
             "p_mkt": None if l is None or l.p_market is None else round(l.p_market, 4),
             "p_model": round(l.p_model, 4) if l else None,
             "checked": bool(l and l.checked and l.p_market is not None)}
        d["display"] = describe_leg(nm, gid, l, ginfo)["name"]
        _leg_extras(d, l, ginfo, refs)
        out.append(d)
    return out


def _leg_extras(d: dict, obj, ginfo: Dict[str, dict], refs: Optional[Dict[tuple, str]]) -> None:
    """The leg's own game start and, for player lines, the book its fair price came from."""
    gi = ginfo.get(str(d.get("game"))) if d.get("game") is not None else None
    if gi and gi.get("start"):
        d["start"] = gi["start"]
    group = getattr(obj, "group", None)
    if refs and group and (str(d.get("game")), group) in refs:
        d["ref"] = refs[(str(d.get("game")), group)]


def select(slate: dict, legs: List[Leg], picks: List[Pick], cfg: Config, with_promos: bool = True,
           with_sgp_pairs: bool = True) -> dict:
    """Apply one profile's searches and thresholds to already-simulated games.
    with_sgp_pairs=False skips the (display-only) same-game pair table for callers that
    discard it."""
    singles = find_singles(legs, cfg)
    parlays = find_parlays(legs, cfg)
    sgps = find_sgp_pairs(legs, cfg) if with_sgp_pairs else []
    ud = find_pickem_entries(picks, "Underdog", cfg.ud_payouts, cfg) if picks else []
    pp: List[dict] = []
    for kind in cfg.pp_payouts:
        pp += find_pickem_entries(picks, "PrizePicks", kind, cfg) if picks else []
    pp.sort(key=lambda x: x["ev"], reverse=True)
    promos = evaluate_promos(slate.get("promos", []), legs, {"Underdog": ud, "PrizePicks": pp}, cfg) if with_promos else []

    alerts, checks, combine_only = [], [], []
    hit_ok = lambda t: (t.get("p") or 0) >= cfg.min_hit_dk
    # Legs are identified by (game, label): game-line labels repeat across games.
    checked_lbl = {(l.game_id, l.label) for l in legs if l.checked and l.p_market is not None}
    if cfg.live_props_only:
        # Live: game lines (moneyline, spread, total) are priced for the board but never bet.
        # In-game game lines move faster than any feed can check them; live props don't.
        prop_lbl = {(l.game_id, l.label) for l in legs if l.market == "PROP"}
        singles = [x for x in singles if x.get("market") == "PROP"]
        parlays = [p for p in parlays if _leg_keys(p) <= prop_lbl]
        sgps = [q for q in sgps if _leg_keys(q) <= prop_lbl]
    for s in singles:
        if cfg.singles_checked_only and (s["game"], s["label"]) not in checked_lbl:
            continue   # live: no fresh other-book price to confirm DraftKings is off, so no bet
        if (s["ev"] >= cfg.single_min_ev + s.get("extra_bar", 0.0) and s["info"] >= cfg.min_info and s["verified"]
                and s["decimal"] >= cfg.min_single_decimal and hit_ok(s) and s.get("model_agrees", True)
                and s.get("over_ok", True)):
            if s["suspect"]:
                checks.append(s)
            elif cfg.singles_ml_only and s.get("market") not in cfg.single_markets:
                combine_only.append(s)      # an edge, but only bet inside a combination
            else:
                alerts.append(s)
    ok_parlays = [p for p in parlays if p["ev"] >= cfg.parlay_min_ev and p["info"] >= cfg.min_info and p["verified"]
                  and hit_ok(p)]
    ok_parlays.sort(key=value_score, reverse=True)
    alerts += _with_mixed(ok_parlays, lambda p: p["sport"] == "multi", cfg.max_parlay_alerts)
    # Parlays made only of this run's single picks (different games). Each leg already
    # clears the single bar, so the ticket is +EV too; the best one is always alerted
    # so a slate with several picks also offers them combined.
    picked = {(s["game"], s["label"]) for s in alerts + combine_only if s.get("type") == "single"}
    picked_legs = [l for l in legs if (l.game_id, l.label) in picked]
    # (No minimum multiplier here: Royal Flush's 4x floor is for parlays hunting long prices.)
    pick_parlays = [dict(p, from_picks=True)
                    for p in find_parlays(picked_legs, replace(cfg, min_parlay_decimal=1.0))
                    if p["verified"] and p["info"] >= cfg.min_info and p["ev"] >= cfg.parlay_min_ev and hit_ok(p)]
    pick_parlays.sort(key=value_score, reverse=True)
    keys = {_alert_key(x) for x in alerts}
    def _add(t):
        k = _alert_key(t)
        if k in keys:
            for x in alerts:
                if _alert_key(x) == k and t.get("from_picks"):
                    x["from_picks"] = True
            return False
        alerts.append(t); keys.add(k)
        return True
    if pick_parlays:
        _add(pick_parlays[0])
    # Every edge that can't be bet alone goes out inside a combination: the best
    # cross-game parlay that holds it, otherwise a same-game parlay to build in
    # DraftKings' SGP builder at a minimum price.
    added = 0
    covered = lambda key: any(key in _leg_keys(x) for x in alerts if x.get("legs"))
    sgq = find_sgp_quotes(slate, legs, cfg)
    sgp_checks = find_sgp_checks(picked_legs, cfg, {q["game"] for q in sgq})
    for s in combine_only:
        key = (s["game"], s["label"])
        if covered(key) or added >= cfg.max_combo_alerts:
            continue
        pool = [p for p in pick_parlays + ok_parlays if key in _leg_keys(p)]
        if pool and _add(max(pool, key=value_score)):
            added += 1
            continue
        same = [q for q in sgp_checks if key in _leg_keys(q) and hit_ok(q)]
        if same and _add(same[0]):
            added += 1
    ok_sgp = [q for q in sgq if len(q["legs"]) <= cfg.max_parlay_legs and q["ev"] >= cfg.parlay_min_ev and q["info"] >= cfg.min_info
              and q["verified"] and not q["suspect"] and q["decimal"] >= cfg.min_single_decimal and hit_ok(q)]
    alerts += ok_sgp[:cfg.max_parlay_alerts]
    for entries in (ud, pp):
        ok = sorted([e for e in entries if e["ev"] >= cfg.ud_min_ev and e["info"] >= cfg.min_info
                     and e.get("p_paid", 1.0) >= cfg.min_paid_pickem],
                    key=value_score, reverse=True)
        # Entries sharing more than one pick are mostly the same bet: keep the best of them.
        distinct: List[dict] = []
        for e in ok:
            if all(len(set(e["picks"]) & set(x["picks"])) <= cfg.max_shared_picks for x in distinct):
                distinct.append(e)
        alerts += _with_mixed(distinct, lambda e: e["sport"] == "multi", cfg.max_entry_alerts)
    for r in promos:
        if r["action"].startswith("use"):
            alerts.append(r)
    # Best first: the site's "best bet" is the top of this order. Pick'em entries lead
    # (pickem_first), then DraftKings tickets; each group best value first.
    alerts.sort(key=lambda a: (cfg.pickem_first and _is_pickem_ticket(a), value_score(a)), reverse=True)
    # Exposure: at most 2 tickets touching any one game per model, best first, so one
    # misjudged game costs one or two stakes, not a pile of them. Promos are exempt.
    per_game: Dict[str, int] = {}
    kept = []
    for a in alerts:
        gs = set(a.get("games") or ([a["game"]] if a.get("game") else []))
        if a.get("type") != "promo" and any(per_game.get(gm, 0) >= cfg.max_per_game_alerts for gm in gs):
            continue
        for gm in gs:
            per_game[gm] = per_game.get(gm, 0) + 1
        kept.append(a)
    alerts = kept
    alerts, exposure = apply_exposure(alerts, slate.get("open_tickets") or [], cfg)
    ginfo = game_info(slate)
    refs = ref_books(slate)
    leg_by = {(l.game_id, l.label): l for l in legs}
    pick_by: Dict[str, List[Pick]] = {}
    for pk in picks:
        pick_by.setdefault(pk.label, []).append(pk)
    alerts = [dict({k: v for k, v in a.items() if k != "dist"}, model=cfg.profile, value=round(value_score(a), 5),
                   legs_detail=_legs_detail(a, leg_by, pick_by, ginfo, refs))
              for a in alerts]
    slim = lambda es: [{k: v for k, v in e.items() if k != "dist"} for e in es[:10]]
    if cfg.profile == "live":
        # One ticket per game: the live scan's worst nights came from four tickets built on
        # the same read of one game (Knicks, FIU, Cavaliers), so one wrong read cost four bets.
        # Keep the best-value ticket touching each game; a parlay counts against every game in it.
        used: Dict[str, int] = {}
        kept = []
        for a in sorted(alerts, key=value_score, reverse=True):
            gids = set(a.get("games") or [])
            if a.get("game"):
                gids.add(a["game"])
            if any(used.get(gid, 0) >= cfg.live_max_ml_per_game for gid in gids):
                continue
            for gid in gids:
                used[gid] = used.get(gid, 0) + 1
            kept.append(a)
        alerts = kept
    return {"alerts": alerts, "exposure": exposure, "check_inputs": checks, "singles": singles, "parlays": parlays[:20],
            "pick_parlays": pick_parlays[:3],
            "sgp_pairs": sgps[:10], "sgp_quotes": sgq, "underdog": slim(ud), "prizepicks": slim(pp),
            "promos": promos,
            "closest": closest_miss([] if cfg.profile == "safe" else
                                    [x for x in singles if not cfg.singles_ml_only or x.get("market") in cfg.single_markets], parlays + [q for q in sgq if not q["suspect"]], ud + pp, legs, cfg,
                                    picks, game_info(slate))}


def value_score(t: dict) -> float:
    """Best bang for the buck: how likely the ticket pays and how much, together. It is the
    bankroll growth from the bet at its best (Kelly) stake: a big edge counts, but payouts
    that rarely come are discounted, so a long-shot parlay doesn't win on edge alone.
    Pick'em entries (partial payouts) use the all-hit chance and the payout that gives
    the same edge."""
    p = t.get("p_all_hit", t.get("p"))
    ev = t.get("ev")
    if p is None or ev is None or not (0 < p < 1):
        return (ev or 0.0) / 4
    de = (1 + ev) / p
    b = de - 1
    if b <= 0:
        return -1.0
    f = (b * p - (1 - p)) / b
    if f <= 0:
        return min(0.0, ev)
    return p * math.log(1 + b * f) + (1 - p) * math.log(1 - f)


def _with_mixed(ranked: List[dict], is_mixed, k: int) -> List[dict]:
    """Top k by EV, but if a qualifying ticket mixes sports and none of the top k does,
    swap it in for the k-th so cross-sport tickets are always surfaced."""
    top = ranked[:k]
    if top and not any(is_mixed(x) for x in top):
        mixed = next((x for x in ranked[k:] if is_mixed(x)), None)
        if mixed is not None:
            top = top[:k - 1] + [mixed] if k > 1 else top + [mixed]
    return top


STAT_WORDS = {"PTS": "points", "REB": "rebounds", "AST": "assists", "3PM": "threes",
              "PRA": "pts + reb + ast", "PASS_YDS": "passing yards", "PASS_TD": "passing TDs",
              "PASS_ATT": "pass attempts", "COMP": "completions", "INT": "interceptions",
              "RUSH_YDS": "rushing yards", "RUSH_ATT": "rush attempts", "REC": "receptions",
              "REC_YDS": "receiving yards", "ANY_TD": "anytime TD", "GOALS": "goals",
              "SOG": "shots on goal", "SAVES": "saves", "BLOCKS": "blocked shots",
              "ASSISTS": "assists", "SOT": "shots on target", "SHOTS": "shots",
              "FGM": "field goals made", "FTM": "free throws made", "PR": "pts + reb", "PA": "pts + ast",
              "RA": "reb + ast", "STL": "steals", "BLK": "blocks", "STL_BLK": "steals + blocks",
              "TO": "turnovers", "PAT": "extra points made", "KICK_PTS": "kicking points",
              "RUSH_REC_YDS": "rush + rec yards", "PASS_RUSH_YDS": "pass + rush yards"}


def game_info(slate: dict) -> Dict[str, dict]:
    """game id -> {matchup, start, sport} for display ("Knicks @ Cavaliers")."""
    out = {}
    for sl in slate.get("slates", [slate]):
        sport = str(sl.get("sport", "")).lower()
        for g in sl.get("games", []):
            if g.get("id") is None:
                continue
            m = g.get("matchup") or f"{g.get('away', '?')} @ {g.get('home', '?')}"
            out[str(g["id"])] = {"matchup": m, "start": g.get("start"), "sport": sport}
        for x in sl.get("priced_legs", []) + sl.get("priced_picks", []):
            if x.get("game") is None:
                continue
            gid = str(x["game"])
            if gid not in out or x.get("matchup"):
                out[gid] = {"matchup": x.get("matchup") or gid, "start": x.get("start"), "sport": sport}
    return out


def describe_leg(label: str, gid: Optional[str], obj, ginfo: Dict[str, dict]) -> dict:
    """Readable leg for the site: who it's on, the line in words, and which game."""
    d = {"name": label}
    group = getattr(obj, "group", None)
    is_prop = obj is not None and (isinstance(obj, Pick) or getattr(obj, "market", "") == "PROP")
    if is_prop and group and " " in group:
        player, stat = group.rsplit(" ", 1)
        if label.startswith(player + " "):
            rest = label[len(player) + 1:]
            if rest.startswith(stat + " "):          # DraftKings prop: "<stat> Over 6.5"
                rest = rest[len(stat) + 1:] + " " + STAT_WORDS.get(stat, stat)
            else:                                     # pick'em: "Higher 24.5 PTS (promo line)"
                rest = rest.replace(" " + stat, " " + STAT_WORDS.get(stat, stat), 1)
            d.update(name=f"{player}: {rest}", player=player)
    gi = ginfo.get(str(gid)) if gid is not None else None
    if gi:
        d["game"] = gi["matchup"]
        if gi.get("start"):
            d["start"] = gi["start"]
        if gi.get("sport"):
            d["sport"] = SPORT_NAMES.get(gi["sport"], gi["sport"].upper())
    return d


def closest_miss(singles, parlays, entries, legs: List[Leg], cfg: Config,
                 picks: Optional[List[Pick]] = None, ginfo: Optional[Dict[str, dict]] = None) -> Optional[dict]:
    """The ticket that came nearest to alerting, with every leg and line, for the site's
    'no edge' message. Ranked by EV minus that bet type's bar; tickets that fail a hard
    check (unverified odds, model far from market, stale live odds) are not considered."""
    odds_of = {(l.game_id, l.label): l.odds for l in legs if l.odds is not None}
    cands = []
    # Only tickets that could actually be alerted: the chance-to-cash floor applies here
    # too, so a +600 long shot with a sliver of price edge isn't shown as a near miss.
    for s in singles:
        if (s["verified"] and not s["suspect"] and s["decimal"] >= cfg.min_single_decimal
                and (s.get("p") or 0) >= cfg.min_hit_dk):
            cands.append((s, cfg.single_min_ev, "single"))
    for p in sorted(parlays, key=lambda x: x["ev"], reverse=True)[:60]:
        if p["verified"] and (p.get("p") or 0) >= cfg.min_hit_dk:
            cands.append((p, cfg.parlay_min_ev, "parlay"))
    for e in entries[:50]:
        if e.get("p_paid", 1.0) >= cfg.min_paid_pickem:     # same chance-to-cash floor as the alerts
            cands.append((e, cfg.ud_min_ev, "pickem"))
    if not cands:
        return None
    ok = [c for c in cands if c[0]["info"] >= cfg.min_info]
    a, bar, kind = max(ok or cands, key=lambda c: c[0]["ev"] - c[1])
    ginfo = ginfo or {}
    leg_by = {(l.game_id, l.label): l for l in legs}
    pick_by = {p.label: p for p in (picks or [])}

    def dk_leg(name, gid, odds):
        d = describe_leg(name, gid, leg_by.get((gid, name)), ginfo)
        d["odds"] = odds
        return d

    if kind == "single":
        bet, platform = a["label"], "DraftKings"
        legs_out = [dk_leg(a["label"], a["game"], a["odds"])]
        mult, p = a["decimal"], a["p"]
    elif kind == "parlay":
        bet = (f"{len(a['legs'])}-leg same-game parlay" if a.get("type") == "sgp" else
               f"{len(a['legs'])}-leg parlay" + (" (mixed sports)" if a.get("sport") == "multi" else ""))
        platform = "DraftKings"
        gids = [a["game"]] * len(a["legs"]) if a.get("type") == "sgp" else a.get("games", [None] * len(a["legs"]))
        legs_out = [dk_leg(n, g, odds_of.get((g, n))) for n, g in zip(a["legs"], gids)]
        mult, p = a["decimal"], a["p"]
    else:
        kind_name = {"power": "Power Play", "flex": "Flex Play"}.get(a["payouts"], "entry")
        bet = f"{a['size']}-pick {kind_name}" + (" (mixed sports)" if a["sport"] == "multi" else "")
        platform = a["platform"]
        legs_out = []
        for n in a["picks"]:
            pk = pick_by.get(n)
            legs_out.append(describe_leg(n, pk.game_id if pk else None, pk, ginfo))
        mult, p = a["multiplier"], a["p_all_hit"]
    if kind == "single":
        bet = legs_out[0]["name"]
    if a["info"] < cfg.min_info:
        short = f"information quality {a['info']:.0%}, needs {cfg.min_info:.0%}"
    elif a["ev"] < bar:
        short = f"edge {a['ev']:+.1%}, needs {bar:+.1%}"
    else:
        short = "cleared the bar but was outranked by the alerts above"
    games = list(dict.fromkeys(l["game"] for l in legs_out if l.get("game")))
    return {"model": cfg.profile, "kind": kind, "bet": bet, "platform": platform, "legs": legs_out,
            "games": games,
            "decimal": round(float(mult), 3), "p": round(float(p), 4), "ev": round(float(a["ev"]), 4),
            "needed_ev": bar, "info": round(float(a["info"]), 3), "short_by": short,
            "sport": a.get("sport", "multi")}


def find_sgp_checks(qlegs: List[Leg], cfg: Config, quoted: set) -> List[dict]:
    """Same-game combinations of legs that each have an edge on their own, for games with
    no looked-up SGP quote. The scanner can't see DraftKings' SGP price, so the ticket
    carries the minimum price worth taking (from the simulated chance that every leg
    hits, correlation included); the user builds it in the SGP builder and bets it only
    at that price or better."""
    by_game: Dict[str, List[Leg]] = {}
    for l in qlegs:
        if (l.odds is not None and not _suspect(l, cfg) and l.verified and l.info >= cfg.min_info
                and (l.alt != "stretched" or cfg.alt_stretched_in_tickets)):
            by_game.setdefault(l.game_id, []).append(l)
    out = []
    for gid, ls in by_game.items():
        if gid in quoted or len(ls) < 2:
            continue
        ls = sorted(ls, key=lambda l: l.ev, reverse=True)[:6]
        best = None
        for k in range(2, min(3, cfg.max_parlay_legs, len(ls)) + 1):
            for combo in itertools.combinations(ls, k):
                if len({l.group for l in combo}) < k:
                    continue                      # two sides of one market
                if cfg.no_same_game_unders and _same_game_unders([(l.game_id, l.label) for l in combo]):
                    continue                      # two unders from one game (Dec 5, 2026)
                mk = {l.market for l in combo}
                if {"ML", "SPREAD"} <= mk or {"DRAW", "SPREAD"} <= mk:
                    continue                      # moneyline + spread: near-duplicates, priced as such
                m = np.stack([l.hits for l in combo])
                valid = (m >= 0).all(axis=0)
                if not valid.any():
                    continue
                mv = m[:, valid]
                rates = mv.mean(axis=1)
                if (rates <= 0).any():
                    continue
                lift = float(mv.all(axis=0).mean() / np.prod(rates)) if _documented(combo) else 1.0
                if lift < 1.02:
                    continue                      # only legs that tend to hit together
                p = math.prod(l.p_final for l in combo) * lift
                prod_d = math.prod(l.decimal for l in combo)
                min_d = (1 + cfg.parlay_min_ev) / p
                # DraftKings pays at most about the product of the legs on an SGP, so only
                # keep tickets where the minimum price is reachable.
                if min_d > prod_d * 0.97:
                    continue
                t = {"type": "sgp", "price_check": True, "game": gid, "sport": combo[0].sport,
                     "legs": [l.label for l in combo], "leg_odds": [l.odds for l in combo],
                     "leg_p": [round(l.p_final, 4) for l in combo],
                     "p": p, "lift": lift, "decimal": min_d, "american": to_american(min_d),
                     "odds": to_american(min_d), "worst_odds": to_american(min_d),
                     "bet_if_dk_pays_at_least": to_american(min_d),
                     "product_american": to_american(prod_d), "ev": p * min_d - 1,
                     "ev_at_product": p * prod_d - 1, "stake_pct": kelly(p, min_d, cfg),
                     "info": min(l.info for l in combo), "verified": True, "suspect": False,
                     "fair_american": to_american(1 / p),
                     "how_to": (f"Build these {k} legs in DraftKings' same-game parlay builder and bet it only "
                                f"if DraftKings pays {to_american(min_d):+d} or better.")}
                if best is None or t["ev_at_product"] > best["ev_at_product"]:
                    best = t
        if best:
            out.append(best)
    out.sort(key=lambda x: x["ev_at_product"], reverse=True)
    return out


def find_sgp_quotes(slate: dict, legs: List[Leg], cfg: Config) -> List[dict]:
    """Price DraftKings same-game parlay quotes the scan looked up ("sgp_quotes":
    [{game, legs: [labels], odds}]). The joint chance uses the simulated correlation
    between the legs, so a quote that underprices linked legs shows up as an edge."""
    out = []
    by_label = {(l.game_id, l.label): l for l in legs}
    for q in slate.get("sgp_quotes", []) or []:
        ls = [by_label.get((str(q.get("game")), n)) for n in q.get("legs", [])]
        if len(ls) < 2 or any(l is None for l in ls) or q.get("odds") is None:
            continue
        m = np.stack([l.hits for l in ls])
        valid = (m >= 0).all(axis=0)
        if not valid.any():
            continue
        mv = m[:, valid]
        rates = mv.mean(axis=1)
        if (rates <= 0).any():
            continue
        lift = float(mv.all(axis=0).mean() / np.prod(rates)) if _documented(ls) else 1.0
        p = math.prod(l.p_final for l in ls) * lift
        d = dec(q["odds"])
        out.append({"type": "sgp", "game": ls[0].game_id, "sport": ls[0].sport,
                    "legs": [l.label for l in ls], "leg_odds": [l.odds for l in ls],
                    "leg_p": [round(l.p_final, 4) for l in ls],
                    "odds": q["odds"], "american": int(q["odds"]), "decimal": d, "p": p,
                    "lift": lift, "ev": p * d - 1, "stake_pct": kelly(p, d, cfg),
                    "info": min(l.info for l in ls), "verified": all(l.verified for l in ls),
                    "suspect": any(_suspect(l, cfg) for l in ls),
                    "fair_american": to_american(1 / p)})
    out.sort(key=lambda x: x["ev"], reverse=True)
    return out


MIN_SIMS = 1000


def _prob_or_none(x) -> Optional[float]:
    try:
        p = float(x)
    except (TypeError, ValueError):
        return None
    return p if 0.0 < p < 1.0 else None


def _cal_factors(cal) -> Dict[str, float]:
    cal = cal or {}
    raw = cal.get("factors", cal) if isinstance(cal, dict) else {}
    out = {}
    for k, v in (raw.items() if isinstance(raw, dict) else []):
        if raw is cal and k == "trust":
            continue        # {"trust": {...}} without "factors": not a factor
        try:
            out[str(k)] = float(v)
        except (TypeError, ValueError):
            print(f"edge_engine: ignoring calibration factor {k!r}={v!r} (not a number)", file=sys.stderr)
    return out


def simulate_all(slate: dict, cfg: Config, skipped: Optional[list] = None):
    """Simulate every game. A game (or pre-priced leg) the engine can't read is left out
    and listed in `skipped` ({game, sport, reason}) instead of stopping the whole scan;
    so is a game that is already over."""
    if cfg.sims < MIN_SIMS:
        print(f"edge_engine: sims={cfg.sims} is too few to price anything; using {MIN_SIMS}", file=sys.stderr)
        cfg = replace(cfg, sims=MIN_SIMS)
    skipped = skipped if skipped is not None else []
    rng = np.random.default_rng(cfg.seed)
    _ALT_BARS[:] = [cfg.alt_extra_direct, cfg.alt_extra_stretched]
    _CAL.clear()
    _CAL.update(_cal_factors(slate.get("calibration")))
    _TRUST.clear()
    tr = (slate.get("calibration") or {}).get("trust") if isinstance(slate.get("calibration"), dict) else None
    if isinstance(tr, dict):
        for k in ("game", "prop"):
            try:
                if tr.get(k) is not None:
                    _TRUST[k] = max(0.0, min(1.0, float(tr[k])))
            except (TypeError, ValueError):
                pass
    slates = slate.get("slates", [slate])
    legs: List[Leg] = []
    picks: List[Pick] = []
    diags = []
    for sl in slates:
        sport = str(sl.get("sport") or "").lower()
        # Pre-priced legs from another engine (tennis via parlay_engine.py), so they can
        # join cross-sport parlays and entries. Each: {game, label, odds, p (final blended
        # probability), p_market?, p_model?, info?, verified?, market?} and pick'em picks
        # {game, label, group?, p, platform, mult?}.
        for x in sl.get("priced_legs", []):
            p = _prob_or_none(x.get("p"))
            try:
                if x.get("odds") is not None:
                    dec(x["odds"])
            except (TypeError, ValueError):
                p = None
            if p is None or "game" not in x or "label" not in x:
                skipped.append({"game": x.get("game"), "sport": sport,
                                "reason": f"priced leg needs game, label, valid odds and p in (0,1): {x.get('label')!r}"})
                continue
            p_raw = p
            if _prob_or_none(x.get("p_market")) is not None:
                p = trusted(p, float(x["p_market"]), x.get("market", "ML"))
            hits = (rng.random(cfg.sims) < p).astype(np.int8)
            legs.append(Leg(str(x["game"]), sport, x.get("market", "ML"), x.get("group", x["label"]),
                            x["label"], x.get("odds"), x.get("p_market"), float(x.get("p_model", p_raw)), p,
                            hits, float(x.get("info", 1.0)), bool(x.get("verified", True)),
                            live=bool(x.get("live")), checked=x.get("p_market") is not None))
        for x in sl.get("priced_picks", []):
            p = _prob_or_none(x.get("p"))
            if p is None or "game" not in x or "label" not in x:
                skipped.append({"game": x.get("game"), "sport": sport, "reason": f"priced pick needs game, label and p in (0,1): {x.get('label')!r}"})
                continue
            hits = (rng.random(cfg.sims) < p).astype(np.int8)
            picks.append(Pick(str(x["game"]), sport, x["label"], x.get("group", x["label"]), p, hits,
                              float(x.get("mult", 1.0)), False, x.get("platform", "Underdog"),
                              float(x.get("info", 1.0)), team=x.get("team"), player=x.get("player"),
                              # the market's own chance for the pick is needed to pass the pick'em gate
                              p_mkt=_prob_or_none(x.get("p_mkt", x.get("p_market"))),
                              mkt_checked=bool(x.get("checked", x.get("p_market") is not None))))
        for g0 in sl.get("games", []):
            if sport in cfg.skip_sports:
                skipped.append({"game": g0.get("id"), "sport": sport, "reason": "sport turned off"})
                continue
            if sport not in SPORT:
                skipped.append({"game": g0.get("id"), "sport": sport or None,
                                "reason": f"no game model for sport {sport!r} (pre-priced legs only)"})
                continue
            g = align_teams(g0, sl.get("team_names"))
            try:
                if sport == "soccer":
                    lg, pk, dg = simulate_soccer(g, cfg, rng)
                elif sport == "nhl":
                    lg, pk, dg = simulate_hockey(g, cfg, rng)
                else:
                    lg, pk, dg = simulate_points(g, sport, cfg, rng)
                for l in lg:
                    _ = l.decimal          # every price must be valid American odds
            except (KeyError, ValueError, TypeError, ZeroDivisionError) as e:
                reason = f"{type(e).__name__}: {e}"
                skipped.append({"game": g0.get("id"), "sport": sport, "reason": reason[:200]})
                print(f"edge_engine: skipped game {g0.get('id')!r} ({sport}): {reason[:200]}", file=sys.stderr)
                continue
            if game_finished(g0):
                # Over: nothing to bet. It is still simulated (and thrown away) so every
                # other game keeps the same random draws as before.
                skipped.append({"game": g0.get("id"), "sport": sport, "reason": "game is over"})
                continue
            legs += lg
            picks += pk
            diags.append(dg)
    return legs, picks, diags


def coverage(slate: dict, legs: List[Leg], picks: List[Pick]) -> dict:
    """How much of the market this scan actually saw, per sport, so thin scans are visible.
    A game counts as 'full' when it has other books' prices, at least 8 DraftKings player
    lines (over/under sides count once) and at least 8 pick'em lines."""
    out: Dict[str, dict] = {}
    props_by_game: Dict[str, set] = {}
    for l in legs:
        if l.market == "PROP":
            props_by_game.setdefault(l.game_id, set()).add(l.group + "|" + l.label.rsplit(" ", 1)[-1])
    pk_by_game: Dict[str, set] = {}
    for p in picks:
        pk_by_game.setdefault(p.game_id, set()).add((p.platform, p.group))
    for sl in slate.get("slates", [slate]):
        sport = str(sl.get("sport", "")).lower()
        c = out.setdefault(sport, {"games": 0, "live": 0, "with_consensus": 0, "player_lines": 0,
                                   "pickem_lines": 0, "full_games": 0})
        for g in sl.get("games", []):
            gid = str(g.get("id"))
            n_props, n_pk = len(props_by_game.get(gid, ())), len(pk_by_game.get(gid, ()))
            c["games"] += 1
            c["live"] += 1 if g.get("live") else 0
            c["with_consensus"] += 1 if g.get("consensus") else 0
            c["player_lines"] += n_props
            c["pickem_lines"] += n_pk
            c["full_games"] += 1 if (g.get("consensus") and n_props >= 8 and n_pk >= 8) or g.get("live") else 0
        tennis = {str(x.get("game")) for x in sl.get("priced_legs", [])}
        if tennis:
            c["games"] += len(tennis)
            c["full_games"] += len(tennis)
            c["live"] += len({str(x.get("game")) for x in sl.get("priced_legs", []) if x.get("live")})
            c["pickem_lines"] += len(sl.get("priced_picks", []))
    tot = {k: sum(v[k] for v in out.values()) for k in
           ("games", "live", "with_consensus", "player_lines", "pickem_lines", "full_games")}
    tot["sports"] = sorted(s for s, v in out.items() if v["games"])
    tot["thin_games"] = tot["games"] - tot["full_games"]
    return {"total": tot, "by_sport": out}


def live_only(slate: dict) -> dict:
    """The slate cut down to games in progress (and tennis legs marked "live": true)."""
    out = {k: v for k, v in slate.items() if k != "slates"}
    out["slates"] = []
    for sl in slate.get("slates", [slate]):
        games = [g for g in sl.get("games", []) if g.get("live")]
        pl = [x for x in sl.get("priced_legs", []) if x.get("live")]
        if games or pl:
            s2 = {k: v for k, v in sl.items() if k not in ("games", "priced_legs", "priced_picks")}
            s2["games"], s2["priced_legs"] = games, pl
            out["slates"].append(s2)
    out["sgp_quotes"] = []
    return out


def run_live(slate: dict, cfg: Config) -> dict:
    """In-game scan for the Live tab: prices every live market from one simulation of the
    rest of each game, so a DraftKings live line that overreacts to a run, lags other
    books, or disagrees with DraftKings' own other live markets shows up as an edge."""
    ls = live_only(slate)
    lcfg = replace(cfg, **PROFILES["live"])
    skipped: list = []
    legs, _, diags = simulate_all(ls, lcfg, skipped)
    res = select(ls, legs, [], lcfg, with_promos=False, with_sgp_pairs=False)
    stale = sum(1 for l in legs if l.live and not l.verified)
    # Games where no market could be judged (no clock, no pregame line, or stale odds):
    # "no edge" would be misleading for these, so the scan reports them separately.
    by_game: Dict[str, list] = {}
    for l in legs:
        by_game.setdefault(l.game_id, []).append(l.verified)
    unpriced = sorted(gid for gid, v in by_game.items() if not any(v))
    # Live betting is paused (Oct 2026 review: -39% on 35 tickets, and in-game prices can't be
    # checked against a sharp book fast enough). Live games are still priced for reference.
    return {"mode": "live", "paused": True, "alerts": [], "check_inputs": res["check_inputs"],
            "unpriced_games": unpriced,
            "singles": res["singles"], "parlays": res["parlays"], "pick_parlays": res["pick_parlays"],
            "closest": res["closest"],
            "games": diags, "coverage": coverage(ls, legs, []),
            "stale_legs": stale, "skipped_games": skipped}


def moneyline_board(slate: dict, legs: List[Leg], cfg: Config) -> List[dict]:
    """Every game's moneyline, for the site's Moneylines tab: the simulation tally for each
    side (how often it won in the runs), the market's fair chance, the final blended chance,
    DraftKings' price and the edge at that price. "pick" is the side most likely to win;
    "value" is the side with the best edge, whether or not it clears an alert bar. This is
    a board, not a list of bets: the alert bars still decide what is recommended."""
    ginfo = game_info(slate)
    by_game: Dict[str, List[Leg]] = {}
    for l in legs:
        # The game's own moneyline (NHL's regulation-time 3-way is a different bet).
        if l.market in ("ML", "DRAW") and l.odds is not None and l.group != "REG":
            by_game.setdefault(l.game_id, []).append(l)
    out = []
    for gid, ls in by_game.items():
        gi = ginfo.get(str(gid), {})
        sides = []
        for l in sorted(ls, key=lambda x: (x.market == "DRAW", -x.p_final)):
            name = l.label[:-3] if l.label.endswith(" ML") else l.label[:-4] if l.label.endswith(" win") else l.label
            sides.append({"name": name, "draw": l.market == "DRAW", "odds": l.odds, "decimal": round(l.decimal, 3),
                          "sim_p": round(float(l.p_model), 4), "market_p": None if l.p_market is None else round(float(l.p_market), 4),
                          "p": round(float(l.p_final), 4), "ev": round(float(l.ev), 4),
                          "worst_odds": to_american((1 + cfg.single_min_ev) / l.p_final) if l.p_final > 0 else None,
                          "suspect": _suspect(l, cfg), "agrees": _model_agrees(l)})
        teams = [x for x in sides if not x["draw"]]
        if not teams:
            continue
        pick = max(teams, key=lambda x: x["p"])
        value = max(sides, key=lambda x: x["ev"])
        verified = all(l.verified for l in ls)
        info = min(l.info for l in ls)
        out.append({"game": gid, "matchup": gi.get("matchup") or gid, "sport": gi.get("sport") or ls[0].sport,
                    "start": gi.get("start"), "live": any(l.live for l in ls), "verified": verified,
                    "info": round(float(info), 3), "sides": sides,
                    "pick": pick["name"], "pick_p": pick["p"],
                    "value": value["name"], "value_ev": value["ev"],
                    "value_ok": bool(verified and info >= cfg.min_info and not value["suspect"] and value["ev"] > 0
                                     and value["p"] >= cfg.min_hit_dk)})
    out.sort(key=lambda g: (g["sport"], g["start"] or "", g["matchup"]))
    return out


def lean_board(picks: List[Pick], cfg: Config, ginfo: Dict[str, dict], n: int = 15) -> List[dict]:
    """The "Lean" board (Oct 30, 2026 review): the pick'em sides the sharp market rates best,
    whether or not an entry built from them clears the bar, so the owner sees more options and
    can build his own entries. Each shows the market's chance and the break-even per pick of a
    2-pick (3x) and 3-pick (6x) entry on its app. These are not alerts."""
    rows, seen, objs = [], set(), []
    for p in sorted(picks, key=lambda q: _p_eff(q, cfg) or 0.0, reverse=True):
        pe = _p_eff(p, cfg)
        if pe is None or p.suspect or pe < 0.52 or (p.game_id, p.label, p.platform) in seen:
            continue
        if p.platform not in PICKEM_PAYOUTS:
            continue        # a pre-priced pick from an app the engine has no payout table for
        seen.add((p.game_id, p.label, p.platform))
        tab = PICKEM_PAYOUTS[p.platform]["champions_ca" if p.platform == "Underdog" else "power"]
        be2 = (tab[2][0] * p.mult) ** -0.5 if 2 in tab else None
        be3 = (tab[3][0] * p.mult) ** (-1 / 3) if 3 in tab else None
        gi = ginfo.get(str(p.game_id)) or {}
        rows.append({"label": p.label, "display": describe_leg(p.label, p.game_id, p, ginfo)["name"],
                     "game": p.game_id, "matchup": gi.get("matchup") or p.game_id, "start": gi.get("start"),
                     "sport": p.sport, "platform": p.platform, "p_mkt": round(p.p_mkt, 4), "p_eff": round(pe, 4),
                     "checked": p.mkt_checked, "promo": p.promo,
                     "be2": None if be2 is None else round(be2, 4), "be3": None if be3 is None else round(be3, 4)})
        objs.append(p)
        if len(rows) >= n:
            break
    # Each lean's best 2-pick partner on the same app (another player; one game needs both
    # teams) and that entry's value on the market's numbers: a lean only becomes a bet in
    # an entry worth more than it costs (two 53% leans at 3x are about -16%).
    for r, p in zip(rows, objs):
        best = None
        tab = PICKEM_PAYOUTS[p.platform]["champions_ca" if p.platform == "Underdog" else "power"]
        for r2, q in zip(rows, objs):
            if q is p or q.platform != p.platform or (q.player and q.player == p.player):
                continue
            if q.game_id == p.game_id and (p.team is None or q.team is None or p.team == q.team):
                continue
            ev = tab[2][0] * p.mult * q.mult * r["p_eff"] * r2["p_eff"] - 1 if 2 in tab else None
            if ev is not None and (best is None or ev > best[1]):
                best = (r2["display"], ev)
        r["pair_with"] = best[0] if best else None
        r["pair_ev"] = round(best[1], 4) if best else None
    return rows


# ============================================================================
# Arbitrage and middles (Dec 3, 2026)
# ============================================================================

_EXCHANGES = ("kalshi", "novig", "polymarket_us", "prophetx")


def find_arbs(slate: dict, cfg: Config) -> List[dict]:
    """Both sides of one market at different books for a guaranteed profit, from each game's
    per-book lines ("book_lines" from the odds feed). Two-way markets only (moneylines outside
    soccer, totals and spreads at the same number). An exchange's price is cut by its fee on
    winnings, which the feed doesn't show. Kept: margin above cfg.arb_min_margin, with at least
    one side at a book in cfg.user_books (the other side says which account it needs)."""
    out = []
    for sl in slate.get("slates", [slate]):
        sport = str(sl.get("sport") or "").lower()
        if sport in cfg.skip_sports:
            continue
        for g in sl.get("games", []):
            bl = g.get("book_lines") or {}
            if g.get("in_progress"):
                continue
            def d_net(book, price):
                d = dec(price)
                return 1 + (d - 1) * (1 - cfg.exchange_fee) if book in _EXCHANGES else d
            markets = []
            if sport != "soccer" and bl.get("ml"):
                markets.append(("ML", None, {b: (v.get("home"), v.get("away")) for b, v in bl["ml"].items()},
                                (f"{g.get('home')} ML", f"{g.get('away')} ML")))
            for name, lk, sides, lbl in (("total", "line", ("over", "under"), ("Over {}", "Under {}")),
                                         ("spread", "home_line", ("home", "away"), (None, None))):
                by_line: Dict[float, dict] = {}
                for b, v in (bl.get(name) or {}).items():
                    if v.get(lk) is not None:
                        by_line.setdefault(float(v[lk]), {})[b] = (v.get(sides[0]), v.get(sides[1]))
                for L, prices in by_line.items():
                    if name == "total":
                        labels = (f"Over {L:g}", f"Under {L:g}")
                    else:
                        labels = (f"{g.get('home')} {L:+g}", f"{g.get('away')} {-L:+g}")
                    markets.append((name.upper(), L, prices, labels))
            for mkt, L, prices, labels in markets:
                best = []
                for i in (0, 1):
                    cands = [(d_net(b, pr[i]), b, pr[i]) for b, pr in prices.items() if pr[i] is not None]
                    if not cands:
                        break
                    best.append(max(cands))
                if len(best) < 2 or best[0][1] == best[1][1]:
                    continue
                inv = 1 / best[0][0] + 1 / best[1][0]
                margin = 1 / inv - 1
                if margin < cfg.arb_min_margin or not ({best[0][1], best[1][1]} & set(cfg.user_books)):
                    continue
                stakes = [round(100 * (1 / best[i][0]) / inv, 2) for i in (0, 1)]
                out.append({"type": "arb", "game": g.get("id"), "sport": sport, "market": mkt, "line": L,
                            "start": g.get("start"), "margin": round(margin, 4),
                            "sides": [{"label": labels[i], "book": best[i][1], "odds": best[i][2],
                                       "stake_per_100": stakes[i]} for i in (0, 1)],
                            "accounts_needed": sorted({best[0][1], best[1][1]} - set(cfg.user_books)),
                            "note": "exchange fee taken off" if {best[0][1], best[1][1]} & set(_EXCHANGES) else ""})
    out.sort(key=lambda x: x["margin"], reverse=True)
    return out


_POS_RX = re.compile(r"^(?P<head>.*?)\s*(?P<side>Over|Under) (?P<line>[\d.]+)$")


def find_middles(slate: dict, legs: List[Leg], cfg: Config) -> List[dict]:
    """Open DraftKings singles (slate "open_positions": [{id, name, game, odds}]) whose line has
    moved: the other side at the new number now leaves a window where both bets win. For a held
    Over L1 and a current Under L2 > L1 the window is L1 < x < L2 (Under L1 / Over L2 < L1 the
    reverse). The result is read from a normal fitted to the current market at the new number.
    Kept when the window is at least cfg.middle_min_window and the hedge bet's own value is at
    least cfg.middle_min_hedge_ev (a middle usually costs a little on the hedge)."""
    from statistics import NormalDist
    nd = NormalDist()
    by_game: Dict[str, List[Leg]] = {}
    for l in legs:
        if l.odds is not None and l.market in ("PROP", "TOTAL") and not l.live:
            by_game.setdefault(l.game_id, []).append(l)
    out = []
    for pos in slate.get("open_positions") or []:
        m = _POS_RX.match(str(pos.get("name") or ""))
        if not m or pos.get("odds") is None:
            continue
        head, side, L1 = m.group("head").strip(), m.group("side"), float(m.group("line"))
        want = "Under" if side == "Over" else "Over"
        for l in by_game.get(str(pos.get("game")), []):
            m2 = _POS_RX.match(l.label)
            if not m2 or m2.group("head").strip() != head or m2.group("side") != want:
                continue
            L2 = float(m2.group("line"))
            if (side == "Over" and L2 <= L1) or (side == "Under" and L2 >= L1):
                continue
            if l.p_market is None or not (0.01 < l.p_market < 0.99):
                continue
            if l.market == "TOTAL":
                sd = SPORT.get(l.sport, SPORT.get(family(l.sport), {})).get("total_sd", 10.0)
            else:
                stat = head.rsplit(" ", 1)[-1]
                sd = default_sd(l.sport, stat, L2)
            p_over_L2 = l.p_market if want == "Over" else 1 - l.p_market
            mu = L2 + sd * nd.inv_cdf(p_over_L2)
            lo, hi = min(L1, L2), max(L1, L2)
            p_window = max(0.0, nd.cdf((hi - mu) / sd) - nd.cdf((lo - mu) / sd))
            hedge_ev = l.p_final * l.decimal - 1
            p_held = (1 - nd.cdf((L1 - mu) / sd)) if side == "Over" else nd.cdf((L1 - mu) / sd)
            held_ev_now = p_held * dec(pos["odds"]) - 1
            if p_window < cfg.middle_min_window or hedge_ev < cfg.middle_min_hedge_ev:
                continue
            out.append({"type": "middle", "position_id": pos.get("id"), "game": l.game_id, "sport": l.sport,
                        "held": pos.get("name"), "held_odds": pos.get("odds"),
                        "hedge": l.label, "hedge_odds": l.odds, "window": [lo, hi],
                        "p_window": round(p_window, 4), "hedge_ev": round(hedge_ev, 4),
                        "held_ev_now": round(held_ev_now, 4), "both_ev": round(held_ev_now + hedge_ev, 4),
                        "checked": bool(l.checked)})
    out.sort(key=lambda x: (x["p_window"], x["hedge_ev"]), reverse=True)
    return out


def run(slate: dict, cfg: Config) -> dict:
    skipped: list = []
    legs, picks, diags = simulate_all(slate, cfg, skipped)
    core = select(slate, legs, picks, cfg)
    # One book (Oct 2026 review): Royal Flush and Pocket Rockets were retired and their
    # rules folded into this one. Their keys stay, empty, for older readers of results.json.
    core["risky"] = {"alerts": [], "parlays": [], "pick_parlays": [], "underdog": [], "prizepicks": [],
                     "closest": None, "retired": True}
    core["safe"] = {"alerts": [], "parlays": [], "closest": None, "retired": True}
    core["closest_overall"] = core["closest"]
    # Dec 3, 2026 (user): DraftKings often lists steals/blocks only as "1+ / 2+" milestones with
    # no Under. The feed has shown an Under price for these, but the app may not offer it, so
    # any DraftKings ticket with such an Under says to confirm it before betting.
    for t in core["alerts"] + ([core["closest"]] if core.get("closest") else []):
        if (t.get("platform") or "DraftKings") != "DraftKings":
            continue
        bad = [l.get("display") or l.get("name") for l in t.get("legs_detail") or t.get("legs") or []
               if re.search(r"\b(STL|BLK|STL_BLK)\b.*\bUnder\b|Under [\d.]+ (steals|blocks)", str(l.get("name") or ""))]
        if bad:
            t["confirm_under"] = bad
            t["confirm_note"] = ("Check DraftKings shows an Under for " + ", ".join(map(str, bad)) +
                                 " (steals and blocks are often posted only as 1+ / 2+). If it doesn't, skip this ticket.")
            # The scan copies "how_to" into the alert's reasons and the message to the user.
            t["how_to"] = (t["how_to"] + " " if t.get("how_to") else "") + t["confirm_note"]
    core["leans"] = lean_board(picks, cfg, game_info(slate))
    # Every pick'em pick priced this run (for the closing-line snapshot and leg grading).
    core["picks_priced"] = [{"game": pk.game_id, "sport": pk.sport, "label": pk.label, "platform": pk.platform,
                             "p": round(pk.p, 4), "p_mkt": None if pk.p_mkt is None else round(pk.p_mkt, 4),
                             "p_model": None if pk.p_model is None else round(pk.p_model, 4),
                             "checked": pk.mkt_checked} for pk in picks]
    core["games"] = diags
    core["coverage"] = coverage(slate, legs, picks)
    core["moneylines"] = moneyline_board(slate, legs, cfg)
    core["skipped_games"] = skipped
    # Dec 3, 2026: pricing inside one book, arbitrage, middles (reported, not bet on their own:
    # alternate rungs also feed parlays through the usual bars).
    alt = [x for x in core["singles"] if (x["game"], x["label"]) in {(l.game_id, l.label) for l in legs if l.alt}]
    alt_kind = {(l.game_id, l.label): (l.alt, l.main_line) for l in legs if l.alt}
    core["alt_edges"] = [dict(x, alt=alt_kind[(x["game"], x["label"])][0], main_line=alt_kind[(x["game"], x["label"])][1])
                         for x in alt if x["verified"] and x["ev"] >= cfg.single_min_ev + x.get("extra_bar", 0.0)
                         and x.get("over_ok", True)][:15]
    core["arbs"] = find_arbs(slate, cfg)
    core["middles"] = find_middles(slate, legs, cfg)
    return core


def _usd(x):
    return ("+" if x >= 0 else "-") + f"${abs(x):.2f}"


def _fmt_pct(x):
    return "  n/a" if x is None else f"{x:5.1%}"


def print_report(res: dict, cfg: Config) -> None:
    print("=" * 78)
    print(f"ALERTS: {len(res['alerts'])}  (singles >= {cfg.single_min_ev:+.0%} EV, parlays >= "
          f"{cfg.parlay_min_ev:+.0%}, Underdog >= {cfg.ud_min_ev:+.0%}; info >= {cfg.min_info:.0%})")
    print("=" * 78)
    for a in res["alerts"]:
        if a["type"] == "single":
            print(f"  SINGLE   {a['label']} {a['odds']:+.0f} [{a['sport']} {a['game']}]  "
                  f"p {a['p']:.1%} vs market {_fmt_pct(a['p_market'])}  EV {a['ev']:+.1%}  "
                  f"stake {a['stake_pct']:.2%}")
        elif a["type"] == "parlay":
            print(f"  PARLAY   {' + '.join(a['legs'])}  {a['american']:+d}  p {a['p']:.1%}  "
                  f"EV {a['ev']:+.1%}  stake {a['stake_pct']:.2%}")
        elif a["type"] == "pickem":
            print(f"  {a['platform'].upper():<10} {a['size']}-pick {a['payouts']}: {' + '.join(a['picks'])}  "
                  f"all hit {a['p_all_hit']:.1%}  EV {a['ev']:+.1%}")
        elif a["type"] == "sgp":
            print(f"  SGP      {' + '.join(a['legs'])}  DK {a['american']:+d} (fair {a['fair_american']:+d})  "
                  f"p {a['p']:.1%}  EV {a['ev']:+.1%}")
        else:
            print(f"  PROMO    {a['promo']} -> {' + '.join(a['use_on'])}  "
                  f"${a['stake']:g} stake, {_usd(a['ev_usd'])} expected ({a['ev']:+.1%}; "
                  f"{a['base_ev']:+.1%} without the promo)  [{a['action']}]")
    if not res["alerts"]:
        print("  None. No opportunity clears the thresholds. Correct action: don't bet.")
    if res["check_inputs"]:
        print("\nCHECK INPUTS (model far from market: likely bad data or unseen news; not alerted)")
        for s in res["check_inputs"]:
            print(f"  {s['label']} {s['odds']:+.0f}: model {s['p_model']:.1%} vs market "
                  f"{s['p_market']:.1%} (gap {s['gap']:.1%})")

    cv = res.get("coverage", {}).get("total")
    if cv:
        print(f"\nCOVERAGE: {cv['games']} games ({', '.join(cv['sports'])}), {cv['player_lines']} DraftKings "
              f"player lines, {cv['pickem_lines']} pick'em lines, {cv['with_consensus']} with other books' "
              f"prices; {cv['thin_games']} thin game(s)")
        for s, v in res["coverage"]["by_sport"].items():
            if v["games"]:
                print(f"  {s:<7} games {v['games']:>3}  full {v['full_games']:>3}  player lines {v['player_lines']:>4}  "
                      f"pick'em {v['pickem_lines']:>4}  consensus {v['with_consensus']:>3}  live {v['live']}")
    print("\nGames")
    for d in res["games"]:
        src = "market" if d["from_market"] else "ratings"
        extra = (f"margin model {d['margin_model']:+.1f} vs market {d['margin_market']:+.1f}, "
                 f"total {d['total_model']:.1f} vs {d['total_market']:.1f}"
                 if "margin_model" in d else
                 f"goal rates model {d['goal_rates_model'][0]:.2f}-{d['goal_rates_model'][1]:.2f} "
                 f"vs market {d['goal_rates_market'][0]:.2f}-{d['goal_rates_market'][1]:.2f}")
        src += "/LIVE" if d.get("live") else ""
        src += " vs consensus" if d.get("market_source") == "consensus" else ""
        print(f"  {d['sport']:<6} {d['game']:<12} base={src:<7} info {d['info']:.0%}  home win "
              f"{d['home_win_model']:.1%} (mkt {d['home_win_market']:.1%})  {extra}")

    print("\nTop singles")
    for s in res["singles"][:10]:
        flag = "" if s["verified"] else "  [odds unverified]"
        print(f"  {s['label']:<40} {s['odds']:+5.0f}  model {s['p_model']:5.1%}  market "
              f"{_fmt_pct(s['p_market'])}  final {s['p']:5.1%}  EV {s['ev']:+5.1%}{flag}")
    if res["parlays"]:
        print("\nTop cross-game parlays (+EV legs only)")
        for p in res["parlays"][:5]:
            print(f"  {' + '.join(p['legs'])}  {p['american']:+d}  p {p['p']:.1%}  EV {p['ev']:+.1%}")
    if res["sgp_pairs"]:
        print("\nSame-game pairs (bet only if DK's SGP price is at least the threshold)")
        for s in res["sgp_pairs"][:5]:
            print(f"  {' + '.join(s['legs'])}: p {s['p']:.1%}, lift {s['lift'] - 1:+.0%}, fair "
                  f"{s['fair_american']:+d}, needs >= {s['bet_if_dk_pays_at_least']:+d}")
    for key, name in (("underdog", "Underdog"), ("prizepicks", "PrizePicks")):
        if res[key]:
            print(f"\nTop {name} entries")
            for e in res[key][:5]:
                print(f"  {e['size']}-pick {e['payouts']} EV {e['ev']:+.1%} all hit {e['p_all_hit']:.1%} | "
                      f"{' + '.join(e['picks'])}")
    if res["promos"]:
        print("\nPromos (where each one is worth the most right now)")
        for r in res["promos"]:
            if "use_on" not in r:
                print(f"  {r['promo']}: hold. {r['why']}")
                continue
            print(f"  {r['promo']}: {r['action'].upper()} on {' + '.join(r['use_on'])} "
                  f"(${r['stake']:g}, {_usd(r['ev_usd'])} expected, {r['ev']:+.1%})")


def print_live_report(res: dict) -> None:
    cv = res["coverage"]["total"]
    print("=" * 78)
    print(f"LIVE ALERTS: {len(res['alerts'])}  ({cv['live']} live games; {res['stale_legs']} stale prices skipped)")
    print("=" * 78)
    for a in res["alerts"]:
        if a["type"] == "single":
            print(f"  {a['label']} {a['odds']:+.0f}  p {a['p']:.1%} vs market {_fmt_pct(a['p_market'])}  EV {a['ev']:+.1%}")
        else:
            print(f"  PARLAY {' + '.join(a['legs'])}  {a['american']:+d}  p {a['p']:.1%}  EV {a['ev']:+.1%}")
    if not res["alerts"]:
        print("  None.")
    for s in res["check_inputs"]:
        print(f"  CHECK INPUTS {s['label']} {s['odds']:+.0f}: model {s['p_model']:.1%} vs market {s['p_market']:.1%}")
    if res["closest"]:
        c = res["closest"]
        print(f"\nClosest: {c['bet']} ({c['short_by']})")
    print("\nTop live prices")
    for s in res["singles"][:8]:
        print(f"  {s['label']:<34}{s['odds']:+6.0f}  model {s['p_model']:5.1%}  market {_fmt_pct(s['p_market'])}  EV {s['ev']:+5.1%}"
              + ("  [stale]" if not s["verified"] else ""))


EXAMPLE_SLATE = {
    "config": {"ud_payouts": "champions_ca", "pp_payouts": ["power", "flex"]},
    "promos": [
        {"id": "dk-boost-1", "platform": "DraftKings", "type": "profit_boost", "value": 25,
         "max_stake": 10, "applies": ["single", "parlay"], "min_legs": 1, "expires_hours": 30},
        {"id": "dk-bonus-1", "platform": "DraftKings", "type": "bonus_bet", "value": 10},
        {"id": "pp-flexfri", "platform": "PrizePicks", "type": "loss_refund", "value": 10,
         "max_stake": 10, "entry_type": "flex", "min_picks": 3},
        {"id": "ud-boost-1", "platform": "Underdog", "type": "entry_boost", "value": 20,
         "max_stake": 10, "min_picks": 3}],
    "slates": [
        {
            "sport": "nfl",
            "games": [{
                "id": "AAA@BBB", "away": "AAA", "home": "BBB", "start": "2026-10-25T17:00:00Z",
                "ml": {"away": 130, "home": -155},
                "spread": {"home_line": -3.0, "home": -110, "away": -110},
                "total": {"line": 44.5, "over": -110, "under": -110},
                "report_age_hours": 4,
                "ratings": {"AAA": {"off": 1.5, "def": 0.5}, "BBB": {"off": 2.0, "def": -2.5}},
                "defense": {"BBB": {"QB_PASS_YDS": 0.92, "WR_REC_YDS": 0.90, "RB_RUSH_YDS": 1.04},
                            "AAA": {"QB_PASS_YDS": 1.06, "WR_REC_YDS": 1.08, "RB_RUSH_YDS": 0.97}},
                "injuries": [
                    {"player": "AAA WR1", "team": "AAA", "status": "questionable", "impact": 1.0,
                     "total_impact": 0.8, "priced_in": 0.5,
                     "boosts": {"AAA WR2|REC_YDS": 12, "AAA TE1|REC_YDS": 6}},
                    {"player": "BBB LT", "team": "BBB", "status": "out", "impact": 0.8, "priced_in": 0.8}],
                "factors": [
                    {"team": None, "category": "weather", "name": "Wind 16 mph", "effect": 0.0,
                     "total_effect": -2.5, "confidence": 0.8, "priced_in": 0.5},
                    {"team": "AAA", "category": "travel", "name": "West-coast team, 1 p.m. ET",
                     "effect": -1.0, "confidence": 0.6, "priced_in": 0.5}],
                "player_factors": [
                    {"player": "AAA QB1", "stat": "PASS_YDS", "mult": 0.93, "confidence": 0.8,
                     "note": "wind"},
                    {"player": "BBB QB1", "stat": "PASS_YDS", "mult": 0.93, "confidence": 0.8,
                     "note": "wind; LT out raises pressure"}],
                "props": [
                    {"player": "AAA QB1", "team": "AAA", "stat": "PASS_YDS", "line": 244.5,
                     "over": -115, "under": -105, "baseline": 251, "def_key": "QB_PASS_YDS",
                     "ud_line": 239.5, "pp_line": 241.5},
                    {"player": "BBB RB1", "team": "BBB", "stat": "RUSH_YDS", "line": 68.5,
                     "over": -110, "under": -110, "baseline": 74, "def_key": "RB_RUSH_YDS",
                     "ud_line": 66.5, "pp_line": 59.5, "pp_promo": True},
                    {"player": "AAA WR2", "team": "AAA", "stat": "REC_YDS", "line": 41.5,
                     "over": -110, "under": -110, "baseline": 39, "def_key": "WR_REC_YDS",
                     "ud_line": 42.5, "pp_line": 42.5},
                    {"player": "BBB RB1", "team": "BBB", "stat": "ANY_TD", "line": 0.5, "over": 110,
                     "baseline": 0.55}],
            }],
        },
        {
            "sport": "soccer",
            "games": [{
                "id": "CCC-DDD", "home": "CCC", "away": "DDD", "start": "2026-10-24T14:00:00Z",
                "ml": {"home": 120, "draw": 250, "away": 230},
                "total": {"line": 2.5, "over": -105, "under": -115},
                "btts": {"yes": -120, "no": 100},
                "ratings": {"CCC": {"att": 1.15, "def": 0.95}, "DDD": {"att": 1.05, "def": 1.00}},
                "injuries": [{"player": "DDD ST9", "team": "DDD", "status": "doubtful",
                              "impact": 0.20, "side": "attack", "priced_in": 0.5}],
                "factors": [
                    {"team": "DDD", "category": "rotation", "name": "Europa League Thursday, rotation",
                     "effect": -0.20, "total_effect": -0.10, "confidence": 0.6, "priced_in": 0.4},
                    {"team": None, "category": "derby", "name": "Local derby", "effect": 0.0,
                     "total_effect": -0.15, "sd": 0.2, "confidence": 1.0, "priced_in": 0.5}],
                "defense": {"DDD": {"SOT": 1.10}, "CCC": {"SOT": 0.95}},
                "props": [
                    {"player": "CCC ST9", "team": "CCC", "stat": "GOALS", "line": 0.5, "over": 140,
                     "baseline": 0.48, "def_key": "XG"},
                    {"player": "CCC ST9", "team": "CCC", "stat": "SOT", "line": 1.5, "over": 105,
                     "under": -135, "baseline": 1.6, "def_key": "SOT", "ud_line": 1.5, "pp_line": 1.5}],
            }],
        },
    ],
}


def config_from_slate(slate: dict) -> Config:
    """Config from the slate's "config" block. Unknown keys are reported and ignored
    instead of stopping the scan; list values become the tuples Config expects."""
    known = {f.name for f in fields(Config)}
    cfg_kw = {}
    for k, v in dict(slate.get("config") or {}).items():
        if k not in known:
            print(f"edge_engine: ignoring unknown config key {k!r}", file=sys.stderr)
            continue
        if k in ("ud_sizes", "pp_payouts", "flex_sizes") and v is not None:
            v = tuple(v)
        elif k == "early_exit" and v is not None:
            v = tuple(tuple(x) for x in (v.items() if isinstance(v, dict) else v))
        cfg_kw[k] = v
    return Config(**cfg_kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("slate", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--sims", type=int)
    ap.add_argument("--example", action="store_true")
    ap.add_argument("--priors")
    ap.add_argument("--live", action="store_true", help="in-game scan only (Live tab)")
    args = ap.parse_args(argv)

    if args.example:
        print(json.dumps(EXAMPLE_SLATE, indent=2))
        return
    if args.priors:
        for cat, sit, eff, teff in QUALITATIVE_PRIORS[args.priors.lower()]:
            print(f"  {cat:<11} {sit:<55} effect {eff:+.2f}  total {teff:+.2f}")
        return
    if not args.slate:
        ap.error("give a slate JSON file (or --example / --priors SPORT)")
    with open(args.slate) as fh:
        slate = json.load(fh)
    cfg = config_from_slate(slate)
    if args.sims:
        cfg.sims = args.sims
    if args.live:
        res = run_live(slate, cfg)
        print_live_report(res)
    else:
        res = run(slate, cfg)
        print_report(res, cfg)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=2, default=float)


if __name__ == "__main__":
    main()
