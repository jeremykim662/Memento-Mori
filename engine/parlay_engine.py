"""
parlay_engine.py — a tennis moneyline parlay engine.

Pipeline
--------
1. RATINGS     Surface-blended Elo  -> pre-match win probability.
2. POINT MODEL Back out serve-point win rates (pA, pB) that reproduce the Elo
               probability (Klaassen & Magnus / Barnett-Clarke approach).
3. IN-PLAY     Exact Markov chain over point -> game -> tiebreak -> set -> match,
               so any live score maps to a win probability.
4. MARKET      Remove the bookmaker's vig (power method) to get the market's
               fair probability.
5. BLEND       Shrink the model toward the market in logit space. The market is
               a strong prior; the model only earns a partial vote.
6. SELECT      Keep legs with positive expected value after blending.
7. OPTIMIZE    Search leg subsets for the parlay with the highest expected log
               growth at fractional Kelly, subject to risk constraints.
8. TRACK       Log every bet; measure closing-line value (CLV), Brier score and
               log loss. CLV is the earliest reliable signal that an edge is real.

Key facts the optimizer is built around
---------------------------------------
* Parlay EV = prod(p_i * d_i) - 1. If every leg is +EV, edges compound in your
  favour. If legs are priced at the book's line (-EV), the vig compounds against
  you. A parlay never manufactures edge; it only multiplies what is there.
* Legs are assumed independent, so the engine allows at most one leg per match.
  Same-match legs are correlated and books price that correlation in.
* Variance grows fast with leg count, so the engine sizes by Kelly on the
  combined bet, not by "feel".

No external dependencies. Python 3.9+.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 1. Odds utilities
# ---------------------------------------------------------------------------


def american_to_decimal(american: float) -> float:
    if american >= 100:
        return 1 + american / 100
    if american <= -100:
        return 1 + 100 / abs(american)
    raise ValueError("American odds must be <= -100 or >= +100")


def decimal_to_american(decimal: float) -> int:
    if decimal >= 2:
        return round((decimal - 1) * 100)
    return round(-100 / (decimal - 1))


def prob_to_american(p: float) -> int:
    return decimal_to_american(1 / p)


def devig_power(decimals: List[float], tol: float = 1e-10) -> List[float]:
    """Power-method de-vig: find k with sum((1/d_i)^k) = 1.

    Handles favourite-longshot bias better than simple normalisation.
    """
    implied = [1 / d for d in decimals]
    lo, hi = 0.5, 3.0
    for _ in range(200):
        k = (lo + hi) / 2
        s = sum(q ** k for q in implied)
        if abs(s - 1) < tol:
            break
        if s > 1:
            lo = k
        else:
            hi = k
    return [q ** k for q in implied]


# ---------------------------------------------------------------------------
# 2. Elo ratings
# ---------------------------------------------------------------------------


@dataclass
class EloBook:
    """Overall + per-surface Elo with a decaying K-factor (FiveThirtyEight style)."""

    base: float = 1500.0
    surface_weight: float = 0.5
    ratings: Dict[Tuple[str, str], float] = field(default_factory=dict)
    matches: Dict[Tuple[str, str], int] = field(default_factory=dict)

    def _get(self, player: str, surface: str) -> float:
        return self.ratings.get((player, surface), self.base)

    def _k(self, player: str, surface: str) -> float:
        n = self.matches.get((player, surface), 0)
        return 250 / (n + 5) ** 0.4

    def rating(self, player: str, surface: str) -> float:
        w = self.surface_weight
        return (1 - w) * self._get(player, "all") + w * self._get(player, surface)

    def win_prob(self, a: str, b: str, surface: str) -> float:
        diff = self.rating(a, surface) - self.rating(b, surface)
        return 1 / (1 + 10 ** (-diff / 400))

    def update(self, winner: str, loser: str, surface: str) -> None:
        for s in ("all", surface):
            rw, rl = self._get(winner, s), self._get(loser, s)
            expected = 1 / (1 + 10 ** ((rl - rw) / 400))
            self.ratings[(winner, s)] = rw + self._k(winner, s) * (1 - expected)
            self.ratings[(loser, s)] = rl - self._k(loser, s) * (1 - expected)
            for p in (winner, loser):
                self.matches[(p, s)] = self.matches.get((p, s), 0) + 1

    def set_rating(self, player: str, overall: float, by_surface: Optional[Dict[str, float]] = None) -> None:
        self.ratings[(player, "all")] = overall
        for s, r in (by_surface or {}).items():
            self.ratings[(player, s)] = r


# ---------------------------------------------------------------------------
# 3. Markov model of a tennis match
# ---------------------------------------------------------------------------
# Convention: probabilities are always from player A's point of view.
# pa = P(A wins a point on A's serve), pb = P(B wins a point on B's serve).
# server: "A" or "B".


@lru_cache(maxsize=None)
def p_game(p: float, a: int, b: int) -> float:
    """P(server wins the game) from point score (a, b) in the server's favour."""
    if a >= 4 and a - b >= 2:
        return 1.0
    if b >= 4 and b - a >= 2:
        return 0.0
    if a >= 3 and b >= 3:
        # Deuce-type state: reduce to deuce, advantage server or advantage receiver.
        q = 1 - p
        deuce = p * p / (p * p + q * q)
        if a == b:
            return deuce
        if a > b:
            return p + q * deuce
        return p * deuce
    return p * p_game(p, a + 1, b) + (1 - p) * p_game(p, a, b + 1)


def _tb_server(first: str, n: int) -> str:
    """Server of the n-th tiebreak point (0-indexed)."""
    if n == 0:
        return first
    other = "B" if first == "A" else "A"
    return other if ((n - 1) // 2) % 2 == 0 else first


@lru_cache(maxsize=None)
def p_tiebreak(pa: float, pb: float, a: int, b: int, first: str, target: int = 7) -> float:
    """P(A wins the tiebreak) from points (a, b); `first` served point 0."""
    if a >= target and a - b >= 2:
        return 1.0
    if b >= target and b - a >= 2:
        return 0.0
    if a >= target - 1 and a == b:
        # Each pair of points now has one serve each, so this is closed form.
        win_a = pa * (1 - pb)
        win_b = (1 - pa) * pb
        return win_a / (win_a + win_b)
    server = _tb_server(first, a + b)
    p_a_point = pa if server == "A" else 1 - pb
    return p_a_point * p_tiebreak(pa, pb, a + 1, b, first, target) + (1 - p_a_point) * p_tiebreak(
        pa, pb, a, b + 1, first, target
    )


def _other(s: str) -> str:
    return "B" if s == "A" else "A"


@lru_cache(maxsize=None)
def set_outcomes(pa: float, pb: float, ga: int, gb: int, server: str) -> Tuple[Tuple[str, str, float], ...]:
    """Distribution over (set winner, server of the next set's first game).

    Starts at the beginning of a game with games (ga, gb) and `server` to serve.
    """
    if (ga >= 6 and ga - gb >= 2) or ga == 7:
        return (("A", server, 1.0),)
    if (gb >= 6 and gb - ga >= 2) or gb == 7:
        return (("B", server, 1.0),)
    if ga == 6 and gb == 6:
        p = p_tiebreak(pa, pb, 0, 0, server)
        nxt = _other(server)  # the tiebreak counts as one game for rotation
        return (("A", nxt, p), ("B", nxt, 1 - p))
    p_hold = p_game(pa, 0, 0) if server == "A" else p_game(pb, 0, 0)
    p_a_game = p_hold if server == "A" else 1 - p_hold
    out: Dict[Tuple[str, str], float] = {}
    for won_by_a, prob in ((True, p_a_game), (False, 1 - p_a_game)):
        nga, ngb = (ga + 1, gb) if won_by_a else (ga, gb + 1)
        for w, ns, pr in set_outcomes(pa, pb, nga, ngb, _other(server)):
            out[(w, ns)] = out.get((w, ns), 0.0) + prob * pr
    return tuple((w, ns, pr) for (w, ns), pr in out.items())


@lru_cache(maxsize=None)
def p_match_from_set_start(pa: float, pb: float, sa: int, sb: int, server: str, best_of: int) -> float:
    need = best_of // 2 + 1
    if sa == need:
        return 1.0
    if sb == need:
        return 0.0
    total = 0.0
    for w, nxt, pr in set_outcomes(pa, pb, 0, 0, server):
        nsa, nsb = (sa + 1, sb) if w == "A" else (sa, sb + 1)
        total += pr * p_match_from_set_start(pa, pb, nsa, nsb, nxt, best_of)
    return total


@dataclass
class LiveState:
    """A live score. Leave everything at zero for pre-match."""

    sets_a: int = 0
    sets_b: int = 0
    games_a: int = 0
    games_b: int = 0
    points_a: int = 0  # in-game points (0,1,2,3,...) or tiebreak points
    points_b: int = 0
    server: str = "A"  # who serves the current point/game
    tiebreak_first_server: Optional[str] = None  # set if currently in a tiebreak
    best_of: int = 3


def p_match(pa: float, pb: float, st: LiveState) -> float:
    """P(A wins the match) from any live state."""
    need = st.best_of // 2 + 1

    def after_set(winner: str, next_server: str) -> float:
        nsa, nsb = (st.sets_a + 1, st.sets_b) if winner == "A" else (st.sets_a, st.sets_b + 1)
        if nsa == need:
            return 1.0
        if nsb == need:
            return 0.0
        return p_match_from_set_start(pa, pb, nsa, nsb, next_server, st.best_of)

    # Currently in a tiebreak.
    if st.games_a == 6 and st.games_b == 6:
        first = st.tiebreak_first_server or st.server
        p_tb = p_tiebreak(pa, pb, st.points_a, st.points_b, first)
        nxt = _other(first)
        return p_tb * after_set("A", nxt) + (1 - p_tb) * after_set("B", nxt)

    # Finish the current game, then the set, then the match.
    if st.server == "A":
        p_a_game = p_game(pa, st.points_a, st.points_b)
    else:
        p_a_game = 1 - p_game(pb, st.points_b, st.points_a)

    total = 0.0
    for won_by_a, prob in ((True, p_a_game), (False, 1 - p_a_game)):
        ga, gb = (st.games_a + 1, st.games_b) if won_by_a else (st.games_a, st.games_b + 1)
        for w, nxt, pr in set_outcomes(pa, pb, ga, gb, _other(st.server)):
            total += prob * pr * after_set(w, nxt)
    return total


# Typical serve-point win rates (tour level). Tune these from your own data.
BASE_SERVE = {
    ("ATP", "hard"): 0.645, ("ATP", "indoor"): 0.655, ("ATP", "clay"): 0.62, ("ATP", "grass"): 0.67,
    ("WTA", "hard"): 0.565, ("WTA", "indoor"): 0.575, ("WTA", "clay"): 0.55, ("WTA", "grass"): 0.585,
}


def calibrate_serve(p_pre: float, tour: str, surface: str, best_of: int = 3) -> Tuple[float, float]:
    """Find (pa, pb) = (base + d, base - d) whose pre-match win prob equals p_pre."""
    base = BASE_SERVE.get((tour, surface), 0.62 if tour == "ATP" else 0.56)
    lo, hi = -0.25, 0.25
    pre = LiveState(best_of=best_of)
    for _ in range(60):
        d = (lo + hi) / 2
        pa, pb = round(base + d, 6), round(base - d, 6)
        if p_match(pa, pb, pre) < p_pre:
            lo = d
        else:
            hi = d
    d = (lo + hi) / 2
    return round(base + d, 6), round(base - d, 6)


# ---------------------------------------------------------------------------
# 4. Legs, blending and parlay optimisation
# ---------------------------------------------------------------------------


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def blend(p_model: float, p_market: float, model_weight: float) -> float:
    """Logit-space shrinkage of the model toward the market."""
    return _sigmoid(model_weight * _logit(p_model) + (1 - model_weight) * _logit(p_market))


@dataclass
class Leg:
    match_id: str
    pick: str  # player you are backing (player A in the model)
    opponent: str
    odds_pick: float  # American odds offered on the pick
    odds_opp: float  # American odds offered on the opponent (for de-vig)
    p_model: float  # model probability that `pick` wins
    p_market: float = 0.0
    p_final: float = 0.0
    decimal: float = 0.0

    @property
    def ev(self) -> float:
        return self.p_final * self.decimal - 1


@dataclass
class EngineConfig:
    model_weight: float = 0.35  # raise only once CLV proves the model has edge
    min_leg_ev: float = 0.01  # each leg must be at least +1% EV after blending
    min_leg_prob: float = 0.20  # no extreme longshots
    max_legs: int = 4
    min_parlay_prob: float = 0.10  # cap how lottery-like a ticket may be
    kelly_fraction: float = 0.25  # quarter Kelly: model error is real
    max_stake_pct: float = 0.02  # hard cap per ticket, share of bankroll


@dataclass
class Parlay:
    legs: Tuple[Leg, ...]
    prob: float
    decimal: float
    ev: float
    kelly_stake: float
    log_growth: float

    def describe(self) -> str:
        lines = [
            f"  {l.pick:<22} {l.odds_pick:+6.0f}   model {l.p_model:5.1%}  market {l.p_market:5.1%}"
            f"  blended {l.p_final:5.1%}  leg EV {l.ev:+6.1%}"
            for l in self.legs
        ]
        lines.append(
            f"  -> hit prob {self.prob:5.1%} | pays {decimal_to_american(self.decimal):+d} "
            f"| EV {self.ev:+.1%} | stake {self.kelly_stake:.2%} of bankroll"
        )
        return "\n".join(lines)


def prepare(legs: Iterable[Leg], cfg: EngineConfig) -> List[Leg]:
    out = []
    for leg in legs:
        d_pick, d_opp = american_to_decimal(leg.odds_pick), american_to_decimal(leg.odds_opp)
        leg.decimal = d_pick
        leg.p_market = devig_power([d_pick, d_opp])[0]
        leg.p_final = blend(leg.p_model, leg.p_market, cfg.model_weight)
        out.append(leg)
    return out


def _evaluate(combo: Tuple[Leg, ...], cfg: EngineConfig) -> Optional[Parlay]:
    p = math.prod(l.p_final for l in combo)
    d = math.prod(l.decimal for l in combo)
    ev = p * d - 1
    if ev <= 0 or p < cfg.min_parlay_prob:
        return None
    b = d - 1
    f_full = (p * d - 1) / b
    f = min(f_full * cfg.kelly_fraction, cfg.max_stake_pct)
    growth = p * math.log(1 + f * b) + (1 - p) * math.log(1 - f)
    return Parlay(combo, p, d, ev, f, growth)


def build_parlays(legs: Iterable[Leg], cfg: EngineConfig = EngineConfig(), top_n: int = 5) -> List[Parlay]:
    pool = [
        l for l in prepare(legs, cfg)
        if l.ev >= cfg.min_leg_ev and l.p_final >= cfg.min_leg_prob
    ]
    # One leg per match keeps legs independent.
    best_per_match: Dict[str, Leg] = {}
    for l in pool:
        if l.match_id not in best_per_match or l.ev > best_per_match[l.match_id].ev:
            best_per_match[l.match_id] = l
    pool = list(best_per_match.values())

    results = []
    for k in range(2, min(cfg.max_legs, len(pool)) + 1):
        for combo in itertools.combinations(pool, k):
            parlay = _evaluate(combo, cfg)
            if parlay:
                results.append(parlay)
    results.sort(key=lambda x: x.log_growth, reverse=True)
    return results[:top_n]


# ---------------------------------------------------------------------------
# 5. Tracking: how you find out whether any of this works
# ---------------------------------------------------------------------------


@dataclass
class BetRecord:
    p_final: float
    taken_decimal: float
    closing_decimal_pick: float
    closing_decimal_opp: float
    won: Optional[bool] = None


def clv(rec: BetRecord) -> float:
    """Closing-line value: your price vs the no-vig closing price. Positive is good."""
    p_close = devig_power([rec.closing_decimal_pick, rec.closing_decimal_opp])[0]
    return rec.taken_decimal * p_close - 1


def calibration(records: List[BetRecord]) -> Dict[str, float]:
    done = [r for r in records if r.won is not None]
    if not done:
        return {}
    brier = sum((r.p_final - r.won) ** 2 for r in done) / len(done)
    logloss = -sum(
        math.log(r.p_final if r.won else 1 - r.p_final) for r in done
    ) / len(done)
    avg_clv = sum(clv(r) for r in done) / len(done)
    return {"n": len(done), "brier": brier, "log_loss": logloss, "avg_clv": avg_clv}


# ---------------------------------------------------------------------------
# 6. Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Ratings are illustrative placeholders. In production, build them by
    # replaying several seasons of results through EloBook.update().
    elo = EloBook()
    for name, r in {
        "Duckworth": 1700, "Kecmanovic": 1760,
        "Vukic": 1690, "Mannarino": 1680,
        "Cirstea": 1880, "Shi Han": 1600,
        "Boulter": 1760, "Sakatsume": 1590,
    }.items():
        elo.set_rating(name, r, {"hard": r, "indoor": r})

    def model_prob(pick, opp, tour, surface, state):
        p_pre = elo.win_prob(pick, opp, surface)
        pa, pb = calibrate_serve(p_pre, tour, surface, state.best_of)
        return p_pre, p_match(pa, pb, state)

    print("Live-state examples")
    examples = [
        # Duckworth up 6-4, 3-0 (he is player A here), Kecmanovic to serve.
        ("Duckworth", "Kecmanovic", "ATP", "indoor",
         LiveState(sets_a=1, games_a=3, games_b=0, server="B")),
        ("Cirstea", "Shi Han", "WTA", "hard", LiveState(games_a=2, games_b=0, server="A")),
        ("Boulter", "Sakatsume", "WTA", "hard", LiveState(games_a=1, games_b=1, server="A")),
        ("Vukic", "Mannarino", "ATP", "indoor", LiveState()),
    ]
    probs = {}
    for pick, opp, tour, surf, st in examples:
        pre, live = model_prob(pick, opp, tour, surf, st)
        probs[pick] = live
        print(f"  {pick:<10} vs {opp:<11} pre-match {pre:5.1%}  -> now {live:5.1%}")

    # Illustrative DraftKings-style prices (replace with a live odds feed).
    legs = [
        Leg("ALM-KEC-DUC", "Duckworth", "Kecmanovic", -900, +550, probs["Duckworth"]),
        Leg("NGB-CIR-SHI", "Cirstea", "Shi Han", -600, +400, probs["Cirstea"]),
        Leg("OSA-BOU-SAK", "Boulter", "Sakatsume", -240, +190, probs["Boulter"]),
        Leg("ALM-MAN-VUK", "Vukic", "Mannarino", +105, -135, probs["Vukic"]),
    ]

    print("\nTop parlays by expected log growth")
    parlays = build_parlays(legs)
    if not parlays:
        print("  No +EV parlay today. Correct answer: don't bet.")
    for i, p in enumerate(parlays, 1):
        print(f"#{i}\n{p.describe()}")
