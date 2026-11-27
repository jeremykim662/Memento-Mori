"""
tennis_live.py - price DraftKings' live tennis moneylines for the Live tab.

    python3 tennis_live.py feed.json --pregame pregame-lines.json --players tennis-players.json \
        --out tennis_slate.json

Reads feed.json "tennis" (DraftKings live moneyline, other books as "consensus_ml", and the
ESPN live score that odds_feed.py fills in "live"), and for every match in progress:

  1. Pre-match strength: the pregame closing moneyline from the "pregame-lines" cache
     (de-vigged), else the surface-blended Elo from the "tennis-players" cache.
  2. Serve-point rates that reproduce that pre-match probability (parlay_engine.py).
  3. The exact Markov chain from the live score (sets, games, server) to a match win
     probability. ESPN doesn't publish the point score, so each game starts at 0-0,
     which is the unbiased estimate; info is set to 0.9 for that reason.
  4. Blend toward the market (other books' de-vigged price when available, else
     DraftKings' own) in logit space with MODEL_WEIGHT.

Writes {"sport": "tennis", "priced_legs": [...], "matches": [...], "unpriced": [...]}:
add it to slate.json "slates" and edge_engine.py --live prices it with the other sports.
A leg is "verified" only with a DraftKings price under MAX_AGE_S seconds old and an ESPN
score; unverified legs are priced but never alerted.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import unicodedata

from parlay_engine import LiveState, blend, calibrate_serve, devig_power, american_to_decimal, p_match

MODEL_WEIGHT = 0.45  # the model's vote against the market (points are unknown, so below the team-sport 0.60)
MAX_AGE_S = 90       # DraftKings live tennis prices older than this are treated as stale
INFO = 0.9


def _norm(x: str) -> list:
    x = unicodedata.normalize("NFKD", x or "").encode("ascii", "ignore").decode().lower()
    return x.replace(".", "").replace("-", " ").replace("'", "").split()


def same_player(a: str, b: str) -> bool:
    pa, pb = _norm(a), _norm(b)
    return bool(pa and pb) and (pa == pb or (pa[-1] == pb[-1] and pa[0][0] == pb[0][0]))


def fair(ml: dict | None) -> float | None:
    """De-vigged home win probability from {home, away} American prices."""
    if not ml or ml.get("home") is None or ml.get("away") is None:
        return None
    try:
        return devig_power([american_to_decimal(ml["home"]), american_to_decimal(ml["away"])])[0]
    except (ValueError, ZeroDivisionError):
        return None


def find_pregame(m: dict, games: dict) -> dict | None:
    for key in (m.get("matchup"), f"{m['away']} @ {m['home']}", f"{m['home']} vs {m['away']}"):
        if key in games:
            return games[key]
    for g in games.values():
        h, a = g.get("home", ""), g.get("away", "")
        if same_player(h, m["home"]) and same_player(a, m["away"]):
            return g
        if same_player(h, m["away"]) and same_player(a, m["home"]):  # stored the other way round
            pm = g.get("pre_ml") or {}
            return dict(g, pre_ml={"home": pm.get("away"), "away": pm.get("home")})
    return None


def elo_prob(home: str, away: str, players: dict, surface: str) -> float | None:
    def rating(name):
        for n, r in players.items():
            if same_player(n, name):
                ov = r.get("elo_overall")
                sf = (r.get("elo_surface") or {}).get(surface)
                if ov is None:
                    return None
                return 0.5 * ov + 0.5 * (sf if sf is not None else ov)
        return None
    ra, rb = rating(home), rating(away)
    if ra is None or rb is None:
        return None
    return 1 / (1 + 10 ** (-(ra - rb) / 400))


def live_state(lv: dict, server: str) -> LiveState:
    sw, gm = lv.get("sets_won") or {}, lv.get("games") or {}
    ga, gb = int(gm.get("home", 0)), int(gm.get("away", 0))
    st = LiveState(sets_a=int(sw.get("home", 0)), sets_b=int(sw.get("away", 0)), games_a=ga, games_b=gb,
                   server=server, best_of=int(lv.get("best_of") or 3))
    if ga == 6 and gb == 6:
        st.tiebreak_first_server = server
    return st


def price_match(m: dict, pregame: dict, players: dict) -> tuple[list, dict | None, str | None]:
    lv = m.get("live") or {}
    if m.get("finished"):
        return [], None, "finished"
    ml = m.get("ml")
    if not ml or ml.get("home") is None or ml.get("away") is None:
        return [], None, "no DraftKings live price"
    why = None if "sets_won" in lv else "no live score from ESPN"
    pg = find_pregame(m, pregame)
    surface = (pg or {}).get("surface") or m.get("surface") or "hard"
    tour = m.get("tour") or (pg or {}).get("tour") or "ATP"
    p_pre, src = fair((pg or {}).get("pre_ml")), "pregame line"
    if p_pre is None:
        p_pre, src = elo_prob(m["home"], m["away"], players, surface), "Elo"
    if p_pre is None and why is None:
        why = "no pregame line or Elo rating"
    p_dk = fair(ml)
    p_cons = fair(m.get("consensus_ml"))
    p_mkt = p_cons if p_cons is not None else p_dk
    srv = lv.get("server")
    if why:  # can't judge it: priced at the market, never alerted (the engine lists it as unpriced)
        p_model = p_mkt
    else:
        p_pre = min(max(p_pre, 0.02), 0.98)
        best_of = int(lv.get("best_of") or 3)
        pa, pb = calibrate_serve(p_pre, tour, surface, best_of)
        if srv in ("home", "away"):
            p_model = p_match(pa, pb, live_state(lv, "A" if srv == "home" else "B"))
        else:  # server unknown: average both
            p_model = 0.5 * (p_match(pa, pb, live_state(lv, "A")) + p_match(pa, pb, live_state(lv, "B")))
    p_home = blend(p_model, p_mkt, MODEL_WEIGHT)
    age = m.get("odds_age_s")
    verified = not why and bool(m.get("verified")) and age is not None and age <= MAX_AGE_S
    info = {"matchup": m["matchup"], "tournament": m.get("tournament"), "score": lv.get("score_text"),
            "server": m["home"] if srv == "home" else m["away"] if srv == "away" else None,
            "detail": lv.get("detail"), "p_pre_home": round(p_pre, 4) if p_pre is not None else None,
            "pre_source": None if p_pre is None else src, "unpriced_reason": why,
            "p_model_home": round(p_model, 4), "p_market_home": round(p_mkt, 4),
            "market_source": "consensus" if p_cons is not None else "draftkings",
            "odds_age_s": age, "surface": surface}
    legs = []
    for side, name, opp in (("home", m["home"], m["away"]), ("away", m["away"], m["home"])):
        flip = side == "away"
        legs.append({"game": m["matchup"], "matchup": m["matchup"], "start": m.get("start"),
                     "label": f"LIVE {name} ML", "group": f"{m['matchup']}|ML", "market": "ML",
                     "odds": ml[side],
                     "p": round(1 - p_home if flip else p_home, 5),
                     "p_model": round(1 - p_model if flip else p_model, 5),
                     "p_market": round(1 - p_mkt if flip else p_mkt, 5),
                     "info": INFO, "verified": verified, "live": True,
                     "score": lv.get("score_text"), "opponent": opp})
    return legs, info, why


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("feed")
    ap.add_argument("--pregame", help="cache doc 'pregame-lines' (its data object, or {games: ...})")
    ap.add_argument("--players", help="cache doc 'tennis-players'")
    ap.add_argument("--out")
    a = ap.parse_args(argv)

    def load(path, key):
        if not path:
            return {}
        try:
            with open(path) as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            return {}
        d = d.get("data", d)
        return d.get(key, {}) or {}

    with open(a.feed) as fh:
        feed = json.load(fh)
    pregame, players = load(a.pregame, "games"), load(a.players, "players")
    legs, matches, unpriced = [], [], []
    for m in feed.get("tennis", []):
        if not m.get("in_progress"):
            continue
        lg, info, why = price_match(m, pregame, players)
        if why and why != "finished":
            unpriced.append({"matchup": m["matchup"], "reason": why})
        if info:
            legs += lg
            matches.append(info)
    out = {"sport": "tennis", "priced_legs": legs, "matches": matches, "unpriced": unpriced}
    txt = json.dumps(out, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt)
    else:
        print(txt)
    print(f"tennis: {len(matches) - len([u for u in unpriced if 'DraftKings' not in u['reason']])} live matches "
          f"priced, {len(unpriced)} unpriced"
          + "".join(f"; {u['matchup']}: {u['reason']}" for u in unpriced), file=sys.stderr)


if __name__ == "__main__":
    main()
