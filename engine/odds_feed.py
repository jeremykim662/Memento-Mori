"""
odds_feed.py - pull verified, timestamped prices from The Odds API and turn them into
slate fragments for edge_engine.py.

What it fetches (and what it costs; the free plan has 500 credits a month):
  * Which sports have games in the window           /sports, /events     FREE
  * Game lines: DraftKings + sharp/other books       /odds                3 credits per sport
    (moneyline, spread, total; DraftKings is what you bet, the others form "consensus")
  * Live scores for games in progress                /scores              1 credit per sport
  * Player props: DraftKings + PrizePicks + Underdog /events/{id}/odds    1 credit per prop
    (+ other books for consensus), one call per game                       market per game

Usage
-----
    python3 odds_feed.py --key KEY --mode pregame --out feed.json
    python3 odds_feed.py --key KEY --mode live --out feed.json
    python3 odds_feed.py --key KEY --mode pregame --props nba,wnba --props-games 4 --out feed.json
    python3 odds_feed.py --key KEY --credits          # remaining credits only (free)

Every run stops before spending more than --max-credits (default 40), and never lets the
account fall below --reserve credits (default 25) except for --mode live, so a Scan live
tap always has credits left.

Output: {"slates": [{"sport": "nba", "games": [...]}, ...], "tennis": [...],
         "feed": {credits_used, credits_remaining, fetched_at, notes}}
Each game: id, event_id, matchup, home, away, start, ml, spread, total, consensus,
verified, odds_age_s, in_progress, live (score + odds_age_s for games in progress),
props (when fetched). Teams are full names as the feed gives them. The scan adds what the
feed can't know: ratings, injuries, factors, the game clock (remaining_frac), possession,
pregame closing lines (pre_ml / pre_total) and each prop's player baseline and team.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

API = "https://api.the-odds-api.com/v4"

# feed sport key -> engine slate name
SPORTS = {
    "basketball_nba": "nba",
    "basketball_wnba": "wnba",
    "americanfootball_nfl": "nfl",
    "americanfootball_ncaaf": "ncaaf",
    "icehockey_nhl": "nhl",
    # Dec 3, 2026: college basketball (a thin market the books put less work into). Pinnacle
    # prices about two-thirds of the games' lines; props are mostly DraftKings plus FanDuel /
    # BetOnline, so a prop is checked against those (SHARP_PROP_ORDER).
    "basketball_ncaab": "ncaab",
    "soccer_epl": "soccer",
    "soccer_efl_champ": "soccer",
    "soccer_spain_la_liga": "soccer",
    "soccer_italy_serie_a": "soccer",
    "soccer_germany_bundesliga": "soccer",
    "soccer_france_ligue_one": "soccer",
    "soccer_netherlands_eredivisie": "soccer",
    "soccer_portugal_primeira_liga": "soccer",
    "soccer_uefa_champs_league": "soccer",
    "soccer_uefa_europa_league": "soccer",
    "soccer_uefa_europa_conference_league": "soccer",
    "soccer_usa_mls": "soccer",
    "soccer_mexico_ligamx": "soccer",
}
# Dec 3, 2026: hockey was turned off at the user's request (29 hockey-only tickets: -1.0 unit;
# 153 tickets with a hockey leg: -12 units). A sport here is skipped unless --sports names it.
OFF_SPORTS = {"icehockey_nhl"}
OFF_PROP_SPORTS = {"ncaab", "ncaaf"}
# Up to 10 bookmakers cost the same as one region. DraftKings is what the user bets;
# Pinnacle is the sharpest reference; the rest fill in when Pinnacle has no line.
# Dec 3, 2026: two exchanges (Kalshi, Novig) replace BetRivers and ESPN Bet for the same credit:
# they are both a sharp-ish reference and the second side of an arbitrage against DraftKings.
LINE_BOOKS = "draftkings,pinnacle,fanduel,betmgm,caesars,betonlineag,lowvig,bovada,kalshi,novig"
EXCHANGES = ("kalshi", "novig", "polymarket_us", "prophetx")
PROP_BOOKS = "draftkings,prizepicks,underdog,pinnacle,fanduel,betmgm,caesars,betonlineag,bovada,espnbet"
SHARP_ORDER = ["pinnacle", "lowvig", "betonlineag", "fanduel", "betmgm", "caesars", "betrivers", "bovada", "espnbet"]

PROP_MARKETS = {
    # Oct 30, 2026 review (value per credit on the archive): NBA threes and NFL passing /
    # anytime TDs almost never produced a pick'em side the market rated above break-even, so
    # they were dropped to cover more games for the same credits (4 per game instead of 5-6).
    "nba": {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST",
            "player_points_rebounds_assists": "PRA"},
    "nfl": {"player_pass_yds": "PASS_YDS", "player_rush_yds": "RUSH_YDS",
            "player_receptions": "REC", "player_reception_yds": "REC_YDS"},
    "soccer": {"player_shots": "SHOTS", "player_shots_on_target": "SOT",
               "player_goal_scorer_anytime": "GOALS"},
}
PROP_MARKETS["wnba"] = PROP_MARKETS["nba"]
# NHL: the three markets the apps post most (shots, points, saves): 3 credits a game.
PROP_MARKETS["nhl"] = {"player_shots_on_goal": "SOG", "player_points": "PTS", "player_total_saves": "SAVES"}
# In-game: the core stats only, to keep a Scan live tap cheap (1 credit per market per game).
LIVE_PROP_MARKETS = {
    "nba": {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST"},
    "nfl": {"player_pass_yds": "PASS_YDS", "player_rush_yds": "RUSH_YDS", "player_reception_yds": "REC_YDS"},
}
LIVE_PROP_MARKETS["wnba"] = LIVE_PROP_MARKETS["nba"]
LIVE_PROP_MARKETS["nhl"] = {"player_shots_on_goal": "SOG", "player_points": "PTS", "player_total_saves": "SAVES"}
LIVE_PROP_MARKETS["ncaaf"] = LIVE_PROP_MARKETS["nfl"]
PROP_MARKETS["ncaaf"] = PROP_MARKETS["nfl"]
# College basketball: points, rebounds, assists (3 credits a game); PRA is rarely posted.
PROP_MARKETS["ncaab"] = {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST"}
LIVE_PROP_MARKETS["ncaab"] = PROP_MARKETS["ncaab"]
# Dec 3, 2026: DraftKings' alternate lines for the core stats (pricing inside one book). Pulled
# for a few games after everything else (--alt-games), from DraftKings and the books that post
# alternate lines too, so a rung can be checked against another book at the same number.
ALT_MARKETS = {"nba": {"player_points_alternate": "PTS", "player_rebounds_alternate": "REB",
                       "player_assists_alternate": "AST"},
               "nfl": {"player_pass_yds_alternate": "PASS_YDS", "player_rush_yds_alternate": "RUSH_YDS",
                       "player_reception_yds_alternate": "REC_YDS"}}
ALT_MARKETS["wnba"] = ALT_MARKETS["nba"]
ALT_BOOKS = "draftkings,pinnacle,fanduel,betonlineag"
# Nov 19, 2026: the other stats the books and the pick'em apps post (two-stat combos, steals,
# blocks; NFL kickers' field goals made and kicking points, rush + receiving yards). They are a
# SECOND pull, made only after every game's core props and every league's lines are in, only
# for games that already have core props, and only with what is left of the run's credit cap,
# so they never cost a game its core coverage. The Odds API bills one credit per market that
# comes back with prices, so a market no book posts for a game is free.
EXTRA_PROP_MARKETS = {
    "nba": {"player_points_rebounds": "PR", "player_points_assists": "PA", "player_rebounds_assists": "RA",
            "player_steals": "STL", "player_blocks": "BLK", "player_blocks_steals": "STL_BLK"},
    "nfl": {"player_field_goals": "FGM", "player_kicking_points": "KICK_PTS",
            "player_rush_reception_yds": "RUSH_REC_YDS"},
}
# Checked live on Nov 19, 2026 (three NBA games): field goals made, free throws made and turnovers
# are posted by PrizePicks only. No sportsbook prices them, so there is nothing to price the app's
# line against and each would cost a credit a game for no pick. The engine, the grader and the
# closing check all know these stats; move a market into EXTRA_PROP_MARKETS["nba"] when a
# sportsbook starts posting it. (NBA threes stay out as well: the Oct 30 review dropped them.)
APP_ONLY_MARKETS = {"nba": {"player_field_goals": "FGM", "player_frees_made": "FTM", "player_turnovers": "TO"}}
EXTRA_PROP_MARKETS["wnba"] = EXTRA_PROP_MARKETS["nba"]


class Budget:
    def __init__(self, max_credits: int, reserve: int, live: bool):
        self.max, self.reserve, self.live = max_credits, reserve, live
        self.used, self.remaining, self.notes = 0, None, []

    def allow(self, cost: int, what: str) -> bool:
        if self.used + cost > self.max:
            self.notes.append(f"skipped {what}: would pass this run's {self.max}-credit cap")
            return False
        if self.remaining is not None and not self.live and self.remaining - cost < self.reserve:
            self.notes.append(f"skipped {what}: keeping {self.reserve} credits in reserve for Scan live")
            return False
        if self.remaining is not None and self.remaining - cost < 0:
            self.notes.append(f"skipped {what}: out of credits")
            return False
        return True


def get(path: str, key: str, budget: Budget | None = None, **params):
    params["apiKey"] = key
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": "sage-slip-edge-engine"})
    with urllib.request.urlopen(req, timeout=25) as r:
        body = json.loads(r.read().decode())
        if budget is not None:
            rem, last = r.headers.get("x-requests-remaining"), r.headers.get("x-requests-last")
            if rem is not None:
                budget.remaining = int(float(rem))
            if last is not None:
                budget.used += int(float(last))
        return body


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def age_s(ts: str | None, now: datetime) -> float | None:
    if not ts:
        return None
    t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return max(0.0, (now - t).total_seconds())


def dec(a: float) -> float:
    return 1 + a / 100 if a >= 100 else 1 + 100 / abs(a)


def amer(d: float) -> int:
    return round((d - 1) * 100) if d >= 2 else round(-100 / (d - 1))


# The reference price for "is DraftKings off?" (Oct 2026 review): the sharpest single book
# that has both sides at the same line, in this order; the median of the rest only when
# none of these has it. Retail books copy each other, so their median is not a sharp line.
SHARP_LINE_ORDER = ["pinnacle", "lowvig", "betonlineag"]
SHARP_PROP_ORDER = ["pinnacle", "betonlineag", "fanduel"]


def sharp_or_median(by_book: dict, sides, order) -> tuple:
    """by_book: {book: {side: price}}. Returns ({side: price}, source) from the first book in
    `order` quoting every side, else the per-side median of all books ("median")."""
    for b in order:
        q = by_book.get(b)
        if q and all(q.get(s) is not None for s in sides):
            return {s: q[s] for s in sides}, b
    vals = [q for q in by_book.values() if q]
    if not vals:
        return None, None
    out = {s: median_price([q.get(s) for q in vals]) for s in sides}
    if any(v is None for v in out.values()):
        return None, None
    return out, "median"


def median_price(prices):
    prices = [p for p in prices if p is not None]
    if not prices:
        return None
    return amer(statistics.median(dec(p) for p in prices))


def book_markets(ev: dict) -> dict:
    """{bookmaker: {market: (outcomes, last_update)}}"""
    out = {}
    for b in ev.get("bookmakers", []):
        for m in b.get("markets", []):
            out.setdefault(b["key"], {})[m["key"]] = (m.get("outcomes", []), m.get("last_update") or b.get("last_update"))
    return out


def _ml(outs, home, away):
    d = {}
    for o in outs:
        if o["name"] == home:
            d["home"] = o["price"]
        elif o["name"] == away:
            d["away"] = o["price"]
        elif o["name"].lower() == "draw":
            d["draw"] = o["price"]
    return d if "home" in d and "away" in d else None


def _spread(outs, home, away):
    h = next((o for o in outs if o["name"] == home), None)
    a = next((o for o in outs if o["name"] == away), None)
    if not h or not a or h.get("point") is None:
        return None
    return {"home_line": h["point"], "home": h["price"], "away": a["price"]}


def _total(outs):
    ov = next((o for o in outs if o["name"].lower() == "over"), None)
    un = next((o for o in outs if o["name"].lower() == "under"), None)
    if not ov or not un or ov.get("point") is None:
        return None
    return {"line": ov["point"], "over": ov["price"], "under": un["price"]}


def build_game(ev: dict, sport: str, now: datetime) -> dict:
    home, away = ev["home_team"], ev["away_team"]
    bm = book_markets(ev)
    start = datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
    sep = " vs " if sport == "soccer" else " @ "
    g = {"id": f"{away}{sep}{home}" if sep == " @ " else f"{home} vs {away}",
         "event_id": ev["id"], "home": home, "away": away, "start": iso(start),
         "matchup": f"{away} @ {home}" if sep == " @ " else f"{home} vs {away}",
         "league": ev.get("sport_title"), "in_progress": start <= now}
    dk = bm.get("draftkings", {})
    ages = []
    for mkey, fn in (("h2h", lambda o: _ml(o, home, away)), ("spreads", lambda o: _spread(o, home, away)),
                     ("totals", _total)):
        if mkey in dk:
            val = fn(dk[mkey][0])
            if val:
                g[{"h2h": "ml", "spreads": "spread", "totals": "total"}[mkey]] = val
                a = age_s(dk[mkey][1], now)
                if a is not None:
                    ages.append(a)
    g["verified"] = "ml" in g
    if ages:
        g["odds_age_s"] = round(max(ages))
    # Consensus: the sharpest other book with the same line; else the median of the others.
    cons = {}
    others = [b for b in SHARP_ORDER if b in bm]
    ml_by = {b: _ml(bm[b]["h2h"][0], home, away) for b in others if "h2h" in bm[b]}
    ml_c = [x for x in ml_by.values() if x]
    if ml_c:
        # The sharpest single book with a complete line (same order as spreads and totals);
        # otherwise the median of the others.
        q, src = sharp_or_median(ml_by, list(ml_c[0]), SHARP_LINE_ORDER)
        if q:
            cons["ml"] = q
            cons.setdefault("books", {})["ml"] = src
        # How old the other books' moneylines are (the freshest one used). In-game, a
        # DraftKings price that "lags" books whose own prices are older is not lagging.
        c_ages = [age_s(bm[b]["h2h"][1], now) for b in others if "h2h" in bm[b]]
        c_ages = [x for x in c_ages if x is not None]
        if c_ages:
            cons["ml_age_s"] = round(min(c_ages))
    for mkey, name, fn, linekey in (("spreads", "spread", lambda o: _spread(o, home, away), "home_line"),
                                    ("totals", "total", _total, "line")):
        if name not in g:
            continue
        same = {b: fn(bm[b][mkey][0]) for b in others if mkey in bm[b]}
        same = {b: x for b, x in same.items() if x and x[linekey] == g[name][linekey]}
        if same:
            keys = [k for k in next(iter(same.values())) if k != linekey]
            q, src = sharp_or_median(same, keys, SHARP_LINE_ORDER)
            if q:
                cons[name] = dict({linekey: g[name][linekey]}, **q)
                cons.setdefault("books", {})[name] = src
    if cons:
        g["consensus"] = cons
    if not g["verified"] and "ml" in cons:  # no DraftKings line: keep the market, never alert it
        g["ml"] = cons["ml"]
    g["books"] = sorted(bm)
    # Every book's own line (Dec 3, 2026), for arbitrage and middles across books.
    bl: dict = {}
    for b, mk in bm.items():
        for mkey, name, fn in (("h2h", "ml", lambda o: _ml(o, home, away)),
                               ("spreads", "spread", lambda o: _spread(o, home, away)), ("totals", "total", _total)):
            if mkey in mk:
                v = fn(mk[mkey][0])
                if v:
                    bl.setdefault(name, {})[b] = v
    if bl:
        g["book_lines"] = bl
    return g


def fetch_props(sport: str, slates: dict, props_for: set, a, budget: "Budget", limit: int | None = None) -> None:
    """DraftKings player props (plus pick'em lines) for the soonest games of one sport, within the budget.

    limit: stop once this many games of the sport have props (default a.props_games)."""
    if sport not in props_for or sport not in PROP_MARKETS:
        return
    cap = a.props_games if limit is None else min(limit, a.props_games)
    now = datetime.now(timezone.utc)
    # Games with an open alert first (--focus: so the late pass reprices them for their close),
    # then the soonest.
    focus = set(filter(None, (getattr(a, "focus", None) or "").split(";")))
    games = sorted((g for g in slates.get(sport, []) if not g["in_progress"]),
                   key=lambda g: (g["id"] not in focus, g["start"]))
    done = sum(1 for g in games if "props" in g)
    for g in games:
        if done >= cap:
            break
        if "props" in g:
            continue
        n = len(PROP_MARKETS[sport])
        if not budget.allow(n, f"props for {g['matchup']}"):
            break
        try:
            ev = get(f"/sports/{g['sport_key']}/events/{g['event_id']}/odds", a.key, budget,
                     bookmakers=PROP_BOOKS, markets=",".join(PROP_MARKETS[sport]), oddsFormat="american")
        except Exception as e:
            budget.notes.append(f"props for {g['matchup']} failed: {e}")
            continue
        g["props"] = build_props(ev, sport, now)
        done += 1


def fetch_extra_props(sport: str, slates: dict, props_for: set, a, budget: "Budget") -> None:
    """The extra stats (EXTRA_PROP_MARKETS) for games of one sport that already have their core
    props: soonest first (games with an open alert before that), up to a.extra_props_games
    games, within what is left of the budget. Rows are added to the game's "props"."""
    mk = EXTRA_PROP_MARKETS.get(sport)
    cap = int(getattr(a, "extra_props_games", 0) or 0)
    if not mk or sport not in props_for or cap <= 0:
        return
    now = datetime.now(timezone.utc)
    focus = set(filter(None, (getattr(a, "focus", None) or "").split(";")))
    games = sorted((g for g in slates.get(sport, []) if not g["in_progress"] and "props" in g),
                   key=lambda g: (g["id"] not in focus, g["start"]))
    done = sum(1 for g in games if g.get("props_extra"))
    for g in games:
        if done >= cap:
            break
        if g.get("props_extra"):
            continue
        if not budget.allow(len(mk), f"extra props for {g['matchup']}"):
            break
        try:
            ev = get(f"/sports/{g['sport_key']}/events/{g['event_id']}/odds", a.key, budget,
                     bookmakers=PROP_BOOKS, markets=",".join(mk), oddsFormat="american")
        except Exception as e:
            budget.notes.append(f"extra props for {g['matchup']} failed: {e}")
            continue
        have = {(r["player"], r["stat"]) for r in g["props"]}
        g["props"] += [r for r in build_props(ev, sport, now, markets=mk) if (r["player"], r["stat"]) not in have]
        g["props_extra"] = True
        done += 1


def fetch_alt_props(sport: str, slates: dict, props_for: set, a, budget: "Budget") -> None:
    """DraftKings' alternate lines (ALT_MARKETS) for games that already have core props, soonest
    first, up to a.alt_games games, within what is left of the budget. Each prop row gets its
    alternate rungs in "alt_lines" [{line, over, under}] and other books' prices at the same
    rung in "alt_consensus" {line: {over, under, book}}."""
    mk = ALT_MARKETS.get(sport)
    cap = int(getattr(a, "alt_games", 0) or 0)
    if not mk or sport not in props_for or cap <= 0:
        return
    focus = set(filter(None, (getattr(a, "focus", None) or "").split(";")))
    games = sorted((g for g in slates.get(sport, []) if not g["in_progress"] and "props" in g),
                   key=lambda g: (g["id"] not in focus, g["start"]))
    done = sum(1 for g in games if g.get("props_alt"))
    for g in games:
        if done >= cap:
            break
        if g.get("props_alt"):
            continue
        if not budget.allow(len(mk), f"alternate lines for {g['matchup']}"):
            break
        try:
            ev = get(f"/sports/{g['sport_key']}/events/{g['event_id']}/odds", a.key, budget,
                     bookmakers=ALT_BOOKS, markets=",".join(mk), oddsFormat="american")
        except Exception as e:  # noqa: BLE001
            budget.notes.append(f"alternate lines for {g['matchup']} failed: {str(e)[:80]}")
            continue
        merge_alt_lines(g, ev, mk)
        g["props_alt"] = True
        done += 1


def merge_alt_lines(g: dict, ev: dict, mk: dict) -> int:
    """Add an event's alternate-line outcomes to the game's prop rows. Returns rungs added."""
    bm = book_markets(ev)
    rungs: dict = {}     # (player, stat) -> book -> line -> {side: price}
    for book, mks in bm.items():
        for mkey, stat in mk.items():
            if mkey not in mks:
                continue
            for o in mks[mkey][0]:
                player, side, pt = o.get("description"), _side(o), o.get("point")
                if not player or side is None or pt is None:
                    continue
                rungs.setdefault((player, stat), {}).setdefault(book, {}).setdefault(float(pt), {})[side] = o.get("price")
    added = 0
    for r in g.get("props") or []:
        got = rungs.get((r.get("player"), r.get("stat")))
        if not got:
            continue
        have = {float(x["line"]) for x in r.get("alt_lines") or [] if x.get("line") is not None}
        alts = list(r.get("alt_lines") or [])
        for pt, sides in (got.get("draftkings") or {}).items():
            if pt == r.get("line") or pt in have:
                continue
            alts.append({"line": pt, "over": sides.get("over"), "under": sides.get("under")})
            added += 1
        if alts:
            r["alt_lines"] = sorted(alts, key=lambda x: x["line"])
        cons = {}
        for book in ("pinnacle", "betonlineag", "fanduel"):
            for pt, sides in (got.get(book) or {}).items():
                if sides.get("over") is not None and sides.get("under") is not None and str(pt) not in cons:
                    cons[str(pt)] = {"over": sides["over"], "under": sides["under"], "book": book}
        if cons:
            r["alt_consensus"] = cons
    return added


DFS_BOOKS = {"prizepicks": "pp", "underdog": "ud"}


def _side(o: dict) -> str | None:
    n = str(o.get("name") or "").lower()
    return "over" if n in ("over", "yes") else "under" if n in ("under", "no") else None


def _dfs_mult(o: dict):
    """An explicit payout multiplier on a pick'em outcome, when the feed gives one."""
    for k in ("multiplier", "payout_multiplier"):
        v = o.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
    return None


def build_props(ev: dict, sport: str, now: datetime, markets: dict | None = None) -> list:
    """Player props: DraftKings over/under at its main line (alternate lines kept apart in
    "alt_lines"), other books' prices at that line ("consensus"), and PrizePicks /
    Underdog lines. A pick'em line paid at a non-standard multiplier (goblin/demon,
    boosted or reduced) is kept only when the feed gives the multiplier, as
    pp_mult_higher / pp_mult_lower (ud_ likewise); otherwise it is left out, because the
    engine would price it at the standard payout."""
    markets = markets or PROP_MARKETS[sport]
    bm = book_markets(ev)
    rows = {}
    dk: dict = {}      # (player, stat) -> {"main": {point: {side: price}}, "alt": {...}, "upd": ts}
    dfs: dict = {}     # (player, stat) -> {book: {point: {side: (price, mult)}}}
    cons: dict = {}    # (player, stat) -> {point: {book: {side: price}}}
    for mkey, stat in markets.items():
        for book in ("draftkings",) + tuple(DFS_BOOKS) + tuple(SHARP_ORDER):
            for mk, kind in ((mkey, "main"), (mkey + "_alternate", "alt")):
                if mk not in bm.get(book, {}):
                    continue
                outs, upd = bm[book][mk]
                for o in outs:
                    player, side = o.get("description"), _side(o)
                    if not player or side is None:
                        continue
                    point = o.get("point", 0.5 if stat in ("ANY_TD", "GOALS") else None)
                    if point is None:
                        continue
                    key = (player, stat)
                    rows.setdefault(key, {"player": player, "stat": stat})
                    if book == "draftkings":
                        d = dk.setdefault(key, {"main": {}, "alt": {}, "upd": None})
                        d[kind].setdefault(point, {})[side] = o.get("price")
                        if kind == "main":
                            d["upd"] = upd
                    elif book in DFS_BOOKS:
                        # The Odds API files every non-standard pick'em line (PrizePicks
                        # goblins/demons, Underdog and Pick6 multipliers other than x1) under
                        # the "_alternate" markets, and gives goblins the default price, so
                        # only the main markets are standard lines.
                        if kind == "alt":
                            continue
                        dfs.setdefault(key, {}).setdefault(book, {}).setdefault(point, {})[side] = (
                            o.get("price"), _dfs_mult(o))
                    elif kind == "main":
                        cons.setdefault(key, {}).setdefault(point, {}).setdefault(book, {})[side] = o.get("price")
    out = []
    for key, r in rows.items():
        c = cons.get(key, {})
        d = dk.get(key)
        if d and d["main"]:
            two = {pt: v for pt, v in d["main"].items() if v.get("over") is not None and v.get("under") is not None}
            if two:   # the main line is the most balanced two-way line DraftKings posts
                line = min(two, key=lambda pt: abs(1 / dec(two[pt]["over"]) - 1 / dec(two[pt]["under"])))
            else:
                ov = [pt for pt, v in d["main"].items() if v.get("over") is not None]
                line = min(ov) if ov else None
            if line is not None:
                m = d["main"][line]
                r.update(line=line, over=m.get("over"), under=m.get("under"),
                         odds_age_s=round(age_s(d["upd"], now) or 0))
                alts = [{"line": pt, "over": v.get("over"), "under": v.get("under")}
                        for src in ("main", "alt") for pt, v in d[src].items() if pt != line]
                if alts:
                    r["alt_lines"] = sorted(alts, key=lambda x: x["line"])
        # Pick'em lines: the standard-payout line closest to DraftKings' main line, or a
        # non-standard one whose multiplier the feed gives.
        ref = r.get("line")
        for book, pre in DFS_BOOKS.items():
            cands = []
            for pt, sides in dfs.get(key, {}).get(book, {}).items():
                mults = {sd: pm[1] for sd, pm in sides.items() if pm[1] is not None}
                if not mults:
                    cands.append((0, abs(pt - ref) if ref is not None else 0, pt, {}))
                elif mults:
                    cands.append((1, abs(pt - ref) if ref is not None else 0, pt, mults))
            if cands:
                _, _, pt, mults = min(cands, key=lambda x: (x[0], x[1], x[2]))
                r[f"{pre}_line"] = pt
                if "over" in mults:
                    r[f"{pre}_mult_higher"] = mults["over"]
                if "under" in mults:
                    r[f"{pre}_mult_lower"] = mults["under"]
        if "line" not in r:  # no DraftKings line: use another book's line as the market, unverified
            if not c or not (r.get("pp_line") is not None or r.get("ud_line") is not None):
                continue
            point = max(c, key=lambda p: sum(len(q) for q in c[p].values()))
            q, src = sharp_or_median(c[point], ("over", "under"), SHARP_PROP_ORDER)
            if not q:
                q = {"over": median_price([x.get("over") for x in c[point].values()]),
                     "under": median_price([x.get("under") for x in c[point].values()])}
                src = "median"
            r.update(line=point, over=q["over"], under=q["under"], verified=False, consensus_book=src)
        elif r["line"] in c:
            q, src = sharp_or_median(c[r["line"]], ("over", "under"), SHARP_PROP_ORDER)
            if q:
                r["consensus"] = q
                r["consensus_book"] = src
        if r.get("over") is None:
            continue
        out.append(r)
    return out


# ---------------------------------------------------------------------------------------
# ESPN live game state (free, no key; host site.api.espn.com must be allowed for the run).
# Fills what The Odds API can't give: the game clock (remaining_frac), period, possession,
# soccer red cards, a fresher score, and for games with props each player's stat so far
# ("current"), his team, "out" if he fouled out / was ejected / did not play, and a
# full-game "baseline" from his ESPN season averages.
# ---------------------------------------------------------------------------------------
ESPN = "https://site.api.espn.com/apis"
ESPN_PATH = {"nfl": "football/nfl", "ncaaf": "football/college-football",
             "nba": "basketball/nba", "wnba": "basketball/wnba", "nhl": "hockey/nhl"}
ESPN_SOCCER = {"soccer_epl": "eng.1", "soccer_efl_champ": "eng.2", "soccer_spain_la_liga": "esp.1",
               "soccer_italy_serie_a": "ita.1", "soccer_germany_bundesliga": "ger.1",
               "soccer_france_ligue_one": "fra.1", "soccer_netherlands_eredivisie": "ned.1",
               "soccer_portugal_primeira_liga": "por.1", "soccer_uefa_champs_league": "uefa.champions",
               "soccer_uefa_europa_league": "uefa.europa", "soccer_uefa_europa_conference_league": "uefa.europa.conf",
               "soccer_usa_mls": "usa.1", "soccer_mexico_ligamx": "mex.1"}
# regulation periods and seconds per period
REG = {"nfl": (4, 900), "ncaaf": (4, 900), "nba": (4, 720), "wnba": (4, 600), "soccer": (2, 2700), "nhl": (3, 1200)}
FOUL_OUT = {"nba": 6, "wnba": 6}
NFL_BOX = {"passing": {"YDS": "PASS_YDS", "TD": "PASS_TD"}, "rushing": {"YDS": "RUSH_YDS"},
           "receiving": {"YDS": "REC_YDS", "REC": "REC"}}
BB_BOX = {"PTS": "PTS", "REB": "REB", "AST": "AST", "3PT": "3PM"}
# ESPN's NHL box score splits skaters into "forwards" and "defenses" (older boxes: "skaters").
# "S" is shots on goal (shotsTotal); ESPN's "SOG" label is shootout goals, never read it.
_NHL_SKATER = {"G": "GOALS", "A": "AST", "S": "SOG", "BS": "BLOCKS"}
NHL_BOX = {"forwards": _NHL_SKATER, "defenses": _NHL_SKATER, "skaters": _NHL_SKATER, "goalies": {"SV": "SAVES"}}
# The stats espn_box fills in, per sport.
BOX_STATS = {"nfl": {v for m in NFL_BOX.values() for v in m.values()},
             "nba": set(BB_BOX.values()),
             "nhl": {v for m in NHL_BOX.values() for v in m.values()} | {"PTS"}}
BOX_STATS["ncaaf"], BOX_STATS["wnba"] = BOX_STATS["nfl"], BOX_STATS["nba"]
NFL_SEASON = {"passingYards": "PASS_YDS", "rushingYards": "RUSH_YDS", "receivingYards": "REC_YDS",
              "receptions": "REC", "passingTouchdowns": "PASS_TD"}
BB_SEASON = {"avgPoints": "PTS", "avgRebounds": "REB", "avgAssists": "AST"}
NHL_SEASON = {"goals": "GOALS", "assists": "AST", "points": "PTS", "shotsTotal": "SOG", "saves": "SAVES",
              "blockedShots": "BLOCKS"}


def espn_get(path: str, timeout: float = 12):
    req = urllib.request.Request(f"{ESPN}/{path}", headers={"User-Agent": "sage-slip/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
# Short forms the two feeds disagree on ("LA Clippers" vs "Los Angeles Clippers").
_TEAM_WORDS = {"la": "los angeles", "ny": "new york", "st": "saint", "utd": "united"}


def _norm(s: str) -> str:
    """Lower-case, accents and punctuation dropped, name suffixes (Jr, III) removed as
    whole words."""
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    s = s.lower().replace(".", "").replace("'", "").replace("-", " ")
    return " ".join(w for w in s.split() if w not in _SUFFIXES)


def _tokens(name: str) -> set:
    words = " ".join(_TEAM_WORDS.get(w, w) for w in _norm(name).split()).split()
    return {t for t in words if t not in ("fc", "cf", "sc", "afc", "club", "de", "the")}


def _same_team(a: str, b: str) -> bool:
    if _norm(a) == _norm(b):
        return True
    ta, tb = _tokens(a), _tokens(b)
    if not (ta and tb):
        return False
    if ta <= tb or tb <= ta:
        return True
    # Two shared words are enough only with the same last word (the nickname), so
    # "Los Angeles Clippers" never matches "Los Angeles Lakers".
    la, lb = _norm(a).split(), _norm(b).split()
    return len(ta & tb) >= 2 and la[-1] == lb[-1]


def _num(x):
    """A box-score number: "12", "1,234", "12/20" and "2-5" (made-attempted) give the first."""
    t = str(x).replace(",", "").strip()
    try:
        return float(t)
    except (TypeError, ValueError):
        pass
    for sep in ("/", "-"):
        head = t.split(sep)[0] if sep in t[1:] else None
        if head:
            try:
                return float(head)
            except ValueError:
                return None
    return None


def _remaining_frac(sport: str, st: dict) -> float | None:
    n, per = REG.get(sport, (None, None))
    if not n:
        return None
    t = st.get("type", {})
    if t.get("state") != "in":
        return None
    period = int(st.get("period") or 0)
    if sport == "soccer":
        if "HALFTIME" in (t.get("name") or ""):
            return 0.5
        elapsed = float(st.get("clock") or 0)  # soccer clock = seconds elapsed
        return max(0.002, (n * per - elapsed) / (n * per))
    if period > n:  # overtime
        return 0.002
    clock = float(st.get("clock") or 0)  # seconds left in the period
    return max(0.002, ((n - period) * per + clock) / (n * per))


def espn_box(sport: str, path: str, event_id: str) -> dict:
    """{normalized player: {"name", "id", "team", "stats": {STAT: value}, "out": bool}}"""
    d = espn_get(f"site/v2/sports/{path}/summary?event={event_id}")
    out = {}
    for t in d.get("boxscore", {}).get("players", []):
        team = t["team"]["displayName"]
        for cat in t.get("statistics", []):
            labels = cat.get("labels") or []
            cmap = (NFL_BOX.get(cat.get("name"), {}) if sport in ("nfl", "ncaaf")
                    else NHL_BOX.get(cat.get("name"), {}) if sport == "nhl" else BB_BOX)
            for a in cat.get("athletes", []):
                ath = a.get("athlete", {})
                p = out.setdefault(_norm(ath.get("displayName")), {"name": ath.get("displayName"), "id": ath.get("id"),
                                                                    "team": team, "stats": {}, "out": False})
                if a.get("didNotPlay") or a.get("ejected"):
                    p["out"] = True
                stats = a.get("stats") or []
                for lab, stat in cmap.items():
                    if lab in labels and labels.index(lab) < len(stats):
                        v = _num(stats[labels.index(lab)])
                        if v is not None:
                            p["stats"][stat] = v
                if sport in FOUL_OUT and "PF" in labels and labels.index("PF") < len(stats):
                    if (_num(stats[labels.index("PF")]) or 0) >= FOUL_OUT[sport]:
                        p["out"] = True
                if sport == "nhl" and "GOALS" in p["stats"] and "AST" in p["stats"]:
                    p["stats"]["PTS"] = p["stats"]["GOALS"] + p["stats"]["AST"]
    return out


def espn_baseline(sport: str, path: str, athlete_id: str) -> dict:
    """Full-game per-game averages {STAT: value} from the player's ESPN season stats."""
    if sport in ("nfl", "ncaaf"):
        # football: average over the games he actually played this season (game log)
        d = espn_get(f"common/v3/sports/{path}/athletes/{athlete_id}/gamelog", timeout=8)
        names = d.get("names") or []
        sts = d.get("seasonTypes") or []
        st0 = next((s for s in sts if "Regular" in (s.get("displayName") or "")), sts[0] if sts else {})
        rows = [e.get("stats") or [] for c in st0.get("categories", []) for e in c.get("events", [])]
        out = {}
        if len(rows) >= 2:
            for nm, stat in NFL_SEASON.items():
                if nm in names:
                    vals = [_num(r[names.index(nm)]) for r in rows if names.index(nm) < len(r)]
                    vals = [v for v in vals if v is not None]
                    if vals:
                        out[stat] = round(sum(vals) / len(vals), 2)
        return out
    d = espn_get(f"common/v3/sports/{path}/athletes/{athlete_id}/overview", timeout=8)
    st = d.get("statistics") or {}
    names, splits = st.get("names") or [], st.get("splits") or []
    by = {s.get("displayName"): s.get("stats") or [] for s in splits}
    out = {}
    if sport in ("nba", "wnba"):
        rs, ps = by.get("Regular Season"), by.get("Postseason")
        gi = names.index("gamesPlayed") if "gamesPlayed" in names else None
        for nm, stat in BB_SEASON.items():
            if nm not in names:
                continue
            i, tot, w = names.index(nm), 0.0, 0.0
            for row in (rs, ps):
                if row and gi is not None and i < len(row):
                    gp, v = _num(row[gi]) or 0, _num(row[i])
                    if v is not None and gp:
                        tot, w = tot + v * gp, w + gp
            if w:
                out[stat] = round(tot / w, 2)
    elif sport == "nhl":  # per game from season totals and games played
        rs = by.get("Regular Season")
        gi = names.index("gamesPlayed") if "gamesPlayed" in names else None
        gp = (_num(rs[gi]) if rs and gi is not None and gi < len(rs) else None) or 0
        if rs and gp:
            for nm, stat in NHL_SEASON.items():
                if nm in names and names.index(nm) < len(rs):
                    v = _num(rs[names.index(nm)])
                    if v is not None:
                        out[stat] = round(v / gp, 2)
    return out


def espn_enrich(slates: dict, notes: list) -> None:
    """Add the game clock, possession, red cards, score and live player stats from ESPN."""
    from concurrent.futures import ThreadPoolExecutor
    boards = {}
    for sport, games in slates.items():
        for g in games:
            if not g.get("in_progress"):
                continue
            path = ESPN_PATH.get(sport) or (f"soccer/{ESPN_SOCCER[g['sport_key']]}" if g["sport_key"] in ESPN_SOCCER else None)
            if path:
                boards.setdefault(path, []).append((sport, g))
    if not boards:
        return

    def fetch_board(path):
        q = "?groups=80&limit=300" if path.endswith("college-football") else ""
        return path, espn_get(f"site/v2/sports/{path}/scoreboard{q}")

    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(lambda p: _safe(fetch_board, p), boards))
    jobs = []
    for res in results:
        if isinstance(res, Exception):
            notes.append(f"ESPN scoreboard failed: {str(res)[:120]}")
            continue
        path, board = res
        for sport, g in boards[path]:
            ev = None
            for e in board.get("events", []):
                comp = e["competitions"][0]
                side = {c["homeAway"]: c for c in comp["competitors"]}
                if "home" in side and _same_team(side["home"]["team"]["displayName"], g["home"]) \
                        and _same_team(side["away"]["team"]["displayName"], g["away"]):
                    ev = e
                    break
            if not ev:
                notes.append(f"ESPN: no match for {g['matchup']}")
                continue
            comp = ev["competitions"][0]
            st = comp.get("status") or ev.get("status") or {}
            ids = {c["team"]["id"]: (g["home"] if c["homeAway"] == "home" else g["away"]) for c in comp["competitors"]}
            live = g.setdefault("live", {"odds_age_s": g.get("odds_age_s"), "score": None})
            live["espn_id"] = ev["id"]
            live["period"] = st.get("period")
            live["clock"] = st.get("type", {}).get("shortDetail") or st.get("displayClock")
            live["state"] = st.get("type", {}).get("state")    # "post" = over (engine skips it)
            if st.get("type", {}).get("completed"):
                live["completed"] = True
            rf = _remaining_frac(sport, st)
            if rf is not None:
                live["remaining_frac"] = round(rf, 4)
            live["score"] = {ids[c["team"]["id"]]: _num(c.get("score")) or 0.0 for c in comp["competitors"]}
            poss = (comp.get("situation") or {}).get("possession")
            if poss in ids:
                live["possession"] = ids[poss]
            if sport == "soccer":
                reds = {g["home"]: 0, g["away"]: 0}
                for dt in comp.get("details") or []:
                    if dt.get("redCard") and dt.get("team", {}).get("id") in ids:
                        reds[ids[dt["team"]["id"]]] += 1
                live["red_cards"] = reds
            live["state_source"] = "espn"
            if g.get("props"):
                jobs.append((sport, path, g))

    if not jobs:
        return
    with ThreadPoolExecutor(8) as ex:
        boxes = list(ex.map(lambda j: _safe(espn_box, j[0], j[1], j[2]["live"]["espn_id"]), jobs))
    base_jobs = {}
    for (sport, path, g), box in zip(jobs, boxes):
        if isinstance(box, Exception):
            notes.append(f"ESPN box score for {g['matchup']} failed: {str(box)[:120]}")
            continue
        for pr in g["props"]:
            p = box.get(_norm(pr["player"]))
            if not p:
                continue
            pr["team"] = g["home"] if _same_team(p["team"], g["home"]) else g["away"]
            # A player in the box score with no entry for a stat we read has 0 so far; a
            # stat this box score isn't read for stays unknown (no live view).
            pr["current"] = p["stats"].get(pr["stat"], 0.0 if pr["stat"] in BOX_STATS.get(sport, ()) else None)
            if p["out"]:
                pr["status"] = "out"
            if p.get("id"):
                base_jobs.setdefault((sport, path, p["id"]), []).append(pr)
    keys = list(base_jobs)
    with ThreadPoolExecutor(8) as ex:
        bases = list(ex.map(lambda k: _safe(espn_baseline, *k), keys))
    n_base = 0
    for k, b in zip(keys, bases):
        if isinstance(b, Exception):
            continue
        for pr in base_jobs[k]:
            if pr["stat"] in b and pr.get("baseline") is None:
                pr["baseline"], pr["baseline_src"] = b[pr["stat"]], "espn"
                n_base += 1
    n_cur = sum(1 for _, _, g in jobs for pr in g["props"] if pr.get("current") is not None)
    notes.append(f"ESPN: player stats for {n_cur} lines, baselines for {n_base}")


def _same_player(a: str, b: str) -> bool:
    """Tennis names across feeds: same surname and same first initial (accents ignored)."""

    def parts(x):
        x = unicodedata.normalize("NFKD", x or "").encode("ascii", "ignore").decode()
        return _norm(x).split()
    pa, pb = parts(a), parts(b)
    if not pa or not pb:
        return False
    if pa == pb:
        return True
    return pa[-1] == pb[-1] and pa[0][0] == pb[0][0]


def espn_tennis(tennis: list, notes: list) -> None:
    """Live set and game score, server and match format for tennis matches in progress, from
    ESPN's free ATP/WTA scoreboards. Fills each match's "live": {sets: [[home, away], ...] per
    set (the last one is the set in play), sets_won {home, away}, games {home, away} in the
    current set, server "home"/"away" (None when ESPN doesn't show it), best_of, score_text,
    detail, state_source "espn"}. Point scores aren't published, so the model starts each
    game at 0-0 (the unbiased estimate). Matches ESPN shows as finished get "finished": true."""
    live = [m for m in tennis if m.get("in_progress")]
    if not live:
        return
    comps = []
    for tour in ("atp", "wta"):
        try:
            board = espn_get(f"site/v2/sports/tennis/{tour}/scoreboard")
        except Exception as e:  # noqa: BLE001
            notes.append(f"ESPN tennis {tour} failed: {str(e)[:80]}")
            continue
        for ev in board.get("events", []):
            for g in ev.get("groupings") or [{"competitions": ev.get("competitions", [])}]:
                for c in g.get("competitions", []):
                    if c.get("status", {}).get("type", {}).get("state") in ("in", "post"):
                        comps.append(c)
    filled = 0
    for m in live:
        for c in comps:
            cs = c.get("competitors", [])
            if len(cs) != 2:
                continue
            names = [x.get("athlete", {}).get("displayName", "") for x in cs]
            if _same_player(names[0], m["home"]) and _same_player(names[1], m["away"]):
                h, w = cs[0], cs[1]
            elif _same_player(names[1], m["home"]) and _same_player(names[0], m["away"]):
                h, w = cs[1], cs[0]
            else:
                continue
            st = c["status"]["type"]
            if st.get("state") == "post" or st.get("completed"):
                m["finished"] = True
                m["live"] = {"state": "final", "detail": st.get("detail"), "state_source": "espn"}
                break
            hl, wl = h.get("linescores", []), w.get("linescores", [])
            sets, won, cur = [], {"home": 0, "away": 0}, {"home": 0, "away": 0}
            for i in range(max(len(hl), len(wl))):
                a_ = hl[i] if i < len(hl) else {}
                b_ = wl[i] if i < len(wl) else {}
                ga, gb = int(a_.get("value") or 0), int(b_.get("value") or 0)
                sets.append([ga, gb])
                done = "winner" in a_ or "winner" in b_
                if done:
                    if a_.get("winner") or (not b_.get("winner") and ga > gb):
                        won["home"] += 1
                    else:
                        won["away"] += 1
                else:
                    cur = {"home": ga, "away": gb}
            # every set finished but the match isn't: a new set has just begun at 0-0
            if sets and all(("winner" in (hl[i] if i < len(hl) else {})) for i in range(len(sets))):
                sets.append([0, 0])
                cur = {"home": 0, "away": 0}
            server = "home" if h.get("possession") else "away" if w.get("possession") else None
            best_of = int(c.get("format", {}).get("regulation", {}).get("periods") or 3)
            m["live"] = {"sets": sets, "sets_won": won, "games": cur, "server": server,
                         "best_of": best_of if best_of in (3, 5) else 3,
                         "score_text": " ".join(f"{x}-{y}" for x, y in sets) or "0-0",
                         "detail": st.get("detail"), "odds_age_s": m.get("odds_age_s"),
                         "espn_id": c.get("id"), "state_source": "espn"}
            filled += 1
            break
    notes.append(f"ESPN tennis: live score for {filled} of {len(live)} matches")


def _safe_tennis(tennis: list, notes: list) -> None:
    try:
        espn_tennis(tennis, notes)
    except Exception as e:  # noqa: BLE001
        notes.append(f"ESPN tennis failed: {str(e)[:120]}")


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001 - ESPN is best-effort; never break the feed
        return e


def odds_url(key: str, sport_key: str, live: bool) -> str:
    """The exact /odds URL a scan can fetch another way when the shell is blocked."""
    now = datetime.now(timezone.utc)
    frm = now - timedelta(hours=4.5)
    to = now if live else now + timedelta(hours=24)
    q = dict(apiKey=key, bookmakers=LINE_BOOKS, markets="h2h,spreads,totals", oddsFormat="american",
             commenceTimeFrom=iso(frm), commenceTimeTo=iso(to))
    return f"{API}/sports/{sport_key}/odds?{urllib.parse.urlencode(q)}"


def parse_saved(a) -> None:
    now = datetime.now(timezone.utc)
    slates, tennis = {}, []
    for item in a.parse:
        k, path = item.split("=", 1)
        with open(path) as fh:
            evs = json.load(fh)
        for ev in evs:
            if a.mode == "live" and ev["commence_time"] > iso(now):
                continue
            if k.startswith("tennis_"):
                continue
            sport = SPORTS.get(k)
            if not sport:
                continue
            g = build_game(ev, sport, now)
            g["sport_key"] = k
            if g["in_progress"]:
                g["live"] = {"odds_age_s": g.get("odds_age_s"), "score": None}
            slates.setdefault(sport, []).append(g)
    out = {"slates": [{"sport": s, "games": gs} for s, gs in slates.items()], "tennis": tennis,
           "feed": {"credits_used": None, "credits_remaining": None, "fetched_at": iso(now),
                    "mode": a.mode, "notes": ["built from saved responses"]}}
    with open(a.out or "feed.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"feed (parsed): {sum(len(s['games']) for s in out['slates'])} games", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True)
    ap.add_argument("--mode", choices=["pregame", "live"], default="pregame")
    ap.add_argument("--focus", default="", help='game ids to price props for first, separated by ";" '
                    '(e.g. the games of open alerts on the late pass)')
    ap.add_argument("--hours", type=float, default=None, help="pregame window (hours ahead; default 24, or 3 with --policy late)")
    ap.add_argument("--sports", help="comma list of engine sports to limit to (nba,wnba,nfl,ncaaf,soccer,tennis)")
    ap.add_argument("--props", default="", help="engine sports to fetch player props for, e.g. nba,nfl")
    ap.add_argument("--props-games", type=int, default=3, help="max games per sport to fetch props for (soonest first)")
    ap.add_argument("--extra-props-games", type=int, default=None,
                    help="max games per sport to also fetch the extra stats for (field goals made, free throws, "
                         "combos, kickers...: EXTRA_PROP_MARKETS), from what is left of the run's cap after the "
                         "core props; default 6 on a paid plan, 0 on the free plan")
    ap.add_argument("--alt-games", type=int, default=None,
                    help="max games per sport to fetch DraftKings' alternate lines for (ALT_MARKETS), from what is "
                         "left after the extra stats; default 4 on a paid plan, 0 on the free plan")
    ap.add_argument("--live-props", type=int, default=0,
                    help="live mode: fetch DraftKings in-game player props for up to N games in progress "
                         "(3 credits per game); the scan must add each player's current stat as 'current'")
    ap.add_argument("--max-credits", type=int, default=40)
    ap.add_argument("--reserve", type=int, default=25)
    ap.add_argument("--key2", help="backup key, used only once --key is out of credits for this kind of run")
    ap.add_argument("--key3", help="second backup key, used only once --key and --key2 are both out")
    ap.add_argument("--credits", action="store_true", help="print remaining credits and exit (free)")
    ap.add_argument("--print-urls", nargs="+", metavar="SPORT_KEY",
                    help="print the /odds URLs for these feed sport keys (for fetching another way)")
    ap.add_argument("--policy", choices=["live", "button", "hourly", "daily", "late", "news"],
                    help="spending policy for the scans: live = Scan live tap (max 20 credits); "
                         "button = Scan now tap (max 40, only while more than 150 remain); "
                         "hourly = automatic scan (max 30, only while more than 1000 remain, i.e. a paid plan); "
                         "daily = the once-a-day automatic scan (max 12, while more than 200 remain)")
    ap.add_argument("--no-espn", action="store_true",
                    help="live mode: skip the free ESPN game clock / box score lookup")
    ap.add_argument("--espn-only", metavar="FEED_JSON",
                    help="re-run only the ESPN lookup on a saved feed.json (no credits); writes --out")
    ap.add_argument("--out")
    ap.add_argument("--parse", nargs="+", metavar="SPORT_KEY=FILE",
                    help="build the feed from saved /odds responses instead of calling the API "
                         "(fallback when the shell can't reach the API: fetch the URL another way, "
                         "save the JSON, pass e.g. americanfootball_nfl=nfl.json)")
    a = ap.parse_args(argv)
    if a.espn_only:
        with open(a.espn_only) as fh:
            feed = json.load(fh)
        slates = {s["sport"]: s["games"] for s in feed["slates"]}
        notes = []
        espn_enrich(slates, notes)
        if feed.get("tennis"):
            _safe_tennis(feed["tennis"], notes)
        feed["feed"]["notes"] = (feed["feed"].get("notes") or []) + notes
        with open(a.out or a.espn_only, "w") as fh:
            json.dump(feed, fh, indent=1)
        print("espn: " + "; ".join(notes), file=sys.stderr)
        return
    if a.parse:
        return parse_saved(a)
    if a.print_urls:
        for k in a.print_urls:
            print(odds_url(a.key, k, a.mode == "live"))
        return

    now = datetime.now(timezone.utc)
    budget = Budget(a.max_credits, a.reserve, a.mode == "live")
    sports = get("/sports", a.key, budget)  # free; also reads remaining credits from headers
    # Backup key: only when the main key is out for this kind of run (fewer than 25 credits,
    # or at/below the floor this run's policy keeps in reserve).
    floor0 = 25
    if a.policy and a.policy != "live":
        floor0 = max(25, {"button": 30, "hourly": 60, "daily": 60, "news": 0}.get(a.policy, 25) + 1)
    # Backup keys in order: each is tried only when every key before it is out for this run.
    for i, bk in enumerate([k for k in (a.key2, a.key3) if k], start=2):
        if budget.remaining is None or budget.remaining >= floor0:
            break
        prev_left = budget.remaining
        try:
            sports = get("/sports", bk, budget)
            a.key = bk
            budget.notes.append(f"key {i - 1} out of credits ({prev_left} left); using backup key {i}")
        except Exception as e:  # noqa: BLE001
            budget.remaining = prev_left
            budget.notes.append(f"backup key {i} failed: {str(e)[:80]}")
    if a.credits:
        print(json.dumps({"credits_remaining": budget.remaining}))
        return
    # Spending policy: keeps the free plan's 500 credits for the taps that matter most and
    # turns on automatic (hourly) use by itself on a paid plan.
    # daily = the automatic morning scan: a small cap so the free plan's 500 credits
    # still leave most of the month's budget for taps (12 x 30 days = 360 at most).
    POLICY = {"live": (20, 0), "button": (30, 30), "hourly": (30, 60), "daily": (30, 60),
              "late": (15, 40), "news": (8, 60)}   # news: one affected game's props (Oct 30 review)  # "hourly" = the automatic scan, now once a day; "news" needs a paid plan
    # Oct 30, 2026: live betting is off, so its share goes to the daily scan's player props
    # (props for more games are where pick'em edges come from). 3 keys x 500 a month is about
    # 50 a day: the main scan takes up to 30, each late pre-game pass ("late") 15, injury-news
    # scans 8, Scan now taps 30.
    # Free plan: 500 a month is about 16 a day. The daily scan gets 18 and keeps running down to
    # 60 credits (left for Scan now taps and Scan live); taps get 25 each down to 30.
    # Paid plan (more than 2,500 credits left, e.g. The Odds API 20K at ~$30/month): every
    # scan pulls player props for many more games, and the injury-report ("news") scans
    # run. Budget per month at 20K: daily 250 x 30 + news 2 x 120 x 30 + taps ~ 17,000.
    PAID = {"live": (40, 0), "button": (250, 600), "hourly": (250, 600), "daily": (250, 600), "late": (150, 600),
            "news": (120, 2500)}
    paid = (budget.remaining or 0) > 2500
    if paid:
        POLICY = PAID
        if a.props_games == 3 and a.policy and a.policy != "live":
            a.props_games = 10      # props for the 10 soonest games per sport instead of 3
        if a.extra_props_games is None and a.policy != "live":
            a.extra_props_games = 6     # the extra stats for the 6 soonest games per sport, from what is left
        if a.alt_games is None and a.policy != "live":
            a.alt_games = 4             # DraftKings' alternate lines for the 4 soonest games per sport
    elif a.props_games == 3 and a.policy and a.policy != "live":
        a.props_games = 6           # free plan: up to 6 games per sport, as far as the budget goes
    if a.hours is None:             # the late pre-game pass: games starting in the next 3 hours
        a.hours = 3.0 if a.policy == "late" else 24.0
    if a.policy:
        cap, floor_ = POLICY[a.policy]
        budget.max = min(budget.max, cap) if a.max_credits != 40 else cap
        if a.policy == "live":
            budget.live = True
        if (budget.remaining or 0) <= floor_:
            out = {"slates": [], "tennis": [], "feed": {"credits_used": 0, "credits_remaining": budget.remaining,
                   "fetched_at": iso(now), "mode": a.mode, "skipped": True,
                   "notes": [f"{a.policy} scans use the feed only while more than {floor_} credits remain"]}}
            if a.out:
                with open(a.out, "w") as fh:
                    json.dump(out, fh)
            print(f"feed skipped: {budget.remaining} credits left; {a.policy} scans need more than {floor_}",
                  file=sys.stderr)
            return
    active = {s["key"] for s in sports if s.get("active")}
    want = set(a.sports.split(",")) if a.sports else None
    keys = [k for k in SPORTS if k in active and (not want or SPORTS[k] in want)
            and (k not in OFF_SPORTS or (want and SPORTS[k] in want))]
    # Player picks are where the edges are, so on a tight budget the sports with props come
    # first and each sport's props are pulled right after its lines (before the next sport's
    # lines), instead of spending the whole run on game lines across every league.
    # The order follows the day: college football leads Saturdays, the NFL leads Sundays, Mondays
    # and Thursdays, the NBA the other days; the rest follow, soccer's biggest leagues first.
    wd = datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=-7))).weekday()  # 0 = Monday, Pacific
    PRIORITY = {5: ["americanfootball_ncaaf", "americanfootball_nfl", "basketball_nba"],
                6: ["americanfootball_nfl", "basketball_nba", "americanfootball_ncaaf"],
                0: ["americanfootball_nfl", "basketball_nba", "americanfootball_ncaaf"],
                3: ["americanfootball_nfl", "basketball_nba", "americanfootball_ncaaf"]}.get(
        wd, ["basketball_nba", "americanfootball_nfl", "americanfootball_ncaaf"])
    PRIORITY += ["basketball_ncaab", "basketball_wnba", "soccer_epl", "soccer_uefa_champs_league"]
    keys.sort(key=lambda k: PRIORITY.index(k) if k in PRIORITY else len(PRIORITY))
    tennis_keys = [s["key"] for s in sports if s.get("active") and s["key"].startswith("tennis_")
                   and (not want or "tennis" in want)]
    # Dec 5, 2026: college player props off (DraftKings-only prices; the engine skips them too).
    props_for = set(filter(None, a.props.split(","))) - OFF_PROP_SPORTS
    MAX_LIVE_TENNIS = 4  # tournaments per Scan live tap (1 credit each: h2h only; scores come from ESPN)

    if a.mode == "live":
        frm, to = now - timedelta(hours=4.5), now
    else:
        frm, to = now - timedelta(hours=4.5), now + timedelta(hours=a.hours)
    slates, tennis = {}, []
    n_live_tennis = 0
    def pull_lines(k):
        nonlocal n_live_tennis
        # One league's failed request (timeout, 5xx, bad JSON) skips that league only.
        try:
            evs = get(f"/sports/{k}/events", a.key, None, commenceTimeFrom=iso(frm), commenceTimeTo=iso(to))  # free
        except Exception as e:  # noqa: BLE001
            budget.notes.append(f"{k} events failed: {str(e)[:120]}")
            return
        if a.mode == "live":
            evs = [e for e in evs if e["commence_time"] <= iso(now)]
        if not evs:
            return
        is_tennis = k.startswith("tennis_")
        if is_tennis and a.mode == "live":
            if n_live_tennis >= MAX_LIVE_TENNIS:
                budget.notes.append(f"skipped {k}: more than {MAX_LIVE_TENNIS} tennis events in progress")
                return
            n_live_tennis += 1
        markets = "h2h" if is_tennis else "h2h,spreads,totals"
        cost = len(markets.split(","))
        if not budget.allow(cost, f"{k} lines"):
            return
        try:
            odds = get(f"/sports/{k}/odds", a.key, budget, bookmakers=LINE_BOOKS, markets=markets,
                       oddsFormat="american", commenceTimeFrom=iso(frm), commenceTimeTo=iso(to))
        except Exception as e:  # noqa: BLE001
            budget.notes.append(f"{k} lines failed: {str(e)[:120]}")
            return
        ids = {e["id"] for e in evs}
        odds = [e for e in odds if e["id"] in ids]
        scores = {}
        if not (is_tennis and a.mode == "live") and any(e["commence_time"] <= iso(now) for e in odds) \
                and budget.allow(1, f"{k} scores"):
            try:
                score_rows = get(f"/sports/{k}/scores", a.key, budget)
            except Exception as e:  # noqa: BLE001
                budget.notes.append(f"{k} scores failed: {str(e)[:120]}")
                score_rows = []
            for s in score_rows:
                if s.get("scores") and not s.get("completed"):
                    scores[s["id"]] = {x["name"]: _num(x.get("score")) or 0.0 for x in s["scores"]}
                elif s.get("completed"):
                    scores[s["id"]] = "final"
        for ev in odds:
            if scores.get(ev["id"]) == "final":
                continue
            if is_tennis:
                bm = book_markets(ev)
                dk = bm.get("draftkings", {}).get("h2h")
                ml = _ml(dk[0], ev["home_team"], ev["away_team"]) if dk else None
                others = [_ml(bm[b]["h2h"][0], ev["home_team"], ev["away_team"]) for b in SHARP_ORDER if "h2h" in bm.get(b, {})]
                others = [x for x in others if x]
                tennis.append({"event_id": ev["id"], "tournament": ev.get("sport_title"), "sport_key": k,
                               "tour": "WTA" if "_wta" in k else "ATP",
                               "matchup": f"{ev['home_team']} vs {ev['away_team']}",
                               "home": ev["home_team"], "away": ev["away_team"], "start": ev["commence_time"],
                               "in_progress": ev["commence_time"] <= iso(now),
                               "ml": ml, "verified": ml is not None,
                               "consensus_ml": others[0] if others else None,
                               "odds_age_s": round(age_s(dk[1], now) or 0) if dk else None})
                continue
            sport = SPORTS[k]
            g = build_game(ev, sport, now)
            g["sport_key"] = k
            sc = scores.get(ev["id"])
            if g["in_progress"]:
                g["live"] = {"odds_age_s": g.get("odds_age_s"),
                             "score": sc if isinstance(sc, dict) else None}
            slates.setdefault(sport, []).append(g)
        if not is_tennis and a.mode != "live":
            fetch_props(SPORTS[k], slates, props_for, a, budget, limit=1)   # one game per sport first


    # Oct 30, 2026 review: credits go to player props first. Sports with props get their
    # lines and props (soonest games first, a game per sport per round) before any league
    # whose game lines never produce a pick on their own (soccer, tennis); those come last,
    # capped, with whatever budget is left.
    MAX_SOCCER_LEAGUES, MAX_TENNIS_EVENTS = 2, 2
    primary = [k for k in keys if SPORTS[k] in props_for and SPORTS[k] != "soccer"]
    secondary = [k for k in keys if k not in primary]
    for k in primary:
        pull_lines(k)
    if a.mode != "live":
        order = []
        for k in primary:
            if SPORTS[k] not in order:
                order.append(SPORTS[k])
        for n in range(2, a.props_games + 1):
            for sport in order:
                fetch_props(sport, slates, props_for, a, budget, limit=n)
    soccer_done = 0
    for k in secondary:
        if SPORTS[k] == "soccer" and a.mode != "live":
            if soccer_done >= MAX_SOCCER_LEAGUES:
                budget.notes.append(f"skipped {k}: soccer capped at {MAX_SOCCER_LEAGUES} leagues per scan")
                continue
            soccer_done += 1
        pull_lines(k)
    # Soccer props past the first game (soccer is a secondary league, so its lines come last).
    if a.mode != "live" and "soccer" in props_for:
        for n in range(2, a.props_games + 1):
            fetch_props("soccer", slates, props_for, a, budget, limit=n)
    for k in (tennis_keys if a.mode == "live" else tennis_keys[:MAX_TENNIS_EVENTS]):
        pull_lines(k)
    # The extra stats come last: only with what the core props and the lines left of the cap.
    if a.mode != "live" and a.extra_props_games:
        for sport in sorted({SPORTS[k] for k in keys}, key=lambda sp: min(keys.index(k) for k in keys if SPORTS[k] == sp)):
            fetch_extra_props(sport, slates, props_for, a, budget)
    # DraftKings' alternate lines come after that, with what is still left.
    if a.mode != "live" and getattr(a, "alt_games", 0):
        for sport in sorted({SPORTS[k] for k in keys}, key=lambda sp: min(keys.index(k) for k in keys if SPORTS[k] == sp)):
            fetch_alt_props(sport, slates, props_for, a, budget)

    # Live player props (DraftKings in-game), for games in progress, within the budget.
    if a.mode == "live" and a.live_props:
        live_games = sorted((g for s in slates.values() for g in s if g["in_progress"]),
                            key=lambda g: g["start"], reverse=True)  # most recently started first
        for g in live_games[: a.live_props]:
            sport = next(sp for sp, gs in slates.items() if g in gs)
            mk = LIVE_PROP_MARKETS.get(sport)
            if not mk or not budget.allow(len(mk), f"live props for {g['matchup']}"):
                continue
            try:
                ev = get(f"/sports/{g['sport_key']}/events/{g['event_id']}/odds", a.key, budget,
                         bookmakers=PROP_BOOKS, markets=",".join(mk), oddsFormat="american")
            except Exception as e:
                budget.notes.append(f"live props for {g['matchup']} failed: {e}")
                continue
            g["props"] = [dict(r, current=None) for r in build_props(ev, sport, now, markets=mk)]


    # Game clock, possession, red cards and live player stats from ESPN (free).
    if a.mode == "live" and not a.no_espn:
        try:
            espn_enrich(slates, budget.notes)
        except Exception as e:  # noqa: BLE001
            budget.notes.append(f"ESPN enrichment failed: {str(e)[:120]}")
        if tennis:
            _safe_tennis(tennis, budget.notes)

    out = {"slates": [{"sport": s, "games": gs} for s, gs in slates.items()], "tennis": tennis,
           "feed": {"credits_used": budget.used, "credits_remaining": budget.remaining,
                    "fetched_at": iso(now), "mode": a.mode, "notes": budget.notes,
                    "extra_props_games": sum(1 for gs in slates.values() for g in gs if g.get("props_extra")),
                    "alt_games": sum(1 for gs in slates.values() for g in gs if g.get("props_alt"))}}
    txt = json.dumps(out, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt)
    n_games = sum(len(s["games"]) for s in out["slates"])
    n_props = sum(len(g.get("props", [])) for s in out["slates"] for g in s["games"])
    print(f"feed: {n_games} games, {len(tennis)} tennis matches, {n_props} player lines; "
          f"credits used {budget.used}, remaining {budget.remaining}" + (f"; {'; '.join(budget.notes)}" if budget.notes else ""),
          file=sys.stderr)
    if not a.out:
        print(txt)


if __name__ == "__main__":
    main()
