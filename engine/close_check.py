#!/usr/bin/env python3
"""close_check.py - re-price only the games of open picks shortly before they start, so each
pick gets a real closing price (closing-line value), for as few odds credits as possible.

Why (Nov 3, 2026): most picks are posted by the last scan before their game, so no later
price existed and every pick's "close" was the price it was alerted at ("no_gap"): closing-line
value could not be measured. This check runs a few times around game time. For each open pick
whose game starts soon, it fetches ONLY the markets that pick's legs need (one credit per market
per game: a player's points line, a moneyline, a total), from the same books the scans use,
prices them with edge_engine.py (market only) and writes them to a small "overlay" snapshot
(cache doc "closing-lines-late") that clv.py merges into the closing snapshot leg by leg.

    python3 close_check.py --alerts recent_alerts.json [--overlay closing-lines-late.json] \
        --key K [--key2 K2 --key3 K3] --out overlay.json [--window-min 45] [--max-credits 12] [--dry-run]

recent_alerts.json: a JSON list of the alert docs created in the last 36 hours (stored data plus
"id"; a folder of saved docs also works). --overlay: the current "closing-lines-late" doc's data
(optional). Writes --out only when something was re-priced, and prints one line saying what it
did. With no open pick whose game starts soon it touches nothing and spends nothing.

A leg is re-priced when:
  * its pick has no result, no "clv" yet, model "core" (or none), was created on or after
    2026-10-30, within the last 36 hours, and at least 10 minutes ago (sooner can't measure anything);
  * its game starts between 3 and --window-min minutes from now (game times come from The Odds
    API's free events list);
  * the overlay doesn't already hold a price for it taken at least 10 minutes after the pick and
    within 90 minutes of the start.
Credits: one per distinct (game, market). Picks still open (not passed or stale) go first; the
run stops at --max-credits. The events lookup is free; --dry-run spends nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import odds_feed as of  # noqa: E402
import clv  # noqa: E402

SINCE = datetime(2026, 10, 30, tzinfo=timezone.utc)
MIN_GAP = timedelta(minutes=10)
# A close must be taken this near the start to stand: a price from 70 minutes out is replaced by
# the next check's (Nov 25, 2026 review: 46 of 62 closes were ~70 minutes early because the first
# check in the window blocked every later one).
MAX_LEAD = timedelta(minutes=35)
MIN_START = timedelta(minutes=3)
RECENT = timedelta(hours=36)

# Engine stat -> The Odds API market key, per sport (every stat the scans price).
STAT_MARKET = {
    "nba": {"PTS": "player_points", "REB": "player_rebounds", "AST": "player_assists",
            "PRA": "player_points_rebounds_assists", "3PM": "player_threes",
            "FGM": "player_field_goals", "FTM": "player_frees_made", "PR": "player_points_rebounds",
            "PA": "player_points_assists", "RA": "player_rebounds_assists", "STL": "player_steals",
            "BLK": "player_blocks", "STL_BLK": "player_blocks_steals", "TO": "player_turnovers"},
    "nfl": {"PASS_YDS": "player_pass_yds", "RUSH_YDS": "player_rush_yds", "REC": "player_receptions",
            "REC_YDS": "player_reception_yds", "PASS_TD": "player_pass_tds", "ANY_TD": "player_anytime_td",
            "FGM": "player_field_goals", "KICK_PTS": "player_kicking_points", "PAT": "player_pats",
            "RUSH_REC_YDS": "player_rush_reception_yds", "PASS_RUSH_YDS": "player_pass_rush_yds"},
    "nhl": {"SOG": "player_shots_on_goal", "PTS": "player_points", "SAVES": "player_total_saves",
            "AST": "player_assists", "GOALS": "player_goals", "BLOCKS": "player_blocked_shots"},
    "soccer": {"SHOTS": "player_shots", "SOT": "player_shots_on_target", "GOALS": "player_goal_scorer_anytime"},
}
STAT_MARKET["wnba"] = STAT_MARKET["nba"]
STAT_MARKET["ncaaf"] = STAT_MARKET["nfl"]
SPORT_KEYS: dict = {}
for _k, _s in of.SPORTS.items():
    SPORT_KEYS.setdefault(_s, []).append(_k)

DK_PROP = re.compile(r"^(?P<player>.+) (?P<stat>[A-Z0-9_]+) (?:Over|Under) [\d.]+$")
PICK = re.compile(r"^(?P<player>.+) (?:More|Less|Higher|Lower) [\d.]+ (?P<stat>[A-Z0-9_]+)\b")


def market_for(name: str, sport: str | None) -> str | None:
    """The Odds API market a leg's price comes from, from its engine label."""
    n = (name or "").strip()
    if n.startswith("LIVE "):
        return None
    if n.endswith(" ML") or n.endswith(" draw"):
        return "h2h"
    if re.match(r"^(Over|Under) [\d.]+$", n):
        return "totals"
    m = PICK.match(n) or DK_PROP.match(n)
    if m:
        return STAT_MARKET.get(sport or "", {}).get(m.group("stat"))
    if re.search(r" [+-][\d.]+$", n):
        return "spreads"
    return None


def legs_of(a: dict) -> list:
    return a.get("legs_detail") or [l if isinstance(l, dict) else {"name": l} for l in a.get("legs") or []]


def created_dt(a: dict) -> datetime | None:
    try:
        return datetime.fromtimestamp(float(a["created"]) / 1000, timezone.utc)
    except (KeyError, TypeError, ValueError):
        return None


def candidates(alerts: list, now: datetime) -> list:
    """Picks that could still get a measurable close: open, recent, old enough."""
    out = []
    for a in alerts:
        if not isinstance(a, dict) or a.get("result") or a.get("clv") is not None:
            continue
        if a.get("model") not in (None, "core"):
            continue
        cr = created_dt(a)
        if cr is None or cr < SINCE or now - cr < MIN_GAP or now - cr > RECENT:
            continue
        out.append(a)
    return out


def plan(alerts: list, events: dict, overlay: dict, now: datetime, window: timedelta) -> tuple:
    """Which (game, market) pairs to fetch. events: {game id: (sport, sport_key, event)} for games
    starting soon. Returns ({game: {"sport", "start", "markets": {mk: priority}}}, notes)."""
    ogames = (overlay or {}).get("games") or {}
    want: dict = {}
    notes = []
    for a in alerts:
        cr = created_dt(a)
        prio = 0 if a.get("status") in (None, "open") else 1
        pickem = a.get("platform") in ("Underdog", "PrizePicks") or a.get("kind") in ("underdog", "prizepicks")
        for l in legs_of(a):
            gid = str(l.get("game") or "")
            hit = events.get(gid)
            if not hit:
                continue
            sport, _, ev = hit
            st = clv.parse_time(ev.get("commence_time"))
            if st is None or not (now + MIN_START <= st <= now + window):
                continue
            mk = market_for(l.get("name"), sport)
            if not mk:
                notes.append(f"no market for {l.get('name')!r}")
                continue
            c = ((ogames.get(gid) or {}).get("picks" if pickem else "legs") or {}).get(l.get("name"))
            t = clv.parse_time((c or {}).get("t"))
            # Already re-priced by an earlier check after the pick and close to the start; or its
            # market was fetched then and this line wasn't posted any more (fetching again won't help).
            tf = clv.parse_time(((ogames.get(gid) or {}).get("fetched") or {}).get(mk))
            if any(x is not None and x >= cr + MIN_GAP and st - x <= MAX_LEAD for x in (t, tf)):
                continue
            g = want.setdefault(gid, {"sport": sport, "start": ev.get("commence_time"), "markets": {}})
            g["markets"][mk] = min(prio, g["markets"].get(mk, 9))
    return want, notes


# Scans only alert games starting in the next 24 hours, so 26 hours after the alert every game has
# started. (It was 30 hours while the check only saw 36 hours of alerts and stopped at 6:57 PM:
# picks posted in the afternoon whose games it never fetched were never given a closing value.)
FINALIZE_AFTER = timedelta(hours=26)


def leg_start(a: dict, l: dict, og: dict) -> datetime | None:
    """A leg's game start: the overlay's, else the one stored on the leg or on the alert."""
    g = str(l.get("game") or "")
    return (clv.parse_time((og.get(g) or {}).get("start")) or clv.parse_time(l.get("start"))
            or clv.parse_time((a.get("starts") or {}).get(g)))


def finalize(alerts: list, overlay: dict, now: datetime) -> list:
    """Closing-line value for picks whose games have all started, from the overlay's closing
    prices (Nov 4, 2026: the scans can no longer load the big closing snapshot, so the check that
    took the closes also attaches the value). A leg the overlay never re-priced closes at the
    price it was alerted at, so such a pick comes out "no_gap" (not measurable) rather than lost.
    Returns clv.attach updates: [{id, data}]."""
    og = (overlay or {}).get("games") or {}
    out = []
    for a in alerts:
        if not isinstance(a, dict) or a.get("clv") is not None or a.get("model") not in (None, "core"):
            continue
        cr = created_dt(a)
        legs = legs_of(a)
        if cr is None or cr < SINCE or not legs:
            continue
        gids = [str(l.get("game") or "") for l in legs]
        starts = [leg_start(a, l, og) for l in legs]
        ready = all(st is not None and st <= now for st in starts) or now - cr > FINALIZE_AFTER
        if not ready:
            continue
        if not any((og.get(g) or {}).get("legs") or (og.get(g) or {}).get("picks") for g in gids):
            # No closing price was ever taken for any of its games: say so plainly instead of
            # leaving the pick without a closing record at all.
            out.append({"id": a["id"], "data": {"clv": {"status": "no_close", "kpi": False, "mean": None,
                        "alert_ev": a.get("ev_market", a.get("ev")), "legs": len(legs),
                        "legs_with_close": 0, "legs_measured": 0, "leg_edge_mean": None}}})
            continue
        pickem = a.get("platform") in ("Underdog", "PrizePicks") or a.get("kind") in ("underdog", "prizepicks")
        stamp = cr.isoformat().replace("+00:00", "Z")
        games = {}
        for l, g in zip(legs, gids):
            src = og.get(g) or {}
            st = leg_start(a, l, og)
            e = games.setdefault(g, {"start": src.get("start") or (of.iso(st) if st else stamp), "sport": src.get("sport"),
                                     "legs": dict(src.get("legs") or {}), "picks": dict(src.get("picks") or {})})
            kind = "picks" if pickem else "legs"
            if l.get("name") not in e[kind]:
                # Never re-priced: its close is the alerted price (no information).
                e[kind][l.get("name")] = {"o": l.get("odds"), "pm": l.get("p_mkt"), "c": bool(l.get("checked", True)), "t": stamp}
        out += clv.attach([a], {"games": games}, now)
    return out


def load_alerts(path: str) -> list:
    if os.path.isdir(path):
        out = []
        for root, _, names in os.walk(path):
            for n in sorted(names):
                if n.endswith(".json"):
                    d = clv.load(os.path.join(root, n), None)
                    if isinstance(d, dict):
                        d = d.get("data") if isinstance(d.get("data"), dict) and "id" in d else d
                        out.append(dict(d, id=d.get("id") or n[:-5]))
        return out
    d = clv.load(path, [])
    if isinstance(d, dict):
        d = d.get("alerts") or list(d.values())
    # Accept rows as returned by the database tool ({"id", "data": {...}}) or flat docs.
    return [dict(x["data"], id=x.get("id")) if isinstance(x, dict) and isinstance(x.get("data"), dict) else x
            for x in d]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alerts", required=True)
    ap.add_argument("--overlay", help="the current closing-lines-late doc's data (optional)")
    ap.add_argument("--key")
    ap.add_argument("--key2")
    ap.add_argument("--key3")
    ap.add_argument("--out", default="overlay.json")
    ap.add_argument("--clv-out", default="clv_updates.json",
                    help="closing-line value for picks whose games have started (written when there are any)")
    ap.add_argument("--window-min", type=float, default=80,
                    help="re-price games starting within this many minutes (80 suits hourly runs; 45 for runs every 30 minutes)")
    ap.add_argument("--max-credits", type=int, default=12)
    ap.add_argument("--floor", type=int, default=30, help="leave at least this many credits on a key")
    ap.add_argument("--now")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    now = clv.now_arg(a.now)
    window = timedelta(minutes=a.window_min)
    alerts = load_alerts(a.alerts)
    overlay = clv.load(a.overlay, None) if a.overlay else None
    if isinstance(overlay, dict) and isinstance(overlay.get("data"), dict):
        overlay = overlay["data"]
    ups = finalize(alerts, overlay or {}, now)
    updates: dict = {u["id"]: dict(u["data"]) for u in ups}
    # When a pick was first seen marked stale (the scans don't time-stamp it): at or before now.
    n_stale = 0
    now_ms = int(now.timestamp() * 1000)
    for x in alerts:
        if isinstance(x, dict) and x.get("id") and x.get("status") == "stale" and x.get("stale_seen_at") is None \
                and not x.get("result"):  # already-graded picks stay blank: their stale time is unknown
            updates.setdefault(x["id"], {})["stale_seen_at"] = now_ms
            n_stale += 1
    n_times = 0

    def say(msg: str, code: int = 0) -> int:
        att = "; no pick updates to write"
        if updates:
            clv.dump([{"id": i, "data": d_} for i, d_ in updates.items()], a.clv_out)
            # One file per alert as well (its "update" data), so the writes can use file_path.
            d = os.path.splitext(a.clv_out)[0]
            os.makedirs(d, exist_ok=True)
            for i, d_ in updates.items():
                clv.dump(d_, os.path.join(d, f"{i}.json"))
            ok = sum(1 for u in ups if (u["data"].get("clv") or {}).get("kpi"))
            leg_ok = sum(1 for u in ups if (u["data"].get("clv") or {}).get("legs_measured"))
            att = (f"; closing-line value for {len(updates)} pick(s) ({len(ups)} with a closing record: {ok} fully measured, "
                   f"{leg_ok} with a measured leg; first seen stale {n_stale}; game times {n_times}): "
                   + ", ".join(updates) + f" in {d}/<id>.json")
        print(msg + att)
        return code

    cands = candidates(alerts, now)
    if not cands:
        return say("close check: nothing to re-price (no open pick from the last 36 hours); 0 credits")
    if not a.key:
        return say("close check: no key given", 2)
    budget = of.Budget(a.max_credits, a.floor, False)
    key = None
    for k in [x for x in (a.key, a.key2, a.key3) if x]:
        try:
            of.get("/sports", k, budget)          # free; reads the key's remaining credits
        except Exception as e:  # noqa: BLE001
            budget.notes.append(f"key check failed: {type(e).__name__}")
            continue
        if (budget.remaining or 0) > a.floor:
            key = k
            break
    if key is None:
        return say(f"close check: skipped re-pricing, every key is at or below {a.floor} credits")
    # Game times (free): the events of the picks' sports starting in the window.
    sports = set()
    for x in cands:
        s = x.get("sport")
        sports |= set(SPORT_KEYS) if s in (None, "multi") or s not in SPORT_KEYS else {s}
    events = {}
    # Every game of the next 30 hours (free), not only the ones about to start: their start times
    # are stored on the picks, so each pick's closing value is settled as soon as its games begin.
    frm, to = now - timedelta(hours=5), now + timedelta(hours=30)
    for s in sorted(sports):
        for k in SPORT_KEYS.get(s, []):
            try:
                evs = of.get(f"/sports/{k}/events", key, None, commenceTimeFrom=of.iso(frm), commenceTimeTo=of.iso(to))
            except Exception as e:  # noqa: BLE001
                budget.notes.append(f"{k} events failed: {str(e)[:60]}")
                continue
            for ev in evs or []:
                gid = f"{ev['home_team']} vs {ev['away_team']}" if s == "soccer" else f"{ev['away_team']} @ {ev['home_team']}"
                events[gid] = (s, k, ev)
    for x in cands:
        have = x.get("starts") or {}
        new = {str(l.get("game")): events[str(l.get("game"))][2]["commence_time"] for l in legs_of(x)
               if str(l.get("game")) in events and str(l.get("game")) not in have and not l.get("start")}
        if new and x.get("id"):
            updates.setdefault(x["id"], {})["starts"] = dict(have, **new)
            n_times += 1
    want, notes = plan(cands, events, overlay or {}, now, window)
    need = sum(len(g["markets"]) for g in want.values())
    if not want:
        return say("close check: nothing to re-price (no open pick's game starts in the next "
                   f"{a.window_min:g} minutes); 0 credits" + (f"; {'; '.join(notes)}" if notes else ""))
    order = sorted(((min(g["markets"].values()), g["start"], gid) for gid, g in want.items()))
    if a.dry_run:
        return say(f"close check (dry run): would re-price {need} market(s) in {len(want)} game(s): "
                   + "; ".join(f"{gid} [{','.join(sorted(want[gid]['markets']))}]" for _, _, gid in order))
    slates: dict = {}
    fetched: dict = {}      # game -> markets fetched this run (only these go into the overlay)
    priced = []
    for _, _, gid in order:
        g = want[gid]
        sport, k, ev = events[gid]
        allowed = []
        for m in sorted(g["markets"], key=lambda m: g["markets"][m]):
            if budget.used + len(allowed) + 1 > budget.max:
                break
            allowed.append(m)
        if not allowed:
            budget.notes.append(f"credit cap reached before {gid}")
            break
        prop_mk = {m: st for st, m in STAT_MARKET.get(sport, {}).items() if m in allowed}
        books = of.PROP_BOOKS if prop_mk else of.LINE_BOOKS
        try:
            body = of.get(f"/sports/{k}/events/{ev['id']}/odds", key, budget, bookmakers=books,
                          markets=",".join(allowed), oddsFormat="american")
        except Exception as e:  # noqa: BLE001
            budget.notes.append(f"{gid} failed: {str(e)[:60]}")
            continue
        body = dict(body, home_team=ev["home_team"], away_team=ev["away_team"],
                    commence_time=ev["commence_time"], id=ev["id"])
        game = of.build_game(body, sport, now)
        game["sport_key"] = k
        if "ml" not in game:
            # The engine needs a moneyline to run at all; a neutral placeholder costs no credit,
            # and only the markets fetched here go into the overlay (the placeholder never does).
            game["ml"] = {"home": -110, "away": -110} if sport != "soccer" else {"home": 200, "draw": 250, "away": 200}
        if prop_mk:
            game["props"] = of.build_props(body, sport, now, markets=prop_mk)
        slates.setdefault(sport, []).append(game)
        fetched[gid] = set(allowed)
        priced.append(f"{gid} [{','.join(allowed)}]")
    if not slates:
        return say(f"close check: nothing re-priced; credits used {budget.used}, remaining {budget.remaining}"
                   + (f"; {'; '.join(budget.notes)}" if budget.notes else ""))
    slate = {"slates": [{"sport": s, "games": gs} for s, gs in slates.items()],
             "config": {"ud_payouts": "champions_ca", "pp_payouts": ["power", "flex"]}}
    base = os.path.dirname(os.path.abspath(a.out)) or "."
    tmp, res_path = os.path.join(base, "close_slate.json"), os.path.join(base, "close_results.json")
    with open(tmp, "w") as fh:
        json.dump(slate, fh)
    r = subprocess.run([sys.executable, os.path.join(HERE, "edge_engine.py"), tmp, "--out", res_path],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return say("close check: engine failed: " + (r.stderr or r.stdout)[-300:].replace("\n", " "), 1)
    results = clv.load(res_path, {})
    sport_of = {gid: want[gid]["sport"] for gid in fetched}
    fresh = lambda row: market_for(row.get("label"), sport_of.get(str(row.get("game")))) in fetched.get(str(row.get("game")), ())
    results["singles"] = [s for s in results.get("singles") or [] if fresh(s)]
    results["picks_priced"] = [p for p in results.get("picks_priced") or [] if fresh(p)]
    results["moneylines"] = []
    results["games"] = [{"game": gid, "start": want[gid]["start"], "sport": want[gid]["sport"]} for gid in fetched]
    n_fresh = len(results["singles"]) + len(results["picks_priced"])
    snap = clv.snapshot(results, overlay or {}, now)
    prev_games = (overlay or {}).get("games") or {}
    for gid, g in snap["games"].items():
        f = dict((prev_games.get(gid) or {}).get("fetched") or {})
        if gid in fetched:
            g.update(start=want[gid]["start"], sport=want[gid]["sport"])
            f.update({m: snap["updated_at"] for m in fetched[gid]})
        if f:
            g["fetched"] = f
    doc = {"overlay": True, "updated_at": snap["updated_at"], "games": snap["games"]}
    clv.dump(doc, a.out)
    return say(f"close check: re-priced {'; '.join(priced)} ({n_fresh} legs and picks); credits used {budget.used}, "
               f"remaining {budget.remaining}; wrote {a.out} ({len(doc['games'])} games)"
               + (f"; {'; '.join(budget.notes)}" if budget.notes else ""))


if __name__ == "__main__":
    sys.exit(main())
