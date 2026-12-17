"""news_watch.py: injury news -> lagging lines, in about a minute (Dec 3, 2026).

The scheduled scans run at most every 30-60 minutes, so by the time they see an injury the
books have moved (the old news scan went 2 for 22). This script is meant to run on a computer
that stays on (the user's Mac), and spends odds credits only when news breaks:

  1. Every --interval seconds it reads ESPN's free injury feed (NBA, NFL, college basketball).
  2. When a player newly turns "Out" (or Doubtful) and his team plays later today, it pulls
     that ONE game's player props (4 credits) from The Odds API.
  3. Every prop in the game is checked: a PrizePicks / Underdog line the sharp books' price
     now rates at 58% or better on one side (a 2-pick needs 57.7%), or a DraftKings price
     3% or more better than the sharp books' fair price.
  4. Hits are printed, appended to --out (one JSON line each) and, with --notify on a Mac,
     shown as a notification.

It never bets, never writes to the site, and keeps to --max-credits-per-day.

Usage:
  ODDS_API_KEY=... python3 news_watch.py --sports nba,nfl --interval 60 --notify --out news_hits.jsonl
  python3 news_watch.py --once --injuries saved.json ...   (one pass, for testing)

Needs odds_feed.py next to it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import odds_feed as of  # noqa: E402

ESPN = "https://site.api.espn.com/apis/site/v2/sports"
PATHS = {"nba": "basketball/nba", "nfl": "football/nfl", "ncaab": "basketball/mens-college-basketball"}
ODDS_KEYS = {"nba": "basketball_nba", "nfl": "americanfootball_nfl", "ncaab": "basketball_ncaab"}
TRIGGER = {"out", "doubtful", "injured reserve", "suspension"}
PICK_BAR = 0.58          # a 2-pick at 3x needs 57.7% a pick
DK_BAR = 0.03            # DraftKings price at least 3% better than the sharp books' fair price
SD = {("nba", "PTS"): lambda m: max(5.0, 0.27 * m), ("nba", "REB"): lambda m: 0.30 * m + 1.0,
      ("nba", "AST"): lambda m: 0.33 * m + 0.8, ("nba", "PRA"): lambda m: max(6.0, 0.22 * m),
      ("nfl", "PASS_YDS"): lambda m: 0.22 * m + 15, ("nfl", "RUSH_YDS"): lambda m: 0.40 * m + 8,
      ("nfl", "REC"): lambda m: 0.30 * m + 1.0, ("nfl", "REC_YDS"): lambda m: 0.55 * m + 6}
nd = NormalDist()


def _get_json(url: str):
    with urllib.request.urlopen(url, timeout=20) as r:
        return json.load(r)


def injuries(sport: str) -> dict:
    """player id -> {name, team, status, date} from ESPN's injury feed."""
    j = _get_json(f"{ESPN}/{PATHS[sport]}/injuries")
    out = {}
    for t in j.get("injuries") or []:
        for x in t.get("injuries") or []:
            a = x.get("athlete") or {}
            out[str(x.get("id") or a.get("id"))] = {"name": a.get("displayName"), "team": t.get("displayName"),
                                                   "status": str(x.get("status") or "").lower(), "date": x.get("date"),
                                                   "note": x.get("shortComment")}
    return out


def newly_out(prev: dict, cur: dict) -> list:
    """Players whose status turned to a trigger status since the last read (first read: none)."""
    if prev is None:
        return []
    hits = []
    for pid, x in cur.items():
        if x["status"] in TRIGGER and (pid not in prev or prev[pid]["status"] not in TRIGGER):
            hits.append(dict(x, id=pid))
    return hits


def todays_game(sport: str, team: str, now: datetime):
    """The team's game later today (not started), from ESPN's scoreboard: (home, away, start) or None."""
    d = now.astimezone(timezone(timedelta(hours=-5))).strftime("%Y%m%d")
    j = _get_json(f"{ESPN}/{PATHS[sport]}/scoreboard?dates={d}&limit=200")
    for ev in j.get("events") or []:
        comp = ev["competitions"][0]
        names = {c["homeAway"]: c["team"]["displayName"] for c in comp["competitors"]}
        if team in names.values() and ev["status"]["type"].get("state") == "pre":
            return names.get("home"), names.get("away"), ev.get("date")
    return None


def _p_over_at(row: dict, sport: str, line: float):
    """The sharp books' chance of the over at another line: a normal fitted to their price at
    DraftKings' line (row["consensus"])."""
    c = row.get("consensus") or {}
    if c.get("over") is None or c.get("under") is None or row.get("line") is None:
        return None
    p = of_devig(c["over"], c["under"])
    L = float(row["line"])
    sd = SD.get((sport if sport != "ncaab" else "nba", row["stat"]), lambda m: 0.3 * m + 1)(L)
    mu = L + sd * nd.inv_cdf(min(max(p, 1e-4), 1 - 1e-4))
    return 1 - nd.cdf((line - mu) / sd)


def of_devig(over, under) -> float:
    a, b = 1 / of_dec(over), 1 / of_dec(under)
    return a / (a + b)


def of_dec(american) -> float:
    a = float(american)
    return 1 + a / 100 if a > 0 else 1 + 100 / abs(a)


def lagging(rows: list, sport: str) -> list:
    """Pick'em lines and DraftKings prices that lag the sharp books in one game's props."""
    hits = []
    for r in rows:
        for pre, app, up, down in (("pp", "PrizePicks", "More", "Less"), ("ud", "Underdog", "Higher", "Lower")):
            A = r.get(f"{pre}_line")
            if A is None:
                continue
            po = _p_over_at(r, sport, float(A))
            if po is None:
                continue
            side, p = (up, po) if po >= 0.5 else (down, 1 - po)
            if p >= PICK_BAR:
                hits.append({"kind": "pickem", "app": app, "pick": f"{r['player']} {side} {A:g} {r['stat']}",
                             "p_sharp": round(p, 3), "sharp_line": r.get("line")})
        c = r.get("consensus") or {}
        if c.get("over") is not None and c.get("under") is not None:
            p = of_devig(c["over"], c["under"])
            for side, price, ps in (("Over", r.get("over"), p), ("Under", r.get("under"), 1 - p)):
                if price is not None and ps * of_dec(price) - 1 >= DK_BAR:
                    hits.append({"kind": "draftkings", "bet": f"{r['player']} {r['stat']} {side} {r['line']:g}",
                                 "odds": price, "p_sharp": round(ps, 3), "ev": round(ps * of_dec(price) - 1, 3)})
    hits.sort(key=lambda h: h.get("ev", h.get("p_sharp", 0)), reverse=True)
    return hits


def check_game(sport: str, home: str, away: str, key: str, budget) -> list:
    k = ODDS_KEYS[sport]
    evs = of.get(f"/sports/{k}/events", key, None)                      # free
    ev = next((e for e in evs if e["home_team"] == home and e["away_team"] == away), None)
    if ev is None:
        return []
    mk = of.PROP_MARKETS.get(sport) or of.PROP_MARKETS["nba"]
    if not budget.allow(len(mk), f"props for {away} @ {home}"):
        return []
    body = of.get(f"/sports/{k}/events/{ev['id']}/odds", key, budget, bookmakers=of.PROP_BOOKS,
                  markets=",".join(mk), oddsFormat="american")
    return of.build_props(body, sport, datetime.now(timezone.utc), markets=mk)


def notify(title: str, msg: str) -> None:
    if sys.platform == "darwin":
        subprocess.run(["osascript", "-e", f'display notification {json.dumps(msg)} with title {json.dumps(title)}'],
                       check=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="injury news -> lagging lines")
    ap.add_argument("--key", default=os.environ.get("ODDS_API_KEY"))
    ap.add_argument("--sports", default="nba,nfl")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--max-credits-per-day", type=int, default=300)
    ap.add_argument("--out", default="news_hits.jsonl")
    ap.add_argument("--notify", action="store_true")
    ap.add_argument("--once", action="store_true", help="one pass (with --injuries: compare against that file)")
    ap.add_argument("--injuries", help="saved injuries JSON {sport: {id: {...}}} to use as the previous read")
    a = ap.parse_args(argv)
    if not a.key:
        print("news_watch: give --key or set ODDS_API_KEY", file=sys.stderr)
        return 2
    sports = [s for s in a.sports.split(",") if s in PATHS]
    prev = json.load(open(a.injuries)) if a.injuries else {s: None for s in sports}
    day, used = None, 0
    while True:
        now = datetime.now(timezone.utc)
        if now.date() != day:
            day, used = now.date(), 0
        for s in sports:
            try:
                cur = injuries(s)
            except Exception as e:  # noqa: BLE001
                print(f"{now:%H:%M} {s}: injury feed failed ({str(e)[:60]})", file=sys.stderr)
                continue
            for x in newly_out(prev.get(s), cur):
                try:
                    g = todays_game(s, x["team"], now)
                except Exception:  # noqa: BLE001
                    g = None
                if not g:
                    continue
                budget = of.Budget(max(0, a.max_credits_per_day - used), 0, live=False)
                try:
                    rows = check_game(s, g[0], g[1], a.key, budget)
                except Exception as e:  # noqa: BLE001
                    print(f"{now:%H:%M} odds pull failed: {str(e)[:80]}", file=sys.stderr)
                    rows = []
                used += budget.used
                hits = lagging(rows, s)
                rec = {"at": now.isoformat(), "sport": s, "news": f"{x['name']} ({x['team']}) {x['status']}",
                       "note": x.get("note"), "game": f"{g[1]} @ {g[0]}", "start": g[2],
                       "credits": budget.used, "hits": hits[:8]}
                print(json.dumps(rec), flush=True)
                with open(a.out, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                if hits and a.notify:
                    top = hits[0]
                    notify(f"{x['name']} {x['status']}", top.get("pick") or f"{top['bet']} {top['odds']}")
            prev[s] = cur
        if a.once:
            return 0
        time.sleep(max(15, a.interval))


if __name__ == "__main__":
    sys.exit(main())
