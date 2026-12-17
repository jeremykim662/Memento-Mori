"""build_players.py: player baselines for the scans, straight from ESPN box scores (Dec 5, 2026).

The stats refresh task used to research player baselines by hand and kept running out of time,
so from Dec 2 to Dec 5 it carried stale baselines forward and the scans (which only use
baselines under 20 hours old) attached none. This script builds them in a minute or two:

  python3 build_players.py --sports nba,nfl --out players_out

For every team playing in the next 36 hours it reads the team's schedule and the box scores of
its games this season (ESPN's free API, cached under --cache), then writes per-player baselines
in the engine's units, recent games weighted most:
  NBA: last 3 games 35%, the 7 before 35%, the rest of the season 30%; top 8 by minutes.
  NFL: last 2 games 35%, the 3 before 35%, the rest 30%; the QB, top 2 rushers, top 4
       receivers and the top tight end by targets.
Output: <out>/<sport>-players.json ({"baselines": {...}, "updated_at": ms}), split into
<sport>-players-2.json, ... when over about 220 KB so each fits a cache document.
Each baseline: {team, pos, minutes, stats, sd, def_key, recent: {n, stats, dates}, role_note}.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

PATH = {"nba": "basketball/nba", "nfl": "football/nfl"}
BASE = "https://site.api.espn.com/apis/site/v2/sports/"


def get(url: str, tries: int = 3):
    err = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(1 + 2 * i)
    raise err


def teams_in_window(sport: str, now: datetime, hours: int = 36) -> dict:
    """team id -> full name for teams with a game starting in the next `hours`."""
    out = {}
    for d in range(0, 3):
        day = (now + timedelta(days=d)).astimezone(timezone(timedelta(hours=-5)))
        try:
            sb = get(f"{BASE}{PATH[sport]}/scoreboard?dates={day:%Y%m%d}&limit=100")
        except Exception:  # noqa: BLE001
            continue
        for ev in sb.get("events") or []:
            st = datetime.fromisoformat(ev["date"].replace("Z", "+00:00"))
            if not (now - timedelta(hours=3) <= st <= now + timedelta(hours=hours)):
                continue
            for c in ev["competitions"][0]["competitors"]:
                out[c["team"]["id"]] = c["team"]["displayName"]
    return out


def team_games(sport: str, tid: str) -> list:
    """Completed games this season, oldest first: [(event id, date)]."""
    j = get(f"{BASE}{PATH[sport]}/teams/{tid}/schedule")
    out = []
    for ev in j.get("events") or []:
        comp = ev["competitions"][0]
        if comp.get("status", {}).get("type", {}).get("completed"):
            out.append((ev["id"], ev["date"][:10]))
    return out


def roster_pos(sport: str, tid: str) -> dict:
    """player -> position abbreviation from the team roster (NFL box scores carry none)."""
    try:
        j = get(f"{BASE}{PATH[sport]}/teams/{tid}/roster")
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    groups = j.get("athletes") or []
    for g in groups:
        for a in (g.get("items") if isinstance(g, dict) and "items" in g else [g]):
            if isinstance(a, dict) and a.get("displayName"):
                out[a["displayName"]] = (a.get("position") or {}).get("abbreviation", "")
    return out


def box(sport: str, eid: str, cache: str) -> dict:
    p = os.path.join(cache, f"{sport}-{eid}.json")
    if os.path.exists(p):
        return json.load(open(p))
    j = get(f"{BASE}{PATH[sport]}/summary?event={eid}")
    keep = {"boxscore": j.get("boxscore")}
    json.dump(keep, open(p, "w"))
    return keep


def _num(x) -> float:
    try:
        return float(str(x).split("-")[0].split("/")[0])
    except ValueError:
        return 0.0


def nba_lines(b: dict, tname: str) -> dict:
    """player -> {stats..., MIN, pos} for one team in one box score (played only)."""
    out = {}
    for tm in (b.get("boxscore") or {}).get("players") or []:
        if tm["team"]["displayName"] != tname:
            continue
        st = tm["statistics"][0]
        lab = st["labels"]
        for a in st["athletes"]:
            s = a.get("stats") or []
            if not s:
                continue
            d = dict(zip(lab, s))
            mins = _num(d.get("MIN"))
            if mins <= 0:
                continue
            pts, reb, ast = _num(d.get("PTS")), _num(d.get("REB")), _num(d.get("AST"))
            stl, blk = _num(d.get("STL")), _num(d.get("BLK"))
            out[a["athlete"]["displayName"]] = {
                "MIN": mins, "PTS": pts, "REB": reb, "AST": ast, "3PM": _num(d.get("3PT")),
                "STL": stl, "BLK": blk, "TO": _num(d.get("TO")), "FGM": _num(d.get("FG")), "FTM": _num(d.get("FT")),
                "PRA": pts + reb + ast, "PR": pts + reb, "PA": pts + ast, "RA": reb + ast, "STL_BLK": stl + blk,
                "pos": (a["athlete"].get("position") or {}).get("abbreviation", "")}
    return out


def nfl_lines(b: dict, tname: str) -> dict:
    out: dict = {}
    for tm in (b.get("boxscore") or {}).get("players") or []:
        if tm["team"]["displayName"] != tname:
            continue
        for st in tm["statistics"]:
            lab = st["labels"]
            for a in st["athletes"]:
                d = dict(zip(lab, a.get("stats") or []))
                r = out.setdefault(a["athlete"]["displayName"], {"PASS_YDS": 0, "PASS_TD": 0, "PASS_ATT": 0, "COMP": 0, "INT": 0,
                                                                 "RUSH_YDS": 0, "RUSH_ATT": 0, "REC": 0, "REC_YDS": 0, "TGT": 0,
                                                                 "ANY_TD": 0, "pos": (a["athlete"].get("position") or {}).get("abbreviation", "")})
                if st["name"] == "passing":
                    ca = str(d.get("C/ATT", "0/0")).split("/")
                    r["COMP"], r["PASS_ATT"] = _num(ca[0]), _num(ca[-1])
                    r["PASS_YDS"], r["PASS_TD"], r["INT"] = _num(d.get("YDS")), _num(d.get("TD")), _num(d.get("INT"))
                elif st["name"] == "rushing":
                    r["RUSH_ATT"], r["RUSH_YDS"] = _num(d.get("CAR")), _num(d.get("YDS"))
                    r["ANY_TD"] += _num(d.get("TD"))
                elif st["name"] == "receiving":
                    r["REC"], r["REC_YDS"], r["TGT"] = _num(d.get("REC")), _num(d.get("YDS")), _num(d.get("TGTS"))
                    r["ANY_TD"] += _num(d.get("TD"))
    for r in out.values():
        r["ANY_TD"] = 1.0 if r["ANY_TD"] > 0 else 0.0
        r["RUSH_REC_YDS"] = r["RUSH_YDS"] + r["REC_YDS"]
        r["PASS_RUSH_YDS"] = r["PASS_YDS"] + r["RUSH_YDS"]
    return out


def weighted(vals: list, w1: int, w2: int) -> float:
    """vals newest first: last w1 games 35%, the next w2 35%, the rest 30% (missing shares
    move to the windows that exist)."""
    a, b, c = vals[:w1], vals[w1:w1 + w2], vals[w1 + w2:]
    parts = [(0.35, a), (0.35, b), (0.30, c)]
    tot = sum(w for w, v in parts if v)
    return sum(w * statistics.mean(v) for w, v in parts if v) / tot if tot else 0.0


NBA_STATS = ["PTS", "REB", "AST", "3PM", "PRA", "PR", "PA", "RA", "STL", "BLK", "STL_BLK", "TO", "FGM", "FTM"]
NFL_STATS = ["PASS_YDS", "PASS_TD", "PASS_ATT", "COMP", "INT", "RUSH_YDS", "RUSH_ATT", "REC", "REC_YDS", "ANY_TD",
             "RUSH_REC_YDS", "PASS_RUSH_YDS"]


def nba_def_key(pos: str) -> dict:
    p = (pos or "").upper()
    slot = "C" if p.startswith("C") else "PG" if p in ("PG", "G") else "SG" if p == "SG" else "SF" if p in ("SF", "GF", "F") else "PF"
    return {"PTS": f"{slot}_PTS", "REB": "C_REB" if slot == "C" else "PF_REB", "AST": "PG_AST", "3PM": "3PM"}


def build(sport: str, cache: str, now: datetime, log=print) -> dict:
    teams = teams_in_window(sport, now)
    log(f"{sport}: {len(teams)} teams in the window")
    sched = {}
    with ThreadPoolExecutor(6) as ex:
        for tid, gs in zip(teams, ex.map(lambda t: team_games(sport, t), teams)):
            sched[tid] = gs
    with ThreadPoolExecutor(6) as ex:
        rpos = dict(zip(teams, ex.map(lambda t: roster_pos(sport, t), teams)))
    need = sorted({e for gs in sched.values() for e, _ in gs})
    with ThreadPoolExecutor(8) as ex:
        boxes = dict(zip(need, ex.map(lambda e: box(sport, e, cache), need)))
    w1, w2 = (3, 7) if sport == "nba" else (2, 3)
    lines_of = nba_lines if sport == "nba" else nfl_lines
    stats_list = NBA_STATS if sport == "nba" else NFL_STATS
    out = {}
    for tid, gs in sched.items():
        tname = teams[tid]
        per: dict = {}
        for eid, day in reversed(gs):                      # newest first
            for pl, ln in lines_of(boxes[eid], tname).items():
                per.setdefault(pl, []).append((day, ln))
        n_team = len(gs)
        recent_ids = {d for _, d in list(reversed(gs))[:5]}
        cands = []
        for pl, rows in per.items():
            if not any(d in recent_ids for d, _ in rows):
                continue                                   # hasn't played in the team's last 5
            pos = rpos.get(tid, {}).get(pl) or next((r["pos"] for _, r in rows if r.get("pos")), "")
            base = {"team": tname, "pos": pos}
            if sport == "nba":
                base["minutes"] = round(weighted([r["MIN"] for _, r in rows], w1, w2), 1)
                key = base["minutes"]
            else:
                base["minutes"] = None
                key = None
            base["stats"] = {s: round(weighted([r[s] for _, r in rows], w1, w2), 2) for s in stats_list}
            base["sd"] = {s: round(max(statistics.pstdev([r[s] for _, r in rows]) if len(rows) > 1 else 0.0,
                                       0.5 if sport == "nba" else 1.0), 2) for s in stats_list}
            last = rows[:w1]
            base["recent"] = {"n": len(last), "dates": [d for d, _ in last],
                              "stats": {s: round(statistics.mean(r[s] for _, r in last), 2) for s in stats_list}}
            base["role_note"] = f"{len(rows)} gp in {n_team} team games" + (f"; {base['minutes']} min (recency-wtd)" if sport == "nba" else "")
            if sport == "nba":
                base["def_key"] = nba_def_key(pos)
            else:
                p = pos.upper()
                base["def_key"] = {"PASS_YDS": "QB_PASS_YDS", "RUSH_YDS": "RB_RUSH_YDS",
                                   "REC_YDS": "TE_REC_YDS" if p == "TE" else "WR_REC_YDS"}
                key = (base["stats"]["PASS_ATT"] * 3 if p == "QB" else base["stats"]["RUSH_ATT"] + 2 * base["stats"]["REC"])
            cands.append((key or 0, pl, base, pos.upper()))
        cands.sort(reverse=True)
        if sport == "nba":
            keep = cands[:8]
        else:
            qb = [c for c in cands if c[3] == "QB"][:1]
            rb = sorted([c for c in cands if c[3] in ("RB", "FB")], key=lambda c: -c[2]["stats"]["RUSH_ATT"])[:2]
            wr = sorted([c for c in cands if c[3] == "WR"], key=lambda c: -c[2]["stats"]["REC"])[:4]
            te = sorted([c for c in cands if c[3] == "TE"], key=lambda c: -c[2]["stats"]["REC"])[:1]
            keep = qb + rb + wr + te
        for _, pl, base, _ in keep:
            out[pl] = base
    log(f"{sport}: {len(out)} player baselines from {len(need)} box scores")
    return out


def write_parts(sport: str, baselines: dict, out_dir: str, limit: int = 220_000) -> list:
    os.makedirs(out_dir, exist_ok=True)
    now_ms = int(time.time() * 1000)
    parts, cur = [], {}
    for k, v in baselines.items():
        cur[k] = v
        if len(json.dumps({"baselines": cur, "updated_at": now_ms})) > limit:
            cur.pop(k)
            parts.append(cur)
            cur = {k: v}
    if cur:
        parts.append(cur)
    files = []
    for i, p in enumerate(parts):
        name = f"{sport}-players" + ("" if i == 0 else f"-{i + 1}") + ".json"
        path = os.path.join(out_dir, name)
        json.dump({"baselines": p, "updated_at": now_ms, "source": "build_players.py (ESPN box scores)"}, open(path, "w"))
        files.append(path)
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="player baselines from ESPN box scores")
    ap.add_argument("--sports", default="nba,nfl")
    ap.add_argument("--out", default="players_out")
    ap.add_argument("--cache", default="box_cache")
    a = ap.parse_args(argv)
    os.makedirs(a.cache, exist_ok=True)
    now = datetime.now(timezone.utc)
    for s in [x for x in a.sports.split(",") if x in PATH]:
        try:
            b = build(s, a.cache, now)
        except Exception as e:  # noqa: BLE001
            print(f"{s}: failed ({str(e)[:120]})", file=sys.stderr)
            continue
        for f in write_parts(s, b, a.out):
            print(f"wrote {f} ({os.path.getsize(f)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
