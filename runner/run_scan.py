#!/usr/bin/env python3
"""run_scan.py: one Memento Mori scan with no AI in the loop (Dec 16, 2026).

It does what the scheduled Claude scan did, in code:
  1. odds_feed.py    DraftKings, sharp books and Underdog/PrizePicks lines (The Odds API)
  2. build_players.py NBA/NFL player baselines from ESPN box scores, attached to each prop
  3. edge_engine.py  prices everything and picks the tickets (same engine, same rules)
  4. compares the picks with the open alerts: new ones, updated ones, ones gone stale
  5. grader.py       settles finished alerts from ESPN
and writes the results as files. A small posting task copies them into the site's database.

  python3 runner/run_scan.py --state data/state --out data/out --source hourly

Keys come only from the environment (ODDS_API_KEY, ODDS_API_KEY2, ODDS_API_KEY3, set as
GitHub repository secrets) and are never printed or written to a file.

State (from the data branch, kept up to date by this script and the posting task):
  alerts.json       alert docs from the last 10 days: {id: data}
  promos.json       the user's promos from the site: {id: data}
  calibration.json  the weekly calibration doc (trust and factors)
Output (in --out):
  writes.json       site writes for the posting task: [{op, collection, doc_id, data}]
  scan_latest.json  the Slip tab's scan status (the posting task merges it into scans/latest)
  slate.json, results.json, feed_summary.json   this run's inputs and outputs
  notify.txt        the message for the user when there are new picks (empty otherwise)

What the Claude scan did that this does not (yet): browse the apps for free/discounted picks
and DraftKings boosts (enter them under My promos instead), news-based factors, referees,
projected minutes, same-game parlay price lookups, and tennis (off-season until late Dec).
Since trust is 0 these only shaped the simulation, not the prices.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "engine")
sys.path.insert(0, ENGINE)
import edge_engine as ee  # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
OPEN_H = 36            # open tickets: alerts from the last 36 hours (as the scan did)
PAPER_STAKE = 20       # flat $20 a ticket since Dec 1, 2026
OFF_SPORTS = {"nhl"}   # hockey off since Dec 3, 2026
PAYOUT_NAMES = {"power": "Power", "flex": "Flex", "champions_ca": "Champions", "standard": "Standard"}


# ------------------------------------------------------------------------------- helpers
def now_ms() -> int:
    return int(time.time() * 1000)


def load_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def dump(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'’]", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def pt_text(iso: str | None) -> str:
    if not iso:
        return ""
    t = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(PT)
    return t.strftime("%a %-I:%M %p PT")


def ticket_key(platform, names) -> tuple:
    return (platform or "", tuple(sorted(names)))


def leg_names(doc: dict) -> list:
    return [l.get("name", "") for l in (doc.get("legs_detail") or doc.get("legs") or [])]


def leg_games(doc: dict) -> list:
    return [l.get("game") for l in (doc.get("legs_detail") or doc.get("legs") or []) if l.get("game")]


def is_open(doc: dict, now: int, hours: float = OPEN_H) -> bool:
    return (not doc.get("result") and doc.get("status") not in ("dismissed", "stale")
            and (doc.get("model") or "core") == "core" and doc.get("created", 0) >= now - hours * 3600e3)


# ------------------------------------------------------------------------------- inputs
def run_feed(work: str, policy: str, focus: str | None) -> dict:
    keys = [os.environ.get(k, "") for k in ("ODDS_API_KEY", "ODDS_API_KEY2", "ODDS_API_KEY3")]
    if not keys[0]:
        raise SystemExit("ODDS_API_KEY is not set (add it as a repository secret)")
    out = os.path.join(work, "feed.json")
    cmd = [sys.executable, "odds_feed.py", "--key", keys[0]]
    if keys[1]:
        cmd += ["--key2", keys[1]]
    if keys[2]:
        cmd += ["--key3", keys[2]]
    cmd += ["--mode", "pregame", "--policy", policy, "--props", "nba,wnba,nfl,ncaab,soccer",
            "--props-games", "3", "--out", out]
    if focus:
        cmd += ["--focus", focus]
    r = subprocess.run(cmd, cwd=ENGINE, capture_output=True, text=True)
    for k in keys:  # never let a key reach the log
        if k:
            r.stdout, r.stderr = r.stdout.replace(k, "***"), r.stderr.replace(k, "***")
    print(r.stdout[-2000:], r.stderr[-2000:], sep="\n")
    if r.returncode != 0:
        raise SystemExit(f"odds_feed.py failed ({r.returncode})")
    return load_json(out, {})


def build_players(work: str, cache: str) -> dict:
    out = os.path.join(work, "players")
    r = subprocess.run([sys.executable, "build_players.py", "--sports", "nba,nfl", "--out", out, "--cache", cache],
                       cwd=ENGINE, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:], sep="\n")
    base = {}
    for f in sorted(glob.glob(os.path.join(out, "*-players*.json"))):
        sport = os.path.basename(f).split("-")[0]
        for name, b in (load_json(f, {}).get("baselines") or {}).items():
            base[(sport, norm_name(name))] = b
    return base


def attach_baselines(slates: list, base: dict) -> dict:
    """Puts each player's baseline on his props, as the scan did (stats, sd, def_key, team,
    minutes, recent). Returns counts for the scan status."""
    n = hit = 0
    for sl in slates:
        sport = sl.get("sport")
        if sport not in ("nba", "nfl"):
            continue
        for g in sl.get("games") or []:
            for pr in g.get("props") or []:
                n += 1
                b = base.get((sport, norm_name(pr.get("player", ""))))
                stat = str(pr.get("stat", "")).upper()
                if not b or stat not in (b.get("stats") or {}):
                    continue
                hit += 1
                pr["baseline"] = b["stats"][stat]
                if stat in (b.get("sd") or {}):
                    pr["sd"] = b["sd"][stat]
                if stat in (b.get("def_key") or {}):
                    pr["def_key"] = b["def_key"][stat]
                pr.setdefault("team", b.get("team"))
                if b.get("minutes") is not None:
                    pr["minutes"] = b["minutes"]
                rec = b.get("recent") or {}
                if stat in (rec.get("stats") or {}):
                    pr["recent"] = {"n": rec.get("n", 0), "mean": rec["stats"][stat]}
    return {"props": n, "with_baseline": hit}


def slate_promos(promos: dict, now: int) -> tuple[list, list]:
    """Active promos in the engine's shape, and the user-entered discounted picks."""
    out, picks = [], []
    for pid, p in promos.items():
        if p.get("status") != "active":
            continue
        exp = p.get("expires")
        if exp and float(exp) < now:
            continue
        if p.get("type") == "discounted_pick":
            picks.append(dict(p, id=pid))
            continue
        d = {"id": pid, "platform": p.get("platform"), "type": p.get("type"), "value": p.get("value"),
             "max_stake": p.get("max_stake")}
        d["applies"] = p.get("applies") or (["single", "parlay"] if p.get("platform") == "DraftKings" else None)
        for k in ("min_legs", "min_picks", "entry_type"):
            if p.get(k) is not None:
                d[k] = p[k]
        if exp:
            d["expires_hours"] = round((float(exp) - now) / 3600e3, 2)
        out.append({k: v for k, v in d.items() if v is not None})
    return out, picks


def place_discounted(slates: list, picks: list) -> dict:
    """User-entered discounted picks go on the player's prop (step C of the old scan).
    Returns {promo id: note} for the ones that could not be placed."""
    notes = {}
    for dp in picks:
        name, stat = norm_name(dp.get("player", "")), str(dp.get("stat", "")).upper()
        found = None
        for sl in slates:
            for g in sl.get("games") or []:
                for pr in g.get("props") or []:
                    if norm_name(pr.get("player", "")) == name and str(pr.get("stat", "")).upper() == stat:
                        found = (g, pr)
        if not found:
            notes[dp["id"]] = "Player not on a slate in the next 24 hours"
            continue
        g, pr = found
        side = "higher" if dp.get("side") == "over" else "lower"
        plat = dp.get("platform")
        if plat in ("PrizePicks", "Underdog"):
            pre = "pp" if plat == "PrizePicks" else "ud"
            pr[f"{pre}_line"] = dp.get("line")
            pr[f"{pre}_promo"] = True
            pr[f"{pre}_promo_side"] = side
            if dp.get("max_stake") is not None:
                pr[f"{pre}_promo_max_stake"] = dp["max_stake"]
        elif plat == "DraftKings" and dp.get("odds") is not None:
            extra = {k: pr[k] for k in ("player", "team", "stat", "baseline", "sd", "def_key") if k in pr}
            extra.update(line=dp.get("line"), verified=True, promo=True, promo_id=dp["id"])
            extra[dp.get("side", "over")] = dp["odds"]
            g["props"].append(extra)
    return notes


def open_inputs(alerts: dict, now: int) -> tuple[list, list]:
    tickets, positions = [], []
    for aid, a in alerts.items():
        if not is_open(a, now):
            continue
        tickets.append({"games": leg_games(a), "legs": leg_names(a)})
        if a.get("platform") == "DraftKings" and a.get("kind") == "single":
            ld = (a.get("legs_detail") or a.get("legs") or [{}])[0]
            start = ld.get("start")
            if start and datetime.fromisoformat(start.replace("Z", "+00:00")).timestamp() * 1000 > now:
                positions.append({"id": aid, "name": ld.get("name"), "game": ld.get("game"), "odds": a.get("odds")})
    return tickets, positions


# ------------------------------------------------------------------------------- alert docs
def _kind(a: dict) -> str:
    t = a.get("type")
    if t == "pickem":
        return "prizepicks" if a.get("platform") == "PrizePicks" else "underdog"
    if t in ("parlay", "sgp"):
        return "parlay"
    if t == "promo":
        return "promo"
    return "single"


def _bet_text(a: dict, legs: list) -> str:
    disp = [l.get("display") or l.get("name") for l in legs]
    sports = {l.get("sport") for l in legs} | ({a.get("sport")} if a.get("sport") else set())
    where = "mixed sports" if a.get("sport") == "multi" or len(sports - {None}) > 1 else ""
    t = a.get("type")
    if t == "pickem":
        head = f"{a.get('platform')} {a.get('size') or len(legs)}-pick {PAYOUT_NAMES.get(a.get('payouts'), '')}".strip()
        return f"{head}{f' ({where})' if where else ''}: " + " + ".join(disp)
    if t == "sgp":
        return "SGP: " + " + ".join(disp)
    if t == "parlay":
        return f"{len(legs)}-leg parlay{f' ({where})' if where else ''}: " + " + ".join(disp)
    if t == "promo":
        return f"{a.get('promo')}: " + " + ".join(disp)
    label = disp[0] if disp else a.get("label", "")
    if a.get("market") == "TOTAL" and legs:
        label = f"{legs[0].get('game')} {a.get('label')}"
    return label


def _source_word(ref) -> str:
    return {"pinnacle": "Pinnacle", "betonlineag": "BetOnline", "fanduel": "FanDuel", "median": "the middle of the regular books",
            "draftkings": "DraftKings alone", None: "DraftKings alone"}.get(ref, str(ref))


def _reasons(a: dict, legs: list) -> str:
    t = a.get("type")
    if t == "pickem":
        parts = [f"{(l.get('display') or l.get('name')).split(':')[0]} {l.get('p_mkt', l.get('p', 0)):.1%} ({_source_word(l.get('ref'))})"
                 for l in legs]
        s = (f"Market chances: {', '.join(parts)}, against {a.get('break_even_pick', 0):.1%} a pick to break even "
             f"at {a.get('multiplier', a.get('decimal', 0)):g}x.")
        if (a.get("corr_lift") or 0) > 0.005:
            s += f" Same-game picks tend to hit together (+{a['corr_lift']:.1%}); skip it if the app refuses the combination."
        if a.get("platform") == "Underdog":
            s += " Confirm each pick shows 1.0x."
        if a.get("max_stake"):
            s += f" Stake capped at ${a['max_stake']:g} by the discounted pick."
        return s
    if t in ("single", "parlay", "sgp"):
        evm = a.get("ev_market")
        s = (f"The sharp market's price alone says {evm:+.1%}." if evm is not None
             else "No sharp book priced every leg, so the higher bar applied.")
        if a.get("worst_odds") is not None:
            s += f" Worth it down to {a['worst_odds']:+d}."
        if a.get("how_to"):
            s += " " + a["how_to"]
        return s
    if t == "promo":
        return f"Best use of {a.get('promo')} on this slate."
    return ""


def alert_doc(a: dict, created: int, source: str) -> dict:
    legs = a.get("legs_detail") or []
    t, plat = a.get("type"), a.get("platform") or "DraftKings"
    starts = sorted(l.get("start") for l in legs if l.get("start"))
    if t == "pickem":
        odds, dec = f"{a.get('multiplier', 0):g}x", a.get("multiplier")
        p = a.get("p_all_hit", a.get("p"))
    else:
        odds = a.get("odds") if t in ("single", "sgp") else a.get("american", a.get("odds"))
        dec, p = a.get("decimal"), a.get("p")
    markets = {l.get("market") for l in legs}
    doc = {"model": "core", "created": created, "scan": source,
           "sport": a.get("sport") or "multi", "kind": _kind(a),
           "market": "PICKEM" if t == "pickem" else (a.get("market") or (markets.pop() if len(markets) == 1 else "MIXED")),
           "platform": plat, "bet": _bet_text(a, legs), "odds": odds, "decimal": dec, "p": p, "ev": a.get("ev"),
           "stake": min(PAPER_STAKE, a["max_stake"]) if a.get("max_stake") else PAPER_STAKE,
           "start": pt_text(starts[0]) if starts else "", "reasons": _reasons(a, legs),
           "legs_detail": legs, "status": "open"}
    if t == "pickem":
        doc.update(payouts=a.get("payouts"), break_even_pick=a.get("break_even_pick"), picks=a.get("size") or len(legs),
                   corr_lift=a.get("corr_lift"), ev_market=a.get("ev_market"))
        doc["legs"] = [{"name": l["name"], "game": l.get("game"), "p": l.get("p"), "p_mkt": l.get("p_mkt")} for l in legs]
    else:
        doc.update(worst_odds=a.get("worst_odds"), ev_market=a.get("ev_market"))
        doc["legs"] = [{"name": l["name"], "odds": l.get("odds"), "game": l.get("game"), "p": l.get("p"),
                        "p_mkt": l.get("p_mkt")} for l in legs]
    if t == "promo":
        doc.update(promo_id=a.get("promo_id"), promo=a.get("promo"))
    return {k: v for k, v in doc.items() if v is not None}


def diff_alerts(engine_alerts: list, alerts: dict, results: dict, slate_games: dict, now: int, source: str):
    """Step F of the old scan: new alerts, refreshed open ones, and open ones gone stale."""
    writes, new_ids = [], []
    open_by_key = {}
    for aid, d in alerts.items():
        if is_open(d, now):
            open_by_key[ticket_key(d.get("platform"), leg_names(d))] = aid
    stamp = datetime.fromtimestamp(now / 1000, timezone.utc).strftime("%Y-%m-%d-%H%M")
    seen = set()
    for a in engine_alerts:
        if a.get("type") == "promo" and a.get("action", "").startswith("hold"):
            continue
        k = ticket_key(a.get("platform") or "DraftKings", [l["name"] for l in a.get("legs_detail") or []])
        seen.add(k)
        doc = alert_doc(a, now, source)
        if k in open_by_key:
            aid = open_by_key[k]
            old = alerts[aid]
            upd = {f: doc[f] for f in ("odds", "decimal", "p", "ev", "ev_market", "worst_odds", "legs_detail")
                   if f in doc and doc[f] != old.get(f)}
            if upd:
                writes.append({"op": "update", "collection": "alerts", "doc_id": aid, "data": upd})
                old.update(upd)
            continue
        aid = f"{stamp}-{len(new_ids) + 1}"
        new_ids.append(aid)
        writes.append({"op": "set", "collection": "alerts", "doc_id": aid, "data": doc})
        alerts[aid] = doc
    blocked = {ticket_key(None, b.get("ticket") or [])[1]: b.get("reason")
               for b in (results.get("exposure") or {}).get("blocked") or []}
    for k, aid in open_by_key.items():
        if k in seen:
            continue
        d = alerts[aid]
        games = leg_games(d)
        # Only call a ticket stale when this scan actually priced all its games before they started.
        if not games or any(g not in slate_games or slate_games[g] <= now for g in games):
            continue
        reason = blocked.get(k[1])
        reason = f"Blocked by the exposure caps: {reason}." if reason else "No longer clears the bar at the latest prices."
        upd = {"status": "stale", "stale_reason": reason}
        writes.append({"op": "update", "collection": "alerts", "doc_id": aid, "data": upd})
        d.update(upd)
    return writes, new_ids


# ------------------------------------------------------------------------------- grading
def grade(work: str, alerts: dict, now: int) -> list:
    todo = [dict(d, id=aid) for aid, d in alerts.items()
            if d.get("created", 0) >= now - 10 * 86400e3 and (not d.get("result") or not d.get("leg_results"))]
    if not todo:
        return []
    dump(os.path.join(work, "alerts_in.json"), todo)
    out = os.path.join(work, "grade_updates.json")
    r = subprocess.run([sys.executable, "grader.py", "alerts", "--in", os.path.join(work, "alerts_in.json"), "--out", out],
                       cwd=ENGINE, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:], sep="\n")
    ups = load_json(out, [])
    if isinstance(ups, dict):
        ups = [dict(v, id=k) for k, v in ups.items()]
    writes = []
    for u in ups:
        aid = u.pop("id", None) or u.pop("doc_id", None)
        if not aid or aid not in alerts:
            continue
        u = u.get("data", u)
        u["settled_at"] = now
        alerts[aid].update(u)
        writes.append({"op": "update", "collection": "alerts", "doc_id": aid, "data": u})
    return writes


# ------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description="One Memento Mori scan without AI.")
    ap.add_argument("--state", required=True, help="folder with alerts.json, promos.json, calibration.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="hourly", choices=["hourly", "late", "news", "button"])
    ap.add_argument("--feed", help="use this saved feed.json instead of calling the odds API (testing)")
    ap.add_argument("--players", help="use saved <sport>-players.json files from this folder (testing)")
    ap.add_argument("--box-cache", default=os.path.join(ROOT, ".box_cache"))
    ap.add_argument("--focus")
    ap.add_argument("--no-grade", action="store_true")
    a = ap.parse_args(argv)

    t0 = now = now_ms()
    a.out, a.state = os.path.abspath(a.out), os.path.abspath(a.state)
    a.box_cache = os.path.abspath(a.box_cache)
    work = a.out
    os.makedirs(work, exist_ok=True)
    alerts = load_json(os.path.join(a.state, "alerts.json"), {})
    promos = load_json(os.path.join(a.state, "promos.json"), {})
    cal = load_json(os.path.join(a.state, "calibration.json"), {})

    feed = load_json(a.feed, {}) if a.feed else run_feed(work, a.source, a.focus)
    slates = [s for s in feed.get("slates") or [] if s.get("sport") not in OFF_SPORTS]
    if a.players:
        base = {}
        for f in glob.glob(os.path.join(a.players, "*-players*.json")):
            sport = os.path.basename(f).split("-")[0]
            for n, b in (load_json(f, {}).get("baselines") or {}).items():
                base[(sport, norm_name(n))] = b
    else:
        base = build_players(work, a.box_cache)
    attach = attach_baselines(slates, base)
    promo_list, dpicks = slate_promos(promos, now)
    dnotes = place_discounted(slates, dpicks)
    tickets, positions = open_inputs(alerts, now)
    slate = {"slates": slates, "promos": promo_list, "open_tickets": tickets, "open_positions": positions,
             "config": {"ud_payouts": "champions_ca", "pp_payouts": ["power", "flex"]}}
    if cal.get("trust") or cal.get("factors"):
        slate["calibration"] = {"trust": cal.get("trust") or {}, "factors": cal.get("factors") or {}}
    dump(os.path.join(work, "slate.json"), slate)

    r = subprocess.run([sys.executable, "edge_engine.py", os.path.join(work, "slate.json"), "--out",
                        os.path.join(work, "results.json")], cwd=ENGINE, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:], sep="\n")
    if r.returncode != 0:
        dump(os.path.join(work, "scan_latest.json"), {"status": "failed", "finished_at": now_ms(),
                                                      "summary": "The engine failed on this slate."})
        raise SystemExit("edge_engine.py failed")
    res = load_json(os.path.join(work, "results.json"), {})

    slate_games = {}
    for sl in slates:
        for g in sl.get("games") or []:
            st = g.get("start")
            if st:
                slate_games[g["id"]] = int(datetime.fromisoformat(st.replace("Z", "+00:00")).timestamp() * 1000)
    writes, new_ids = diff_alerts(res.get("alerts") or [], alerts, res, slate_games, now, a.source)

    for pid, note in dnotes.items():
        writes.append({"op": "update", "collection": "promos", "doc_id": pid,
                       "data": {"scan_eval": {"checked_at": now, "p": None, "ev": None, "used_in": None, "note": note}}})

    finished = now_ms()
    n_new = len(new_ids)
    summary = (f"{n_new} new pick{'s' if n_new != 1 else ''}." if n_new else "No good edge right now.") \
        if slate_games else "No games in progress or in the next 24 hours."
    latest = {"status": "done", "source": a.source, "started_at": t0, "finished_at": finished, "progress": 1,
              "phase": "Done", "duration_ms": finished - t0, "alerts": n_new, "summary": summary,
              "closest": res.get("closest_overall"), "closest_core": res.get("closest"),
              "closest_safe": None, "closest_risky": None,
              "exposure": {"open": (res.get("exposure") or {}).get("open"),
                           "blocked": len((res.get("exposure") or {}).get("blocked") or [])},
              "coverage": (res.get("coverage") or {}).get("total"), "leans": res.get("leans") or [],
              "moneylines": res.get("moneylines") or [], "alt_edges": res.get("alt_edges") or [],
              "arbs": (res.get("arbs") or [])[:10], "middles": res.get("middles") or [],
              "credits_remaining": (feed.get("feed") or {}).get("credits_remaining"),
              "runner": {"baselines": attach, "engine": "github-actions"}}

    if not a.no_grade:
        gw = grade(work, alerts, now)
        writes += gw
        latest["graded"] = len(gw)

    dump(os.path.join(work, "writes.json"), writes)
    dump(os.path.join(work, "scan_latest.json"), latest)
    dump(os.path.join(work, "feed_summary.json"), feed.get("feed") or {})
    # keep only the last 10 days in the state file
    keep = {k: v for k, v in alerts.items() if v.get("created", 0) >= now - 10 * 86400e3}
    dump(os.path.join(a.state, "alerts.json"), keep)
    lines = []
    for aid in new_ids:
        d = alerts[aid]
        lines.append(f"{d['bet']} ({d['platform']}, {d['odds']}). {d['reasons']} Starts {d.get('start', '')}.")
    with open(os.path.join(work, "notify.txt"), "w") as f:
        f.write("\n\n".join(lines))
    print(f"scan done: {summary} writes={len(writes)} baselines={attach}")


if __name__ == "__main__":
    main()
