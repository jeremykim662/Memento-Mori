#!/usr/bin/env python3
"""Closing-line value (CLV) and leg-level records for the edge engine.

Why: two weeks of win/loss results can't tell a real edge from luck (it takes thousands of
bets). Whether a bet beat the price the market settled on just before the game (the
"close") can, within a few weeks. Every scan therefore keeps the latest sharp price of every
leg it priced, per game, until the game starts; the last one before the start is the close.

Subcommands (all files are JSON; nothing here touches the network except `record`, which
grades finished games through grader.py / ESPN):

  snapshot --results results.json [--prev closing.json [closing-2.json ...]] --out closing.json [--now ISO]
      Merge this run's prices into the closing snapshot. Games not yet started are
      overwritten with this run's prices; started games keep their last pregame prices
      (their close). Games that started more than --keep-days (default 2) ago are dropped.
      Output is split into closing.json, closing-2.json, ... when it would pass ~230 KB
      (the site database takes 256 KB per document); --prev / --closing take all shards.

  attach --alerts alerts.json --closing closing.json --out updates.json [--now ISO]
      For alerts whose games have all started and that have no "clv" yet: each leg's closing
      DraftKings price and closing sharp chance, the leg's CLV, and the ticket's. Output is a
      list of {"id", "data"} merges for the alert docs.

  record --closing closing.json --out leggrades.json [--now ISO] [--graded-out closing.json]
      Grade every leg and pick of the finished games in the snapshot (not just alerted ones)
      and write compact records for calibration: {g, s, l, m, p, pm, pmod, o, co, cp, r}.
      Games graded are marked so they are not graded twice.

CLV (positive = the ticket was still worth more than it cost at the close): the ticket's
expected value at the sharp market's closing price. DraftKings: product of (closing sharp
chance x decimal taken) - 1. Pick'em: multiplier x product of closing market chances - 1.
Each alert also gets gap_h (hours from the alert to its close); "no_gap" alerts (priced by the
same snapshot that became the close) are left out of the measure.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timedelta, timezone


def dec(american) -> float | None:
    try:
        a = float(american)
    except (TypeError, ValueError):
        return None
    if -100 < a < 100:
        return None
    return 1 + (a / 100 if a > 0 else 100 / -a)


def amer(d: float | None) -> int | None:
    if d is None or d <= 1:
        return None
    return int(round((d - 1) * 100)) if d >= 2 else int(round(-100 / (d - 1)))


def parse_time(s) -> datetime | None:
    if not s:
        return None
    try:
        t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def now_arg(s) -> datetime:
    return parse_time(s) or datetime.now(timezone.utc)


def load(path, default=None):
    if not path:
        return default
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, separators=(",", ":"))


MAX_DOC_BYTES = 230_000   # the site's database takes documents up to 256 KB


def shard_path(path: str, i: int) -> str:
    """closing.json -> closing.json, closing-2.json, closing-3.json, ..."""
    if i == 1:
        return path
    stem, dot, ext = path.rpartition(".")
    return f"{stem}-{i}.{ext}" if dot else f"{path}-{i}"


def dump_sharded(head: dict, key: str, items, path: str, max_bytes: int = MAX_DOC_BYTES) -> list:
    """Write head + items under `key` (a dict or a list) split across files that each stay
    under max_bytes. Returns the paths written (one when it fits)."""
    is_dict = isinstance(items, dict)
    seq = list(items.items()) if is_dict else list(items)
    base = len(json.dumps(head, separators=(",", ":"))) + 64
    parts, cur, size = [], [], base
    for it in seq:
        n = len(json.dumps(it, separators=(",", ":"))) + 2
        if cur and size + n > max_bytes:
            parts.append(cur)
            cur, size = [], base
        cur.append(it)
        size += n
    parts.append(cur)
    out = []
    for i, part in enumerate(parts, 1):
        doc = dict(head, part=i, parts=len(parts))
        doc[key] = dict(part) if is_dict else part
        p = shard_path(path, i)
        dump(doc, p)
        out.append(p)
    return out


def load_closing(paths) -> dict:
    """Merge closing snapshot shards (missing files are skipped). Only the shards of the newest
    snapshot are used: a shard left over from an older, bigger snapshot (a closing-N file or
    doc that wasn't deleted) would otherwise bring back or overwrite games."""
    loaded = [d for d in (load(p) for p in paths or []) if d]
    # An "overlay" doc (cache "closing-lines-late", written by close_check.py between scans)
    # holds only the legs it re-priced; it is merged on top leg by leg, newest price wins.
    over = [d for d in loaded if d.get("overlay")]
    docs = [d for d in loaded if not d.get("overlay")]
    stamps = [d.get("updated_at") for d in docs if d.get("updated_at")]
    newest = max(stamps) if stamps else None
    games = {}
    for d in docs:
        if newest is None or d.get("updated_at") in (None, newest):
            games.update(d.get("games") or {})
    for d in over:
        merge_overlay(games, d.get("games") or {})
    return {"updated_at": newest, "games": games}


def merge_overlay(games: dict, over: dict) -> None:
    """Merge re-priced legs into a snapshot's games in place: a leg or pick is replaced only by
    a price taken later (its "t"); games the snapshot lacks are added."""
    for gid, og in over.items():
        g = games.get(gid)
        if g is None:
            games[gid] = json.loads(json.dumps(og))
            continue
        g = games[gid] = dict(g)
        for k in ("start", "sport"):
            if not g.get(k) and og.get(k):
                g[k] = og[k]
        for kind in ("legs", "picks"):
            cur = dict(g.get(kind) or {})
            for name, x in (og.get(kind) or {}).items():
                old = cur.get(name)
                if old is None or (parse_time(x.get("t")) or datetime.min.replace(tzinfo=timezone.utc)) > \
                        (parse_time(old.get("t")) or datetime.min.replace(tzinfo=timezone.utc)):
                    cur[name] = dict(x, rec=old.get("rec")) if old and old.get("rec") else x
            g[kind] = cur


def _r(x, k=4):
    return None if x is None else round(float(x), k)


# --------------------------------------------------------------------------------------
# snapshot
# --------------------------------------------------------------------------------------

def snapshot(results: dict, prev: dict | None, now: datetime, keep_days: float = 2.0) -> dict:
    prev = prev or {}
    games = dict(prev.get("games") or {})
    starts = {str(g.get("game")): g.get("start") for g in results.get("games") or []}
    sports = {str(g.get("game")): g.get("sport") for g in results.get("games") or []}
    # Pre-priced legs (tennis) have no game diagnostics; the moneyline board carries their start.
    for m in results.get("moneylines") or []:
        gid = str(m.get("game"))
        if m.get("start") and not starts.get(gid):
            starts[gid] = m["start"]
        if m.get("sport") and not sports.get(gid):
            sports[gid] = m["sport"]
    stamp = now.isoformat().replace("+00:00", "Z")
    fresh: dict = {}
    for s in results.get("singles") or []:
        if s.get("live") or s.get("odds") is None:
            continue
        gid = str(s["game"])
        e = fresh.setdefault(gid, {"legs": {}, "picks": {}})
        e["legs"][s["label"]] = {"o": s["odds"], "pm": _r(s.get("p_market")), "p": _r(s.get("p")),
                                 "pmod": _r(s.get("p_model")), "m": s.get("market"),
                                 "c": bool(s.get("checked")), "s": s.get("sport"), "t": stamp}
    for pk in results.get("picks_priced") or []:
        gid = str(pk["game"])
        e = fresh.setdefault(gid, {"legs": {}, "picks": {}})
        e["picks"][pk["label"]] = {"pl": pk.get("platform"), "pm": _r(pk.get("p_mkt")), "p": _r(pk.get("p")),
                                   "pmod": _r(pk.get("p_model")), "c": bool(pk.get("checked")), "s": pk.get("sport"),
                                   "t": stamp}
    for gid, e in fresh.items():
        st = parse_time(starts.get(gid)) or parse_time((games.get(gid) or {}).get("start"))
        if st is not None and st <= now:
            continue        # started: the stored pregame prices are its close
        old = games.get(gid) or {}
        # Keep legs this run didn't price (a prop pulled late keeps its last price), except a
        # line this run priced at a NEW number: the old number is superseded, so it is dropped
        # and a pick on it reads as "line moved" (Dec 3, 2026: keeping it hid every line move;
        # 0 of 795 legs had recorded one).
        legs = {k: v for k, v in (old.get("legs") or {}).items() if not _superseded(k, e["legs"])}
        legs.update(e["legs"])
        picks = {k: v for k, v in (old.get("picks") or {}).items() if not _superseded(k, e["picks"])}
        picks.update(e["picks"])
        games[gid] = {"start": starts.get(gid) or old.get("start"), "sport": sports.get(gid) or old.get("sport"),
                      "at": stamp, "legs": legs, "picks": picks, "graded": old.get("graded", False)}
    cutoff = now - timedelta(days=keep_days)
    games = {gid: g for gid, g in games.items()
             if (parse_time(g.get("start")) or parse_time(g.get("at")) or now) >= cutoff}
    return {"updated_at": stamp, "games": games}


# --------------------------------------------------------------------------------------
# attach
# --------------------------------------------------------------------------------------

def _leg_list(alert: dict) -> list:
    if alert.get("legs_detail"):
        return alert["legs_detail"]
    return [l if isinstance(l, dict) else {"name": l} for l in alert.get("legs") or []]


UNCHECKED_EXTRA = 0.015   # a pick priced from DraftKings alone counts 1.5 points lower (as in the engine)
MIN_GAP_MIN = 10          # an alert priced by the same snapshot that became its close has no CLV to measure
MAX_LEAD_H = 1.5          # closes taken more than this long before the start don't count in the KPI


def _entry_mult(a: dict) -> float | None:
    for k in ("multiplier", "decimal"):
        try:
            if a.get(k) is not None and float(a[k]) > 1:
                return float(a[k])
        except (TypeError, ValueError):
            pass
    m = str(a.get("odds") or "").rstrip("xX")
    try:
        return float(m) if float(m) > 1 else None
    except ValueError:
        return None


def _leg_times(row: dict, c: dict | None, snap: dict, created: datetime | None) -> None:
    """When this leg's close was taken: minutes after the alert and minutes before the start. A
    close counts as "measured" when it is a real later price: at least MIN_GAP_MIN after the alert."""
    t = parse_time((c or {}).get("t") or (snap.get("at") if c else None))
    if t is None:
        return
    st = parse_time(snap.get("start"))
    row["t"] = t.isoformat().replace("+00:00", "Z")
    if created is not None:
        row["gap_min"] = round((t - created).total_seconds() / 60)
    if st is not None:
        row["lead_min"] = round((st - t).total_seconds() / 60)
    row["measured"] = bool(created is not None and (t - created).total_seconds() >= MIN_GAP_MIN * 60
                           and row.get("close_p_mkt") is not None)


_LBL_DK = re.compile(r"^(?P<head>.+ [A-Z0-9_+]+) (?P<side>Over|Under) (?P<line>[\d.]+)$")
_LBL_PICK = re.compile(r"^(?P<head>.+) (?P<side>More|Less|Higher|Lower) (?P<line>[\d.]+) (?P<tail>[A-Z0-9_+]+)\b")


_LBL_TOT = re.compile(r"^(?P<side>Over|Under) (?P<line>[\d.]+)$")
_LBL_SPR = re.compile(r"^(?P<head>.+?) (?P<line>[+-][\d.]+)$")


def _line_key(name: str):
    """((kind, head, side, tail), line) of a label that carries a line, or None. Game totals
    ("Over 224.5") and spreads ("Boston Celtics -3.5") are keyed within their game."""
    for kind, rx in (("dk", _LBL_DK), ("pick", _LBL_PICK), ("total", _LBL_TOT)):
        m = rx.match(name or "")
        if m:
            d = m.groupdict()
            return (kind, d.get("head") or "", d["side"], d.get("tail") or ""), float(d["line"])
    m = _LBL_SPR.match(name or "")
    if m:
        return ("spread", m.group("head"), "spread", ""), float(m.group("line"))
    return None


def _superseded(old_name: str, fresh: dict) -> bool:
    """True when this run priced the same player/stat/side (or game total side, or team spread)
    at a different line and not at the old one."""
    if old_name in fresh:
        return False
    k = _line_key(old_name)
    if not k:
        return False
    return any((fk := _line_key(f)) and fk[0] == k[0] and fk[1] != k[1] for f in fresh)


def _moved_line(name: str, priced: dict) -> dict | None:
    """The leg's exact line is gone from the closing snapshot: if the same player, stat and side
    (or game total side, or team spread) is there at another line, the market moved. Records the
    new line and whether the move was toward the pick (an over whose line went up, an under
    whose line went down, a spread that grew for that team), instead of dropping the leg."""
    k = _line_key(name)
    if not k:
        return None
    (kind, _, side, _), line = k
    for other in priced:
        o = _line_key(other)
        if o and o[0] == k[0] and o[1] != line:
            new = o[1]
            if kind == "spread":
                toward = new < line
            else:
                toward = (new > line) if side in ("Over", "More", "Higher") else (new < line)
            return {"line_moved": True, "close_line": new, "line_for": toward}
    return None


def attach(alerts: list, closing: dict, now: datetime) -> list:
    """Closing-line value per alert (Oct 30, 2026 review): the ticket's expected value at the
    CLOSE, i.e. what the bet was worth against the sharp market's final price.
      DraftKings single or parlay: product over legs of (closing sharp chance x decimal taken) - 1.
      Pick'em entry (all-hit payout): multiplier x product of closing market chances - 1.
    "gap_h" is the hours from the alert to the snapshot that became its close; an alert whose
    close is the very snapshot it was priced from ("no_gap") is left out of the measure."""
    games = (closing or {}).get("games") or {}
    out = []
    for a in alerts:
        if not isinstance(a, dict) or a.get("clv") is not None or a.get("model") == "live":
            continue
        legs = _leg_list(a)
        if not legs:
            continue
        gids = [str(l.get("game")) for l in legs]
        snaps = [games.get(g) for g in gids]
        if any(s is None for s in snaps):
            if all(s is None for s in snaps):
                continue
            missing = [g for g, s in zip(gids, snaps) if s is None]
            out.append({"id": a["id"], "data": {"clv": {"status": "no_close", "missing_games": missing}}})
            continue
        starts = [parse_time(s.get("start")) for s in snaps]
        if any(st is None or st > now for st in starts):
            continue        # not every game has started: the close isn't in yet
        pickem = a.get("kind") in ("underdog", "prizepicks") or a.get("platform") in ("Underdog", "PrizePicks")
        rows, factors, ok = [], [], True
        leg_t, leg_start = [], []
        created_dt = (datetime.fromtimestamp(float(a["created"]) / 1000, timezone.utc)
                      if a.get("created") else None)
        for l, s in zip(legs, snaps):
            name = l.get("name")
            if pickem:
                c = (s.get("picks") or {}).get(name)
                row = {"name": name, "close_p_mkt": c.get("pm") if c else None}
                if c and c.get("pm") is not None:
                    # Same basis as the alert: the DraftKings-only penalty follows how the pick was
                    # priced when alerted, so a pick losing its sharp check at the close doesn't
                    # create 1.5 points of artificial CLV.
                    checked_then = l.get("checked") if l.get("checked") is not None else c.get("c")
                    pe = c["pm"] - (0.0 if checked_then else UNCHECKED_EXTRA)
                    factors.append(pe)
                    leg_t.append(parse_time(c.get("t") or s.get("at")))
                    leg_start.append(parse_time(s.get("start")))
                    if l.get("p_mkt") is not None:
                        row["move"] = round(c["pm"] - float(l["p_mkt"]), 4)
                else:
                    ok = False
                _leg_times(row, c, s, created_dt)
                if row.get("measured") and row.get("move") is not None:
                    row["edge_at_close"] = row["move"]          # change in the pick's market chance
            else:
                c = (s.get("legs") or {}).get(name)
                d_taken = dec(l.get("odds"))
                row = {"name": name, "closing_odds": c.get("o") if c else None,
                       "close_p_mkt": c.get("pm") if c else None}
                if c and d_taken and c.get("pm") is not None and c.get("c"):
                    factors.append(c["pm"] * d_taken)
                    leg_t.append(parse_time(c.get("t") or s.get("at")))
                    leg_start.append(parse_time(s.get("start")))
                    row["ev_at_close"] = round(c["pm"] * d_taken - 1, 4)
                else:
                    ok = False
                dc = dec(c.get("o")) if c else None
                if dc and d_taken:
                    row["price_move"] = round(d_taken / dc - 1, 4)
                _leg_times(row, c, s, created_dt)
                if row.get("measured") and row.get("ev_at_close") is not None:
                    row["edge_at_close"] = row["ev_at_close"]   # the leg's value at the closing fair price
            if c is None:
                moved = _moved_line(name, (s.get("picks") if pickem else s.get("legs")) or {})
                if moved:
                    row.update(moved)
            rows.append(row)
        # When was the close taken relative to the alert?
        created = a.get("created")
        # Each leg's own close time (when that leg was last priced), not the game's: a late pass
        # that reprices some of a game's lines must not make an unrepriced leg look closed later.
        gap_h = lead_h = None
        if leg_t and all(leg_t):
            if created:
                gap_h = round((min(leg_t).timestamp() * 1000 - float(created)) / 3.6e6, 2)
            if all(leg_start):
                lead_h = round(max((st - lt).total_seconds() for st, lt in zip(leg_start, leg_t)) / 3600, 2)
        if ok and factors:
            if pickem:
                mult = _entry_mult(a)
                # Same basis as the alert's EV: outcomes where a pick is voided are break-even.
                pv = 1.0 - float(a.get("p_void") or 0.0)
                value = pv * (mult * math.prod(factors) - 1) if mult else None
            else:
                value = math.prod(factors) - 1
        else:
            value = None
        status = ("no_gap" if gap_h is not None and gap_h * 60 < MIN_GAP_MIN else "ok") if value is not None \
            else ("partial" if factors else "no_sharp_close")
        # The KPI only counts closes taken near the start (lead_h <= MAX_LEAD_H): a "close" hours
        # before the game is just another price.
        kpi = status == "ok" and lead_h is not None and lead_h <= MAX_LEAD_H
        # Leg by leg (Nov 25, 2026 review): one leg nobody re-priced used to void the whole ticket's
        # reading (98 of 177 "no_gap" tickets had a leg with a real later price). Each leg now says
        # whether its own close is a real later price ("measured"), and the ticket carries the
        # count and the average over its measured legs, whatever the ticket's own status.
        meas = [r for r in rows if r.get("measured")]
        edges = [r["edge_at_close"] for r in meas if r.get("edge_at_close") is not None]
        data = {"leg_clv": rows,
                "clv": {"status": status, "kind": "ev_at_close", "mean": None if value is None else round(value, 4),
                        "alert_ev": a.get("ev_market", a.get("ev")), "gap_h": gap_h, "lead_h": lead_h,
                        "kpi": kpi, "legs_with_close": len(factors), "legs": len(legs),
                        "legs_measured": len(meas),
                        "legs_line_moved": sum(1 for r in rows if r.get("line_moved")),
                        "leg_edge_mean": round(sum(edges) / len(edges), 4) if edges else None}}
        if not pickem:
            ds = [dec(r.get("closing_odds")) for r in rows]
            if ds and all(ds):
                data["closing_odds"] = amer(math.prod(ds))
        out.append({"id": a["id"], "data": data})
    return out


# --------------------------------------------------------------------------------------
# record (grade every priced leg of finished games)
# --------------------------------------------------------------------------------------

def record(closing: dict, now: datetime, grade_legs=None, wait_hours: float = 4.0) -> tuple:
    if grade_legs is None:
        sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")
        from grader import grade_legs as _gl  # noqa: E402
        grade_legs = _gl
    games = (closing or {}).get("games") or {}
    todo, meta = [], {}
    for gid, g in games.items():
        st = parse_time(g.get("start"))
        if g.get("graded") or st is None or st > now - timedelta(hours=wait_hours):
            continue
        for kind in ("legs", "picks"):
            for name, x in (g.get(kind) or {}).items():
                if x.get("rec"):
                    continue        # already recorded on an earlier run
                key = f"{gid}||{kind}||{name}"
                todo.append({"key": key, "sport": g.get("sport") or x.get("s"), "game": gid,
                             "start": g.get("start"), "label": name})
                meta[key] = (gid, kind, name, x)
    if not todo:
        return [], closing, {"graded_games": 0, "legs": 0}
    res = grade_legs(todo)
    recs, done_games, pending, recorded = [], set(), set(), set()
    for key, (gid, kind, name, x) in meta.items():
        r = (res or {}).get(key) or {}
        if r.get("result") in (None, "ungraded"):
            # Retry later, but not forever: a leg the grader still can't settle two days
            # after the start (unreadable label, no ESPN match) is given up on.
            st = parse_time(games[gid].get("start"))
            if st is None or st > now - timedelta(days=2):
                pending.add(gid)
            continue
        done_games.add(gid)
        recorded.add((gid, kind, name))
        rec = {"g": gid, "s": x.get("s"), "l": name, "m": x.get("m") or "PICK", "p": x.get("p"),
               "pm": x.get("pm"), "c": x.get("c"), "r": r["result"], "a": r.get("actual")}
        if kind == "legs":
            rec.update(o=x.get("o"), pmod=x.get("pmod"))
        else:
            rec.update(pl=x.get("pl"), pmod=x.get("pmod"))
        rec["t"] = x.get("t") or games[gid].get("at")
        recs.append(rec)
    new = dict(closing)
    new["games"] = dict(games)
    for gid, kind, name in recorded:      # mark each recorded leg so a re-run never repeats it
        g = new["games"][gid] = dict(new["games"][gid])
        g[kind] = dict(g.get(kind) or {})
        g[kind][name] = dict(g[kind][name], rec=True)
    attempted = {m[0] for m in meta.values()}
    for gid in attempted - pending:
        new["games"][gid] = dict(new["games"][gid], graded=True)
    return recs, new, {"graded_games": len(done_games - pending), "legs": len(recs)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("--results", required=True)
    s.add_argument("--prev", nargs="*", default=[], help="previous snapshot shard(s)")
    s.add_argument("--out", required=True)
    s.add_argument("--now")
    s.add_argument("--keep-days", type=float, default=2.0)
    t = sub.add_parser("attach")
    t.add_argument("--alerts", required=True)
    t.add_argument("--closing", nargs="+", required=True, help="snapshot shard(s)")
    t.add_argument("--out", required=True)
    t.add_argument("--now")
    r = sub.add_parser("record")
    r.add_argument("--closing", nargs="+", required=True, help="snapshot shard(s)")
    r.add_argument("--out", required=True)
    r.add_argument("--graded-out")
    r.add_argument("--now")
    a = ap.parse_args(argv)
    now = now_arg(a.now)
    if a.cmd == "snapshot":
        snap = snapshot(load(a.results, {}), load_closing(a.prev), now, a.keep_days)
        files = dump_sharded({"updated_at": snap["updated_at"]}, "games", snap["games"], a.out)
        print(f"closing snapshot: {len(snap['games'])} games in {len(files)} file(s): {' '.join(files)}")
    elif a.cmd == "attach":
        alerts = load(a.alerts, [])
        if isinstance(alerts, dict):
            alerts = alerts.get("alerts") or list(alerts.values())
        ups = attach(alerts, load_closing(a.closing), now)
        dump(ups, a.out)
        ok = sum(1 for u in ups if (u["data"].get("clv") or {}).get("status") in ("ok", "partial"))
        print(f"clv: {len(ups)} alert updates ({ok} with a sharp close)")
    else:
        recs, new, info = record(load_closing(a.closing), now)
        files = dump_sharded({"created": now.isoformat().replace("+00:00", "Z")}, "legs", recs, a.out)
        msg = f"leg records: {info['legs']} legs from {info['graded_games']} finished games in {' '.join(files)}"
        if a.graded_out:
            gf = dump_sharded({"updated_at": new.get("updated_at")}, "games", new.get("games") or {}, a.graded_out)
            msg += f"; snapshot with graded marks: {' '.join(gf)}"
        print(msg)


if __name__ == "__main__":
    main()
