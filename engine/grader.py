#!/usr/bin/env python3
"""Deterministic bet grader for the edge engine, using ESPN's free JSON API (no key).

Library:
    grade_legs(legs, cache_dir=None) -> {key: {"result", "actual", "final", ["reason"]}}
        legs: [{"key", "sport", "game", "start", "label"}]; optional "after" (ISO time /
        epoch ms: the bet was made then, take the first matching game from then on) and
        "window_days" (how many days to search forward from "after"/"start").
    grade_alert(alert, leg_grades) -> {"result", ["payout_mult"], "leg_results", "final"} | None
    alert_legs(alert) -> the grade_legs input for one alert doc (keys match grade_alert).

CLI:
    python3 grader.py alerts --in alerts.json --out updates.json [--cache DIR] [--all]
    python3 grader.py legs   --in legs.json   --out grades.json  [--cache DIR]

Results: "won" | "lost" | "push" | "void" | "ungraded".
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import threading
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # edge_engine.py sits next to this file
try:
    from edge_engine import PICKEM_PAYOUTS  # noqa: E402
except Exception:  # pragma: no cover - engine missing: keep a copy so grading still works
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

ET = ZoneInfo("America/New_York")
PT = ZoneInfo("America/Los_Angeles")

# ---------------------------------------------------------------------------------------
# ESPN (copied from v2/odds_feed.py so this file stands alone)
# ---------------------------------------------------------------------------------------
ESPN = "https://site.api.espn.com/apis"
ESPN_PATH = {"nfl": "football/nfl", "ncaaf": "football/college-football",
             "nba": "basketball/nba", "wnba": "basketball/wnba", "nhl": "hockey/nhl",
             "ncaab": "basketball/mens-college-basketball"}
ESPN_SOCCER = {"soccer_epl": "eng.1", "soccer_efl_champ": "eng.2", "soccer_spain_la_liga": "esp.1",
               "soccer_italy_serie_a": "ita.1", "soccer_germany_bundesliga": "ger.1",
               "soccer_france_ligue_one": "fra.1", "soccer_netherlands_eredivisie": "ned.1",
               "soccer_portugal_primeira_liga": "por.1", "soccer_uefa_champs_league": "uefa.champions",
               "soccer_uefa_europa_league": "uefa.europa", "soccer_uefa_europa_conference_league": "uefa.europa.conf",
               "soccer_usa_mls": "usa.1", "soccer_mexico_ligamx": "mex.1"}
# Searched in this order when a soccer leg comes without its league.
SOCCER_LEAGUES = ["uefa.champions", "uefa.europa", "uefa.europa.conf", "eng.1", "esp.1", "ita.1", "ger.1",
                  "fra.1", "mex.1", "usa.1", "eng.2", "ned.1", "por.1"]
TENNIS_TOURS = ["atp", "wta"]
# Team sports tried (in order) when a leg's sport is unknown ("multi" tickets).
TEAM_SPORTS = ["nba", "wnba", "nhl", "nfl", "ncaaf", "ncaab"]

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
_TEAM_WORDS = {"la": "los angeles", "ny": "new york", "st": "saint", "utd": "united"}
# Odds-API name -> ESPN name, where neither is a word subset of the other.
TEAM_ALIASES = {"inter milan": "internazionale", "sporting lisbon": "sporting cp",
                "paris saint germain": "paris saint germain", "psg": "paris saint germain",
                "man united": "manchester united", "man city": "manchester city",
                "wolves": "wolverhampton wanderers", "spurs": "tottenham hotspur",
                "atletico madrid": "atletico madrid", "app state mountaineers": "appalachian state mountaineers",
                "ole miss rebels": "ole miss rebels", "fiu panthers": "florida international panthers",
                "uconn huskies": "connecticut huskies", "hawaii rainbow warriors": "hawaii rainbow warriors",
                "san jose state spartans": "san jose state spartans"}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    s = s.lower().replace(".", "").replace("'", "").replace("’", "").replace("-", " ")
    s = re.sub(r"[()&,]", " ", s)
    return " ".join(w for w in s.split() if w not in _SUFFIXES)


def _tokens(name: str) -> set:
    n = _norm(name)
    n = TEAM_ALIASES.get(n, n)
    words = " ".join(_TEAM_WORDS.get(w, w) for w in n.split()).split()
    return {t for t in words if t not in ("fc", "cf", "sc", "afc", "club", "de", "the", "ac", "fk", "sk", "rc", "cd", "sv")}


def _same_team(a: str, b: str) -> bool:
    if _norm(a) == _norm(b):
        return True
    ta, tb = _tokens(a), _tokens(b)
    if not (ta and tb):
        return False
    if ta <= tb or tb <= ta:
        return True
    # Two shared words only with the same last word (the nickname), so "Los Angeles
    # Clippers" never matches "Los Angeles Lakers".
    na, nb = _norm(a).split(), _norm(b).split()
    return len(ta & tb) >= 2 and na[-1] == nb[-1]


def _same_player(a: str, b: str) -> bool:
    pa, pb = _norm(a).split(), _norm(b).split()
    if not pa or not pb:
        return False
    if pa == pb:
        return True
    return pa[-1] == pb[-1] and pa[0][0] == pb[0][0]


def _num(x):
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


def _split_num(x):
    """'29/40' or '3-8' -> (29.0, 40.0)."""
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*[/-]\s*(\d+(?:\.\d+)?)\s*$", str(x))
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


class ESPNClient:
    """GETs with a per-run memory cache and an optional disk cache. Disk entries are only
    written for data that can't change any more (every event in a scoreboard over, or a
    finished event's summary), so a cache_dir never freezes a game in progress."""

    def __init__(self, cache_dir=None, fetch=None, timeout=15):
        self.mem = {}
        self.cache_dir = cache_dir
        self.fetch = fetch or self._http
        self.timeout = timeout
        self.requests = 0
        self.lock = threading.Lock()
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def _http(self, path):
        req = urllib.request.Request(f"{ESPN}/{path}", headers={"User-Agent": "sage-grader/1.0",
                                                                 "Accept-Encoding": "identity"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def _disk(self, path):
        return os.path.join(self.cache_dir, hashlib.sha1(path.encode()).hexdigest()[:20] + ".json")

    def get(self, path, final_check=None):
        with self.lock:
            if path in self.mem:
                return self.mem[path]
        if self.cache_dir and os.path.exists(self._disk(path)):
            try:
                with open(self._disk(path)) as f:
                    d = json.load(f)
                with self.lock:
                    self.mem[path] = d
                return d
            except (OSError, ValueError):
                pass
        try:
            d = self.fetch(path)
        except Exception as e:  # noqa: BLE001
            d = {"_error": str(e)[:200]}
        with self.lock:
            self.requests += 1
            self.mem[path] = d
        if self.cache_dir and "_error" not in d and final_check and final_check(d):
            try:
                with open(self._disk(path), "w") as f:
                    json.dump(d, f)
            except OSError:
                pass
        return d

    # --- endpoints
    def scoreboard(self, path, date):
        q = f"dates={date.strftime('%Y%m%d')}"
        if path.endswith("college-football"):
            q += "&groups=80&limit=400"
        elif path.endswith("mens-college-basketball"):
            q += "&groups=50&limit=400"     # every Division I game
        elif path.startswith("tennis/"):
            pass
        else:
            q += "&limit=400"
        return self.get(f"site/v2/sports/{path}/scoreboard?{q}", _board_final)

    def summary(self, path, event_id):
        return self.get(f"site/v2/sports/{path}/summary?event={event_id}", _summary_final)


def _board_final(d):
    evs = d.get("events") or []
    if not evs:
        return False
    if any(e.get("groupings") for e in evs):   # tennis: tournament boards keep changing
        return False
    return all((e.get("competitions") or [{}])[0].get("status", e.get("status", {})).get("type", {}).get("state") == "post"
               for e in evs)


def _summary_final(d):
    try:
        return d["header"]["competitions"][0]["status"]["type"]["state"] == "post"
    except (KeyError, IndexError, TypeError):
        return False


# ---------------------------------------------------------------------------------------
# Label parsing
# ---------------------------------------------------------------------------------------
_STAT_WORDS = {
    "PTS": ["pts", "pt", "points", "point"],
    "REB": ["reb", "rebs", "rebounds", "rebound", "totalrebounds"],
    "AST": ["ast", "asts", "assists", "assist"],
    "3PM": ["3pm", "3pt", "3pts", "3ptm", "threes", "three", "3s", "3pointers", "3pointersmade", "threepointers",
            "threepointersmade", "3pointfieldgoals", "3pointfg", "threepointfieldgoalsmade", "3ptmade"],
    "PRA": ["pra", "pts+reb+ast", "points+rebounds+assists", "p+r+a", "pts+rebs+asts", "ptsrebast",
            "pts+ast+reb", "pts+rebs+ast"],
    "PR": ["pr", "pts+reb", "pts+rebs", "points+rebounds", "p+r"],
    "PA": ["pa", "pts+ast", "pts+asts", "points+assists", "p+a"],
    "RA": ["ra", "reb+ast", "rebs+asts", "rebounds+assists", "r+a"],
    "STL": ["stl", "stls", "steals", "steal"],
    "BLK": ["blk", "blks", "blocks", "block"],
    "STL+BLK": ["stl+blk", "blk+stl", "stocks", "steals+blocks", "blocks+steals", "blks+stls", "stls+blks", "sb",
                "stlblk", "blkstl"],
    # Field goals made: NBA/WNBA made baskets, or an NFL kicker's made field goals (the sport decides
    # which box-score column settles it). "made" at the end of a stat is dropped before the lookup.
    "FGM": ["fgm", "fg", "fgs", "fieldgoals", "fieldgoal"],
    "FTM": ["ftm", "ft", "fts", "freethrows", "freethrow", "frees"],
    "KICK_PTS": ["kickpts", "kickingpts", "kickingpoints", "kickpoints", "kickerpoints"],
    "PAT": ["pat", "pats", "xp", "xps", "extrapoints", "extrapoint", "pointsaftertouchdown", "patsmade"],
    "TO": ["to", "tov", "turnovers"],
    "PASS_YDS": ["passyds", "passingyds", "passingyards", "passyards", "passyd", "passingyard"],
    "PASS_TD": ["passtd", "passtds", "passingtd", "passingtds", "passingtouchdowns", "passtouchdowns"],
    "PASS_ATT": ["passatt", "passattempts", "passingattempts", "passatts"],
    "COMP": ["comp", "comps", "completions", "passcompletions", "passingcompletions"],
    "INT": ["int", "ints", "interceptions", "interceptionsthrown", "passint", "passints"],
    "RUSH_YDS": ["rushyds", "rushingyds", "rushingyards", "rushyards", "rushyd"],
    "RUSH_ATT": ["rushatt", "rushattempts", "rushingattempts", "carries", "rushatts"],
    "REC": ["rec", "recs", "receptions", "reception", "catches"],
    "REC_YDS": ["recyds", "receivingyds", "receivingyards", "recyards", "recyd"],
    "RUSH_REC_YDS": ["rush+recyds", "rushing+receivingyards", "rushrecyds", "rush+recyards", "rush+rec_yds",
                     "rushing+receivingyds", "rushrec_yds"],
    "PASS_RUSH_YDS": ["pass+rushyds", "passing+rushingyards", "passrushyds", "pass+rushyards",
                      "passing+rushingyds"],
    "ANY_TD": ["anytd", "anytimetd", "anytimetouchdown", "anytimetouchdowns", "anytimetds", "td", "tds",
               "touchdown", "touchdowns", "anytimetdscorer"],
    "GOALS": ["goals", "goal", "g"],
    "SOG": ["sog", "shotsongoal", "shotongoal"],
    "SAVES": ["saves", "save", "goaliesaves", "sv"],
    "BLOCKS": ["blockedshots", "blockedshot", "bs"],
    "SOT": ["sot", "shotsontarget", "shotontarget"],
    "SHOTS": ["shots", "totalshots", "shot"],
    "ASSISTS": [],
}
_STAT_LOOKUP = {}
for _k, _ws in _STAT_WORDS.items():
    for _w in _ws:
        _STAT_LOOKUP[_w] = _k
for _k in _STAT_WORDS:
    _STAT_LOOKUP.setdefault(_k.lower().replace("_", ""), _k)
_STAT_LOOKUP["3pm"] = "3PM"
_STAT_LOOKUP["stl+blk"] = "STL+BLK"

UNIT = {"PTS": "pts", "REB": "reb", "AST": "ast", "3PM": "3PM", "PRA": "PRA", "PR": "PR", "PA": "PA", "RA": "RA",
        "STL": "stl", "BLK": "blk", "STL+BLK": "stl+blk", "TO": "TO", "PASS_YDS": "pass yds", "PASS_TD": "pass TD",
        "PASS_ATT": "pass att", "COMP": "comp", "INT": "INT", "RUSH_YDS": "rush yds", "RUSH_ATT": "rush att",
        "REC": "rec", "REC_YDS": "rec yds", "RUSH_REC_YDS": "rush+rec yds", "PASS_RUSH_YDS": "pass+rush yds",
        "ANY_TD": "TD", "GOALS": "goals", "SOG": "SOG", "SAVES": "saves", "BLOCKS": "blocks", "SOT": "SOT",
        "SHOTS": "shots", "ASSISTS": "ast", "FGM": "FG made", "FTM": "FT made", "KICK_PTS": "kicking pts",
        "PAT": "XP made"}

_DIR = {"over": "over", "more": "over", "higher": "over", "under": "under", "less": "under", "lower": "under"}
_NUM = re.compile(r"^[+-]?\d+(?:\.\d+)?$|^[+-]?\.\d+$")


def parse_stat(text: str, sport: str | None = None):
    t = (text or "").strip().lower().replace("_", "")
    t = re.sub(r"\s*\+\s*", "+", t)
    t = t.replace("-", "").replace(".", "").replace(" ", "")
    t = re.sub(r"made$", "", t) if t not in ("3pointersmade", "threepointersmade") else t
    st = _STAT_LOOKUP.get(t)
    if st is None:
        return None
    fam = {"wnba": "nba", "ncaab": "nba", "ncaaf": "nfl"}.get(sport or "", sport)
    if fam == "nhl":
        st = {"BLK": "BLOCKS", "SHOTS": "SOG", "ASSISTS": "AST"}.get(st, st)
    elif fam == "soccer":
        st = {"AST": "ASSISTS", "SOG": "SOT"}.get(st, st)
    elif st == "ASSISTS":
        st = "AST"
    return st


def parse_label(label: str, sport: str | None = None) -> dict:
    """Engine or humanized leg label -> {"type": ML|SPREAD|TOTAL|DRAW|BTTS|REG_WIN|REG_DRAW|PROP, ...}
    or {"type": None, "reason"}."""
    s = (label or "").strip()
    s = re.sub(r"^\s*live[:\s]+", "", s, flags=re.I)
    while True:
        s2 = re.sub(r"\s*\([^()]*\)\s*$", "", s)
        if s2 == s:
            break
        s = s2
    s = re.sub(r"\s+", " ", s).strip()
    low = s.lower()
    if low in ("draw", "tie", "the draw", "x"):
        return {"type": "DRAW"}
    m = re.match(r"^(.*?)[\s-]*tie in regulation$", s, re.I)
    if m:
        return {"type": "REG_DRAW"}
    m = re.match(r"^(.+?) (?:in regulation|regulation win|3-way|reg(?:ulation)? ml)$", s, re.I)
    if m:
        return {"type": "REG_WIN", "team": m.group(1).strip()}
    if low.endswith(" draw") or low.endswith(" tie"):
        return {"type": "DRAW"}
    if re.match(r"^(both teams (to )?score|btts( yes)?|both teams score: yes)$", low):
        return {"type": "BTTS", "yes": True}
    if re.match(r"^(both teams (don'?t|do not|not to|won'?t) score|btts no|both teams score: no)$", low):
        return {"type": "BTTS", "yes": False}
    m = re.match(r"^(over|under|o|u)\s*(\d+(?:\.\d+)?)(?:\s+(?:total\s+)?(points|pts|goals|runs|games|total))?$", low)
    if m:
        return {"type": "TOTAL", "side": "over" if m.group(1) in ("over", "o") else "under", "line": float(m.group(2))}
    m = re.match(r"^(?:total\s+)?(over|under)\s+(\d+(?:\.\d+)?)$", low)
    if m:
        return {"type": "TOTAL", "side": m.group(1), "line": float(m.group(2))}
    m = re.match(r"^(.+?) (?:ml|moneyline|to win|win|wins|money line)$", s, re.I)
    if m:
        return {"type": "ML", "team": m.group(1).strip()}
    m = re.match(r"^(.+?) ([+-]\d+(?:\.\d+)?|pk|pick'?em|ev)$", s, re.I)
    if m:
        v = m.group(2).lower()
        line = 0.0 if v in ("pk", "pickem", "pick'em", "ev") else float(v)
        # a player prop never ends in a signed number; still make sure it isn't "X Over +1.5"
        if not re.search(r"\b(over|under|more|less|higher|lower)\b", m.group(1), re.I):
            return {"type": "SPREAD", "team": m.group(1).strip(), "line": line}
    # ---- player props
    toks = s.split(" ")
    idx = None
    for i in range(len(toks) - 1, -1, -1):
        if toks[i].lower() in _DIR and i + 1 < len(toks) and _NUM.match(toks[i + 1]):
            idx = i
            break
    if idx is None:
        # "Player 27.5+ PTS" / "Player 1+ TD" style
        for i, t in enumerate(toks):
            mm = re.match(r"^(\d+(?:\.\d+)?)\+$", t)
            if mm and i > 0:
                stat = parse_stat(" ".join(toks[i + 1:]) or "td", sport)
                if stat:
                    return {"type": "PROP", "player": " ".join(toks[:i]), "stat": stat, "side": "over",
                            "line": float(mm.group(1)) - 0.5}
        return {"type": None, "reason": f"unrecognized label {label!r}"}
    side, line = _DIR[toks[idx].lower()], float(toks[idx + 1])
    pre, post = toks[:idx], toks[idx + 2:]
    stat = player = None
    if post:
        stat = parse_stat(" ".join(post), sport)
        player = " ".join(pre)
    if stat is None:
        for k in range(min(6, len(pre) - 1), 0, -1):
            st = parse_stat(" ".join(pre[-k:]), sport)
            if st:
                stat, player = st, " ".join(pre[:-k])
                break
    if stat is None or not player:
        if not pre and not post:
            return {"type": "TOTAL", "side": side, "line": line}
        return {"type": None, "reason": f"unknown stat in {label!r}"}
    # the site's readable form is "Player: Over 5.5 points"
    return {"type": "PROP", "player": player.strip().rstrip(":").strip(), "stat": stat, "side": side, "line": line}


# ---------------------------------------------------------------------------------------
# Time / dates
# ---------------------------------------------------------------------------------------
def _parse_time(x):
    """ISO string / epoch (s or ms) -> aware UTC datetime, or a date for a bare date string."""
    if x is None or x == "":
        return None
    if isinstance(x, (int, float)):
        v = float(x) / (1000.0 if x > 1e11 else 1.0)
        return dt.datetime.fromtimestamp(v, dt.timezone.utc)
    s = str(x).strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return dt.date.fromisoformat(s)
    if re.match(r"^\d{8}$", s):
        return dt.date(int(s[:4]), int(s[4:6]), int(s[6:]))
    try:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def _event_time(x):
    t = _parse_time(x)
    return t if isinstance(t, dt.datetime) else None


def _plan(leg):
    """-> (dates to search in order, chooser(list of (event_time, ev)) -> ev | None)."""
    start = _parse_time(leg.get("start"))
    after = _parse_time(leg.get("after"))
    win = int(leg.get("window_days") or 0)
    if isinstance(after, dt.datetime):
        d0 = after.astimezone(ET).date()
        days = [d0 + dt.timedelta(days=i) for i in range(-1, (win or 8) + 1)]
        lo = after - dt.timedelta(hours=8)
        if isinstance(start, dt.datetime):
            lo = min(lo, start - dt.timedelta(hours=3))

        def choose(cands):
            ok = sorted([c for c in cands if c[0] and c[0] >= lo], key=lambda c: c[0])
            return ok[0][1] if ok else None
        return days, choose, True
    if isinstance(start, dt.datetime):
        d0 = start.astimezone(ET).date()
        days = [d0, d0 - dt.timedelta(days=1), d0 + dt.timedelta(days=1)]
        days += [d0 + dt.timedelta(days=i) for i in range(2, win + 1)]

        def choose(cands):
            ok = [c for c in cands if c[0] and abs((c[0] - start).total_seconds()) <= (36 + 24 * win) * 3600]
            ok.sort(key=lambda c: abs((c[0] - start).total_seconds()))
            return ok[0][1] if ok else None
        return days, choose, False
    if isinstance(start, dt.date):
        days = [start, start + dt.timedelta(days=1), start - dt.timedelta(days=1)]
        days += [start + dt.timedelta(days=i) for i in range(2, win + 1)]
        order = {d: i for i, d in enumerate(days)}

        def choose(cands):
            ok = []
            for t, ev in cands:
                if t is None:
                    continue
                dd = t.astimezone(ET).date()
                dp = t.astimezone(PT).date()
                rank = min(order.get(dd, 99), order.get(dp, 99))
                if rank < 99:
                    ok.append((rank, t, ev))
            ok.sort(key=lambda c: (c[0], c[1]))
            return ok[0][2] if ok else None
        return days, choose, False
    return [], (lambda c: None), False


# ---------------------------------------------------------------------------------------
# Game parsing and matching
# ---------------------------------------------------------------------------------------
def split_game(game: str):
    """'Away @ Home' -> (away, home, '@'); 'Home vs Away' -> (home, away, 'vs')."""
    g = (game or "").strip()
    if " @ " in g:
        a, h = g.split(" @ ", 1)
        return a.strip(), h.strip(), "@"
    m = re.split(r"\s+(?:vs\.?|v\.?)\s+", g, maxsplit=1, flags=re.I)
    if len(m) == 2:
        return m[0].strip(), m[1].strip(), "vs"
    return None, None, None


def _team_names(c):
    t = c.get("team") or {}
    return [x for x in (t.get("displayName"), t.get("shortDisplayName"), t.get("name"),
                        t.get("location"), t.get("nickname")) if x]


def _matches(name, comp):
    names = _team_names(comp)
    if any(_same_team(name, n) for n in names[:1]):
        return True
    # short ids ("Commanders @ 49ers"): one word equal to the nickname
    nn = _norm(name)
    return any(nn and nn == _norm(n) for n in names[1:])


def _nick(name, comp):
    """Same nickname (last word) as the competitor's display name."""
    a = _norm(name).split()
    b = _norm(((comp.get("team") or {}).get("displayName")) or "").split()
    return bool(a and b) and a[-1] == b[-1] and len(a[-1]) > 3


def _abbr(c):
    t = c.get("team") or {}
    return t.get("abbreviation") or t.get("shortDisplayName") or t.get("displayName") or "?"


def _team_events(board, t1, t2, soccer=False):
    """Events on a scoreboard whose two teams match (t1, t2) in either orientation;
    soccer also takes an event where one team matches and it's the only such event."""
    out, half = [], []
    for e in board.get("events") or []:
        comp = (e.get("competitions") or [{}])[0]
        cs = comp.get("competitors") or []
        if len(cs) != 2:
            continue
        a, b = cs
        if (_matches(t1, a) and _matches(t2, b)) or (_matches(t1, b) and _matches(t2, a)):
            out.append(e)
        elif (_matches(t1, a) and _nick(t2, b)) or (_matches(t1, b) and _nick(t2, a)) or \
                (_matches(t2, a) and _nick(t1, b)) or (_matches(t2, b) and _nick(t1, a)):
            out.append(e)   # one side exact, the other only by nickname ("UMass" / "Massachusetts Minutemen")
        elif soccer and (_matches(t1, a) or _matches(t1, b) or _matches(t2, a) or _matches(t2, b)):
            half.append(e)
    if not out and soccer and len(half) == 1:
        return half
    return out


def _tennis_comps(board, p1, p2):
    out = []
    for ev in board.get("events") or []:
        for g in ev.get("groupings") or [{"competitions": ev.get("competitions", [])}]:
            gname = ((g.get("grouping") or {}).get("displayName") or "").lower()
            if "doubles" in gname:
                continue
            for c in g.get("competitions") or []:
                cs = c.get("competitors") or []
                if len(cs) != 2:
                    continue
                n = [(x.get("athlete") or {}).get("displayName", "") for x in cs]
                if (_same_player(n[0], p1) and _same_player(n[1], p2)) or \
                        (_same_player(n[1], p1) and _same_player(n[0], p2)):
                    out.append(c)
    return out


def _status(e):
    comp = (e.get("competitions") or [e])[0]
    return comp.get("status") or e.get("status") or {}


# ---------------------------------------------------------------------------------------
# Box scores
# ---------------------------------------------------------------------------------------
BB_KEYS = {"points": "PTS", "rebounds": "REB", "assists": "AST", "steals": "STL", "blocks": "BLK",
           "turnovers": "TO", "threePointFieldGoalsMade-threePointFieldGoalsAttempted": "3PM",
           # "9-17": _num reads the made count before the dash
           "fieldGoalsMade-fieldGoalsAttempted": "FGM", "freeThrowsMade-freeThrowsAttempted": "FTM"}
BB_LABELS = {"PTS": "PTS", "REB": "REB", "AST": "AST", "STL": "STL", "BLK": "BLK", "TO": "TO", "3PT": "3PM",
             "FG": "FGM", "FT": "FTM"}
FB_KEYS = {("passing", "passingYards"): "PASS_YDS", ("passing", "passingTouchdowns"): "PASS_TD",
           ("passing", "interceptions"): "INT", ("rushing", "rushingAttempts"): "RUSH_ATT",
           ("rushing", "rushingYards"): "RUSH_YDS", ("rushing", "rushingTouchdowns"): "RUSH_TD",
           ("receiving", "receptions"): "REC", ("receiving", "receivingYards"): "REC_YDS",
           ("receiving", "receivingTouchdowns"): "REC_TD", ("receiving", "receivingTargets"): "TGTS",
           ("kickReturns", "kickReturnTouchdowns"): "KR_TD", ("puntReturns", "puntReturnTouchdowns"): "PR_TD",
           # kickers: "2/3" made/attempted (the made count is read), and total kicking points
           ("kicking", "fieldGoalsMade/fieldGoalAttempts"): "FGM",
           ("kicking", "extraPointsMade/extraPointAttempts"): "PAT", ("kicking", "totalKickingPoints"): "KICK_PTS"}
FB_LABELS = {("passing", "YDS"): "PASS_YDS", ("passing", "TD"): "PASS_TD", ("passing", "INT"): "INT",
             ("rushing", "CAR"): "RUSH_ATT", ("rushing", "YDS"): "RUSH_YDS", ("rushing", "TD"): "RUSH_TD",
             ("receiving", "REC"): "REC", ("receiving", "YDS"): "REC_YDS", ("receiving", "TD"): "REC_TD",
             ("kickReturns", "TD"): "KR_TD", ("puntReturns", "TD"): "PR_TD",
             ("kicking", "FG"): "FGM", ("kicking", "XP"): "PAT", ("kicking", "PTS"): "KICK_PTS"}
NHL_KEYS = {"goals": "GOALS", "assists": "AST", "shotsTotal": "SOG", "blockedShots": "BLOCKS", "saves": "SAVES",
            "goalsAgainst": "GA"}
NHL_LABELS = {"G": "GOALS", "A": "AST", "S": "SOG", "BS": "BLOCKS", "SV": "SAVES", "GA": "GA"}
SOCCER_KEYS = {"totalGoals": "GOALS", "goalAssists": "ASSISTS", "shotsOnTarget": "SOT", "totalShots": "SHOTS",
               "saves": "SAVES"}


def parse_box(sport, summary):
    """{normalized name: {"name", "team", "stats": {STAT: v}, "played": bool}}"""
    out = {}
    fam = {"wnba": "nba", "ncaab": "nba", "ncaaf": "nfl"}.get(sport, sport)
    if fam == "soccer":
        for r in summary.get("rosters") or []:
            team = (r.get("team") or {}).get("displayName")
            for p in r.get("roster") or []:
                ath = p.get("athlete") or {}
                stats = {SOCCER_KEYS[s["name"]]: float(s.get("value") or 0) for s in p.get("stats") or []
                         if s.get("name") in SOCCER_KEYS}
                for k in SOCCER_KEYS.values():
                    stats.setdefault(k, 0.0)
                stats["AST"] = stats["ASSISTS"]
                played = bool(p.get("starter") or p.get("subbedIn"))
                out[_norm(ath.get("displayName"))] = {"name": ath.get("displayName"), "team": team,
                                                      "stats": stats, "played": played}
        return out
    for t in (summary.get("boxscore") or {}).get("players") or []:
        team = (t.get("team") or {}).get("displayName")
        for cat in t.get("statistics") or []:
            keys, labels, cname = cat.get("keys") or [], cat.get("labels") or [], cat.get("name")
            for a in cat.get("athletes") or []:
                ath = a.get("athlete") or {}
                nm = _norm(ath.get("displayName"))
                p = out.setdefault(nm, {"name": ath.get("displayName"), "team": team, "stats": {}, "played": True})
                vals = a.get("stats") or []
                if a.get("didNotPlay") or (fam == "nba" and not vals):
                    p["played"] = False
                    continue
                if fam == "nba":
                    m = [(keys.index(k), st) for k, st in BB_KEYS.items() if k in keys] or \
                        [(labels.index(lb), st) for lb, st in BB_LABELS.items() if lb in labels]
                elif fam == "nfl":
                    m = [(keys.index(k), st) for (c, k), st in FB_KEYS.items() if c == cname and k in keys] or \
                        [(labels.index(lb), st) for (c, lb), st in FB_LABELS.items() if c == cname and lb in labels]
                    if cname == "passing":
                        ck = "completions/passingAttempts"
                        i = keys.index(ck) if ck in keys else (labels.index("C/ATT") if "C/ATT" in labels else None)
                        if i is not None and i < len(vals):
                            c_, a_ = _split_num(vals[i])
                            if c_ is not None:
                                p["stats"]["COMP"], p["stats"]["PASS_ATT"] = c_, a_
                elif fam == "nhl":
                    m = [(keys.index(k), st) for k, st in NHL_KEYS.items() if k in keys] or \
                        [(labels.index(lb), st) for lb, st in NHL_LABELS.items() if lb in labels]
                else:
                    m = []
                for i, st in m:
                    if i < len(vals):
                        v = _num(vals[i])
                        if v is not None:
                            p["stats"][st] = v
    for p in out.values():
        s = p["stats"]
        if fam == "nba":
            for k in ("PTS", "REB", "AST", "3PM", "STL", "BLK", "TO"):
                s.setdefault(k, 0.0)
            # Made baskets and free throws are only settled from their own columns: a box score
            # without them leaves the leg ungraded rather than calling it 0.
            s["PRA"] = s["PTS"] + s["REB"] + s["AST"]
            s["PR"], s["PA"], s["RA"] = s["PTS"] + s["REB"], s["PTS"] + s["AST"], s["REB"] + s["AST"]
            s["STL+BLK"] = s["STL"] + s["BLK"]
        elif fam == "nfl":
            for k in ("PASS_YDS", "PASS_TD", "INT", "RUSH_ATT", "RUSH_YDS", "RUSH_TD", "REC", "REC_YDS", "REC_TD",
                      "KR_TD", "PR_TD", "COMP", "PASS_ATT"):
                s.setdefault(k, 0.0)
            s["ANY_TD"] = s["RUSH_TD"] + s["REC_TD"] + s["KR_TD"] + s["PR_TD"]
            s["RUSH_REC_YDS"] = s["RUSH_YDS"] + s["REC_YDS"]
            s["PASS_RUSH_YDS"] = s["PASS_YDS"] + s["RUSH_YDS"]
            # A kicker with made kicks but no points column: 3 per field goal, 1 per extra point.
            if "KICK_PTS" not in s and ("FGM" in s or "PAT" in s):
                s["KICK_PTS"] = 3 * s.get("FGM", 0.0) + s.get("PAT", 0.0)
        elif fam == "nhl":
            for k in ("GOALS", "AST", "SOG", "BLOCKS"):
                s.setdefault(k, 0.0)
            s["PTS"] = s["GOALS"] + s["AST"]
    return out


DST_TD_KEYS = {("defensive", "defensiveTouchdowns"), ("interceptions", "interceptionTouchdowns"),
               ("kickReturns", "kickReturnTouchdowns"), ("puntReturns", "puntReturnTouchdowns"),
               ("fumbles", "fumblesTouchdowns")}


def _dst_tds(summary, team):
    """Defensive / special-teams touchdowns for a team, from its box score."""
    total, seen = 0.0, False
    for t in (summary.get("boxscore") or {}).get("players") or []:
        if not _same_team(team, (t.get("team") or {}).get("displayName") or ""):
            continue
        seen = True
        for cat in t.get("statistics") or []:
            keys = cat.get("keys") or []
            for c, k in DST_TD_KEYS:
                if cat.get("name") == c and k in keys:
                    i = keys.index(k)
                    for a in cat.get("athletes") or []:
                        vals = a.get("stats") or []
                        if i < len(vals):
                            total += _num(vals[i]) or 0.0
    return total if seen else None


def _in_plays(summary, name):
    """Is the player named in the play-by-play text ("J.Hasley", "Jeremiah Hasley")?"""
    parts = _norm(name).split()
    if len(parts) < 2:
        return False
    first, last = parts[0], parts[-1]
    pat = re.compile(r"\b" + re.escape(first[0]) + r"\.\s?" + re.escape(last) + r"\b|\b" + re.escape(first) + r"\s+"
                     + re.escape(last) + r"\b", re.I)
    drives = (summary.get("drives") or {}).get("previous") or []
    for d in drives:
        for p in d.get("plays") or []:
            t = unicodedata.normalize("NFKD", p.get("text") or "").encode("ascii", "ignore").decode()
            if pat.search(t.replace("'", "")):
                return True
    for p in summary.get("plays") or []:
        t = unicodedata.normalize("NFKD", p.get("text") or "").encode("ascii", "ignore").decode()
        if pat.search(t.replace("'", "")):
            return True
    return False


def find_player(box, name):
    n = _norm(name)
    if n in box:
        return box[n]
    parts = n.split()
    if not parts:
        return None
    cands = [p for k, p in box.items() if k.split() and k.split()[-1] == parts[-1]]
    ini = [p for p in cands if _norm(p["name"]).split()[0][0] == parts[0][0]]
    if len(ini) == 1:
        return ini[0]
    # compressed / hyphenated surnames ("Alexander-Walker" vs "Alexander Walker")
    flat = n.replace(" ", "")
    hits = [p for k, p in box.items() if k.replace(" ", "") == flat]
    if len(hits) == 1:
        return hits[0]
    if len(cands) == 1 and len(parts[-1]) > 3:
        return cands[0]
    return None


# ---------------------------------------------------------------------------------------
# Settlement
# ---------------------------------------------------------------------------------------
def _cmp(v, line, side):
    if v == line:
        return "push"
    return "won" if (v > line) == (side == "over") else "lost"


def _fmt(v):
    return f"{v:g}" if v is not None else "?"


def _complete_set(a, b):
    hi, lo = max(a, b), min(a, b)
    return (hi >= 6 and hi - lo >= 2) or (hi == 7 and lo in (5, 6))


class Grader:
    def __init__(self, cache_dir=None, fetch=None):
        self.espn = ESPNClient(cache_dir, fetch)

    # ---------------- event lookup
    def _paths(self, sport, sport_key, game, label):
        if sport in ESPN_PATH:
            return [(sport, ESPN_PATH[sport])]
        if sport == "soccer" or (sport_key or "").startswith("soccer"):
            if sport_key in ESPN_SOCCER:
                lg = ESPN_SOCCER[sport_key]
                return [("soccer", f"soccer/{lg}")] + [("soccer", f"soccer/{x}") for x in SOCCER_LEAGUES if x != lg]
            return [("soccer", f"soccer/{x}") for x in SOCCER_LEAGUES]
        if sport == "tennis" or (sport_key or "").startswith("tennis"):
            return [("tennis", f"tennis/{t}") for t in TENNIS_TOURS]
        # unknown sport: guess from the game id and label
        a, h, sep = split_game(game)
        if sep == "vs":
            if re.search(r"\bML\b", label or "") and not re.search(r"\b(win|draw)\b", label or "", re.I):
                return [("tennis", f"tennis/{t}") for t in TENNIS_TOURS] + \
                       [("soccer", f"soccer/{x}") for x in SOCCER_LEAGUES]
            return [("soccer", f"soccer/{x}") for x in SOCCER_LEAGUES] + \
                   [("tennis", f"tennis/{t}") for t in TENNIS_TOURS]
        order = list(TEAM_SPORTS)
        pl = parse_label(label)
        if pl.get("type") == "PROP":
            st = pl["stat"]
            if st in ("PASS_YDS", "PASS_TD", "RUSH_YDS", "REC_YDS", "REC", "ANY_TD", "RUSH_ATT", "PASS_ATT",
                      "COMP", "INT", "RUSH_REC_YDS", "PASS_RUSH_YDS", "KICK_PTS", "PAT"):
                order = ["nfl", "ncaaf"]
            elif st in ("SOG", "SAVES", "BLOCKS", "GOALS"):
                order = ["nhl"]
            elif st in ("REB", "3PM", "PRA", "PR", "PA", "RA", "STL", "BLK", "STL+BLK", "TO", "FTM"):
                order = ["nba", "wnba", "ncaab"]
            elif st in ("PTS", "AST"):
                order = ["nba", "wnba", "ncaab", "nhl"]
        return [(s, ESPN_PATH[s]) for s in order]

    def find_event(self, leg):
        """-> (sport, path, event or tennis competition, None) or (None, None, None, reason)."""
        game, label = leg.get("game") or "", leg.get("label") or ""
        sport = (leg.get("sport") or "").lower() or None
        if sport in ("multi", "mixed", "?", ""):
            sport = None
        sport_key = leg.get("sport_key")
        if sport and sport.startswith("soccer_"):
            sport, sport_key = "soccer", sport
        t1, t2, sep = split_game(game)
        if not t1:
            return None, None, None, f"can't read game {game!r}"
        days, choose, _ = _plan(leg)
        if not days:
            return None, None, None, "no start date"
        paths = self._paths(sport, sport_key, game, label)
        # Fetch a path's dates lazily; go date by date (all candidate paths for a date
        # together, first date that matches wins) so the earliest game is found.
        for d in days:
            cands = []
            for sp, path in paths:
                board = self.espn.scoreboard(path, d)
                if sp == "tennis":
                    for c in _tennis_comps(board, t1, t2):
                        cands.append((_event_time(c.get("date") or c.get("startDate")), (sp, path, c)))
                else:
                    for e in _team_events(board, t1, t2, soccer=(sp == "soccer")):
                        cands.append((_event_time(e.get("date")), (sp, path, e)))
            ch = choose(cands)
            if ch:
                return ch[0], ch[1], ch[2], None
        return None, None, None, f"no ESPN game found for {game!r}"

    # ---------------- leg grading
    def grade(self, leg):
        label = leg.get("label") or ""
        sport, path, ev, why = self.find_event(leg)
        if ev is None:
            return {"result": "ungraded", "actual": "", "final": False, "reason": why}
        if sport == "tennis":
            return self._grade_tennis(leg, ev)
        pl = parse_label(label, sport)
        if pl.get("type") is None:
            return {"result": "ungraded", "actual": "", "final": False, "reason": pl.get("reason")}
        st = _status(ev)
        stype = st.get("type") or {}
        name = (stype.get("name") or "").upper()
        if name in ("STATUS_CANCELED", "STATUS_CANCELLED", "STATUS_ABANDONED", "STATUS_FORFEIT"):
            return {"result": "void", "actual": stype.get("description") or "canceled", "final": True}
        if stype.get("state") != "post" or not stype.get("completed", True) or "POSTPONED" in name:
            return {"result": "ungraded", "actual": stype.get("shortDetail") or "", "final": False,
                    "reason": f"game not final ({stype.get('shortDetail') or stype.get('description') or name})"}
        if pl["type"] == "PROP":
            return self._grade_prop(sport, path, ev, pl)
        return self._grade_line(leg, sport, path, ev, pl, st)

    def _sides(self, leg, ev):
        comp = ev["competitions"][0]
        side = {c.get("homeAway"): c for c in comp["competitors"]}
        if "home" not in side or "away" not in side:
            side = {"home": comp["competitors"][0], "away": comp["competitors"][1]}
        return side["home"], side["away"]

    def _team_of(self, team, leg, ev):
        """Label team -> ESPN competitor (via the game id's names when needed)."""
        home, away = self._sides(leg, ev)
        for c in (home, away):
            if _matches(team, c):
                return c
        t1, t2, _ = split_game(leg.get("game"))
        for gname in (t1, t2):
            if gname and _same_team(team, gname):
                for c in (home, away):
                    if _matches(gname, c):
                        return c
                # game matched on one side only (soccer alias): the other one
                other = t2 if gname == t1 else t1
                for c in (home, away):
                    if _matches(other, c):
                        return away if c is home else home
        return None

    def _score_text(self, home, away, hs, as_, extra="", soccer=False):
        if soccer:   # soccer convention: home team first
            return f"{_abbr(home)} {_fmt(hs)}-{_fmt(as_)} {_abbr(away)}{extra}"
        return f"{_abbr(away)} {_fmt(as_)}-{_fmt(hs)} {_abbr(home)}{extra}"

    def _grade_line(self, leg, sport, path, ev, pl, st):
        home, away = self._sides(leg, ev)
        hs, as_ = _num(home.get("score")), _num(away.get("score"))
        if hs is None or as_ is None:
            return {"result": "ungraded", "actual": "", "final": False, "reason": "no score"}
        stype = st.get("type") or {}
        period = int(st.get("period") or 0)
        extra = ""
        if sport == "nhl":
            if period == 4:
                extra = " (OT)"
            elif period >= 5 or "SO" in (stype.get("shortDetail") or ""):
                extra = " (SO)"
        elif sport != "soccer" and period > (2 if sport == "ncaab" else 4) and sport in ("nba", "wnba", "nfl", "ncaaf", "ncaab"):
            extra = " (OT)"
        if sport == "soccer":
            nm = (stype.get("name") or "").upper()
            sd = (stype.get("shortDetail") or stype.get("detail") or "").upper()
            if "AET" in nm or "PEN" in nm or "AET" in sd or "PEN" in sd or period > 2:
                r = self._soccer_90(path, ev, home, away)
                if r is None:
                    return {"result": "ungraded", "actual": self._score_text(home, away, hs, as_, " (AET)", True),
                            "final": False, "reason": "extra time: can't rebuild the 90-minute score"}
                hs, as_ = r
                extra = " (90 min)"
        actual = self._score_text(home, away, hs, as_, extra, soccer=(sport == "soccer"))
        t = pl["type"]
        if t in ("REG_WIN", "REG_DRAW"):
            if sport != "nhl":
                return {"result": "ungraded", "actual": actual, "final": False, "reason": "regulation market outside NHL"}
            hl = [_num(x.get("value")) or 0 for x in home.get("linescores") or []]
            al = [_num(x.get("value")) or 0 for x in away.get("linescores") or []]
            if len(hl) < 3 or len(al) < 3:
                return {"result": "ungraded", "actual": actual, "final": False, "reason": "no period scores"}
            rh, ra = sum(hl[:3]), sum(al[:3])
            actual = self._score_text(home, away, rh, ra, " (regulation)")
            if t == "REG_DRAW":
                return {"result": "won" if rh == ra else "lost", "actual": actual, "final": True}
            c = self._team_of(pl["team"], leg, ev)
            if c is None:
                return {"result": "ungraded", "actual": actual, "final": False, "reason": f"team {pl['team']!r} not in game"}
            mine, theirs = (rh, ra) if c is home else (ra, rh)
            return {"result": "won" if mine > theirs else "lost", "actual": actual, "final": True}
        if t == "TOTAL":
            return {"result": _cmp(hs + as_, pl["line"], pl["side"]), "actual": f"{actual} ({_fmt(hs + as_)} total)",
                    "final": True}
        if t == "DRAW":
            return {"result": "won" if hs == as_ else "lost", "actual": actual, "final": True}
        if t == "BTTS":
            both = hs > 0 and as_ > 0
            return {"result": "won" if both == pl["yes"] else "lost", "actual": actual, "final": True}
        c = self._team_of(pl["team"], leg, ev)
        if c is None:
            return {"result": "ungraded", "actual": actual, "final": False, "reason": f"team {pl['team']!r} not in game"}
        mine, theirs = (hs, as_) if c is home else (as_, hs)
        if t == "ML":
            if mine == theirs:
                # soccer "X win" is a 3-way leg: a draw loses it; 2-way ML ties push
                return {"result": "lost" if sport == "soccer" else "push", "actual": actual, "final": True}
            return {"result": "won" if mine > theirs else "lost", "actual": actual, "final": True}
        if t == "SPREAD":
            m = mine - theirs + pl["line"]
            return {"result": "push" if m == 0 else ("won" if m > 0 else "lost"), "actual": actual, "final": True}
        return {"result": "ungraded", "actual": actual, "final": False, "reason": f"unhandled {t}"}

    def _soccer_90(self, path, ev, home, away):
        sm = self.espn.summary(path, ev["id"])
        kes = sm.get("keyEvents")
        if kes is None:
            return None
        hid, aid = (home.get("team") or {}).get("id"), (away.get("team") or {}).get("id")
        h = a = 0
        for k in kes:
            if not k.get("scoringPlay"):
                continue
            per = (k.get("period") or {}).get("number") or 0
            if per > 2:
                continue
            txt = ((k.get("type") or {}).get("text") or "").lower()
            if "shootout" in txt or "penalty - " in txt and "scored" not in txt and "goal" not in txt:
                continue
            if "own goal" in txt:
                return None   # attribution unclear in the feed
            tid = (k.get("team") or {}).get("id")
            if tid == hid:
                h += 1
            elif tid == aid:
                a += 1
            else:
                return None
        return float(h), float(a)

    def _grade_prop(self, sport, path, ev, pl):
        sm = self.espn.summary(path, ev["id"])
        if "_error" in sm:
            return {"result": "ungraded", "actual": "", "final": False, "reason": f"summary failed: {sm['_error']}"}
        m = re.match(r"^(.+?)\s+(?:d/st|dst|defense|defence|d/st defense)$", pl["player"], re.I)
        if m and sport in ("nfl", "ncaaf") and pl["stat"] == "ANY_TD":
            v = _dst_tds(sm, m.group(1))
            if v is None:
                return {"result": "ungraded", "actual": "", "final": False, "reason": f"team {m.group(1)!r} not in box"}
            return {"result": _cmp(v, pl["line"], pl["side"]), "actual": f"{_fmt(v)} D/ST TD", "final": True}
        box = parse_box(sport, sm)
        if not box:
            return {"result": "ungraded", "actual": "", "final": False, "reason": "no box score"}
        p = find_player(box, pl["player"])
        stat = pl["stat"]
        note = ""
        if p is None and sport in ("nfl", "ncaaf") and _in_plays(sm, pl["player"]):
            # In the play-by-play but no box line (e.g. targeted, no catch): he played, 0.
            p, note = {"name": pl["player"], "played": True, "stats": {}}, " (no box line; in play-by-play)"
        if p is None and sport != "soccer":
            # No line in the stat tables: active/dressed players settle at 0, only a player
            # who did not play is void. Participation comes from his ESPN game log.
            part, why = self.participation(sport, path, ev, pl["player"])
            if part is True:
                p, note = {"name": pl["player"], "played": True, "stats": {}}, " (no box line; played)"
            else:
                return {"result": "void", "actual": "DNP" if part is False else "not in box score",
                        "final": True, "reason": why}
        if p is None or not p["played"]:
            return {"result": "void", "actual": "DNP" if p else "not in box score", "final": True,
                    "reason": "did not play" if p else "not on the game roster"}
        v = p["stats"].get(stat, 0.0 if not p["stats"] else None)
        if v is None:
            return {"result": "ungraded", "actual": "", "final": False, "reason": f"stat {stat} not in ESPN box"}
        if note:
            return {"result": _cmp(v, pl["line"], pl["side"]), "actual": f"{_fmt(v)} {UNIT.get(stat, stat)}",
                    "final": True, "note": note.strip(" ()")}
        if sport == "nhl" and stat == "PTS":
            actual = f"{_fmt(v)} pts ({_fmt(p['stats']['GOALS'])}G {_fmt(p['stats']['AST'])}A)"
        else:
            actual = f"{_fmt(v)} {UNIT.get(stat, stat)}"
        return {"result": _cmp(v, pl["line"], pl["side"]), "actual": actual, "final": True}

    def participation(self, sport, path, ev, name):
        """Did a player missing from the box score take part in this game?
        -> (True | False | None, reason). Looks him up on both teams' ESPN rosters, then
        checks his ESPN game log for this event: listed = he played (even with no stats),
        a game log without it = did not play, no roster/game-log data = None."""
        comp = (ev.get("competitions") or [{}])[0]
        rosters_ok, aid = False, None
        for c in comp.get("competitors") or []:
            tid = (c.get("team") or {}).get("id")
            if not tid:
                continue
            r = self.espn.get(f"site/v2/sports/{path}/teams/{tid}/roster", lambda d: bool(d.get("athletes")))
            ath = r.get("athletes") or []
            if ath:
                rosters_ok = True
            items = [a for grp in ath for a in (grp.get("items") or [] if isinstance(grp, dict) and "items" in grp
                                                else [grp])]
            hits = [a for a in items if _norm(a.get("displayName") or a.get("fullName") or "") == _norm(name)] or \
                   [a for a in items if _same_player(a.get("displayName") or "", name)]
            if len(hits) == 1:
                aid = hits[0].get("id")
                break
        if aid is None:
            return (False, "not on either team's roster") if rosters_ok else (None, "no participation data")
        year = (ev.get("season") or {}).get("year")
        q = f"?season={year}" if year else ""
        eid = str(ev.get("id"))
        gl = self.espn.get(f"common/v3/sports/{path}/athletes/{aid}/gamelog{q}",
                           lambda d: eid in (d.get("events") or {}))
        evs = gl.get("events") or {}
        if eid in evs:
            return True, "played (ESPN game log)"
        if evs:
            return False, "did not play (not in his ESPN game log)"
        return None, "no participation data"

    def _grade_tennis(self, leg, c):
        label = re.sub(r"^\s*live\s+", "", leg.get("label") or "", flags=re.I).strip()
        m = re.match(r"^(.+?) (?:ML|to win|win|moneyline)$", label, re.I)
        if not m:
            return {"result": "ungraded", "actual": "", "final": False, "reason": f"tennis market not graded: {label!r}"}
        who = m.group(1)
        st = (c.get("status") or {}).get("type") or {}
        cs = c["competitors"]
        names = [(x.get("athlete") or {}).get("displayName", "") for x in cs]

        def hit(n):
            nn, ww = _norm(n).split(), _norm(who).split()
            return bool(ww) and (nn == ww or (nn and ww[-1] == nn[-1] and (len(ww) == 1 or ww[0][0] == nn[0][0])))
        mine = [i for i, n in enumerate(names) if hit(n)]
        if len(mine) != 1:
            return {"result": "ungraded", "actual": "", "final": False, "reason": f"player {who!r} not in match"}
        i = mine[0]
        if st.get("state") != "post":
            return {"result": "ungraded", "actual": st.get("shortDetail") or "", "final": False, "reason": "match not final"}
        sets = list(zip([_num(x.get("value")) or 0 for x in cs[0].get("linescores") or []],
                        [_num(x.get("value")) or 0 for x in cs[1].get("linescores") or []]))
        w = [j for j, x in enumerate(cs) if x.get("winner")]
        score = " ".join(f"{int(a)}-{int(b)}" if w and w[0] == 0 else f"{int(b)}-{int(a)}" for a, b in sets)
        name = (st.get("name") or "").upper()
        detail = (st.get("detail") or st.get("description") or "")
        if "WALKOVER" in name or "walkover" in detail.lower():
            return {"result": "void", "actual": "walkover", "final": True}
        if not w:
            return {"result": "ungraded", "actual": score, "final": False, "reason": "no winner flagged"}
        wn = names[w[0]].split()[-1] if names[w[0]] else "?"
        ln = names[1 - w[0]].split()[-1] if names[1 - w[0]] else "?"
        retired = "RETIRED" in name or "ret" in detail.lower()
        if retired:
            # DraftKings: a retirement stands only once a full set has been played.
            if not any(_complete_set(a, b) for a, b in sets):
                return {"result": "void", "actual": f"{ln} retired {score} (no full set)", "final": True}
            actual = f"{wn} d. {ln} {score} ret."
        else:
            actual = f"{wn} d. {ln} {score}"
        return {"result": "won" if w[0] == i else "lost", "actual": actual, "final": True}

    # ---------------- batch
    def prefetch(self, legs):
        """Fetch the first-choice scoreboards for every leg in parallel (cache warm-up)."""
        jobs = set()
        for leg in legs:
            sport = (leg.get("sport") or "").lower()
            days, _, _ = _plan(leg)
            if not days:
                continue
            for sp, path in self._paths(sport if sport not in ("multi", "") else None, leg.get("sport_key"),
                                        leg.get("game"), leg.get("label"))[:2]:
                for d in days[:2]:
                    jobs.add((path, d))
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda j: self.espn.scoreboard(*j), sorted(jobs)))

    def grade_all(self, legs):
        self.prefetch(legs)
        # resolve events first, then pull all needed summaries in parallel
        found = {}
        for leg in legs:
            k = _key(leg)
            found[k] = self.find_event(leg)
        need = set()
        for leg in legs:
            sp, path, ev, _ = found[_key(leg)]
            if ev is not None and sp != "tennis" and _status(ev).get("type", {}).get("state") == "post":
                pl = parse_label(leg.get("label"), sp)
                if pl.get("type") == "PROP" or sp == "soccer":
                    need.add((path, ev["id"]))
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda j: self.espn.summary(*j), sorted(need)))
        out = {}
        for leg in legs:
            try:
                out[_key(leg)] = self.grade(leg)
            except Exception as e:  # noqa: BLE001 - one bad leg never stops the run
                out[_key(leg)] = {"result": "ungraded", "actual": "", "final": False, "reason": f"error: {e!r}"[:200]}
        return out


def _key(leg):
    k = leg.get("key")
    return k if k is not None else f"{leg.get('game')}|{leg.get('label')}"


def grade_legs(legs, cache_dir=None, fetch=None):
    """legs: [{"key", "sport", "game", "start", "label"}] -> {key: {"result", "actual", "final", ["reason"]}}.
    `fetch(path) -> dict` replaces the HTTP call (tests)."""
    return Grader(cache_dir, fetch).grade_all(list(legs))


# ---------------------------------------------------------------------------------------
# Tickets
# ---------------------------------------------------------------------------------------
def american_to_decimal(odds):
    try:
        o = float(odds)
    except (TypeError, ValueError):
        return None
    if o == 0:
        return None
    return 1 + (o / 100.0 if o > 0 else 100.0 / -o)


def _alert_after(alert):
    c = alert.get("created")
    if isinstance(c, (int, float)):
        return dt.datetime.fromtimestamp(c / 1000.0, dt.timezone.utc).isoformat()
    return c


def alert_leg_key(alert, i, leg):
    return f"{alert.get('id', '')}#{i}|{leg.get('game')}|{leg.get('name')}"


def alert_legs(alert):
    """grade_legs input for one alert doc."""
    sport = alert.get("sport")
    out = []
    for i, l in enumerate(alert.get("legs") or []):
        sp = l.get("sport") or (sport if sport not in (None, "multi", "mixed") else None)
        out.append({"key": alert_leg_key(alert, i, l), "sport": sp, "sport_key": l.get("sport_key"),
                    "game": l.get("game"), "label": l.get("name"), "start": l.get("start"),
                    "after": l.get("after") or _alert_after(alert), "window_days": 9})
    return out


def _round(x):
    return float(f"{x:.4f}")


def grade_alert(alert, leg_grades, early_loss=False):
    """Settle one ticket. Returns None while any leg is ungraded (unless early_loss and a
    DraftKings leg already lost)."""
    legs = alert.get("legs") or []
    lr, results = [], []
    for i, l in enumerate(legs):
        g = leg_grades.get(alert_leg_key(alert, i, l))
        if g is None:
            g = leg_grades.get(f"{l.get('game')}|{l.get('name')}")
        res = (g or {}).get("result", "ungraded")
        results.append(res)
        lr.append({"name": l.get("name"), "result": res, "actual": (g or {}).get("actual", "")})
    kind = (alert.get("kind") or "").lower()
    platform = alert.get("platform") or {"underdog": "Underdog", "prizepicks": "PrizePicks"}.get(kind, "DraftKings")
    final = "; ".join(f"{x['name']}: {x['actual']}" for x in lr if x["actual"])
    if any(r == "ungraded" for r in results):
        if not (early_loss and kind in ("single", "parlay", "sgp") and "lost" in results):
            return None
    out = {"leg_results": lr, "final": final}
    if kind in ("underdog", "prizepicks") or platform in ("Underdog", "PrizePicks"):
        pay = (alert.get("payouts") or ("champions_ca" if platform == "Underdog" else "power")).lower()
        tables = PICKEM_PAYOUTS.get(platform, PICKEM_PAYOUTS["PrizePicks"])
        live = [r for r in results if r not in ("void", "push")]
        n, misses = len(live), sum(r == "lost" for r in live)
        size = len(results)
        if n < 2:
            out.update(result="push", payout_mult=1.0)
            return out
        if pay == "flex":
            tab = tables.get("flex", {}).get(n)
            if tab is None:   # flex shrunk below its smallest size: pays as an all-hit entry
                alt = tables.get("power") or tables.get("standard") or {}
                tab = alt.get(n, {0: 0.0})
            mult = tab.get(misses, 0.0)
            full = n == size and misses == 0
        else:
            tab = tables.get(pay) or tables.get("power") or tables.get("champions_ca")
            mult = tab.get(n, {}).get(0, 0.0) if misses == 0 else 0.0
            full = n == size
        if mult <= 0:
            out.update(result="lost")
            return out
        dec_ = alert.get("decimal")
        if full and misses == 0 and dec_:
            mult = float(dec_)   # the ticket's own price (promos, boosts) when nothing changed
        out["result"] = "won"
        if not (dec_ and abs(mult - float(dec_)) < 1e-9):
            out["payout_mult"] = _round(mult)
        return out
    # DraftKings single / parlay
    if "lost" in results:
        out.update(result="lost")
        return out
    live = [(l, r) for l, r in zip(legs, results) if r not in ("void", "push")]
    if not live:
        out.update(result="push", payout_mult=1.0)
        return out
    if len(live) == len(legs):
        out["result"] = "won"
        return out
    m = 1.0
    for l, _ in live:
        d = l.get("decimal") or american_to_decimal(l.get("odds"))
        if d is None:
            if len(legs) == 1:
                d = alert.get("decimal")
            if d is None:
                return None
        m *= float(d)
    out.update(result="won", payout_mult=_round(m))
    return out


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------
def _load(p):
    with open(p) as f:
        d = json.load(f)
    if isinstance(d, dict):
        for k in ("alerts", "legs", "items", "docs"):
            if isinstance(d.get(k), list):
                return d[k]
        return [dict(v, id=v.get("id", k)) for k, v in d.items() if isinstance(v, dict)]
    return d


def cmd_alerts(args):
    alerts = _load(args.inp)
    todo = [a for a in alerts if args.all or not a.get("result") or not a.get("leg_results")]
    legs = [x for a in todo for x in alert_legs(a)]
    g = Grader(args.cache)
    grades = g.grade_all(legs)
    updates, stats = [], {"alerts": len(alerts), "considered": len(todo), "graded": 0, "pending": 0}
    for a in todo:
        r = grade_alert(a, grades, early_loss=args.early_loss)
        if r is None:
            stats["pending"] += 1
            continue
        stats["graded"] += 1
        if args.all or not a.get("result"):
            data = {"result": r["result"], "leg_results": r["leg_results"], "final": r["final"]}
            if "payout_mult" in r:
                data["payout_mult"] = r["payout_mult"]
        else:
            data = {"leg_results": r["leg_results"]}
        updates.append({"id": a.get("id"), "data": data})
    with open(args.out, "w") as f:
        json.dump(updates, f, indent=1)
    stats["requests"] = g.espn.requests
    print(json.dumps(stats), file=sys.stderr)


def cmd_legs(args):
    legs = _load(args.inp)
    g = Grader(args.cache)
    grades = g.grade_all(legs)
    with open(args.out, "w") as f:
        json.dump(grades, f, indent=1)
    c = {}
    for v in grades.values():
        c[v["result"]] = c.get(v["result"], 0) + 1
    print(json.dumps({"legs": len(legs), "results": c, "requests": g.espn.requests}), file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("alerts", "legs"):
        p = sub.add_parser(name)
        p.add_argument("--in", dest="inp", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--cache", default=None, help="directory for cached finished ESPN responses")
        if name == "alerts":
            p.add_argument("--all", action="store_true", help="re-grade alerts that already have a result")
            p.add_argument("--early-loss", action="store_true",
                           help="settle a DraftKings parlay as lost as soon as one leg loses")
    args = ap.parse_args(argv)
    (cmd_alerts if args.cmd == "alerts" else cmd_legs)(args)


if __name__ == "__main__":
    main()
