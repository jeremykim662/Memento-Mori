#!/usr/bin/env python3
"""Unit tests for grader.py with fake ESPN data (no network).  python3 tests_grader.py"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grader as G  # noqa: E402


# ------------------------------------------------------------------ fake ESPN builders
def team(name, abbr, home, score, lines=None, tid=None):
    return {"homeAway": "home" if home else "away", "score": str(score),
            "team": {"id": tid or abbr, "displayName": name, "abbreviation": abbr, "name": name.split()[-1],
                     "shortDisplayName": name.split()[-1], "location": " ".join(name.split()[:-1])},
            "linescores": [{"value": v} for v in (lines or [])]}


def event(eid, date, away, home, state="post", name="STATUS_FINAL", period=4, short="Final"):
    return {"id": eid, "date": date, "competitions": [{
        "competitors": [home, away],
        "status": {"period": period, "type": {"name": name, "state": state, "completed": state == "post",
                                              "shortDetail": short, "detail": short}}}]}


def bb_box(teams):
    """teams: {team name: [(player, pts, reb, ast, '3pm-3pa', dnp)]}"""
    keys = ["minutes", "points", "fieldGoalsMade-fieldGoalsAttempted",
            "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "rebounds", "assists", "steals", "blocks",
            "turnovers"]
    out = []
    for tname, rows in teams.items():
        ath = []
        for (p, pts, reb, ast, three, dnp) in rows:
            if dnp:
                ath.append({"athlete": {"displayName": p}, "stats": [], "didNotPlay": True})
            else:
                ath.append({"athlete": {"displayName": p}, "didNotPlay": False,
                            "stats": ["30", str(pts), "5-10", three, str(reb), str(ast), "1", "0", "2"]})
        out.append({"team": {"displayName": tname}, "statistics": [{"keys": keys, "labels": [], "athletes": ath}]})
    return {"boxscore": {"players": out}, "header": {"competitions": [{"status": {"type": {"state": "post"}}}]}}


class Fake:
    def __init__(self):
        self.boards, self.summaries, self.calls = {}, {}, []

    def board(self, path, date, events):
        self.boards.setdefault((path, date), []).extend(events)

    def __call__(self, url):
        self.calls.append(url)
        if "/scoreboard?" in url:
            path = url.split("site/v2/sports/")[1].split("/scoreboard")[0]
            date = url.split("dates=")[1][:8]
            return {"events": self.boards.get((path, date), [])}
        if "/summary?" in url:
            eid = url.split("event=")[1]
            return self.summaries.get(eid, {"_error": "no summary"})
        return {}


def build():
    f = Fake()
    # NBA: Celtics @ Pistons, ET date Oct 21 (UTC Oct 22 00:00), OT game 112-104 BOS
    f.board("basketball/nba", "20261021", [
        event("1", "2026-10-22T00:00Z", team("Boston Celtics", "BOS", False, 112),
              team("Detroit Pistons", "DET", True, 104), period=5, short="Final/OT"),
        event("9", "2026-10-22T02:00Z", team("Utah Jazz", "UTAH", False, 100),
              team("Los Angeles Lakers", "LAL", True, 0, ), state="in", name="STATUS_IN_PROGRESS", short="Q3"),
    ])
    f.summaries["1"] = bb_box({
        "Boston Celtics": [("Jayson Tatum", 27, 8, 6, "3-9", False), ("Jaylen Brown", 28, 4, 3, "2-5", False),
                           ("Sam Hauser", 0, 0, 0, "0-0", True)],
        "Detroit Pistons": [("Cade Cunningham", 30, 5, 10, "4-8", False), ("Jalen Duren", 12, 11, 2, "0-0", False)],
    })
    # NHL: Red Wings @ Oilers 4-3 SO (reg 3-3)
    f.board("hockey/nhl", "20261025", [
        event("2", "2026-10-26T01:00Z", team("Detroit Red Wings", "DET", False, 4, [0, 1, 2, 0, 1]),
              team("Edmonton Oilers", "EDM", True, 3, [1, 0, 2, 0, 0]), period=5, short="Final/SO")])
    nhl_keys = ["blockedShots", "hits", "goals", "assists", "shotsTotal", "shootoutGoals"]
    f.summaries["2"] = {"header": {"competitions": [{"status": {"type": {"state": "post"}}}]},
                        "boxscore": {"players": [
                            {"team": {"displayName": "Detroit Red Wings"}, "statistics": [
                                {"name": "forwards", "keys": nhl_keys, "athletes": [
                                    {"athlete": {"displayName": "Dylan Larkin"}, "stats": ["1", "2", "1", "1", "4", "0"]}]},
                                {"name": "goalies", "keys": ["goalsAgainst", "saves"], "athletes": [
                                    {"athlete": {"displayName": "Cam Talbot"}, "stats": ["3", "29"]}]}]}]}}
    # Soccer: Arsenal vs Chelsea, 1-1 at 90, 2-1 AET (league cup path in CL board for the test)
    f.board("soccer/uefa.champions", "20261021", [
        event("3", "2026-10-21T19:00Z", team("Chelsea", "CHE", False, 1, tid="c"), team("Arsenal", "ARS", True, 2, tid="a"),
              name="STATUS_FINAL_AET", period=4, short="AET"),
        event("4", "2026-10-21T19:00Z", team("Viking FK", "VFK", False, 1, tid="v"),
              team("Aston Villa", "AVL", True, 2, tid="av"), name="STATUS_FULL_TIME", period=2, short="FT"),
    ])
    f.summaries["3"] = {"header": {"competitions": [{"status": {"type": {"state": "post"}}}]}, "keyEvents": [
        {"scoringPlay": True, "period": {"number": 1}, "type": {"text": "Goal"}, "team": {"id": "a"}},
        {"scoringPlay": True, "period": {"number": 2}, "type": {"text": "Goal"}, "team": {"id": "c"}},
        {"scoringPlay": True, "period": {"number": 3}, "type": {"text": "Goal"}, "team": {"id": "a"}}],
        "rosters": []}
    f.summaries["4"] = {"header": {"competitions": [{"status": {"type": {"state": "post"}}}]}, "rosters": [
        {"team": {"displayName": "Aston Villa"}, "roster": [
            {"athlete": {"displayName": "Ollie Watkins"}, "starter": True, "subbedIn": False,
             "stats": [{"name": "totalGoals", "value": 2}, {"name": "shotsOnTarget", "value": 3}]},
            {"athlete": {"displayName": "Bench Guy"}, "starter": False, "subbedIn": False, "stats": []}]}]}
    # NFL: Chiefs @ Seahawks, 20-20 tie
    fb = {"header": {"competitions": [{"status": {"type": {"state": "post"}}}]},
          "boxscore": {"players": [{"team": {"displayName": "Kansas City Chiefs"}, "statistics": [
              {"name": "passing", "keys": ["completions/passingAttempts", "passingYards", "passingTouchdowns", "interceptions"],
               "athletes": [{"athlete": {"displayName": "Patrick Mahomes"}, "stats": ["25/38", "280", "2", "1"]}]},
              {"name": "rushing", "keys": ["rushingAttempts", "rushingYards", "rushingTouchdowns"],
               "athletes": [{"athlete": {"displayName": "Isiah Pacheco"}, "stats": ["15", "70", "1"]},
                            {"athlete": {"displayName": "Patrick Mahomes"}, "stats": ["4", "22", "0"]}]},
              {"name": "receiving", "keys": ["receptions", "receivingYards", "receivingTouchdowns"],
               "athletes": [{"athlete": {"displayName": "Travis Kelce"}, "stats": ["6", "75", "0"]}]},
              {"name": "kicking", "keys": ["fieldGoalsMade/fieldGoalAttempts", "fieldGoalPct", "longFieldGoalMade",
                                           "extraPointsMade/extraPointAttempts", "totalKickingPoints"],
               "athletes": [{"athlete": {"displayName": "Harrison Butker"}, "stats": ["2/3", "66.7", "48", "2/2", "8"]}]},
              {"name": "defensive", "keys": ["totalTackles", "defensiveTouchdowns"],
               "athletes": [{"athlete": {"displayName": "Nick Bolton"}, "stats": ["9", "1"]}]}]}]},
          "drives": {"previous": [{"plays": [{"text": "P.Mahomes pass incomplete short left to X.Worthy"}]}]}}
    f.board("football/nfl", "20261026", [
        event("5", "2026-10-26T20:25Z", team("Kansas City Chiefs", "KC", False, 20),
              team("Seattle Seahawks", "SEA", True, 20), period=5, short="Final/OT")])
    f.summaries["5"] = fb
    # Tennis
    def tcomp(cid, date, a, b, sa, sb, win, status="STATUS_FINAL"):
        return {"id": cid, "date": date, "status": {"type": {"name": status, "state": "post", "completed": True,
                                                             "detail": "Retired" if "RET" in status else "Final"}},
                "competitors": [{"athlete": {"displayName": a}, "winner": win == 0,
                                 "linescores": [{"value": v} for v in sa]},
                                {"athlete": {"displayName": b}, "winner": win == 1,
                                 "linescores": [{"value": v} for v in sb]}]}
    f.board("tennis/wta", "20261022", [{"groupings": [{"grouping": {"displayName": "Women's Singles"}, "competitions": [
        tcomp("t1", "2026-10-22T11:05Z", "Polina Kudermetova", "Elena Rybakina", [0], [5], 1, "STATUS_RETIRED"),
        tcomp("t2", "2026-10-22T13:00Z", "Marta Kostyuk", "Ekaterina Alexandrova", [4, 1], [6, 0], 1, "STATUS_RETIRED"),
    ]}]}])
    return f


def run(legs, f=None):
    return G.grade_legs(legs, fetch=f or build())


def L(key, sport, game, start, label, **kw):
    d = {"key": key, "sport": sport, "game": game, "start": start, "label": label}
    d.update(kw)
    return d


NBA_G, NBA_T = "Boston Celtics @ Detroit Pistons", "2026-10-22T00:00:00Z"


class LabelTests(unittest.TestCase):
    def test_parse(self):
        p = G.parse_label
        self.assertEqual(p("Detroit Pistons ML"), {"type": "ML", "team": "Detroit Pistons"})
        self.assertEqual(p("Boston Celtics +4.5")["line"], 4.5)
        self.assertEqual(p("LIVE Over 228.5"), {"type": "TOTAL", "side": "over", "line": 228.5})
        self.assertEqual(p("Under 6")["line"], 6.0)
        self.assertEqual(p("Draw")["type"], "DRAW")
        self.assertEqual(p("Paris Saint-Germain-Lyon draw")["type"], "DRAW")
        self.assertEqual(p("Both teams don't score"), {"type": "BTTS", "yes": False})
        self.assertEqual(p("Edmonton Oilers-Detroit Red Wings tie in regulation")["type"], "REG_DRAW")
        self.assertEqual(p("Detroit Red Wings in regulation")["type"], "REG_WIN")
        cases = {
            "Jayson Tatum Over 27.5 PTS": ("Jayson Tatum", "PTS", "over", 27.5),
            "Jayson Tatum PTS Over 27.5": ("Jayson Tatum", "PTS", "over", 27.5),
            "LIVE Josh Hart AST Over 3.5": ("Josh Hart", "AST", "over", 3.5),
            "Jayson Tatum More 27.5 PTS (promo line)": ("Jayson Tatum", "PTS", "over", 27.5),
            "Jayson Tatum Lower 27.5 PTS": ("Jayson Tatum", "PTS", "under", 27.5),
            "Rhyne Howard More 4 rebounds": ("Rhyne Howard", "REB", "over", 4.0),
            "CeeDee Lamb Less 79.5 receiving yards": ("CeeDee Lamb", "REC_YDS", "under", 79.5),
            "Dylan Harper Higher 24.5 pts + reb + ast": ("Dylan Harper", "PRA", "over", 24.5),
            "Ajay Mitchell pts+reb+ast Over 17.5": ("Ajay Mitchell", "PRA", "over", 17.5),
            "Cade Cunningham threes Under 2.5": ("Cade Cunningham", "3PM", "under", 2.5),
            "Jaime Jaquez Jr PTS Over 12.5": ("Jaime Jaquez Jr", "PTS", "over", 12.5),
            "Caleb Williams More 215.5 PASS_YDS (discounted)": ("Caleb Williams", "PASS_YDS", "over", 215.5),
            "Dak Prescott Higher 9.5 rush yds": ("Dak Prescott", "RUSH_YDS", "over", 9.5),
            "Isiah Pacheco ANY_TD Over 0.5": ("Isiah Pacheco", "ANY_TD", "over", 0.5),
            "Allisha Gray Over 4.5 reb": ("Allisha Gray", "REB", "over", 4.5),
        }
        for lab, (pl, st, side, line) in cases.items():
            r = p(lab)
            self.assertEqual((r.get("player"), r.get("stat"), r.get("side"), r.get("line")), (pl, st, side, line), lab)
        self.assertEqual(p("Dylan Larkin Over 3.5 shots", "nhl")["stat"], "SOG")
        self.assertEqual(p("Ollie Watkins SOT Over 1.5", "soccer")["stat"], "SOT")


class LegTests(unittest.TestCase):
    def test_game_lines_nba(self):
        g = run([L("ml", "nba", NBA_G, NBA_T, "Boston Celtics ML"),
                 L("ml2", "nba", NBA_G, "2026-10-21", "Detroit Pistons ML"),       # bare (ET) date
                 L("sp", "nba", NBA_G, NBA_T, "Detroit Pistons +8"),               # whole-number push
                 L("sp2", "nba", NBA_G, NBA_T, "Boston Celtics -7.5"),
                 L("ov", "nba", NBA_G, NBA_T, "Over 215.5"),
                 L("un", "nba", NBA_G, NBA_T, "Under 216"),                       # 216 total: push
                 L("live", "nba", "Utah Jazz @ Los Angeles Lakers", "2026-10-22T02:00:00Z", "Utah Jazz ML"),
                 L("none", "nba", "Miami Heat @ Orlando Magic", NBA_T, "Miami Heat ML")])
        self.assertEqual(g["ml"]["result"], "won")
        self.assertIn("BOS 112-104 DET", g["ml"]["actual"])
        self.assertEqual(g["ml2"]["result"], "lost")
        self.assertEqual(g["sp"]["result"], "push")
        self.assertEqual(g["sp2"]["result"], "won")
        self.assertEqual(g["ov"]["result"], "won")
        self.assertEqual(g["un"]["result"], "push")
        self.assertEqual(g["live"]["result"], "ungraded")
        self.assertFalse(g["live"]["final"])
        self.assertEqual(g["none"]["result"], "ungraded")
        self.assertIn("reason", g["none"])

    def test_props_nba(self):
        g = run([L("a", "nba", NBA_G, NBA_T, "Jayson Tatum Over 26.5 PTS"),
                 L("b", "nba", NBA_G, NBA_T, "Jayson Tatum More 27 PTS"),                # exact: push
                 L("c", "nba", NBA_G, NBA_T, "Jayson Tatum PRA Under 40.5"),              # 41
                 L("d", "nba", NBA_G, NBA_T, "Sam Hauser Over 5.5 PTS"),                  # DNP: void
                 L("e", "nba", NBA_G, NBA_T, "Nobody Here Over 5.5 PTS"),                 # not in box: void
                 L("f", "nba", NBA_G, NBA_T, "Jaylen Brown Lower 2.5 threes"),            # 2
                 L("g", "nba", NBA_G, NBA_T, "Cade Cunningham Higher 39.5 pts + ast"),     # 40
                 L("h", None, NBA_G, None, "LIVE Jalen Duren REB Over 10.5", after="2026-10-22T01:00:00Z")])
        self.assertEqual((g["a"]["result"], g["a"]["actual"]), ("won", "27 pts"))
        self.assertEqual(g["b"]["result"], "push")
        self.assertEqual((g["c"]["result"], g["c"]["actual"]), ("lost", "41 PRA"))
        self.assertEqual(g["d"]["result"], "void")
        self.assertEqual(g["e"]["result"], "void")
        self.assertEqual(g["f"]["result"], "won")
        self.assertEqual(g["g"]["result"], "won")
        self.assertEqual(g["h"]["result"], "won")   # sport guessed, game found from the bet time

    def test_props_nba_new_stats(self):
        # every fixture player: FG "5-10", 1 steal, 0 blocks, 2 turnovers; Tatum 27 pts / 8 reb / 6 ast
        g = run([L("fg1", "nba", NBA_G, NBA_T, "Jayson Tatum FGM Over 4.5"),               # engine label
                 L("fg2", "nba", NBA_G, NBA_T, "Jayson Tatum More 5 FGM"),                 # exact: push
                 L("fg3", "nba", NBA_G, NBA_T, "Jayson Tatum Less 5.5 FG Made"),           # PrizePicks wording
                 L("fg4", "nba", NBA_G, NBA_T, "Jayson Tatum: Over 5.5 field goals made"), # site wording
                 L("ft", "nba", NBA_G, NBA_T, "Jayson Tatum FTM Over 3.5"),                # no FT column: ungraded
                 L("stl", "nba", NBA_G, NBA_T, "Jayson Tatum STL Over 0.5"),
                 L("blk", "nba", NBA_G, NBA_T, "Jayson Tatum Lower 0.5 BLK"),
                 L("sb", "nba", NBA_G, NBA_T, "Jayson Tatum STL_BLK Under 1.5"),
                 L("to", "nba", NBA_G, NBA_T, "Jayson Tatum TO Under 2.5"),
                 L("pr", "nba", NBA_G, NBA_T, "Jayson Tatum PR Over 34.5"),
                 L("ra", "nba", NBA_G, NBA_T, "Jayson Tatum Higher 13.5 reb + ast"),
                 L("dnp", "nba", NBA_G, NBA_T, "Sam Hauser FGM Over 1.5")])
        self.assertEqual((g["fg1"]["result"], g["fg1"]["actual"]), ("won", "5 FG made"))
        self.assertEqual(g["fg2"]["result"], "push")
        self.assertEqual(g["fg3"]["result"], "won")
        self.assertEqual(g["fg4"]["result"], "lost")
        self.assertEqual(g["ft"]["result"], "ungraded")
        self.assertEqual(g["stl"]["result"], "won")
        self.assertEqual(g["blk"]["result"], "won")
        self.assertEqual(g["sb"]["result"], "won")
        self.assertEqual(g["to"]["result"], "won")
        self.assertEqual(g["pr"]["result"], "won")
        self.assertEqual(g["ra"]["result"], "won")
        self.assertEqual(g["dnp"]["result"], "void")

    def test_nhl(self):
        gm, t = "Detroit Red Wings @ Edmonton Oilers", "2026-10-26T01:00:00Z"
        g = run([L("ml", "nhl", gm, t, "Detroit Red Wings ML"),
                 L("pl", "nhl", gm, t, "Edmonton Oilers +1.5"),          # lost by 1 incl. SO goal: covers
                 L("pl2", "nhl", gm, t, "Detroit Red Wings -1.5"),
                 L("tot", "nhl", gm, t, "Over 6.5"),                     # 4+3 = 7 with the SO goal
                 L("tot2", "nhl", gm, t, "Under 7"),                     # push
                 L("reg", "nhl", gm, t, "Edmonton Oilers-Detroit Red Wings tie in regulation"),
                 L("regw", "nhl", gm, t, "Detroit Red Wings in regulation"),
                 L("pts", "nhl", gm, t, "Dylan Larkin More 1.5 PTS"),     # 1G 1A = 2
                 L("sog", "nhl", gm, t, "Dylan Larkin SOG Under 4.5"),
                 L("sv", "nhl", gm, t, "Cam Talbot SAVES Over 28.5")])
        self.assertEqual(g["ml"]["result"], "won")
        self.assertIn("(SO)", g["ml"]["actual"])
        self.assertEqual(g["pl"]["result"], "won")
        self.assertEqual(g["pl2"]["result"], "lost")
        self.assertEqual(g["tot"]["result"], "won")
        self.assertEqual(g["tot2"]["result"], "push")
        self.assertEqual(g["reg"]["result"], "won")
        self.assertEqual(g["regw"]["result"], "lost")
        self.assertEqual((g["pts"]["result"], g["pts"]["actual"]), ("won", "2 pts (1G 1A)"))
        self.assertEqual(g["sog"]["result"], "won")
        self.assertEqual(g["sv"]["result"], "won")

    def test_soccer_90_minutes(self):
        gm, t = "Arsenal vs Chelsea", "2026-10-21T19:00:00Z"
        g = run([L("d", "soccer", gm, t, "Arsenal-Chelsea draw", sport_key="soccer_uefa_champs_league"),
                 L("w", "soccer", gm, t, "Arsenal win"),
                 L("u", "soccer", gm, t, "Under 2.5"),
                 L("b", "soccer", gm, t, "Both teams score"),
                 L("p", "soccer", "Aston Villa vs Viking FK", t, "Over 3"),          # 3 goals: push
                 L("w2", None, "Aston Villa vs Viking FK", None, "Aston Villa win", after="2026-10-21T12:00:00Z"),
                 L("sot", "soccer", "Aston Villa vs Viking FK", t, "Ollie Watkins SOT Over 2.5"),
                 L("dnp", "soccer", "Aston Villa vs Viking FK", t, "Bench Guy GOALS Over 0.5")])
        self.assertEqual(g["d"]["result"], "won")
        self.assertIn("90 min", g["d"]["actual"])
        self.assertEqual(g["w"]["result"], "lost")
        self.assertEqual(g["u"]["result"], "won")
        self.assertEqual(g["b"]["result"], "won")
        self.assertEqual(g["p"]["result"], "push")
        self.assertEqual(g["w2"]["result"], "won")
        self.assertEqual(g["sot"]["result"], "won")
        self.assertEqual(g["dnp"]["result"], "void")

    def test_nfl(self):
        gm, t = "Kansas City Chiefs @ Seattle Seahawks", "2026-10-26T20:25:00Z"
        g = run([L("tie", "nfl", gm, t, "Kansas City Chiefs ML"),
                 L("td", "nfl", gm, t, "Isiah Pacheco ANY_TD Over 0.5"),
                 L("td2", "nfl", gm, t, "Travis Kelce ANY_TD Over 0.5"),
                 L("py", "nfl", gm, t, "Patrick Mahomes Less 279.5 passing yards"),
                 L("ry", "nfl", gm, t, "Patrick Mahomes More 21.5 rush yds"),
                 L("rec", "nfl", gm, t, "Travis Kelce Over 5.5 receptions"),
                 L("pbp", "nfl", gm, t, "Xavier Worthy Under 30.5 rec yds"),   # only in play-by-play: 0
                 L("dnp", "nfl", "Chiefs @ Seahawks", "2026-10-26", "Hollywood Brown Over 30.5 rec yds"),
                 L("dst", "nfl", gm, t, "Kansas City Chiefs D/ST ANY_TD Over 0.5")])
        self.assertEqual(g["tie"]["result"], "push")
        self.assertEqual(g["td"]["result"], "won")
        self.assertEqual(g["td2"]["result"], "lost")
        self.assertEqual(g["py"]["result"], "lost")
        self.assertEqual(g["ry"]["result"], "won")
        self.assertEqual(g["rec"]["result"], "won")
        self.assertEqual((g["pbp"]["result"], g["pbp"]["actual"]), ("won", "0 rec yds"))
        self.assertEqual(g["dnp"]["result"], "void")
        self.assertEqual(g["dst"]["result"], "won")

    def test_nfl_kicker_and_combos(self):
        gm, t = "Kansas City Chiefs @ Seattle Seahawks", "2026-10-26T20:25:00Z"
        g = run([L("fg", "nfl", gm, t, "Harrison Butker FGM Over 1.5"),                    # 2 of 3 made
                 L("fg2", "nfl", gm, t, "Harrison Butker Less 2 FG Made"),                  # exact: push
                 L("fg3", "nfl", gm, t, "Harrison Butker: Under 2.5 field goals made"),
                 L("kp", "nfl", gm, t, "Harrison Butker KICK_PTS Over 7.5"),                # 8
                 L("kp2", "nfl", gm, t, "Harrison Butker Lower 8.5 kicking points"),
                 L("xp", "nfl", gm, t, "Harrison Butker PAT Under 1.5"),                    # 2
                 L("nk", "nfl", gm, t, "Isiah Pacheco FGM Over 0.5"),                       # not a kicker: no column
                 L("rr", "nfl", gm, t, "Isiah Pacheco RUSH_REC_YDS Over 69.5"),             # 70 + 0
                 L("pru", "nfl", gm, t, "Patrick Mahomes More 300.5 pass + rush yards")])  # 280 + 22
        self.assertEqual((g["fg"]["result"], g["fg"]["actual"]), ("won", "2 FG made"))
        self.assertEqual(g["fg2"]["result"], "push")
        self.assertEqual(g["fg3"]["result"], "won")
        self.assertEqual((g["kp"]["result"], g["kp"]["actual"]), ("won", "8 kicking pts"))
        self.assertEqual(g["kp2"]["result"], "won")
        self.assertEqual(g["xp"]["result"], "lost")
        self.assertEqual(g["nk"]["result"], "ungraded")
        self.assertEqual(g["rr"]["result"], "won")
        self.assertEqual(g["pru"]["result"], "won")

    def test_tennis_retirement(self):
        g = run([L("r1", "tennis", "Elena Rybakina vs Polina Kudermetova", "2026-10-22T11:00:00Z", "Rybakina ML"),
                 L("r2", "tennis", "Ekaterina Alexandrova vs Marta Kostyuk", "2026-10-22T13:00:00Z", "Kostyuk ML"),
                 L("r3", None, "Ekaterina Alexandrova vs Marta Kostyuk", None, "Alexandrova ML",
                   after="2026-10-22T10:00:00Z")])
        self.assertEqual(g["r1"]["result"], "void")       # retired before a full set
        self.assertEqual(g["r2"]["result"], "lost")       # a full set was played: result stands
        self.assertEqual(g["r3"]["result"], "won")

    def test_cache_few_requests(self):
        f = build()
        legs = [L(f"k{i}", "nba", NBA_G, NBA_T, lab) for i, lab in
                enumerate(["Boston Celtics ML", "Over 200.5", "Jayson Tatum Over 20.5 PTS", "Jaylen Brown Over 20.5 PTS"] * 50)]
        G.grade_legs(legs, fetch=f)
        self.assertLessEqual(len(f.calls), 5)
        with tempfile.TemporaryDirectory() as d:
            G.grade_legs(legs, cache_dir=d, fetch=f)
            n = len(f.calls)
            G.grade_legs(legs, cache_dir=d, fetch=f)     # finished data comes from disk
            self.assertLessEqual(len(f.calls) - n, 3)


def grades(**res):
    """{key: grade} for an alert whose legs are named by the kwargs order."""
    return res


class TicketTests(unittest.TestCase):
    def alert(self, kind, names, odds=None, payouts=None, decimal=None, platform=None):
        legs = [{"name": n, "game": "G", **({"odds": odds[i]} if odds else {})} for i, n in enumerate(names)]
        return {"id": "x", "kind": kind, "platform": platform or {"single": "DraftKings", "parlay": "DraftKings",
                                                                   "underdog": "Underdog", "prizepicks": "PrizePicks"}[kind],
                "payouts": payouts, "decimal": decimal, "legs": legs}

    def settle(self, a, results):
        lg = {G.alert_leg_key(a, i, l): {"result": r, "actual": f"a{i}", "final": r != "ungraded"}
              for i, (l, r) in enumerate(zip(a["legs"], results))}
        return G.grade_alert(a, lg)

    def test_draftkings(self):
        s = self.alert("single", ["A"], odds=[-110], decimal=1.909)
        self.assertEqual(self.settle(s, ["won"])["result"], "won")
        self.assertEqual(self.settle(s, ["push"]), {**self.settle(s, ["push"]), "result": "push", "payout_mult": 1.0})
        self.assertIsNone(self.settle(s, ["ungraded"]))
        p = self.alert("parlay", ["A", "B", "C"], odds=[-190, -820, -121], decimal=3.1277)
        r = self.settle(p, ["won", "void", "won"])
        self.assertEqual(r["result"], "won")
        self.assertAlmostEqual(r["payout_mult"], 2.7877, places=3)
        self.assertEqual(self.settle(p, ["won", "lost", "void"])["result"], "lost")
        self.assertEqual(self.settle(p, ["void", "push", "void"])["result"], "push")
        self.assertNotIn("payout_mult", self.settle(p, ["won"] * 3))
        self.assertIsNone(self.settle(p, ["lost", "ungraded", "won"]))
        self.assertEqual(G.grade_alert(p, {G.alert_leg_key(p, i, l): {"result": r, "actual": ""} for i, (l, r) in
                                          enumerate(zip(p["legs"], ["lost", "ungraded", "won"]))},
                                       early_loss=True)["result"], "lost")
        self.assertEqual([x["name"] for x in self.settle(p, ["won"] * 3)["leg_results"]], ["A", "B", "C"])

    def test_power(self):
        a = self.alert("prizepicks", ["A", "B", "C"], payouts="power", decimal=6)
        self.assertEqual(self.settle(a, ["won"] * 3)["result"], "won")
        self.assertNotIn("payout_mult", self.settle(a, ["won"] * 3))
        r = self.settle(a, ["won", "void", "won"])
        self.assertEqual((r["result"], r["payout_mult"]), ("won", 3.0))
        r = self.settle(a, ["won", "push", "lost"])
        self.assertEqual(r["result"], "lost")
        r = self.settle(a, ["won", "void", "void"])
        self.assertEqual((r["result"], r["payout_mult"]), ("push", 1.0))
        b = self.alert("prizepicks", list("ABCDEF"), payouts="power", decimal=37.5)
        self.assertEqual(self.settle(b, ["won"] * 5 + ["void"])["payout_mult"], 20.0)

    def test_flex(self):
        a = self.alert("prizepicks", list("ABCDE"), payouts="flex", decimal=10)
        self.assertNotIn("payout_mult", self.settle(a, ["won"] * 5))
        r = self.settle(a, ["won"] * 4 + ["lost"])
        self.assertEqual((r["result"], r["payout_mult"]), ("won", 2.0))
        r = self.settle(a, ["won"] * 3 + ["lost"] * 2)
        self.assertEqual((r["result"], r["payout_mult"]), ("won", 0.4))
        r = self.settle(a, ["won"] * 2 + ["lost"] * 3)
        self.assertEqual(r["result"], "lost")
        r = self.settle(a, ["won"] * 3 + ["lost", "void"])     # 4-pick flex, one miss: 1.5x
        self.assertEqual((r["result"], r["payout_mult"]), ("won", 1.5))
        c = self.alert("prizepicks", list("ABC"), payouts="flex", decimal=3)
        r = self.settle(c, ["won", "won", "void"])             # shrinks to 2: pays as 2-pick power
        self.assertEqual((r["result"], r.get("payout_mult", 3.0)), ("won", 3.0))   # equals the listed 3x: may be omitted

    def test_underdog(self):
        a = self.alert("underdog", list("ABC"), payouts="champions_ca", decimal=6)
        self.assertEqual(self.settle(a, ["won"] * 3)["result"], "won")
        self.assertEqual(self.settle(a, ["won", "void", "won"])["payout_mult"], 3.0)
        self.assertEqual(self.settle(a, ["won", "lost", "won"])["result"], "lost")
        f = self.alert("underdog", list("ABCD"), payouts="flex", decimal=6)
        self.assertEqual(self.settle(f, ["won", "won", "won", "lost"])["payout_mult"], 1.4)


class CLITests(unittest.TestCase):
    def test_alerts_cli(self):
        f = build()
        alerts = [
            {"id": "a1", "kind": "single", "platform": "DraftKings", "sport": "nba", "decimal": 1.9, "odds": -110,
             "created": 1792540000000, "legs": [{"game": NBA_G, "name": "Boston Celtics ML", "odds": -110}]},
            {"id": "a2", "kind": "single", "platform": "DraftKings", "sport": "nba", "decimal": 1.9, "odds": -110,
             "created": 1792540000000, "result": "won", "legs": [{"game": NBA_G, "name": "Boston Celtics ML", "odds": -110}]},
            {"id": "a3", "kind": "prizepicks", "platform": "PrizePicks", "payouts": "power", "sport": "multi", "decimal": 3,
             "created": 1792540000000, "legs": [{"game": NBA_G, "name": "Jayson Tatum More 25.5 points"},
                                                {"game": "Utah Jazz @ Los Angeles Lakers", "name": "Utah Jazz ML"}]},
        ]
        orig = G.ESPNClient._http
        G.ESPNClient._http = lambda self, path: f(path)
        try:
            with tempfile.TemporaryDirectory() as d:
                inp, out = os.path.join(d, "a.json"), os.path.join(d, "u.json")
                json.dump(alerts, open(inp, "w"))
                G.main(["alerts", "--in", inp, "--out", out])
                ups = {u["id"]: u["data"] for u in json.load(open(out))}
        finally:
            G.ESPNClient._http = orig
        self.assertEqual(ups["a1"]["result"], "won")
        self.assertEqual(ups["a1"]["leg_results"][0]["actual"], "BOS 112-104 DET (OT)")
        self.assertEqual(set(ups["a2"]), {"leg_results"})      # already graded: only leg_results
        self.assertNotIn("a3", ups)                            # a game still in progress


if __name__ == "__main__":
    unittest.main(verbosity=1)
