#!/usr/bin/env python3
"""tests_stats.py - the stats added Nov 19, 2026 (field goals made, free throws made, two-stat
combos, steals/blocks/turnovers; NFL kickers and yardage combos) through the whole chain:
the odds feed's parser, the engine's pricing and the closing check's market map.

    python3 tests_stats.py
"""
import json, math, os, subprocess, sys, tempfile, unittest
from datetime import datetime, timezone
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import edge_engine as ee
import odds_feed as of
import close_check as cc

NBA_NEW = ["FGM", "FTM", "PR", "PA", "RA", "STL", "BLK", "STL_BLK", "TO"]
NFL_NEW = ["FGM", "PAT", "KICK_PTS", "RUSH_REC_YDS", "PASS_RUSH_YDS"]


def prop(player, team, stat, line, over=-110, under=-110, **kw):
    return dict({"player": player, "team": team, "stat": stat, "line": line, "over": over, "under": under,
                 "consensus": {"over": over, "under": under}}, **kw)


def slate():
    nba = {"id": "Away Hoops @ Home Hoops", "away": "Away Hoops", "home": "Home Hoops",
           "start": "2026-11-20T03:00:00Z", "ml": {"away": 120, "home": -140},
           "spread": {"home_line": -2.5, "home": -110, "away": -110},
           "total": {"line": 228.5, "over": -110, "under": -110},
           "consensus": {"ml": {"away": 122, "home": -138}},
           "props": [
               prop("Star One", "Home Hoops", "FGM", 8.5, pp_line=7.5, ud_line=9.5),
               prop("Star One", "Home Hoops", "PTS", 24.5, pp_line=24.5),
               prop("Star One", "Home Hoops", "FTM", 4.5, -120, 100, pp_line=3.5, ud_line=4.5),
               prop("Star One", "Home Hoops", "PR", 31.5, pp_line=30.5),
               prop("Wing Two", "Away Hoops", "PA", 22.5, ud_line=23.5),
               prop("Wing Two", "Away Hoops", "RA", 9.5, pp_line=9.5),
               prop("Wing Two", "Away Hoops", "STL", 1.5, 130, -160, pp_line=1.5),
               prop("Big Three", "Away Hoops", "BLK", 1.5, 105, -130, ud_line=1.5),
               prop("Big Three", "Away Hoops", "STL_BLK", 2.5, pp_line=2.5),
               prop("Big Three", "Away Hoops", "TO", 2.5, -105, -115, pp_line=2.5),
               prop("Bench Four", "Home Hoops", "FGM", 3.5, 100, -120, pp_line=3, baseline=3.9, minutes=24),
               # the sportsbook also posts a two-way line at the app's number: priced from that, no stretching
               prop("Guard Five", "Away Hoops", "FGM", 6.5, pp_line=5.5,
                    alt_lines=[{"line": 5.5, "over": -190, "under": 150}, {"line": 7.5, "over": 170}]),
           ]}
    nfl = {"id": "Away Eleven @ Home Eleven", "away": "Away Eleven", "home": "Home Eleven",
           "start": "2026-11-22T18:00:00Z", "ml": {"away": 150, "home": -180},
           "spread": {"home_line": -3.5, "home": -110, "away": -110},
           "total": {"line": 45.5, "over": -110, "under": -110},
           "consensus": {"ml": {"away": 152, "home": -178}},
           "props": [
               prop("Kick Er", "Home Eleven", "FGM", 1.5, -125, 100, pp_line=1.5, ud_line=1.5),
               prop("Kick Er", "Home Eleven", "KICK_PTS", 7.5, pp_line=6.5, ud_line=8.5),
               prop("Kick Er", "Home Eleven", "PAT", 2.5, 110, -135),
               prop("Back One", "Away Eleven", "RUSH_REC_YDS", 84.5, pp_line=79.5),
               prop("Quarter Back", "Away Eleven", "PASS_RUSH_YDS", 262.5, ud_line=268.5),
           ]}
    return {"config": {"ud_payouts": "champions_ca", "pp_payouts": ["power", "flex"]},
            "slates": [{"sport": "nba", "games": [nba]}, {"sport": "nfl", "games": [nfl]}]}


def run_engine(sl, **config):
    sl = dict(sl, config=dict(sl.get("config") or {}, **config))
    with tempfile.TemporaryDirectory() as d:
        p, o = os.path.join(d, "s.json"), os.path.join(d, "r.json")
        json.dump(sl, open(p, "w"))
        r = subprocess.run([sys.executable, os.path.join(HERE, "edge_engine.py"), p, "--out", o],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-800:]
        return json.load(open(o)), r.stdout


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res, cls.out = run_engine(slate())
        cls.legs = {s["label"]: s for s in cls.res["singles"]}
        cls.picks = {p["label"]: p for p in cls.res["picks_priced"]}
        # the same slate with the same-line rule off (a backtest setting): shows the stretched chances
        cls.loose = {p["label"]: p for p in run_engine(slate(), unproven_same_line=False)[0]["picks_priced"]}

    def test_tables_cover_every_new_stat(self):
        for sport, stats in (("nba", NBA_NEW), ("wnba", NBA_NEW), ("nfl", NFL_NEW), ("ncaaf", NFL_NEW)):
            for st in stats:
                self.assertIn(st, ee.DEFAULTS[sport], (sport, st))
                self.assertIn(st, ee.STAT_WORDS, st)
                dist, a, b = ee.DEFAULTS[sport][st]
                self.assertIn(dist, ("normal", "poisson"))
                c = ee.TEAM_CHANNEL.get(ee.family(sport), {}).get(st, (None, 0.0))[1]
                self.assertLess(a * a + b * b + c * c, 0.95, (sport, st))   # loadings leave room for own noise
        # spreads: a 9-make scorer about 3.3, a kicker's points about 3.6
        self.assertAlmostEqual(ee.default_sd("nba", "FGM", 9.0), 3.33, places=2)
        self.assertAlmostEqual(ee.default_sd("nfl", "KICK_PTS", 7.5), 3.625, places=3)
        self.assertGreater(ee.default_sd("nfl", "PASS_RUSH_YDS", 260), 60)

    def test_every_prop_is_priced_at_the_market(self):
        for g in slate()["slates"]:
            for pr in g["games"][0]["props"]:
                for side in ("Over", "Under"):
                    lbl = f"{pr['player']} {pr['stat']} {side} {pr['line']:g}"
                    self.assertIn(lbl, self.legs, lbl)
                    l = self.legs[lbl]
                    fair = ee.devig([ee.dec(pr["over"]), ee.dec(pr["under"])])[0 if side == "Over" else 1]
                    self.assertAlmostEqual(l["p_market"], fair, places=3, msg=lbl)
                    if pr.get("baseline") is None:      # no model view: the final chance is the market's
                        self.assertAlmostEqual(l["p"], fair, places=3, msg=lbl)

    def test_new_stats_are_not_stretched_to_other_lines(self):
        p = self.picks
        # app line differs from the book's and the book posts nothing there: no market chance
        for lbl in ("Star One More 7.5 FGM", "Star One Higher 9.5 FGM", "Star One More 3.5 FTM",
                    "Star One More 30.5 PR", "Wing Two Lower 23.5 PA", "Kick Er More 6.5 KICK_PTS",
                    "Kick Er Lower 8.5 KICK_PTS", "Back One More 79.5 RUSH_REC_YDS",
                    "Quarter Back Lower 268.5 PASS_RUSH_YDS", "Bench Four More 3 FGM"):
            self.assertIn(lbl, p, lbl)
            self.assertIsNone(p[lbl].get("p_mkt"), lbl)
        # app line equals the book's: the market's own fair chance
        self.assertAlmostEqual(p["Wing Two More 9.5 RA"]["p_mkt"], 0.5, delta=0.01)
        self.assertAlmostEqual(p["Kick Er More 1.5 FGM"]["p_mkt"], ee.devig([ee.dec(-125), ee.dec(100)])[0], delta=0.01)
        self.assertAlmostEqual(p["Star One Higher 4.5 FTM"]["p_mkt"], ee.devig([ee.dec(-120), ee.dec(100)])[0], delta=0.01)
        # the book posts a two-way alternate line at the app's number: that price, not a stretch
        fair = ee.devig([ee.dec(-190), ee.dec(150)])[0]
        self.assertAlmostEqual(p["Guard Five More 5.5 FGM"]["p_mkt"], fair, delta=0.01)
        self.assertAlmostEqual(p["Guard Five Less 5.5 FGM"]["p_mkt"], 1 - fair, delta=0.01)
        # an old stat is untouched by the rule
        self.assertIsNotNone(p["Star One More 24.5 PTS"].get("p_mkt"))
        # and no alerted entry leans on a pick without a market chance
        for a in self.res["alerts"]:
            for d in a.get("legs_detail") or []:
                if d.get("name") in p:
                    self.assertIsNotNone(p[d["name"]].get("p_mkt"), d["name"])

    def test_pickem_lines_move_the_right_way(self):
        p = self.loose
        def mk(lbl):
            self.assertIn(lbl, p, lbl)
            return p[lbl]["p_mkt"]
        # a line one below the book's is easier to go over, one above harder; sizes match the
        # stat's spread (one made basket for a 8.5-line scorer is worth about 12 points of chance)
        self.assertTrue(0.58 <= mk("Star One More 7.5 FGM") <= 0.68, mk("Star One More 7.5 FGM"))
        self.assertTrue(0.32 <= mk("Star One Higher 9.5 FGM") <= 0.42, mk("Star One Higher 9.5 FGM"))
        self.assertAlmostEqual(mk("Star One More 7.5 FGM") + mk("Star One Less 7.5 FGM"), 1.0, places=2)
        self.assertTrue(0.60 <= mk("Star One More 3.5 FTM") <= 0.75, mk("Star One More 3.5 FTM"))
        self.assertTrue(0.52 <= mk("Star One More 30.5 PR") <= 0.60, mk("Star One More 30.5 PR"))
        self.assertTrue(0.40 <= mk("Wing Two Higher 23.5 PA") <= 0.48, mk("Wing Two Higher 23.5 PA"))
        self.assertTrue(0.57 <= mk("Kick Er More 6.5 KICK_PTS") <= 0.67, mk("Kick Er More 6.5 KICK_PTS"))
        self.assertTrue(0.33 <= mk("Kick Er Higher 8.5 KICK_PTS") <= 0.43, mk("Kick Er Higher 8.5 KICK_PTS"))
        self.assertTrue(0.51 <= mk("Back One More 79.5 RUSH_REC_YDS") <= 0.58, mk("Back One More 79.5 RUSH_REC_YDS"))
        self.assertTrue(0.42 <= mk("Quarter Back Higher 268.5 PASS_RUSH_YDS") <= 0.49)
        # same line as the book: the market's own fair chance
        self.assertAlmostEqual(mk("Wing Two More 9.5 RA"), 0.5, delta=0.01)
        self.assertAlmostEqual(mk("Kick Er More 1.5 FGM"), ee.devig([ee.dec(-125), ee.dec(100)])[0], delta=0.01)
        self.assertAlmostEqual(mk("Big Three More 2.5 STL_BLK"), 0.5, delta=0.01)

    def test_whole_number_line_can_void(self):
        # Bench Four More 3 FGM: landing exactly on 3 voids the pick, so both sides stay under 1 in total
        hi, lo = self.loose["Bench Four More 3 FGM"], self.loose["Bench Four Less 3 FGM"]
        self.assertLess(hi["p"] + lo["p"], 1.001)
        self.assertGreater(hi["p"], lo["p"])           # 3 is below the book's 3.5: More is the likelier side

    def test_no_ticket_uses_one_player_twice(self):
        for a in self.res["alerts"]:
            names = [d.get("name", "") for d in a.get("legs_detail") or []]
            players = [n.split(" More ")[0].split(" Less ")[0].split(" Higher ")[0].split(" Lower ")[0]
                       for n in names if any(w in n for w in (" More ", " Less ", " Higher ", " Lower "))]
            self.assertEqual(len(players), len(set(players)), names)

    def test_readable_names(self):
        d = ee.describe_leg("Star One FGM Over 8.5", "g", ee.Leg("g", "nba", "PROP", "Star One FGM",
                            "Star One FGM Over 8.5", -110, 0.5, 0.5, 0.5, None, 1.0, True), {})
        self.assertEqual(d["name"], "Star One: Over 8.5 field goals made")
        k = ee.describe_leg("Kick Er Lower 7.5 KICK_PTS", "g", ee.Pick("g", "nfl", "Kick Er Lower 7.5 KICK_PTS",
                            "Kick Er KICK_PTS", 0.5, None, 1.0, False, "Underdog", 1.0), {})
        self.assertIn("kicking points", k["name"])


class FeedTests(unittest.TestCase):
    def ev(self):
        def o(name, player, point, price):
            return {"name": name, "description": player, "point": point, "price": price}
        def book(key, markets):
            return {"key": key, "markets": [{"key": k, "last_update": "2026-11-19T20:00:00Z", "outcomes": outs}
                                            for k, outs in markets.items()]}
        return {"id": "e1", "home_team": "Home Hoops", "away_team": "Away Hoops",
                "commence_time": "2026-11-20T03:00:00Z", "bookmakers": [
                    book("draftkings", {"player_field_goals": [o("Over", "Star One", 8.5, -115), o("Under", "Star One", 8.5, -105)],
                                        "player_frees_made": [o("Over", "Star One", 4.5, 100), o("Under", "Star One", 4.5, -125)],
                                        "player_points_rebounds": [o("Over", "Star One", 31.5, -110), o("Under", "Star One", 31.5, -110)]}),
                    book("pinnacle", {"player_field_goals": [o("Over", "Star One", 8.5, -125), o("Under", "Star One", 8.5, 104)]}),
                    book("prizepicks", {"player_field_goals": [o("Over", "Star One", 7.5, -137), o("Under", "Star One", 7.5, -137)],
                                        "player_steals": [o("Over", "Wing Two", 1.5, -137), o("Under", "Wing Two", 1.5, -137)]}),
                    book("underdog", {"player_frees_made": [o("Over", "Star One", 4.5, -137), o("Under", "Star One", 4.5, -137)]}),
                    book("fanduel", {"player_steals": [o("Over", "Wing Two", 1.5, 120), o("Under", "Wing Two", 1.5, -150)]}),
                ]}

    def test_extra_markets_parse(self):
        rows = of.build_props(self.ev(), "nba", datetime(2026, 11, 19, 20, 1, tzinfo=timezone.utc),
                              markets=dict(of.EXTRA_PROP_MARKETS["nba"], **of.APP_ONLY_MARKETS["nba"]))
        by = {(r["player"], r["stat"]): r for r in rows}
        fg = by[("Star One", "FGM")]
        self.assertEqual((fg["line"], fg["over"], fg["under"], fg["pp_line"]), (8.5, -115, -105, 7.5))
        self.assertEqual(fg["consensus"], {"over": -125, "under": 104})       # Pinnacle at the same line
        self.assertEqual(fg["consensus_book"], "pinnacle")
        self.assertEqual(by[("Star One", "FTM")]["ud_line"], 4.5)
        self.assertNotIn("consensus", by[("Star One", "PR")])                 # DraftKings alone
        st = by[("Wing Two", "STL")]                                          # no DraftKings line: another book's
        self.assertEqual((st["line"], st["verified"], st["pp_line"]), (1.5, False, 1.5))

    def test_market_maps(self):
        for sport in ("nba", "wnba", "nfl"):
            core, extra = of.PROP_MARKETS[sport], of.EXTRA_PROP_MARKETS[sport]
            self.assertFalse(set(core) & set(extra), sport)                   # never pay for a market twice
            fam = ee.family(sport)
            for mk, st in extra.items():
                self.assertIn(st, ee.DEFAULTS[fam], (sport, st))              # the engine knows every stat fetched
                self.assertEqual(cc.STAT_MARKET[sport].get(st), mk, (sport, st))   # and the closing check can re-price it
        self.assertNotIn("nhl", of.EXTRA_PROP_MARKETS)
        # markets only the apps post are known everywhere but never fetched by default
        for mk, st in of.APP_ONLY_MARKETS["nba"].items():
            self.assertNotIn(mk, of.EXTRA_PROP_MARKETS["nba"])
            self.assertNotIn(mk, of.PROP_MARKETS["nba"])
            self.assertIn(st, ee.DEFAULTS["nba"])
            self.assertEqual(cc.STAT_MARKET["nba"].get(st), mk)

    def test_app_only_line_is_left_out(self):
        # PrizePicks alone posts a line (NBA field goals made today): nothing to price it against
        ev = self.ev()
        ev["bookmakers"] = [b for b in ev["bookmakers"] if b["key"] == "prizepicks"]
        rows = of.build_props(ev, "nba", datetime(2026, 11, 19, 20, 1, tzinfo=timezone.utc),
                              markets=dict(of.EXTRA_PROP_MARKETS["nba"], **of.APP_ONLY_MARKETS["nba"]))
        self.assertEqual(rows, [])

    def test_extra_pull_respects_budget_and_core_first(self):
        calls = []
        real = of.get
        def fake(path, key, budget=None, **params):
            calls.append((path, params.get("markets")))
            if budget is not None:
                budget.used += len(params["markets"].split(","))
            return self.ev()
        of.get = fake
        try:
            class A: key, focus, extra_props_games = "k", "", 2
            def g(i, props=True):
                d = {"id": f"g{i}", "matchup": f"g{i}", "start": f"2026-11-20T0{i}:00:00Z", "in_progress": False,
                     "sport_key": "basketball_nba", "event_id": f"e{i}"}
                if props:
                    d["props"] = [{"player": "Star One", "stat": "FGM", "line": 9.5, "over": -110, "under": -110}]
                return d
            slates = {"nba": [g(3), g(1), g(2, props=False), g(4)]}
            n = len(of.EXTRA_PROP_MARKETS["nba"])
            b = of.Budget(2 * n + n - 1, 0, False)            # room for two games' markets, not three
            of.fetch_extra_props("nba", slates, {"nba"}, A, b)
            done = [x["id"] for x in slates["nba"] if x.get("props_extra")]
            self.assertEqual(done, ["g3", "g1"])              # soonest two with core props; g2 has none
            self.assertEqual(len(calls), 2)
            self.assertEqual(b.used, 2 * n)
            g1 = next(x for x in slates["nba"] if x["id"] == "g1")
            fgm = [r for r in g1["props"] if (r["player"], r["stat"]) == ("Star One", "FGM")]
            self.assertEqual(len(fgm), 1)                     # a stat already there is not duplicated
            self.assertEqual(fgm[0]["line"], 9.5)
            self.assertTrue(any(r["stat"] == "PR" for r in g1["props"]))
            # no room left: nothing more is fetched
            A.extra_props_games = 4
            of.fetch_extra_props("nba", slates, {"nba"}, A, b)
            self.assertEqual(len(calls), 2)
            self.assertTrue(any("extra props" in n for n in b.notes))
            # switched off (free plan): no calls
            A.extra_props_games = 0
            of.fetch_extra_props("nba", {"nba": [g(5)]}, {"nba"}, A, of.Budget(99, 0, False))
            self.assertEqual(len(calls), 2)
        finally:
            of.get = real


class FeedMainTests(unittest.TestCase):
    """The whole feed run against a stand-in for The Odds API: core props for every game first,
    the extra stats afterwards from what is left, nothing extra on the free plan."""

    def run_feed(self, remaining, argv_extra=(), n_games=3):
        from datetime import timedelta
        now = datetime.now(timezone.utc)
        calls, state = [], {"left": remaining}
        def o(name, player, point, price):
            return {"name": name, "description": player, "point": point, "price": price}
        def evs(sk):
            teams = [("Away A", "Home A"), ("Away B", "Home B"), ("Away C", "Home C"), ("Away D", "Home D")][:n_games]
            return [{"id": f"{sk}-{i}", "sport_key": sk, "home_team": h, "away_team": a_,
                     "commence_time": of.iso(now + timedelta(hours=2 + i))} for i, (a_, h) in enumerate(teams)]
        def lines(ev):
            def m(key, outs):
                return {"key": key, "last_update": of.iso(now), "outcomes": outs}
            mk = [m("h2h", [{"name": ev["home_team"], "price": -130}, {"name": ev["away_team"], "price": 110}]),
                  m("totals", [{"name": "Over", "point": 220.5, "price": -110}, {"name": "Under", "point": 220.5, "price": -110}])]
            return dict(ev, bookmakers=[{"key": "draftkings", "markets": mk}, {"key": "pinnacle", "markets": mk}])
        def props(ev, markets):
            mk = [{"key": k, "last_update": of.iso(now),
                   "outcomes": [o("Over", "Star One", 8.5, -115), o("Under", "Star One", 8.5, -105)]} for k in markets]
            return dict(ev, bookmakers=[{"key": "draftkings", "markets": mk},
                                        {"key": "prizepicks", "markets": mk}, {"key": "fanduel", "markets": mk}])
        def fake(path, key, budget=None, **params):
            cost = 0
            if path == "/sports":
                body = [{"key": "basketball_nba", "active": True}]
            elif path.endswith("/events"):
                body = evs(path.split("/")[2])
            elif path.endswith("/scores"):
                body, cost = [], 1
            elif path.endswith("/odds") and "/events/" in path:
                sk, eid = path.split("/")[2], path.split("/")[4]
                mk = params["markets"].split(",")
                body, cost = props(next(e for e in evs(sk) if e["id"] == eid), mk), len(mk)
            else:
                body, cost = [lines(e) for e in evs(path.split("/")[2])], len(params["markets"].split(","))
            calls.append((path, params.get("markets"), cost))
            state["left"] -= cost
            if budget is not None:
                budget.used += cost
                budget.remaining = state["left"]
            return body
        real, of.get = of.get, fake
        try:
            with tempfile.TemporaryDirectory() as d:
                out = os.path.join(d, "feed.json")
                of.main(["--key", "k", "--mode", "pregame", "--policy", "hourly", "--props", "nba,wnba,nfl,nhl,soccer",
                         "--props-games", "3", "--out", out, *argv_extra])
                return json.load(open(out)), calls
        finally:
            of.get = real

    def test_paid_plan_core_first_then_extras(self):
        feed, calls = self.run_feed(15000)
        games = feed["slates"][0]["games"]
        self.assertEqual(len(games), 3)
        core, extra = ",".join(of.PROP_MARKETS["nba"]), ",".join(of.EXTRA_PROP_MARKETS["nba"])
        prop_calls = [m for p, m, _ in calls if "/events/" in p and p.endswith("/odds")]
        alt = ",".join(of.ALT_MARKETS["nba"])
        # every core pull before any extra pull; DraftKings' alternate lines last (Dec 3, 2026)
        self.assertEqual(prop_calls, [core] * 3 + [extra] * 3 + [alt] * 3)
        self.assertEqual(feed["feed"]["extra_props_games"], 3)
        self.assertEqual(feed["feed"]["alt_games"], 3)
        stats = {r["stat"] for r in games[0]["props"]}
        self.assertTrue({"PTS", "REB", "AST", "PRA", "PR", "PA", "RA", "STL", "BLK", "STL_BLK"} <= stats, stats)
        self.assertNotIn("FGM", stats)                                # NBA field goals made: app-only, not fetched
        self.assertEqual(feed["feed"]["credits_used"], 3 + 3 * 4 + 3 * 6 + 3 * 3)
        # the result runs through the engine as it is
        for g in games:
            g.setdefault("ml", {"home": -130, "away": 110})
        res, _ = run_engine({"slates": feed["slates"]})
        self.assertTrue(any(s["label"].startswith("Star One PR ") for s in res["singles"]))

    def test_free_plan_gets_no_extras(self):
        feed, calls = self.run_feed(400)
        self.assertEqual(feed["feed"].get("extra_props_games"), 0)
        extra = ",".join(of.EXTRA_PROP_MARKETS["nba"])
        self.assertNotIn(extra, [m for _, m, _ in calls])
        self.assertLessEqual(feed["feed"]["credits_used"], 30)        # the free plan's cap is unchanged

    def test_extras_can_be_switched_off_or_capped(self):
        feed, _ = self.run_feed(15000, ["--extra-props-games", "0"])
        self.assertEqual(feed["feed"]["extra_props_games"], 0)
        feed, _ = self.run_feed(15000, ["--extra-props-games", "1"])
        self.assertEqual(feed["feed"]["extra_props_games"], 1)

    def test_extras_never_break_the_run_cap(self):
        feed, _ = self.run_feed(15000, ["--max-credits", "20"])        # 3 lines + 12 core leave 5: under one extra pull
        self.assertLessEqual(feed["feed"]["credits_used"], 20)
        self.assertEqual(feed["feed"]["extra_props_games"], 0)
        self.assertEqual(sum(1 for g in feed["slates"][0]["games"] if g.get("props")), 3)   # core coverage kept


class CloseCheckTests(unittest.TestCase):
    def test_labels_map_to_markets(self):
        m = cc.market_for
        self.assertEqual(m("Star One FGM Over 8.5", "nba"), "player_field_goals")
        self.assertEqual(m("Star One More 7.5 FGM", "nba"), "player_field_goals")
        self.assertEqual(m("Star One Higher 4.5 FTM", "wnba"), "player_frees_made")
        self.assertEqual(m("Big Three STL_BLK Under 2.5", "nba"), "player_blocks_steals")
        self.assertEqual(m("Wing Two Less 22.5 PA", "nba"), "player_points_assists")
        self.assertEqual(m("Kick Er FGM Over 1.5", "nfl"), "player_field_goals")
        self.assertEqual(m("Kick Er Lower 7.5 KICK_PTS", "nfl"), "player_kicking_points")
        self.assertEqual(m("Back One RUSH_REC_YDS Over 84.5", "ncaaf"), "player_rush_reception_yds")
        self.assertEqual(m("Home Hoops ML", "nba"), "h2h")                    # unchanged
        self.assertEqual(m("Star One More 24.5 PTS", "nba"), "player_points")


class OverBarTests(unittest.TestCase):
    """Config.over_min_p: a player over needs the sharp market at 58% or better; unders don't."""

    def leg(self, label, p_mkt, market="PROP", odds=-110.0):
        import numpy as np
        return ee.Leg("g", "nba", market, "Star One PTS", label, odds, p_mkt, p_mkt or 0.6, p_mkt or 0.6,
                      np.ones(10, dtype=bool))

    def pick(self, label, p, player, game="g1", promo=False):
        import numpy as np
        return ee.Pick(game, "nba", label, player, p, np.ones(200, dtype=np.int8), platform="PrizePicks",
                       team=player, player=player, p_mkt=p, mkt_checked=True, promo=promo)

    def test_leg_gate(self):
        cfg = ee.Config()
        self.assertEqual(cfg.over_min_p, 0.58)
        self.assertFalse(ee._over_ok(self.leg("Star One PTS Over 24.5", 0.57), cfg))
        self.assertTrue(ee._over_ok(self.leg("Star One PTS Over 24.5", 0.58), cfg))
        self.assertTrue(ee._over_ok(self.leg("Star One PTS Under 24.5", 0.53), cfg))
        self.assertTrue(ee._over_ok(self.leg("Over 220.5", 0.52, market="TOTAL"), cfg))   # game totals untouched
        self.assertTrue(ee._over_ok(self.leg("Star One PTS Over 24.5", 0.51), ee.Config(over_min_p=0.0)))
        # no other book's price: falls back to the final chance
        self.assertFalse(ee._over_ok(self.leg("Star One PTS Over 24.5", None), ee.Config(over_min_p=0.61)))

    def test_singles_carry_the_flag(self):
        rows = ee.find_singles([self.leg("Star One PTS Over 24.5", 0.56), self.leg("Star One PTS Under 24.5", 0.56)],
                               ee.Config())
        self.assertEqual({r["label"]: r["over_ok"] for r in rows},
                         {"Star One PTS Over 24.5": False, "Star One PTS Under 24.5": True})

    def test_pickem_entries_skip_weak_overs(self):
        picks = [self.pick("A One More 20.5 PTS", 0.57, "A One", "g1"),
                 self.pick("B Two Higher 5.5 REB", 0.60, "B Two", "g2"),
                 self.pick("C Three Less 7.5 AST", 0.57, "C Three", "g3"),
                 self.pick("D Four Lower 2.5 3PM", 0.56, "D Four", "g4")]
        used = lambda cfg: {l for e in ee.find_pickem_entries(picks, "PrizePicks", "power", cfg) for l in e["picks"]}
        on, off = used(ee.Config()), used(ee.Config(over_min_p=0.0))
        self.assertNotIn("A One More 20.5 PTS", on)        # over under 58%: out
        self.assertIn("B Two Higher 5.5 REB", on)          # over at 60%: in
        self.assertIn("C Three Less 7.5 AST", on)          # unders keep the old bar
        self.assertIn("A One More 20.5 PTS", off)          # rule off: back in


class NewEdgesTests(unittest.TestCase):
    """Dec 3, 2026: correlated pick'em, DraftKings alternate rungs, arbitrage, middles,
    college basketball, hockey off."""

    def pick(self, label, p, player, team, game="g1", sport="nfl", platform="PrizePicks"):
        import numpy as np
        return ee.Pick(game, sport, label, player, p, np.ones(500, dtype=np.int8), platform=platform,
                       team=team, player=player, p_mkt=p, mkt_checked=True)

    def test_pick_rho_signs(self):
        qb = self.pick("QB One More 250.5 PASS_YDS", 0.57, "QB One", "A")
        wr = self.pick("WR One More 70.5 REC_YDS", 0.57, "WR One", "A")
        wr_u = self.pick("WR One Less 70.5 REC_YDS", 0.57, "WR One", "A")
        opp = self.pick("WR Two More 70.5 REC_YDS", 0.57, "WR Two", "B")
        self.assertAlmostEqual(ee.pick_rho(qb, wr), ee.CORR_TABLE["nfl"]["team|PASS_YDS|REC_YDS"])
        self.assertAlmostEqual(ee.pick_rho(qb, wr_u), -ee.CORR_TABLE["nfl"]["team|PASS_YDS|REC_YDS"])
        self.assertAlmostEqual(ee.pick_rho(qb, opp), ee.CORR_TABLE["nfl"]["opp|PASS_YDS|REC_YDS"])
        self.assertEqual(ee.pick_rho(qb, qb), 0.0)

    def test_stack_priced_above_independence(self):
        picks = [self.pick("QB One More 250.5 PASS_YDS", 0.57, "QB One", "A"),
                 self.pick("WR One More 70.5 REC_YDS", 0.57, "WR One", "A"),
                 self.pick("RB Nine Less 60.5 RUSH_YDS", 0.57, "RB Nine", "C", game="g2")]
        cfg = ee.Config(ud_sizes=(3,), pick_min_mkt=0.5, over_min_p=0.0)
        rows = ee.find_pickem_entries(picks, "PrizePicks", "power", cfg)
        self.assertEqual(len(rows), 1)
        e = rows[0]
        self.assertGreater(e["corr_lift"], 0.04)                  # 0.57^3 x 6 = +11%; the stack adds more
        self.assertAlmostEqual(e["ev_independent"], 6 * 0.57 ** 3 - 1, places=3)
        self.assertTrue(e["corr_pairs"])
        off = ee.find_pickem_entries(picks, "PrizePicks", "power", replace(cfg, use_corr=False))[0]
        self.assertAlmostEqual(off["ev"], off["ev_independent"], places=3)
        self.assertEqual(off["corr_lift"], 0.0)

    def test_alt_rungs_priced_and_deduped_in_parlays(self):
        slate = {"slates": [{"sport": "nba", "games": [{
            "id": "Away @ Home", "home": "Home", "away": "Away", "start": "2030-01-01T00:00:00Z",
            "ml": {"home": -150, "away": 130}, "total": {"line": 220.5, "over": -110, "under": -110},
            "consensus": {"ml": {"home": -150, "away": 130}, "total": {"line": 220.5, "over": -110, "under": -110}},
            "props": [{"player": "Star Guy", "team": "Home", "stat": "PTS", "line": 25.5, "over": -110, "under": -110,
                       "consensus": {"over": -110, "under": -110},
                       "alt_lines": [{"line": 22.5, "over": -150, "under": 115},
                                     {"line": 28.5, "over": 220, "under": -300}],
                       "alt_consensus": {"22.5": {"over": -220, "under": 175, "book": "pinnacle"}}}]}]}]}
        cfg = ee.Config(sims=4000)
        legs, picks, _ = ee.simulate_all(slate, cfg)
        alt = {l.label: l for l in legs if l.alt}
        self.assertEqual(alt["Star Guy PTS Over 22.5"].alt, "direct")
        self.assertAlmostEqual(alt["Star Guy PTS Over 22.5"].p_market,
                               ee.devig([ee.dec(-220), ee.dec(175)])[0], places=6)
        self.assertGreater(alt["Star Guy PTS Over 22.5"].ev, 0.1)   # -150 at a ~67% sharp price
        self.assertEqual(alt["Star Guy PTS Over 28.5"].alt, "stretched")
        res = ee.run(slate, cfg)
        self.assertIn("Star Guy PTS Over 22.5", [x["label"] for x in res["alt_edges"]])

    def test_arbs_and_fee(self):
        g = {"id": "A @ H", "home": "H", "away": "A", "start": "2030-01-01T00:00:00Z",
             "book_lines": {"ml": {"draftkings": {"home": 120, "away": -110}, "kalshi": {"home": -105, "away": 115},
                                   "pinnacle": {"home": 105, "away": -125}},
                            "total": {"draftkings": {"line": 220.5, "over": -110, "under": -110},
                                      "fanduel": {"line": 220.5, "over": -105, "under": -115}}}}
        arbs = ee.find_arbs({"slates": [{"sport": "nba", "games": [g]}]}, ee.Config())
        self.assertEqual(len(arbs), 1)
        a = arbs[0]
        self.assertEqual({s["book"] for s in a["sides"]}, {"draftkings", "kalshi"})
        self.assertEqual(a["accounts_needed"], ["kalshi"])
        d1, d2 = ee.dec(120), 1 + (ee.dec(115) - 1) * 0.98
        self.assertAlmostEqual(a["margin"], round(1 / (1 / d1 + 1 / d2) - 1, 4))
        self.assertAlmostEqual(sum(s["stake_per_100"] for s in a["sides"]), 100, places=1)

    def test_middle_on_moved_total(self):
        slate = {"slates": [{"sport": "nba", "games": [{
            "id": "Away @ Home", "home": "Home", "away": "Away", "start": "2030-01-01T00:00:00Z",
            "ml": {"home": -150, "away": 130}, "total": {"line": 226.5, "over": -110, "under": -105},
            "consensus": {"total": {"line": 226.5, "over": -110, "under": -110}}}]}],
            "open_positions": [{"id": "x1", "name": "Over 221.5", "game": "Away @ Home", "odds": -110}]}
        cfg = ee.Config(sims=4000)
        legs, _, _ = ee.simulate_all(slate, cfg)
        m = ee.find_middles(slate, legs, cfg)
        self.assertEqual(len(m), 1)
        self.assertEqual(m[0]["hedge"], "Under 226.5")
        self.assertEqual(m[0]["window"], [221.5, 226.5])
        self.assertGreater(m[0]["p_window"], 0.08)
        self.assertGreater(m[0]["held_ev_now"], 0.0)                 # the held over is now worth more

    def test_hockey_off_ncaab_on(self):
        g = lambda gid: {"id": gid, "home": "H", "away": "A", "start": "2030-01-01T00:00:00Z",
                         "ml": {"home": -150, "away": 130}, "total": {"line": 145.5, "over": -110, "under": -110}}
        slate = {"slates": [{"sport": "nhl", "games": [dict(g("A @ H"), total={"line": 5.5, "over": -110, "under": -110})]},
                            {"sport": "ncaab", "games": [g("C @ D")]}]}
        skipped = []
        legs, _, _ = ee.simulate_all(slate, ee.Config(sims=4000), skipped)
        self.assertEqual({l.sport for l in legs}, {"ncaab"})
        self.assertEqual(skipped[0]["reason"], "sport turned off")


class NewsWatchTests(unittest.TestCase):
    def test_newly_out_and_lagging_lines(self):
        import news_watch as nw
        prev = {"1": {"name": "Star", "team": "Home", "status": "day-to-day"}}
        cur = {"1": {"name": "Star", "team": "Home", "status": "out"},
               "2": {"name": "Bench", "team": "Home", "status": "out"}}
        self.assertEqual({x["id"] for x in nw.newly_out(prev, cur)}, {"1", "2"})
        self.assertEqual(nw.newly_out(None, cur), [])                  # first read sets the baseline
        self.assertEqual(nw.newly_out(cur, cur), [])
        rows = [{"player": "Teammate", "stat": "PTS", "line": 22.5, "over": -110, "under": -110,
                 "consensus": {"over": -150, "under": 125}, "pp_line": 19.5},     # sharp moved up, app didn't
                {"player": "Other", "stat": "REB", "line": 8.5, "over": -110, "under": -110,
                 "consensus": {"over": -110, "under": -110}, "ud_line": 8.5}]
        hits = nw.lagging(rows, "nba")
        kinds = {(h["kind"], h.get("pick") or h.get("bet")) for h in hits}
        self.assertIn(("pickem", "Teammate More 19.5 PTS"), kinds)
        self.assertIn(("draftkings", "Teammate PTS Over 22.5"), kinds)
        self.assertFalse(any("Other" in (h.get("pick") or h.get("bet")) for h in hits))


class StretchedAltTests(unittest.TestCase):
    """Dec 3, 2026: stretched alternate rungs stay out of parlays and SGP checks."""
    def _leg(self, label, game, alt, odds=-350, p=0.84):
        import edge_engine as ee
        import numpy as np
        rng = np.random.default_rng(1)
        return ee.Leg(game_id=game, sport="nba", market="PROP", group=game + label.split(" Over")[0], label=label,
                      odds=odds, p_market=p, p_model=p, p_final=p, hits=(rng.random(4000) < p).astype(np.int8),
                      alt=alt)
    def test_stretched_not_in_parlays(self):
        import edge_engine as ee
        cfg = ee.Config()
        legs = [self._leg("A PTS Over 11.5", "g1", "stretched"), self._leg("B PTS Over 14.5", "g2", "stretched")]
        self.assertGreater(legs[0].ev, 0.05)          # a real edge on paper, still kept out
        self.assertEqual(ee.find_parlays(legs, cfg), [])
        self.assertEqual(ee.find_sgp_checks(legs, cfg, set()), [])


class PickemFirstTests(unittest.TestCase):
    """Dec 3, 2026: pick'em before DraftKings; DraftKings capped per scan and in the open book."""
    def _t(self, kind, names, games, plat=None):
        a = {"type": kind, "legs": names, "games": games, "p": 0.3, "ev": 0.08, "decimal": 3.5}
        if plat: a["platform"] = plat
        return a
    def test_dk_cap_per_scan_and_open(self):
        import edge_engine as ee
        cfg = ee.Config()
        dk1 = self._t("parlay", ["A PTS Under 10.5", "B REB Under 5.5"], ["g1", "g2"])
        dk2 = self._t("parlay", ["C PTS Under 10.5", "D REB Under 5.5"], ["g3", "g4"])
        pk = self._t("pickem", ["E Less 10.5 PTS", "F More 5.5 REB"], ["g5", "g6"], "PrizePicks")
        kept, exp = ee.apply_exposure([dk1, dk2, pk], [], cfg)
        self.assertIn(pk, kept); self.assertIn(dk1, kept); self.assertNotIn(dk2, kept)
        opens = [{"games": [f"x{i}"], "legs": [f"P{i} PTS Under 9.5"]} for i in range(4)]
        kept, exp = ee.apply_exposure([dk1, pk], opens, cfg)
        self.assertEqual(kept, [pk])            # four DraftKings tickets already open
        opens_pk = [{"games": [f"x{i}"], "legs": [f"P{i} Less 9.5 PTS"]} for i in range(4)]
        kept, exp = ee.apply_exposure([dk1, pk], opens_pk, cfg)
        self.assertEqual(kept, [dk1, pk])       # open pick'em entries don't use DraftKings' room


class Dec5ExposureTests(unittest.TestCase):
    """Dec 5, 2026: one ticket per player, 3 legs per game, no same-game unders, no college props."""
    def test_same_game_unders(self):
        import edge_engine as ee
        self.assertTrue(ee._same_game_unders([("g", "Tyler Tejada Lower 16.5 PTS"), ("g", "Tru Washington Lower 12.5 PTS")]))
        self.assertTrue(ee._same_game_unders([("g", "Under 153.5"), ("g", "A Less 9.5 REB")]))
        self.assertFalse(ee._same_game_unders([("g", "A Lower 9.5 PTS"), ("h", "B Lower 9.5 PTS")]))
        self.assertFalse(ee._same_game_unders([("g", "A Lower 9.5 PTS"), ("g", "B Higher 4.5 REB")]))
    def test_player_and_game_caps(self):
        import edge_engine as ee
        cfg = ee.Config()
        def t(names, games, plat="PrizePicks"):
            return {"type": "pickem", "platform": plat, "legs": names,
                    "legs_detail": [{"name": n, "game": g} for n, g in zip(names, games)], "games": games}
        opens = [{"games": ["g1", "g2"], "legs": ["Tejada Less 16.5 PTS", "X Less 5.5 REB"]}]
        a = t(["Tejada Lower 16.5 PTS", "Y Higher 3.5 AST"], ["g1", "g3"], "Underdog")
        kept, exp = ee.apply_exposure([a], opens, cfg)
        self.assertEqual(kept, [])                       # Tejada already on a ticket
        opens = [{"games": ["g1", "g1"], "legs": ["A Less 1.5 X", "B More 2.5 X"]}]
        b = t(["C Less 3.5 X", "D More 4.5 X"], ["g1", "g4"])
        kept, _ = ee.apply_exposure([b], opens, cfg)
        self.assertEqual(kept, [b])                      # g1 goes to 3 legs: allowed
        c = t(["E Less 3.5 X", "F More 4.5 X"], ["g1", "g5"])
        kept, _ = ee.apply_exposure([b, c], opens, cfg)
        self.assertEqual(kept, [b])                      # a 4th g1 leg: blocked
    def test_college_props_off(self):
        import edge_engine as ee
        self.assertIn("ncaab", ee.Config().prop_skip_sports)


if __name__ == "__main__":
    unittest.main()


class MedianSourceTests(unittest.TestCase):
    """Dec 16, 2026 (Quentin Grimes PRA): a price from the median of retail books is not a
    sharp check, so the leg and the app picks priced from it count as unchecked."""

    def _priced(self, book):
        import copy
        s = copy.deepcopy(json.load(open(os.path.join(os.path.dirname(__file__), "slate_example.json"))))
        for sl in s["slates"]:
            for g in sl.get("games", []):
                for p in g.get("props", []):
                    if p["player"] == "AAA QB1":
                        p["consensus"] = {"over": -120, "under": -110}
                        p["consensus_book"] = book
                if g.get("ml") and sl["sport"] == "nfl":
                    g["consensus"] = {"ml": dict(g["ml"]), "books": {"ml": book}}
        res = ee.run(s, ee.Config(sims=4000))
        legs = [x for x in res.get("singles", []) if "AAA QB1" in x.get("label", x.get("name", ""))]
        picks = [x for x in res.get("picks_priced", []) if "AAA QB1" in x.get("label", "")]
        return legs, picks

    def test_named_book_is_checked_median_is_not(self):
        _, sharp = self._priced("pinnacle")
        _, med = self._priced("median")
        self.assertTrue(sharp and med)
        self.assertTrue(all(p["checked"] for p in sharp))
        self.assertFalse(any(p["checked"] for p in med))

    def test_sharp_src_helper(self):
        from edge_engine import _sharp_src
        self.assertTrue(_sharp_src({"books": {"ml": "pinnacle"}}, "ml"))
        self.assertTrue(_sharp_src({}, "ml"))
        self.assertFalse(_sharp_src({"books": {"ml": "median"}}, "ml"))


class SourcePathTests(unittest.TestCase):
    """Dec 16, 2026: every way a prop can be priced, and whether the engine treats it as
    confirmed by a sharp book. A test fails if a weaker source is ever trusted more."""

    def _pick(self, **prop):
        import copy
        s = copy.deepcopy(json.load(open(os.path.join(os.path.dirname(__file__), "slate_example.json"))))
        for sl in s["slates"]:
            for g in sl.get("games", []):
                for p in g.get("props", []):
                    if p["player"] == "AAA QB1":
                        for k, v in prop.items():
                            if v is None:
                                p.pop(k, None)
                            else:
                                p[k] = v
        legs, picks = ee.simulate_all(s, ee.Config(sims=4000))[:2]
        legs = [l for l in legs if l.group.startswith("AAA QB1")]
        picks = [p for p in picks if p.group.startswith("AAA QB1")]
        return legs, picks

    def test_paths(self):
        sharp = dict(consensus={"over": -120, "under": -110}, consensus_book="pinnacle")
        cases = {
            "sharp": (sharp, True),
            "median": (dict(consensus={"over": -120, "under": -110}, consensus_book="median"), False),
            "draftkings_only": (dict(consensus=None, consensus_book=None), False),
            "one_side_only": (dict(consensus=None, under=None), False),
        }
        for name, (prop, want) in cases.items():
            legs, picks = self._pick(**prop)
            self.assertTrue(legs, name)
            self.assertTrue(all(l.checked == want for l in legs), name)
            self.assertTrue(all(p.mkt_checked == want for p in picks), name)

    def test_red_flags(self):
        sharp = dict(consensus={"over": -120, "under": -110}, consensus_book="pinnacle")
        legs, picks = self._pick(**sharp)                       # line 244.5 vs baseline 251: fine
        self.assertFalse(any(l.flag for l in legs + picks))
        legs, picks = self._pick(baseline=360, **sharp)          # line 30%+ under his average
        self.assertTrue(all(l.flag and ee._suspect(l, ee.Config()) for l in legs))
        self.assertTrue(all(p.suspect for p in picks))
        legs, picks = self._pick(baseline=None, consensus={"over": -120, "under": -110}, consensus_book="median")
        self.assertTrue(all(p.suspect and p.flag for p in picks))   # Grimes: no stats, no sharp book
        legs, picks = self._pick(baseline=None, **sharp)         # no stats but a sharp price: allowed
        self.assertFalse(any(p.flag for p in picks))
