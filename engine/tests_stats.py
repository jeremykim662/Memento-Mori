#!/usr/bin/env python3
"""tests_stats.py - the stats added Nov 19, 2026 (field goals made, free throws made, two-stat
combos, steals/blocks/turnovers; NFL kickers and yardage combos) through the whole chain:
the odds feed's parser, the engine's pricing and the closing check's market map.

    python3 tests_stats.py
"""
import json, math, os, subprocess, sys, tempfile, unittest
from datetime import datetime, timezone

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
        self.assertEqual(prop_calls, [core] * 3 + [extra] * 3)        # every core pull before any extra pull
        self.assertEqual(feed["feed"]["extra_props_games"], 3)
        stats = {r["stat"] for r in games[0]["props"]}
        self.assertTrue({"PTS", "REB", "AST", "PRA", "PR", "PA", "RA", "STL", "BLK", "STL_BLK"} <= stats, stats)
        self.assertNotIn("FGM", stats)                                # NBA field goals made: app-only, not fetched
        self.assertEqual(feed["feed"]["credits_used"], 3 + 3 * 4 + 3 * 6)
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


if __name__ == "__main__":
    unittest.main()
