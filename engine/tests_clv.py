#!/usr/bin/env python3
"""tests_clv.py - closing-line value recording (Nov 25, 2026 fixes): each leg measured on its own,
moved lines recorded, picks never left without a closing record, closes taken near the start,
stale picks time-stamped. The Odds API is replaced by a stand-in.

    python3 tests_clv.py
"""
import json, os, sys, tempfile, unittest, io, contextlib
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import clv, close_check as cc, odds_feed as of

T0 = datetime(2026, 11, 26, 20, 0, tzinfo=timezone.utc)      # the alert
ms = lambda t: int(t.timestamp() * 1000)
iso = lambda t: t.isoformat().replace("+00:00", "Z")
G1, G2 = "Away A @ Home A", "Away B @ Home B"


def dk_alert(**kw):
    return dict({"id": "a1", "created": ms(T0), "model": "core", "status": "open", "sport": "nba",
                 "platform": "DraftKings", "kind": "parlay", "ev": 0.08, "ev_market": 0.08, "decimal": 3.3,
                 "legs_detail": [{"name": "Star One PTS Over 24.5", "game": G1, "odds": -110, "p_mkt": 0.56, "checked": True},
                                 {"name": "Wing Two REB Under 6.5", "game": G2, "odds": -115, "p_mkt": 0.57, "checked": True}]}, **kw)


def pick_alert(**kw):
    return dict({"id": "p1", "created": ms(T0), "model": "core", "status": "open", "sport": "nba",
                 "platform": "PrizePicks", "kind": "prizepicks", "payouts": "power", "picks": 2, "decimal": 3,
                 "ev": 0.05, "ev_market": 0.05,
                 "legs_detail": [{"name": "Star One More 23.5 PTS", "game": G1, "p_mkt": 0.60, "checked": True},
                                 {"name": "Wing Two Less 7.5 REB", "game": G2, "p_mkt": 0.59, "checked": True}]}, **kw)


def game(start, legs=None, picks=None):
    return {"start": iso(start), "sport": "nba", "legs": legs or {}, "picks": picks or {}}


class AttachTests(unittest.TestCase):
    def test_each_leg_is_measured_on_its_own(self):
        st = T0 + timedelta(hours=3)
        closing = {"games": {
            G1: game(st, {"Star One PTS Over 24.5": {"o": -125, "pm": 0.585, "c": True, "t": iso(st - timedelta(minutes=12))}}),
            # never re-priced: its "close" is the alert's own price
            G2: game(st, {"Wing Two REB Under 6.5": {"o": -115, "pm": 0.57, "c": True, "t": iso(T0)}})}}
        (u,) = clv.attach([dk_alert()], closing, st + timedelta(minutes=5))
        c, rows = u["data"]["clv"], u["data"]["leg_clv"]
        self.assertEqual(c["status"], "no_gap")          # the ticket as a whole still isn't fully measured
        self.assertFalse(c["kpi"])
        self.assertEqual(c["legs_measured"], 1)          # ...but its re-priced leg now counts
        self.assertTrue(rows[0]["measured"]); self.assertFalse(rows[1]["measured"])
        self.assertEqual((rows[0]["gap_min"], rows[0]["lead_min"]), (168, 12))
        want = round(0.585 * clv.dec(-110) - 1, 4)
        self.assertAlmostEqual(rows[0]["edge_at_close"], want, places=4)
        self.assertAlmostEqual(c["leg_edge_mean"], want, places=4)
        self.assertNotIn("edge_at_close", rows[1])

    def test_fully_measured_ticket_keeps_its_old_reading(self):
        st = T0 + timedelta(hours=2)
        t = iso(st - timedelta(minutes=10))
        closing = {"games": {
            G1: game(st, picks={"Star One More 23.5 PTS": {"pm": 0.62, "c": True, "t": t}}),
            G2: game(st, picks={"Wing Two Less 7.5 REB": {"pm": 0.56, "c": True, "t": t}})}}
        (u,) = clv.attach([pick_alert()], closing, st + timedelta(minutes=1))
        c = u["data"]["clv"]
        self.assertEqual((c["status"], c["kpi"], c["legs_measured"]), ("ok", True, 2))
        self.assertAlmostEqual(c["mean"], 3 * 0.62 * 0.56 - 1, places=4)
        self.assertAlmostEqual(c["leg_edge_mean"], (0.02 - 0.03) / 2, places=4)   # change in each pick's chance

    def test_a_moved_line_is_recorded_not_dropped(self):
        st = T0 + timedelta(hours=2)
        t = iso(st - timedelta(minutes=10))
        closing = {"games": {
            G1: game(st, {"Star One PTS Over 25.5": {"o": -110, "pm": 0.52, "c": True, "t": t},      # line went up: for the over
                          "Star One PTS Under 25.5": {"o": -110, "pm": 0.48, "c": True, "t": t},
                          "Star Onetwo PTS Over 30.5": {"o": -110, "pm": 0.5, "c": True, "t": t}}),
            G2: game(st, {"Wing Two REB Under 7.5": {"o": -120, "pm": 0.55, "c": True, "t": t}})}}   # went up: against the under
        (u,) = clv.attach([dk_alert()], closing, st + timedelta(minutes=1))
        r0, r1 = u["data"]["leg_clv"]
        self.assertEqual((r0["line_moved"], r0["close_line"], r0["line_for"]), (True, 25.5, True))
        self.assertEqual((r1["line_moved"], r1["close_line"], r1["line_for"]), (True, 7.5, False))
        self.assertEqual(u["data"]["clv"]["legs_line_moved"], 2)
        # pick'em wording
        m = clv._moved_line("Star One More 23.5 PTS", {"Star One More 22.5 PTS": {}, "Star One Less 22.5 PTS": {},
                                                         "Star One More 22.5 PRA": {}})
        self.assertEqual(m, {"line_moved": True, "close_line": 22.5, "line_for": False})
        self.assertIsNone(clv._moved_line("Star One More 23.5 PTS", {"Other Guy More 22.5 PTS": {}}))
        self.assertIsNone(clv._moved_line("Home A ML", {"Away A ML": {}}))


class FinalizeTests(unittest.TestCase):
    def test_afternoon_pick_without_overlay_gets_a_record_after_26_hours(self):
        a = dk_alert()
        self.assertEqual(cc.finalize([a], {}, T0 + timedelta(hours=25)), [])           # games may not have started
        (u,) = cc.finalize([a], {}, T0 + timedelta(hours=27))
        self.assertEqual(u["data"]["clv"]["status"], "no_close")                       # said plainly, not left blank
        self.assertEqual(u["data"]["clv"]["legs_measured"], 0)

    def test_stored_start_times_settle_a_pick_as_soon_as_games_begin(self):
        st = T0 + timedelta(hours=3)
        a = dk_alert(starts={G1: iso(st), G2: iso(st)})
        over = {"games": {G1: game(st, {"Star One PTS Over 24.5": {"o": -130, "pm": 0.59, "c": True,
                                                                     "t": iso(st - timedelta(minutes=8))}})}}
        self.assertEqual(cc.finalize([a], over, st - timedelta(minutes=1)), [])
        (u,) = cc.finalize([a], over, st + timedelta(minutes=2))                        # G2 was never in the overlay
        c = u["data"]["clv"]
        self.assertEqual((c["legs_measured"], c["status"]), (1, "no_gap"))
        self.assertFalse(u["data"]["leg_clv"][1]["measured"])
        # a leg's own "start" works too
        b = dk_alert()
        for l in b["legs_detail"]:
            l["start"] = iso(st)
        self.assertEqual(len(cc.finalize([b], over, st + timedelta(minutes=2))), 1)

    def test_already_finalized_or_other_models_are_left_alone(self):
        self.assertEqual(cc.finalize([dk_alert(clv={"status": "ok"})], {}, T0 + timedelta(hours=40)), [])
        self.assertEqual(cc.finalize([dk_alert(model="live")], {}, T0 + timedelta(hours=40)), [])


class PlanTests(unittest.TestCase):
    def ev(self, start):
        return {G1: ("nba", "basketball_nba", {"id": "e1", "commence_time": iso(start), "home_team": "Home A", "away_team": "Away A"})}

    def test_an_early_close_is_replaced_by_one_near_the_start(self):
        st = T0 + timedelta(hours=3)
        a = dk_alert()
        early = {"games": {G1: dict(game(st, {"Star One PTS Over 24.5": {"o": -110, "pm": 0.56, "c": True,
                                                                           "t": iso(st - timedelta(minutes=70))}}),
                                    fetched={"player_points": iso(st - timedelta(minutes=70))})}}
        now = st - timedelta(minutes=20)
        want, _ = cc.plan([a], self.ev(st), early, now, timedelta(minutes=45))
        self.assertEqual(list(want[G1]["markets"]), ["player_points"])                  # 70 minutes out no longer stands
        near = {"games": {G1: dict(game(st, {"Star One PTS Over 24.5": {"o": -110, "pm": 0.56, "c": True,
                                                                          "t": iso(st - timedelta(minutes=30))}}),
                                   fetched={"player_points": iso(st - timedelta(minutes=30))})}}
        want, _ = cc.plan([a], self.ev(st), near, now, timedelta(minutes=45))
        self.assertEqual(want, {})                                                      # 30 minutes out does

    def test_only_games_inside_the_window(self):
        a = dk_alert()
        now = T0 + timedelta(minutes=30)
        self.assertEqual(cc.plan([a], self.ev(now + timedelta(minutes=50)), {}, now, timedelta(minutes=45))[0], {})
        self.assertIn(G1, cc.plan([a], self.ev(now + timedelta(minutes=40)), {}, now, timedelta(minutes=45))[0])
        self.assertEqual(cc.plan([a], self.ev(now + timedelta(minutes=2)), {}, now, timedelta(minutes=45))[0], {})


class LineMoveTests(unittest.TestCase):
    """Dec 3, 2026: a re-priced line at a new number replaces the old one in the snapshot."""

    def test_snapshot_drops_a_superseded_line(self):
        now = datetime(2026, 12, 3, 20, tzinfo=timezone.utc)
        prev = {"games": {"G": {"start": "2026-12-04T01:00:00Z", "legs": {
            "Kyrie Irving STL Under 1.5": {"o": -190, "pm": 0.68}, "Over 224.5": {"o": -110, "pm": 0.5},
            "LeBron James PTS Over 24.5": {"o": -115, "pm": 0.52}}, "picks": {}}}}
        res = {"games": [{"game": "G", "start": "2026-12-04T01:00:00Z", "sport": "nba"}],
               "singles": [{"game": "G", "label": "Kyrie Irving STL Under 2.5", "odds": -400, "p_market": 0.8},
                           {"game": "G", "label": "Over 226.5", "odds": -110, "p_market": 0.5}]}
        legs = clv.snapshot(res, prev, now)["games"]["G"]["legs"]
        self.assertNotIn("Kyrie Irving STL Under 1.5", legs)
        self.assertNotIn("Over 224.5", legs)
        self.assertIn("LeBron James PTS Over 24.5", legs)      # not re-priced: kept

    def test_moved_line_directions(self):
        self.assertFalse(clv._moved_line("A B STL Under 1.5", {"A B STL Under 2.5": {}})["line_for"])
        self.assertTrue(clv._moved_line("Over 224.5", {"Over 226.5": {}})["line_for"])
        self.assertTrue(clv._moved_line("Boston Celtics -3.5", {"Boston Celtics -4.5": {}})["line_for"])
        self.assertIsNone(clv._moved_line("Over 224.5", {"Under 224.5": {}}))


class MainTests(unittest.TestCase):
    """The whole check against a stand-in for The Odds API."""

    def run_check(self, alerts, overlay, now, starts, extra=()):
        calls = []
        def o(name, player, point, price):
            return {"name": name, "description": player, "point": point, "price": price}
        def fake(path, key, budget=None, **params):
            calls.append((path, params.get("markets")))
            if path == "/sports":
                if budget is not None:
                    budget.remaining = 15000
                return [{"key": "basketball_nba", "active": True}]
            if path.endswith("/events"):
                if "basketball_nba" not in path:
                    return []
                return [{"id": f"e{i}", "home_team": g.split(" @ ")[1], "away_team": g.split(" @ ")[0],
                         "commence_time": iso(st)} for i, (g, st) in enumerate(starts.items())]
            mk = params["markets"].split(",")
            if budget is not None:
                budget.used += len(mk); budget.remaining = 15000 - budget.used
            pts = [o("Over", "Star One", 24.5, -130), o("Under", "Star One", 24.5, 105)]
            reb = [o("Over", "Wing Two", 6.5, 100), o("Under", "Wing Two", 6.5, -125)]
            outs = {"player_points": pts, "player_rebounds": reb}
            books = [{"key": b, "markets": [{"key": m, "last_update": iso(now), "outcomes": outs[m]} for m in mk if m in outs]}
                     for b in ("draftkings", "pinnacle", "fanduel")]
            return {"id": "x", "bookmakers": books}
        real, of.get = of.get, fake
        try:
            with tempfile.TemporaryDirectory() as d:
                ap, op, out, cu = (os.path.join(d, n) for n in ("alerts.json", "prev.json", "overlay.json", "clv_updates.json"))
                json.dump([{"id": a["id"], "data": {k: v for k, v in a.items() if k != "id"}} for a in alerts], open(ap, "w"))
                argv = ["--alerts", ap, "--key", "k", "--out", out, "--clv-out", cu, "--now", iso(now), *extra]
                if overlay is not None:
                    json.dump(overlay, open(op, "w")); argv += ["--overlay", op]
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    cc.main(argv)
                ups = {f[:-5]: json.load(open(os.path.join(d, "clv_updates", f)))
                       for f in (os.listdir(os.path.join(d, "clv_updates")) if os.path.isdir(os.path.join(d, "clv_updates")) else [])}
                ov = json.load(open(out)) if os.path.exists(out) else None
                return buf.getvalue().strip(), ups, ov, calls
        finally:
            of.get = real

    def test_reprice_then_settle_with_per_leg_record(self):
        st1, st2 = T0 + timedelta(hours=3), T0 + timedelta(hours=9)
        starts = {G1: st1, G2: st2}
        a = dk_alert()
        # 30 minutes before the first game: its market is re-priced, both start times are stored on the pick
        line, ups, ov, calls = self.run_check([a], None, st1 - timedelta(minutes=30), starts)
        self.assertIn("re-priced", line); self.assertIn("wrote", line)
        self.assertIn("Star One PTS Over 24.5", ov["games"][G1]["legs"])
        self.assertEqual(ups["a1"]["starts"], {G1: iso(st1), G2: iso(st2)})
        self.assertNotIn("clv", ups["a1"])
        self.assertEqual([m for p, m in calls if "/events/" in p], ["player_points"])   # one market, one credit
        a["starts"] = ups["a1"]["starts"]
        # after the second game starts (never re-priced): the pick is settled with one measured leg
        line, ups, _, _ = self.run_check([a], ov, st2 + timedelta(minutes=5), {})
        c = ups["a1"]["clv"]
        self.assertEqual((c["legs_measured"], c["status"]), (1, "no_gap"))
        rows = ups["a1"]["leg_clv"]
        self.assertTrue(rows[0]["measured"]); self.assertEqual(rows[0]["lead_min"], 30)
        self.assertIn("1 with a measured leg", line)

    def test_stale_picks_are_stamped_once(self):
        now = T0 + timedelta(hours=1)
        s1 = dk_alert(id="s1", status="stale")
        s2 = dk_alert(id="s2", status="stale", stale_seen_at=123)
        line, ups, _, _ = self.run_check([s1, s2, dk_alert(id="o1")], None, now, {G1: now + timedelta(hours=5), G2: now + timedelta(hours=5)})
        self.assertEqual(ups["s1"]["stale_seen_at"], ms(now))
        self.assertNotIn("stale_seen_at", ups.get("s2", {}))
        self.assertNotIn("stale_seen_at", ups.get("o1", {}))
        self.assertIn("first seen stale 1", line)

    def test_nothing_to_do_spends_nothing(self):
        now = T0 + timedelta(hours=1)
        a = dk_alert(starts={G1: iso(now + timedelta(hours=5)), G2: iso(now + timedelta(hours=5))})
        line, ups, ov, calls = self.run_check([a], None, now, {G1: now + timedelta(hours=5), G2: now + timedelta(hours=5)})
        self.assertIn("0 credits", line)
        self.assertEqual(ups, {}); self.assertIsNone(ov)
        self.assertFalse([p for p, _ in calls if "/events/" in p])

    def test_old_pick_with_no_close_is_recorded_as_no_close(self):
        a = dk_alert(created=ms(T0 - timedelta(hours=40)))
        line, ups, _, _ = self.run_check([a], None, T0, {})
        self.assertEqual(ups["a1"]["clv"]["status"], "no_close")


if __name__ == "__main__":
    unittest.main()
