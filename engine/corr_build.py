"""Residual correlations between players' stats in the same game, from ESPN box scores.

For every qualifying player (a regular: >= 10 games, NBA >= 20 minutes a game), each stat is
standardized against his own season (z = (x - his mean) / his sd). Pairs of players in the same
game are pooled by relation (teammate / opponent) and stat pair, and the Pearson correlation of
their z-scores is the latent correlation the engine uses (Gaussian copula) to price two picks
from one game together. Also: each player stat vs his team's points and the game total."""
import json, glob, os, sys, math, itertools, collections
import numpy as np

NBA_STATS = ["PTS", "REB", "AST", "3PM", "PRA", "PR", "PA", "RA", "STL", "BLK"]
NFL_STATS = ["PASS_YDS", "RUSH_YDS", "REC", "REC_YDS"]


def nba_rows(path):
    j = json.load(open(path))
    comp = j["header"]["competitions"][0]
    score = {c["team"]["displayName"]: float(c.get("score") or 0) for c in comp["competitors"]}
    gid = comp["id"]
    rows = []
    for b in (j.get("boxscore") or {}).get("players") or []:
        team = b["team"]["displayName"]
        for st in b["statistics"]:
            lab = st.get("labels") or []
            for a in st.get("athletes", []):
                if a.get("didNotPlay") or not a.get("stats"):
                    continue
                d = dict(zip(lab, a["stats"]))
                try:
                    mins = float(d.get("MIN") or 0)
                    pts, reb, ast = float(d["PTS"]), float(d["REB"]), float(d["AST"])
                    tpm = float(str(d["3PT"]).split("-")[0])
                    stl, blk = float(d["STL"]), float(d["BLK"])
                except (KeyError, ValueError):
                    continue
                if mins <= 0:
                    continue
                rows.append(dict(game=gid, team=team, player=a["athlete"]["id"], min=mins,
                                 team_pts=score.get(team, 0), total=sum(score.values()),
                                 s={"PTS": pts, "REB": reb, "AST": ast, "3PM": tpm, "PRA": pts + reb + ast,
                                    "PR": pts + reb, "PA": pts + ast, "RA": reb + ast, "STL": stl, "BLK": blk}))
    return rows


def nfl_rows(path):
    j = json.load(open(path))
    comp = j["header"]["competitions"][0]
    score = {c["team"]["displayName"]: float(c.get("score") or 0) for c in comp["competitors"]}
    gid = comp["id"]
    per = {}
    for b in (j.get("boxscore") or {}).get("players") or []:
        team = b["team"]["displayName"]
        for st in b["statistics"]:
            name, lab = st.get("name"), st.get("labels") or []
            for a in st.get("athletes", []):
                d = dict(zip(lab, a.get("stats") or []))
                pid = a["athlete"]["id"]
                r = per.setdefault(pid, dict(game=gid, team=team, player=pid, min=1, team_pts=score.get(team, 0),
                                             total=sum(score.values()), s={}))
                try:
                    if name == "passing":
                        r["s"]["PASS_YDS"] = float(d["YDS"])
                    elif name == "rushing":
                        r["s"]["RUSH_YDS"] = float(d["YDS"])
                    elif name == "receiving":
                        r["s"]["REC"] = float(d["REC"]); r["s"]["REC_YDS"] = float(d["YDS"])
                except (KeyError, ValueError):
                    pass
    return list(per.values())


def standardize(rows, stats, min_games, min_minutes):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["player"]].append(r)
    z = []   # (game, team, player, {stat: z}, {"team_pts": z, "total": z} not standardized here)
    for pid, rs in by.items():
        if len(rs) < min_games or np.mean([r["min"] for r in rs]) < min_minutes:
            continue
        zs = {}
        for st in stats:
            v = np.array([r["s"].get(st, np.nan) for r in rs], float)
            ok = ~np.isnan(v)
            if ok.sum() < min_games or np.nanstd(v) < 1e-6 or np.nanmean(v) < 0.5:
                continue
            zs[st] = (v - np.nanmean(v)) / np.nanstd(v)
        for i, r in enumerate(rs):
            z.append((r["game"], r["team"], pid, {st: zs[st][i] for st in zs if not np.isnan(zs[st][i])},
                      r["team_pts"], r["total"]))
    return z


def table(z, stats):
    acc = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0])   # sx, sy, sxx, syy, sxy, n
    games = collections.defaultdict(list)
    for t in z:
        games[t[0]].append(t)
    for gid, ps in games.items():
        for a, b in itertools.permutations(ps, 2):
            rel = "team" if a[1] == b[1] else "opp"
            for sa, xa in a[3].items():
                for sb, xb in b[3].items():
                    k = (rel,) + tuple(sorted((sa, sb)))
                    if (rel, sa, sb) != (k[0], k[1], k[2]) and sa != sb:
                        continue   # count each unordered stat pair once per ordered player pair
                    c = acc[k]
                    c[0] += xa; c[1] += xb; c[2] += xa * xa; c[3] += xb * xb; c[4] += xa * xb; c[5] += 1
    out = {}
    for k, (sx, sy, sxx, syy, sxy, n) in acc.items():
        if n < 200:
            continue
        cov = sxy / n - (sx / n) * (sy / n)
        vx, vy = sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2
        r = cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else 0.0
        out["|".join(k)] = (round(r, 4), n)
    return out


if __name__ == "__main__":
    which = sys.argv[1]
    dirs = sys.argv[2:]
    rows_fn, stats, mg, mm = (nba_rows, NBA_STATS, 10, 20.0) if which == "nba" else (nfl_rows, NFL_STATS, 5, 0)
    allz = []
    for d in dirs:
        rows = []
        for p in glob.glob(os.path.join(d, "*.json")):
            try:
                rows += rows_fn(p)
            except Exception:
                pass
        allz += standardize(rows, stats, mg, mm)   # standardized within each season
    print(json.dumps(table(allz, stats), indent=0))
