"""Download ESPN box scores (free) for correlation estimates. Usage: fetch_box.py SPORT START END OUTDIR"""
import json, os, sys, time, urllib.request, datetime as dt
from concurrent.futures import ThreadPoolExecutor
PATH = {"nba": "basketball/nba", "nfl": "football/nfl"}
sport, start, end, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
os.makedirs(out, exist_ok=True)
base = f"https://site.api.espn.com/apis/site/v2/sports/{PATH[sport]}"
def get(u, tries=3):
    for i in range(tries):
        try:
            return json.load(urllib.request.urlopen(u, timeout=30))
        except Exception as e:
            time.sleep(1 + 2 * i); err = e
    raise err
ids = []
d, e = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
while d <= e:
    try:
        sb = get(f"{base}/scoreboard?dates={d:%Y%m%d}&limit=100")
        for ev in sb.get("events", []):
            if ev["status"]["type"].get("completed"):
                ids.append(ev["id"])
    except Exception as ex:
        print("scoreboard fail", d, ex, file=sys.stderr)
    d += dt.timedelta(days=1)
ids = sorted(set(ids))
print(sport, "events", len(ids), flush=True)
def one(i):
    p = os.path.join(out, f"{i}.json")
    if os.path.exists(p):
        return
    try:
        j = get(f"{base}/summary?event={i}")
        keep = {"header": j.get("header"), "boxscore": j.get("boxscore"), "pickcenter": j.get("pickcenter")}
        json.dump(keep, open(p, "w"))
    except Exception as ex:
        print("summary fail", i, ex, file=sys.stderr)
with ThreadPoolExecutor(6) as ex:
    list(ex.map(one, ids))
print(sport, "done", len(os.listdir(out)), flush=True)
