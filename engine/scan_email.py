#!/usr/bin/env python3
"""Memento Mori scan-complete email (simple version).

A plain notice: one sentence saying a scan just happened and how many bets are ready,
a link to the site, and the disclaimer. No picks, prices or keys in the email.

It also says how many bets the scan posted to place, e.g. "3 bets to place".

Usage:
  python3 scan_email.py --out email.html [--alerts new_alerts.json | --count N] [--finished-ms <epoch ms>]
                        [--text email.txt] [--subject-out subject.txt]
  new_alerts.json: a JSON list of the NEW alerts this scan posted (each the alert data, or {"id", "data"});
                   omit or [] when none.
"""
import argparse, datetime, json, zoneinfo

SITE = "https://claude.ai/artifact/MXEqTqBrUsZ4o41Q2pLeed"
PT = zoneinfo.ZoneInfo("America/Los_Angeles")
# Dark scheme, matching the site in dark mode (its --paper, --paper-2, --ink... dark tokens).
PAPER, PAPER2, INK, INK2, INK3, HAIR, HAIR2 = "#0f0f0e", "#181817", "#f4f4f1", "#c9c9c4", "#8f8f8a", "#262625", "#3a3a38"
SANS = "'Helvetica Neue',Helvetica,Arial,sans-serif"
SERIF = "'Cormorant Garamond',Cormorant,Georgia,'Times New Roman',serif"


def plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def tally(alerts):
    """Count the bets to place, by platform and kind, in a fixed order."""
    groups = {}
    for a in alerts:
        a = a.get("data", a)
        plat = a.get("platform", "")
        kind = a.get("kind", "")
        if plat == "DraftKings":
            word = "DraftKings single" if kind == "single" else "DraftKings parlay"
        elif plat in ("Underdog", "PrizePicks"):
            word = f"{plat} entry"
        else:
            word = "bet"
        groups[word] = groups.get(word, 0) + 1
    order = ["DraftKings parlay", "DraftKings single", "Underdog entry", "PrizePicks entry", "bet"]
    parts = [plural(groups[w], w).replace("entrys", "entries") for w in order if w in groups]
    n = sum(groups.values())
    only_parlays = n > 0 and set(groups) == {"DraftKings parlay"}
    return n, " · ".join(parts), only_parlays


def when(ms):
    t = datetime.datetime.fromtimestamp(ms / 1000, PT) if ms else datetime.datetime.now(PT)
    return f"{t:%a %b} {t.day} · {t:%I:%M %p}".replace(" 0", " ") + " PT"


def build(ms=None, alerts=()):
    """Plain email: one sentence, the link, the disclaimer. No graphic or styling."""
    n, _, _ = tally(alerts or [])
    t = datetime.datetime.fromtimestamp(ms / 1000, PT) if ms else datetime.datetime.now(PT)
    clock = t.strftime("%I:%M %p").lstrip("0") + " PT"
    SUBJECT = f"[Action Required] {clock} \u00b7 Memento Mori says {n} {'bet is' if n == 1 else 'bets are'} available"
    line = f"A scan just happened and there {'is' if n == 1 else 'are'} {n} {'bet' if n == 1 else 'bets'} ready."
    foot = ("Not financial or betting advice. For entertainment only, 21+. "
            "Bet only what you can afford to lose. Reply STOP to unsubscribe.")
    html = (f'<p>{line}</p>\n'
            f'<p><a href="{SITE}">Open Memento Mori</a></p>\n'
            f'<p style="font-size:12px;color:#888888;">{foot}</p>\n')
    text = f"{line}\n\nOpen Memento Mori: {SITE}\n\n{foot}\n"
    return SUBJECT, html, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--finished-ms", type=int)
    ap.add_argument("--alerts")
    ap.add_argument("--count", type=int, help="number of new bets, instead of --alerts")
    ap.add_argument("--text")
    ap.add_argument("--subject-out")
    a = ap.parse_args()
    alerts = json.load(open(a.alerts)) if a.alerts else []
    if a.count is not None:
        alerts = [{} for _ in range(max(0, a.count))]
    subject, html, text = build(a.finished_ms, alerts)
    open(a.out, "w").write(html)
    if a.text:
        open(a.text, "w").write(text)
    if a.subject_out:
        open(a.subject_out, "w").write(subject)
    print(subject)


if __name__ == "__main__":
    main()
