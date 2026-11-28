# 🂡 Memento Mori

I got tired of guessing on player props, so I built a thing that does the math for me. It pulls sportsbook odds, figures out which bets are actually priced wrong, tracks every pick, and then tells me (pretty bluntly) whether I'm any good at this.

Spoiler: the jury's still out. More on that in [Results](#-results).

<p align="center">
  <img src="docs/dashboard.png" alt="The dashboard showing the best pick from the latest scan" width="48%">
  <img src="docs/track-record.png" alt="The track record tab with profit, win rate and closing-line stats" width="48%">
</p>

> ⚠️ This is a research / for-fun project. Not betting advice, not financial advice. 21+. It never places a bet for me, it just flags them.

## 🏀 What it does

- Prices moneylines, spreads, totals and player props across NBA, WNBA, NFL, college football, NHL, soccer and tennis
- Runs a Monte Carlo sim on each game and blends that with the sharp market's price (after stripping out the book's cut)
- Builds singles, parlays and pick'em entries, but only from legs that clear an expected-value bar
- Grades every pick leg by leg against real ESPN box scores, so I can't lie to myself
- Checks the **closing line** on each pick, which turned out to be the most important part (see below)
- Puts it all on a dashboard with open picks, track record and calibration

## 🧩 The 30-second version

Sportsbooks set a price on every bet. Sometimes one book's price is a little off compared with what the sharpest books in the world think. This project hunts for those gaps, only flags a bet when the gap is big enough to matter, and then checks afterwards whether it was right.

Think of it like comparison shopping. If every store sells something for $100 and one store has it for $90, that's probably a deal. Memento Mori does that with betting odds, a few thousand times a day.

## 🔧 How it works, step by step

1. **Collect the prices.** It pulls odds for every game and player line from a bunch of sportsbooks.
2. **Work out the "true" chance.** Books build a fee into their odds. It strips that fee out of the sharpest books' prices to get the market's real opinion, like "this player goes under 8.5 rebounds 58% of the time."
3. **Simulate the games.** It also plays each game out thousands of times on the computer (that's the Monte Carlo part) as a second opinion on that number.
4. **Compare.** If DraftKings or a pick'em app is paying as though the chance is 52% when the market says 58%, that gap is the edge.
5. **Only flag the good ones.** A bet has to clear a minimum expected value before it shows up on the dashboard. Most things it looks at get thrown out.
6. **Grade everything.** After the games, it checks real box scores and marks every pick won or lost. No cherry-picking.
7. **Check the closing line.** Right before each game starts, it looks at where the price ended up. If the price moved toward my pick, the market agreed with me. That's the best early sign of whether the picks are actually good.

In code, that's:

```
odds_feed.py  ->  edge_engine.py  ->  picks  ->  grader.py       (did it win?)
 (steps 1)         (steps 2-5)                   close_check.py   (step 7)
```

## 🤔 Why it should work (and how I'd know if it doesn't)

- **The sharp market is hard to beat, so I don't try to.** Instead of pretending my model is smarter than professional bettors, I use their prices as the answer key and look for apps that are slow to match it.
- **Small edges add up, but only over lots of bets.** Any single pick is close to a coin flip. The idea is to be right slightly more often than the price implies, hundreds of times.
- **It measures itself honestly.** Winning money for a month can just be luck. Beating the closing line consistently is much harder to fake, so that's the number I judge it by.

Whether it truly works is still an open question, and the [Results](#-results) section says so. I'd rather show a project that knows what it hasn't proven yet.

### Quick glossary

| Term | Plain English |
|---|---|
| Expected value (EV) | What a bet is worth on average if you could place it thousands of times |
| Edge | How much better the payout is than the real chance deserves |
| Sharp market | The sportsbooks that take the biggest, smartest bets, so their prices are the most accurate |
| Monte Carlo | Simulating a game thousands of times to see how often something happens |
| Closing line | The final price right before a game starts; the market's best guess |
| Closing-line value (CLV) | Whether you got a better price than the closing line |
| Parlay / pick'em | Several picks combined into one ticket; all (or most) have to hit |

There's a longer walkthrough in [`docs/how-it-works.html`](docs/how-it-works.html) if you want more detail.

## 🚀 Try it

You need Python 3.10+ and NumPy. That's it.

```bash
pip install -r requirements.txt
cd engine

# runs on the example slate, no API key needed
python3 edge_engine.py slate_example.json --out results.json

# tests
python3 tests_grader.py
python3 tests_stats.py
python3 tests_clv.py
```

For live odds you'll need your own key from [The Odds API](https://the-odds-api.com/) (the free tier works, it just runs out fast):

```bash
export ODDS_API_KEY=your_key_here
python3 odds_feed.py --key "$ODDS_API_KEY" --mode pregame --out feed.json
```

Please don't commit your key. The `.gitignore` covers `.env` files, but still.

## 📁 What's in here

| Path | What it is |
|---|---|
| `engine/edge_engine.py` | The big one. Pricing, simulation, ticket selection |
| `engine/odds_feed.py` | Pulls odds and player lines (The Odds API + ESPN) |
| `engine/parlay_engine.py` | Parlay building and pricing |
| `engine/tennis_live.py` | Tennis pricing |
| `engine/grader.py` | Settles picks from box scores |
| `engine/close_check.py`, `engine/clv.py` | Closing-line checks |
| `engine/scan_email.py` | The "a scan just finished" email my friends get |
| `engine/tests_*.py` | 43 tests |
| `engine/slate_example.json` | Example input so you can run it right away |
| `site/index.html` | The dashboard. One file, and it expects a small database behind it, so it won't show data if you just open it |
| `docs/how-it-works.html` | The explainer |

Yes, `edge_engine.py` is way too long. Splitting it up is on the list.

## 📊 Results

About four weeks of picks (Oct 30 to Nov 25, 2026), flat $10 a ticket:

| | |
|---|---|
| Tickets graded | 321 |
| Tickets won | 94 |
| Legs: priced to hit vs actually hit | 58.3% vs 57.3% |
| DraftKings legs, value at the close | +1.9% |
| Pick'em legs, change in win chance by the close | -2.9 points |

It's up money over that stretch, which felt great until I had the numbers reviewed properly. The honest version:

- 🎲 The profit so far **can't be told apart from luck**. A month of parlays just isn't enough data.
- The model is overconfident. Only around 40% of the edge it claims seems to hold up.
- 📉 Overs have been rough: they hit about 7 points below their price. Unders did fine.
- ✅ The grading itself checked out. I re-ran every leg against box scores and no results were wrong.

So right now it's a well-instrumented coin flip that might be slightly better than a coin flip. I'm collecting more data before I change anything.

## 🧠 Stuff I learned the hard way

- Win/loss records lie to you for a long time. Closing-line value tells you whether you have an edge in a few hundred bets instead of a few thousand.
- Three tickets on the same player is one bet wearing a trench coat.
- I had a scan that tried to beat the books to injury news. It went 2 for 22. The books are faster than me. It's turned off now.
- If you pick your rules after looking at the results, they will always look genius. You have to set the test first.

## 🛠️ Built with

Python (standard library + NumPy), The Odds API, ESPN's public scoreboard data, a single-file HTML/JS dashboard, and scheduled jobs for the scans, grading and closing checks.

## 🗺️ Still to do

- [ ] Break up `edge_engine.py`
- [ ] Re-run the review once there's enough closing-line data
- [ ] Make the dashboard runnable without my database setup

## Disclaimer

For research and fun only. Not financial or betting advice, nothing here is guaranteed, and you can absolutely lose money betting on sports. If it stops being fun: 1-800-GAMBLER.
