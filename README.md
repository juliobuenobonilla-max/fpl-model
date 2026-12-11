# FPL Model: transfers and captaincy from expected points

A small, transparent Fantasy Premier League model in plain Python. Each week it projects expected points (xP) for every player, finds the best transfer for your squad and picks your captain. A built-in backtest checks whether the projections beat a simple "recent form" rule.

Built by Julio Bueno, with Claude (Anthropic's AI assistant) as coding partner.

## What it does

1. **Downloads the data** from the official FPL API: players, fixtures and per-gameweek stats, including xG, xA and defensive contributions. Responses are cached locally.
2. **Projects expected points** for each player and fixture from:
   - per-90 rates (xG, xA, defensive contributions, saves, bonus, cards), weighted towards recent games and shrunk towards the position average, so small samples don't mislead;
   - a minutes model: how often he starts and plays 60+ minutes in recent team games, adjusted for FPL injury flags;
   - team attack and defence ratings from goals and xG, plus home advantage;
   - Poisson probabilities for clean sheets, goals conceded and the DefCon thresholds.

   Blank and double gameweeks are handled automatically.
3. **Optimises transfers.** It tries every legal single and double transfer, within budget and the 3-per-club limit. Each move is scored by the gain in your best XI's points, captain included, over the next five gameweeks. A −4 hit is only recommended when it clearly beats the best free move.
4. **Picks captain and vice-captain** for the next gameweek.

## Does it work? The backtest

Each past gameweek is predicted using only the data available before it, then compared with what actually happened. The baseline is each player's average points over the previous 4 gameweeks.

2026/27 season, GW6–14:

| Metric | Model | Form baseline |
|---|---|---|
| Mean absolute error (pts) | **2.11** | 2.27 |
| Rank correlation with actual points | **0.34** | 0.28 |
| Avg points of the top-10 picks | **4.8** | 4.0 |
| Avg points of the #1 pick | **5.1** | 3.6 |

The model was closer than the baseline every week, and its top-10 picks scored about 20% more.

## Quick start

```bash
pip install -r requirements.txt

python fpl_model.py --team-id YOUR_ID               # best transfer + captain
python fpl_model.py --top 10                        # best projected players by position
python fpl_model.py --backtest                      # how accurate are the projections?
python explain_player.py Haaland Saka               # why a player is rated as he is
```

Your team ID is the number in the address of your Points page on the FPL website: `fantasy.premierleague.com/entry/<TEAM_ID>/event/<GW>`.

## Options

| Option | What it does |
|---|---|
| `--team-id 1234567` | Your FPL team |
| `--ft 2` | Free transfers available (default 1) |
| `--max-hits 1` | Extra transfers allowed at −4 each (default 1) |
| `--horizon 6` | Gameweeks to plan over (default 5) |
| `--sell "Calafiori=5.6"` | Your real selling price (selling prices aren't public in the API) |
| `--pending "Konsa>Jacquet"` | A transfer you've already made this week |
| `--start-gw 16` | Plan a later gameweek |
| `--bank 1.0` | Override money in the bank |
| `--offline` | Use cached data only |

Every player's projections are saved to `projections.csv`, next to FPL's own `ep_next` for comparison.

## Tuning

The model settings are at the top of `fpl_model.py`: recency weighting, shrinkage, home advantage, horizon weighting, and the bars for rolling a transfer or taking a hit. Change one at a time and keep the change only if `--backtest` improves.

## Limitations

- Selling prices and free-transfer counts aren't public in the FPL API, so pass them with `--sell` and `--ft`.
- Injury flags aren't stored historically, so the backtest ignores them.
- Single-gameweek FPL points are very noisy. Treat the output as a strong starting point, not a guarantee, and still check team news before the deadline.

## Disclaimer

An independent personal project, not affiliated with the Premier League or Fantasy Premier League. It uses the publicly accessible FPL API.
