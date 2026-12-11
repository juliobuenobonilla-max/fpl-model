"""Show WHY the model rates players the way it does, fixture by fixture.

Usage (same folder as your model file):
  python explain_player.py Jacquet Konsa Silva:BOU Hill Muharemovic
"""
import math
import sys

try:
    import fpl_model as m
except ImportError:
    import transfer as m          # if you renamed fpl_model.py to transfer.py

names = [a for a in sys.argv[1:] if not a.startswith("--")] or ["Jacquet"]
f = m.FPL(offline="--offline" in sys.argv)
gw = f.next_gw
rates, (att, dfn, avg) = f.player_rates(gw), f.team_ratings(gw)

for name in names:
    p = f.find(name)
    pos, t, r = f.pos(p), f.players[p]["team"], rates[p]
    pp, p60, mins = f.minutes_model(p, gw)
    print(f"\n{f.label(p)}  £{f.price(p)}m")
    print(f"  minutes: plays {pp:.0%} of games, 60+ in {p60:.0%}, ~{mins:.0f} mins when he plays")
    print(f"  per 90:  xG {r['xg']:.2f}  xA {r['xa']:.2f}  DefCon actions {r['defcon']:.1f}  "
          f"bonus {r['bonus']:.2f}")
    print(f"  team defence rating {dfn[t]:.2f} (1.00 = average, lower = better)")
    total = 0.0
    for g in range(gw, gw + 5):
        for fx in f.team_gw_fx.get((t, g), []):
            home = fx["team_h"] == t
            opp = fx["team_a"] if home else fx["team_h"]
            v = m.HOME_ADV if home else 1 / m.HOME_ADV
            conceded = avg * att[opp] * dfn[t] / v
            cs = m.CS_PTS[pos] * p60 * math.exp(-conceded)
            gc = -p60 * m.e_floor_div(conceded, 2) if pos in (1, 2) else 0.0
            atk = (m.GOAL_PTS[pos] * r["xg"] + m.ASSIST_PTS * r["xa"]) * pp * mins / 90 * dfn[opp] * v
            dc = 0.0
            if pos > 1:
                need, pts = m.DEFCON[pos]
                dc = pts * pp * m.p_at_least(need, r["defcon"] * mins / 90)
            xp = f.fixture_xp(p, fx, r, (pp, p60, mins), (att, dfn, avg))
            total += xp
            print(f"  GW{g} {'v' if home else '@'} {f.teams[opp]['short_name']:3}  xP {xp:4.1f} = "
                  f"clean sheet {cs:3.1f} ({math.exp(-conceded):.0%})  goals/assists {atk:3.1f}  "
                  f"DefCon {dc:3.1f}  conceded {gc:4.1f}  + appearance/bonus")
    print(f"  total next 5 GWs: {total:.1f} (before injury flags)")
