#!/usr/bin/env python3
"""
fpl_model.py - a small, transparent Fantasy Premier League model.

What it does
  1. Downloads public data from the official FPL API (cached in .fpl_cache/).
  2. Projects expected points (xP) for every player for the next few gameweeks
     from: per-90 rates (xG, xA, defensive contributions, saves, bonus, cards),
     a minutes model (how often he starts / plays 60+), team attack and defence
     ratings (goals + xG), home advantage, and Poisson clean-sheet odds.
     Blank and double gameweeks are handled automatically.
  3. Tries every legal single transfer (and double transfers) for your squad and
     ranks them by the change in your best XI's points, captain included, over
     the horizon, net of any -4 hits.
  4. Picks your captain and vice-captain for the next gameweek.
  5. --backtest replays past gameweeks to show how accurate the projections are
     against a simple "recent form" baseline. Use it to tune the settings below.

Setup
  pip install requests

Examples
  python fpl_model.py --team-id 1234567
  python fpl_model.py --team-id 1234567 --ft 2 --horizon 6
  python fpl_model.py --team-id 1234567 --sell "Calafiori=5.6" --sell "N.Jackson=6.9"
  python fpl_model.py --team-id 1234567 --pending "Calafiori>Silva:BOU" --ft 0
  python fpl_model.py --team-id 1234567 --pending "Calafiori>Silva:BOU" --start-gw 16 --ft 1
  python fpl_model.py --top 10            # best projected players by position
  python fpl_model.py --backtest          # how good are the projections?

Your team ID is the number in the address of your Points page on the FPL website:
  https://fantasy.premierleague.com/entry/<TEAM_ID>/event/<GW>

Notes
  * Selling prices are private in the FPL API, so the script assumes you can sell
    at the current price. Pass your real selling prices (shown on the Transfers
    screen) with --sell NAME=PRICE when they differ.
  * Your number of free transfers isn't public either: pass it with --ft.
  * The squad comes from your last confirmed gameweek. If you've already made
    transfers for the coming week, add them with --pending OUT>IN.
  * Player names: use the short name shown in the app. If two players share it,
    add the club, e.g. Silva:BOU. Accents are optional (Gross = Groß).
"""
import argparse
import csv
import json
import math
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

API = "https://fantasy.premierleague.com/api/"
CACHE = Path(".fpl_cache")
POS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
SQUAD_SHAPE = {1: 2, 2: 5, 3: 5, 4: 3}

# ---------------------------------------------------------------- FPL scoring
# Update these if the official rules change.
GOAL_PTS = {1: 6, 2: 6, 3: 5, 4: 4}
CS_PTS = {1: 4, 2: 4, 3: 1, 4: 0}
ASSIST_PTS = 3
DEFCON = {2: (10, 2), 3: (12, 2), 4: (12, 2)}   # (actions needed, points)
HIT_COST = 4
MAX_PER_CLUB = 3

# ------------------------------------------------------------ model settings
# Tune these with --backtest.
RATE_DECAY = 0.92        # weight of a gameweek k weeks ago in per-90 rates
PRIOR_MINS = 180         # shrink per-90 rates toward the position average
MINUTES_WINDOW = 6       # recent team fixtures used for the minutes model
MINUTES_DECAY = 0.85     # recency weighting inside that window
TEAM_DECAY = 0.95        # recency weighting for team ratings
TEAM_PRIOR_GAMES = 4     # shrink team ratings toward the league average
HOME_ADV = 1.10          # goal multiplier at home (divided away)
HORIZON_DECAY = 0.85     # weight of gameweek k in the horizon (0 = next GW)
BENCH_WEIGHT = 0.10      # value of bench points (auto-sub cover)
ROLL_MARGIN = 1.0        # roll the free transfer if the best move gains less
HIT_MARGIN = 2.0         # only take a -4 if it beats the best free option by this much

RATE_STATS = ("xg", "xa", "bonus", "saves", "defcon", "yc")
STAT_KEYS = {
    "mins": "minutes", "xg": "expected_goals", "xa": "expected_assists",
    "bonus": "bonus", "saves": "saves", "defcon": "defensive_contribution",
    "yc": "yellow_cards", "pts": "total_points",
}


# ------------------------------------------------------------------ helpers
def num(x):
    """FPL sends some numbers as strings ("0.35"); treat missing as 0."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def norm(s):
    """Case- and accent-insensitive form of a name: 'Groß' -> 'gross'."""
    s = unicodedata.normalize("NFKD", s.casefold())
    return "".join(c for c in s if not unicodedata.combining(c))


def poisson_pmf(lam, kmax):
    p, out = math.exp(-lam), []
    for k in range(kmax + 1):
        out.append(p)
        p *= lam / (k + 1)
    return out


def p_at_least(n, lam):
    """P(X >= n) for X ~ Poisson(lam)."""
    if lam <= 0:
        return 0.0
    return max(0.0, 1.0 - sum(poisson_pmf(lam, n - 1)))


def e_floor_div(lam, n, kmax=30):
    """E[floor(X / n)] for X ~ Poisson(lam): e.g. -1 per 2 goals conceded."""
    if lam <= 0:
        return 0.0
    return sum((k // n) * p for k, p in enumerate(poisson_pmf(lam, kmax)))


def mean(v):
    return sum(v) / len(v) if v else 0.0


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r, i = [0.0] * len(v), 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = mean(a), mean(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = math.sqrt(sum((x - ma) ** 2 for x in a))
    vb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return cov / (va * vb) if va and vb else 0.0


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def get(path, offline=False, max_age=None):
    """GET an FPL API endpoint with a file cache.
    max_age=None caches forever (finished gameweeks never change)."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / (path.strip("/").replace("/", "_") + ".json")
    if f.exists() and (offline or max_age is None or time.time() - f.stat().st_mtime < max_age):
        return json.loads(f.read_text())
    if offline:
        sys.exit(f"--offline: no cached copy of {path}")
    import requests
    r = requests.get(API + path, headers={"User-Agent": "Mozilla/5.0 (fpl_model.py)"}, timeout=30)
    r.raise_for_status()
    f.write_text(r.text)
    time.sleep(0.3)   # be polite to the API
    return r.json()


# -------------------------------------------------------------------- model
class FPL:
    def __init__(self, offline=False):
        self.offline = offline
        bs = get("bootstrap-static/", offline, max_age=3600)
        self.players = {e["id"]: e for e in bs["elements"] if e["element_type"] in POS}
        self.teams = {t["id"]: t for t in bs["teams"]}
        self.finished = sorted(e["id"] for e in bs["events"] if e["finished"])
        self.done = set(self.finished)
        nxt = [e["id"] for e in bs["events"] if e.get("is_next")]
        self.next_gw = nxt[0] if nxt else None
        self.last_gw = max(e["id"] for e in bs["events"])
        self.fixtures = [f for f in get("fixtures/", offline, max_age=3600) if f.get("event")]
        self.fixtures.sort(key=lambda f: (f["event"], f.get("kickoff_time") or "", f["id"]))
        self.team_fx = defaultdict(list)       # team -> fixtures in order
        self.team_gw_fx = defaultdict(list)    # (team, gw) -> fixtures (0 = blank, 2 = double)
        for fx in self.fixtures:
            for t in (fx["team_h"], fx["team_a"]):
                self.team_fx[t].append(fx)
                self.team_gw_fx[(t, fx["event"])].append(fx)
        self.hist = defaultdict(dict)          # player -> gw -> stats
        self.fix_mins = defaultdict(dict)      # player -> fixture id -> minutes
        for gw in self.finished:
            self._load_live(gw)

    def _load_live(self, gw):
        live = get(f"event/{gw}/live/", self.offline)
        for el in live["elements"]:
            pid = el["id"]
            if pid not in self.players:
                continue
            s = el["stats"]
            self.hist[pid][gw] = {k: num(s.get(src)) for k, src in STAT_KEYS.items()}
            per_fx = {}
            for ex in el.get("explain") or []:
                per_fx[ex["fixture"]] = sum(num(st.get("value")) for st in ex.get("stats", [])
                                            if st.get("identifier") == "minutes")
            if not per_fx and num(s.get("minutes")):
                fxs = self.team_gw_fx.get((self.players[pid]["team"], gw), [])
                if len(fxs) == 1:
                    per_fx[fxs[0]["id"]] = num(s["minutes"])
            self.fix_mins[pid].update(per_fx)

    # --- small lookups
    def pos(self, pid):
        return self.players[pid]["element_type"]

    def price(self, pid):
        return self.players[pid]["now_cost"] / 10

    def team_short(self, pid):
        return self.teams[self.players[pid]["team"]]["short_name"]

    def label(self, pid):
        return f"{self.players[pid]['web_name']} ({self.team_short(pid)})"

    def find(self, query):
        name, _, club = query.strip().partition(":")
        cands = [pid for pid, p in self.players.items() if norm(p["web_name"]) == norm(name)]
        if not cands:
            cands = [pid for pid, p in self.players.items()
                     if norm(name) in norm(f"{p['first_name']} {p['second_name']}")]
        if club:
            cands = [pid for pid in cands if norm(self.team_short(pid)) == norm(club)]
        if len(cands) != 1:
            opts = ", ".join(self.label(p) for p in cands[:8]) or "none"
            sys.exit(f"Couldn't pin down '{query}' (matches: {opts}). Try Name:CLUB, e.g. Silva:BOU")
        return cands[0]

    # --- model components, all built only from gameweeks before `cutoff`
    def player_rates(self, cutoff):
        """Recency-weighted per-90 rates, shrunk toward the position average."""
        sums, pos_tot = {}, defaultdict(lambda: defaultdict(float))
        for pid in self.players:
            acc = defaultdict(float)
            for gw, s in self.hist[pid].items():
                if gw < cutoff:
                    w = RATE_DECAY ** (cutoff - 1 - gw)
                    acc["mins"] += w * s["mins"]
                    for k in RATE_STATS:
                        acc[k] += w * s[k]
            sums[pid] = acc
            for k, v in acc.items():
                pos_tot[self.pos(pid)][k] += v
        prior = {ps: {k: 90 * t[k] / t["mins"] if t["mins"] else 0.0 for k in RATE_STATS}
                 for ps, t in pos_tot.items()}
        rates = {}
        for pid, acc in sums.items():
            pr = prior.get(self.pos(pid), {})
            rates[pid] = {k: 90 * (acc[k] + pr.get(k, 0.0) * PRIOR_MINS / 90) / (acc["mins"] + PRIOR_MINS)
                          for k in RATE_STATS}
        return rates

    def minutes_model(self, pid, cutoff):
        """(P(plays), P(plays 60+), average minutes when he plays) from recent team fixtures."""
        team = self.players[pid]["team"]
        past = [fx for fx in self.team_fx[team]
                if fx.get("finished") and fx["event"] in self.done and fx["event"] < cutoff]
        past = past[-MINUTES_WINDOW:]
        if not past:
            return 0.5, 0.4, 75.0
        mins = [self.fix_mins[pid].get(fx["id"], 0.0) for fx in past]
        w = [MINUTES_DECAY ** (len(mins) - 1 - i) for i in range(len(mins))]
        tw = sum(w)
        p_play = sum(wi for wi, m in zip(w, mins) if m > 0) / tw
        p60 = sum(wi for wi, m in zip(w, mins) if m >= 60) / tw
        played = [(wi, m) for wi, m in zip(w, mins) if m > 0]
        mip = sum(wi * m for wi, m in played) / sum(wi for wi, _ in played) if played else 0.0
        return p_play, p60, mip

    def team_ratings(self, cutoff):
        """Attack and defence ratings (1.0 = league average) from goals and xG."""
        team_xg = defaultdict(float)
        for pid, gws in self.hist.items():
            t = self.players[pid]["team"]
            for gw, s in gws.items():
                if gw < cutoff:
                    team_xg[(t, gw)] += s["xg"]
        gf, ga, w = defaultdict(float), defaultdict(float), defaultdict(float)
        for fx in self.fixtures:
            e = fx["event"]
            if not fx.get("finished") or e >= cutoff or fx.get("team_h_score") is None:
                continue
            h, a = fx["team_h"], fx["team_a"]
            xh = team_xg[(h, e)] / len(self.team_gw_fx[(h, e)])
            xa = team_xg[(a, e)] / len(self.team_gw_fx[(a, e)])
            hs, as_ = fx["team_h_score"], fx["team_a_score"]
            if xh + xa > 0:   # blend actual goals with xG
                hs, as_ = 0.5 * hs + 0.5 * xh, 0.5 * as_ + 0.5 * xa
            wt = TEAM_DECAY ** (cutoff - 1 - e)
            gf[h] += wt * hs; ga[h] += wt * as_; w[h] += wt
            gf[a] += wt * as_; ga[a] += wt * hs; w[a] += wt
        tot = sum(w.values())
        avg = sum(gf.values()) / tot if tot else 1.35
        k = TEAM_PRIOR_GAMES
        att = {t: (gf[t] + avg * k) / (w[t] + k) / avg for t in self.teams}
        dfn = {t: (ga[t] + avg * k) / (w[t] + k) / avg for t in self.teams}
        return att, dfn, avg

    def availability(self, pid, k):
        """Chance he's available k gameweeks from now (k=0 is next GW), from the FPL flag.
        Injured: assume roughly a 6-week return. Suspended: back after one game
        (longer bans aren't flagged in the API). Doubtful: doubts halve each week."""
        p = self.players[pid]
        status, chance = p.get("status", "a"), p.get("chance_of_playing_next_round")
        if status in ("u", "n"):   # left the club / not eligible
            return 0.0
        if chance is None:
            chance = 100 if status == "a" else (0 if status in ("i", "s") else 75)
        c = chance / 100
        if status == "i":
            return min(1.0, c + (1 - c) * k / 6)
        if status == "s":
            return c if k == 0 else 1.0
        return 1 - (1 - c) * 0.5 ** k

    def fixture_xp(self, pid, fx, r, mm, ratings, avail=1.0):
        """Expected FPL points for one player in one fixture."""
        pos, t = self.pos(pid), self.players[pid]["team"]
        att, dfn, avg = ratings
        home = fx["team_h"] == t
        opp = fx["team_a"] if home else fx["team_h"]
        venue = HOME_ADV if home else 1 / HOME_ADV
        p_play, p60, mip = mm[0] * avail, mm[1] * avail, mm[2]
        e_mins = p_play * mip
        attack = dfn[opp] * venue                    # how leaky the opponent is vs average
        conceded = avg * att[opp] * dfn[t] / venue   # goals his team should concede
        xp = p_play + p60                            # 1 pt for playing, +1 for 60 mins
        xp += (GOAL_PTS[pos] * r["xg"] + ASSIST_PTS * r["xa"]) * e_mins / 90 * attack
        xp += CS_PTS[pos] * p60 * math.exp(-conceded)
        if pos in (1, 2):
            xp -= p60 * e_floor_div(conceded, 2)
        if pos == 1:
            xp += p_play * e_floor_div(r["saves"] * mip / 90 * att[opp] / venue, 3)
        else:
            need, pts = DEFCON[pos]
            xp += pts * p_play * p_at_least(need, r["defcon"] * mip / 90)
        xp += (r["bonus"] - r["yc"]) * e_mins / 90
        return xp

    def project(self, gws, cutoff=None, use_availability=True):
        """xP for every player for each gameweek in `gws` -> {player: [xp per gw]}."""
        cutoff = cutoff or gws[0]
        rates, ratings = self.player_rates(cutoff), self.team_ratings(cutoff)
        ahead = gws[0] - self.next_gw if self.next_gw else 0   # >0 when planning a later week
        out = {}
        for pid, p in self.players.items():
            mm = self.minutes_model(pid, cutoff)
            row = []
            for k, gw in enumerate(gws):
                av = self.availability(pid, k + ahead) if use_availability else 1.0
                row.append(sum(self.fixture_xp(pid, fx, rates[pid], mm, ratings, av)
                               for fx in self.team_gw_fx.get((p["team"], gw), [])))
            out[pid] = row
        return out


# ---------------------------------------------------------------- optimiser
def pick_xi(ids, pos, xp, k):
    """Best legal XI for gameweek k: 1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD.
    Returns (xi, bench), each sorted by xP."""
    by = {1: [], 2: [], 3: [], 4: []}
    for i in ids:
        by[pos[i]].append(i)
    for v in by.values():
        v.sort(key=lambda i: -xp[i][k])
    xi = by[1][:1] + by[2][:3] + by[3][:2] + by[4][:1]
    rest = sorted(by[2][3:] + by[3][2:] + by[4][1:], key=lambda i: -xp[i][k])
    xi = sorted(xi + rest[:4], key=lambda i: -xp[i][k])
    return xi, by[1][1:] + rest[4:]


def squad_value(ids, pos, xp, weights):
    """Horizon-weighted points of the best XI each week, captain doubled."""
    total = 0.0
    for k, w in enumerate(weights):
        by = {1: [], 2: [], 3: [], 4: []}
        for i in ids:
            by[pos[i]].append(xp[i][k])
        for v in by.values():
            v.sort(reverse=True)
        xi = by[1][:1] + by[2][:3] + by[3][:2] + by[4][:1]
        rest = sorted(by[2][3:] + by[3][2:] + by[4][1:], reverse=True)
        xi += rest[:4]
        total += w * (sum(xi) + max(xi) + BENCH_WEIGHT * sum(rest[4:]))
    return total


def search_transfers(fpl, squad, bank, sell, xp, weights, ft, max_hits, pool_size=30, pair_pool=15):
    pos = {pid: fpl.pos(pid) for pid in fpl.players}
    team = {pid: p["team"] for pid, p in fpl.players.items()}
    price = {pid: fpl.price(pid) for pid in fpl.players}
    hval = {pid: sum(w * x for w, x in zip(weights, xp[pid])) for pid in fpl.players}
    base = squad_value(squad, pos, xp, weights)
    clubs = Counter(team[i] for i in squad)
    in_squad = set(squad)
    pool = {}
    for ps in POS:
        cands = [pid for pid in fpl.players if pos[pid] == ps and pid not in in_squad
                 and fpl.players[pid].get("status") not in ("u", "n")]
        pool[ps] = sorted(cands, key=lambda i: -hval[i])[:pool_size]

    options, seen = [(0.0, 0.0, (), ())], set()

    def try_move(outs, ins):
        key = (frozenset(outs), frozenset(ins))
        if key in seen:
            return
        seen.add(key)
        if sum(price[i] for i in ins) - sum(sell[o] for o in outs) > bank + 1e-6:
            return
        c = clubs.copy()
        for o in outs:
            c[team[o]] -= 1
        for i in ins:
            c[team[i]] += 1
        if any(v > MAX_PER_CLUB for v in c.values()):
            return
        new = [x for x in squad if x not in outs] + list(ins)
        gross = squad_value(new, pos, xp, weights) - base
        hits = max(0, len(outs) - ft) * HIT_COST
        options.append((gross - hits, gross, outs, ins))

    if ft >= 1 or max_hits >= 1:
        for o in squad:
            for i in pool[pos[o]]:
                try_move((o,), (i,))
    if ft + max_hits >= 2:
        for o1, o2 in combinations(squad, 2):
            for i1 in pool[pos[o1]][:pair_pool]:
                for i2 in pool[pos[o2]][:pair_pool]:
                    if i1 != i2:
                        try_move((o1, o2), (i1, i2))
    options.sort(key=lambda t: -t[0])
    return options


# ------------------------------------------------------------------- output
def gw_range(gws):
    return f"GW{gws[0]}" if len(gws) == 1 else f"GW{gws[0]}-{gws[-1]}"


def write_csv(fpl, xp, gws, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "club", "pos", "price", "owned_pct", "status", "fpl_ep_next"]
                   + [f"xp_gw{g}" for g in gws] + ["xp_total"])
        for pid in sorted(fpl.players, key=lambda i: -sum(xp[i])):
            p = fpl.players[pid]
            w.writerow([pid, p["web_name"], fpl.team_short(pid), POS[p["element_type"]], fpl.price(pid),
                        p.get("selected_by_percent"), p.get("status"), p.get("ep_next")]
                       + [round(x, 2) for x in xp[pid]] + [round(sum(xp[pid]), 2)])


def print_top(fpl, xp, gws, n):
    for ps, name in POS.items():
        ids = sorted((i for i in fpl.players if fpl.pos(i) == ps), key=lambda i: -sum(xp[i]))[:n]
        print(f"\n{name} - best projected, {gw_range(gws)}")
        print(f"  {'player':24} {'price':>6} {'GW' + str(gws[0]):>6} {'total':>6} {'pts/£m':>7} {'owned':>6}")
        for i in ids:
            t = sum(xp[i])
            print(f"  {fpl.label(i):24} {fpl.price(i):6.1f} {xp[i][0]:6.1f} {t:6.1f} "
                  f"{t / fpl.price(i):7.2f} {fpl.players[i].get('selected_by_percent', '?'):>5}%")


def describe(fpl, outs, ins):
    if not outs:
        return "No transfer (roll it)"
    return ", ".join(f"{fpl.label(o)} -> {fpl.label(i)}" for o, i in zip(outs, ins))


def plan(fpl, args, gws, weights, xp):
    entry = get(f"entry/{args.team_id}/", args.offline, max_age=600)
    gw = entry.get("current_event") or (fpl.finished[-1] if fpl.finished else 1)
    picks = get(f"entry/{args.team_id}/event/{gw}/picks/", args.offline, max_age=600)
    if picks.get("active_chip") == "freehit" and gw > 1:   # Free Hit squads revert
        picks = get(f"entry/{args.team_id}/event/{gw - 1}/picks/", args.offline, max_age=600)
    squad = [p["element"] for p in picks["picks"]]
    bank = args.bank if args.bank is not None else picks["entry_history"]["bank"] / 10
    sell = {pid: fpl.price(pid) for pid in squad}
    for s in args.sell:
        name, _, val = s.rpartition("=")
        pid = fpl.find(name)
        if pid not in sell:
            sys.exit(f"--sell: {fpl.label(pid)} isn't in your squad")
        sell[pid] = float(val)
    for mv in args.pending:
        o, _, i = mv.partition(">")
        po, pi = fpl.find(o), fpl.find(i)
        if po not in squad:
            sys.exit(f"--pending: {fpl.label(po)} isn't in your squad")
        bank += sell.pop(po) - fpl.price(pi)
        squad = [pi if x == po else x for x in squad]
        sell[pi] = fpl.price(pi)
    shape = Counter(fpl.pos(i) for i in squad)
    if any(shape[ps] != n for ps, n in SQUAD_SHAPE.items()):
        sys.exit("Squad doesn't have 2 GK / 5 DEF / 5 MID / 3 FWD - check --pending moves")
    if bank < -1e-6:
        sys.exit(f"Those --pending moves leave you £{-bank:.1f}m short - check prices with --sell / --bank")
    if max(Counter(fpl.players[i]["team"] for i in squad).values()) > MAX_PER_CLUB:
        sys.exit("Those --pending moves give you more than 3 players from one club")

    pos = {pid: fpl.pos(pid) for pid in fpl.players}
    print(f"\nYOUR SQUAD  (bank £{bank:.1f}m, {args.ft} free transfer(s))")
    print(f"  {'player':24} {'sell':>5} {'GW' + str(gws[0]):>6} {gw_range(gws):>9}")
    for i in sorted(squad, key=lambda i: (pos[i], -sum(xp[i]))):
        flag = "" if fpl.players[i].get("status") == "a" else f"  [{fpl.players[i].get('news') or 'flagged'}]"
        print(f"  {POS[pos[i]]} {fpl.label(i):20} {sell[i]:5.1f} {xp[i][0]:6.1f} {sum(xp[i]):9.1f}{flag}")

    options = search_transfers(fpl, squad, bank, sell, xp, weights, args.ft, args.max_hits)
    free = [o for o in options if o[0] == o[1]]          # no hit taken (includes rolling)
    hit = [o for o in options if o[0] != o[1]]

    def show(title, opts):
        opts = [o for o in opts if o[2]][:args.show]
        if not opts:
            return
        print(f"\n{title}")
        for net, gross, outs, ins in opts:
            gw1 = squad_value([x for x in squad if x not in outs] + list(ins), pos, xp, [1.0]) \
                - squad_value(squad, pos, xp, [1.0])
            hits = f", after -{gross - net:.0f} hit" if gross != net else ""
            print(f"  {net:+5.1f}  {describe(fpl, outs, ins)}  (GW{gws[0]} alone {gw1:+.1f}{hits})")

    print(f"\nGains = extra points from your best XI incl. captain over {gw_range(gws)}, "
          f"nearer weeks weighted more.")
    show("BEST MOVES WITH YOUR FREE TRANSFERS", free)
    show("BEST MOVES WITH A HIT", hit[:max(3, args.show // 2)])

    best = free[0]
    if hit and hit[0][0] - best[0] >= HIT_MARGIN:
        best = hit[0]
    print("\nRECOMMENDATION")
    if not best[2] or (best[0] < ROLL_MARGIN and args.ft < 5):
        print(f"  No transfer: nothing gains enough (a free move needs +{ROLL_MARGIN:.1f}, "
              f"a hit must beat that by +{HIT_MARGIN:.1f}).")
        after = squad
    else:
        extra = ", worth the hit" if best[0] != best[1] else ""
        print(f"  {describe(fpl, best[2], best[3])}  ({best[0]:+.1f} pts{extra})")
        after = [x for x in squad if x not in best[2]] + list(best[3])

    xi, bench = pick_xi(after, pos, xp, 0)
    print(f"\nGW{gws[0]} LINE-UP")
    print(f"  Captain: {fpl.label(xi[0])} ({xp[xi[0]][0]:.1f} xP)")
    print(f"  Vice:    {fpl.label(xi[1])} ({xp[xi[1]][0]:.1f} xP)")
    print("  XI:     " + ", ".join(f"{fpl.players[i]['web_name']} {xp[i][0]:.1f}" for i in xi))
    print("  Bench:  " + ", ".join(f"{fpl.players[i]['web_name']} {xp[i][0]:.1f}" for i in bench))


def backtest(fpl, start):
    gws = [g for g in fpl.finished if g >= max(start, 2)]
    if not gws:
        sys.exit("Not enough finished gameweeks to backtest")
    print("Each gameweek is predicted using only data from before it, then compared "
          "with what happened.\nBaseline = average points over the previous 4 gameweeks.\n")
    print(f"{'GW':>3} {'players':>7} | {'MAE':>5} {'base':>5} | {'rank corr':>9} {'base':>5} | "
          f"{'top-10 pts':>10} {'base':>5} | {'#1 pick':>7} {'base':>5}")
    res = defaultdict(list)
    for gw in gws:
        proj = fpl.project([gw], cutoff=gw, use_availability=False)
        base = {pid: mean([fpl.hist[pid].get(g, {}).get("pts", 0.0) for g in range(max(1, gw - 4), gw)])
                for pid in fpl.players}
        ids = [pid for pid in fpl.players if proj[pid][0] >= 1.0]   # players expected to feature
        act = {pid: fpl.hist[pid].get(gw, {}).get("pts", 0.0) for pid in ids}
        pm, bm, am = [proj[i][0] for i in ids], [base[i] for i in ids], [act[i] for i in ids]
        top_m = sorted(ids, key=lambda i: -proj[i][0])[:10]
        top_b = sorted(ids, key=lambda i: -base[i])[:10]
        row = {
            "mae": mean([abs(p - a) for p, a in zip(pm, am)]),
            "mae_b": mean([abs(b - a) for b, a in zip(bm, am)]),
            "rho": spearman(pm, am), "rho_b": spearman(bm, am),
            "top": mean([act[i] for i in top_m]), "top_b": mean([act[i] for i in top_b]),
            "cap": act[top_m[0]], "cap_b": act[top_b[0]],
        }
        for k, v in row.items():
            res[k].append(v)
        print(f"{gw:>3} {len(ids):>7} | {row['mae']:5.2f} {row['mae_b']:5.2f} | {row['rho']:9.2f} "
              f"{row['rho_b']:5.2f} | {row['top']:10.1f} {row['top_b']:5.1f} | "
              f"{row['cap']:7.0f} {row['cap_b']:5.0f}")
    a = {k: mean(v) for k, v in res.items()}
    print(f"{'avg':>3} {'':>7} | {a['mae']:5.2f} {a['mae_b']:5.2f} | {a['rho']:9.2f} {a['rho_b']:5.2f} | "
          f"{a['top']:10.1f} {a['top_b']:5.1f} | {a['cap']:7.1f} {a['cap_b']:5.1f}")
    print("\nLower MAE and higher rank correlation / top-10 / #1-pick points = better.")
    print("Injury flags aren't available historically, so the backtest ignores them.")


def main():
    ap = argparse.ArgumentParser(description="Project FPL points and plan transfers + captain.")
    ap.add_argument("--team-id", type=int, help="your FPL team ID")
    ap.add_argument("--horizon", type=int, default=5, help="gameweeks to plan over (default 5)")
    ap.add_argument("--ft", type=int, default=1, help="free transfers available (default 1)")
    ap.add_argument("--max-hits", type=int, default=1, help="extra transfers allowed at -4 each (default 1)")
    ap.add_argument("--bank", type=float, help="override money in the bank, e.g. 1.0")
    ap.add_argument("--sell", action="append", default=[], metavar="NAME=PRICE",
                    help="your real selling price for a player, e.g. Calafiori=5.6")
    ap.add_argument("--pending", action="append", default=[], metavar="OUT>IN",
                    help="transfer you've already made this week, e.g. 'Calafiori>Silva:BOU'")
    ap.add_argument("--start-gw", type=int,
                    help="plan from a later gameweek, e.g. 16 (default: the next one)")
    ap.add_argument("--show", type=int, default=8, help="transfer options to list (default 8)")
    ap.add_argument("--top", type=int, default=0, help="list the N best projected players per position")
    ap.add_argument("--backtest", action="store_true", help="measure accuracy on past gameweeks")
    ap.add_argument("--from-gw", type=int, default=6, help="first gameweek to backtest (default 6)")
    ap.add_argument("--csv", default="projections.csv", help="where to save all projections")
    ap.add_argument("--offline", action="store_true", help="use cached data only")
    args = ap.parse_args()

    fpl = FPL(args.offline)
    if args.backtest:
        backtest(fpl, args.from_gw)
        return
    if not fpl.next_gw:
        sys.exit("No upcoming gameweek - the season may be over.")
    start = args.start_gw or fpl.next_gw
    if not fpl.next_gw <= start <= fpl.last_gw:
        sys.exit(f"--start-gw must be between GW{fpl.next_gw} and GW{fpl.last_gw}")
    gws = list(range(start, min(start + args.horizon, fpl.last_gw + 1)))
    weights = [HORIZON_DECAY ** k for k in range(len(gws))]
    xp = fpl.project(gws)
    write_csv(fpl, xp, gws, args.csv)
    built_on = f"GW1-{fpl.finished[-1]}" if fpl.finished else "no finished gameweeks yet"
    print(f"Projections for {gw_range(gws)}, built on {built_on}. All players saved to {args.csv}.")
    if args.top or not args.team_id:
        print_top(fpl, xp, gws, args.top or 5)
    if args.team_id:
        plan(fpl, args, gws, weights, xp)


if __name__ == "__main__":
    main()
