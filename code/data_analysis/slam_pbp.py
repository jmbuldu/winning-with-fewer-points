"""Crucial points in Grand Slam men's singles, point by point (2011-2024).

For every point the score before the point is reconstructed (the files
give the score after each point) and the point is classified with the
model's definition: it is crucial at level L (game, set, match) when either
player would close a unit of level L by winning it ("both" perspective).
It is also flagged by type: break point, hold point (game point on serve),
set point, match point.

Validation: every point that actually ended a game / set / match must be
crucial at that level for its winner; the share of violations is printed.

Outputs (results/data/):
    slam_points.csv         one row per point (men's singles)
    slam_player_matches.csv one row per player and match: points, p1, p2
                            for each level, break / hold / set / match
                            points, serve-adjusted pressure index
"""

from pathlib import Path
import glob
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "slam_pointbypoint"
OUT = ROOT / "results" / "data"

SCORE = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4}

# In these files the order of the points within a match is scrambled (the
# score goes backwards), so they are excluded.
EXCLUDED = {(y, s) for y in range(2018, 2022)
            for s in ("ausopen", "frenchopen")}


def final_set_rule(year, slam):
    """(tie-break at games, tie-break target) in the fifth set; None means
    an advantage set (no tie-break)."""
    if slam == "usopen":
        return (6, 7) if year <= 2021 else (6, 10)
    if slam == "ausopen":
        return None if year <= 2018 else (6, 10)
    if slam == "frenchopen":
        return None if year <= 2021 else (6, 10)
    if slam == "wimbledon":
        if year <= 2018:
            return None
        return (12, 7) if year <= 2021 else (6, 10)
    raise ValueError(slam)


def load():
    frames = []
    for f in sorted(glob.glob(str(DATA / "*-points.csv"))):
        year, slam = re.match(r".*/(\d{4})-([a-z]+)-points\.csv", f).groups()
        year = int(year)
        if (year, slam) in EXCLUDED:
            continue
        pts = pd.read_csv(f, low_memory=False, dtype={"P1Score": str,
                                                      "P2Score": str})
        mt = pd.read_csv(f.replace("-points", "-matches"), low_memory=False)
        # Men's singles: match numbers 1xxx, or "MSxxx" (2021 Australian
        # Open).
        num = mt.match_num.astype(str)
        is_men = num.str.startswith("MS") | num.str.fullmatch(r"1\d{3}")
        men = mt[is_men][["match_id", "player1", "player2", "round"]]
        pts = pts.merge(men, on="match_id")
        pts = pts[pts.PointWinner.isin([1, 2])].copy()
        pts["year"], pts["slam"] = year, slam
        frames.append(pts)
    d = pd.concat(frames, ignore_index=True)
    d["PointNumber"] = pd.to_numeric(d.PointNumber, errors="coerce")
    return d.sort_values(["match_id", "SetNo", "PointNumber"],
                         kind="stable").reset_index(drop=True)


def reconstruct(d):
    """Score before each point."""
    g = d.groupby("match_id", sort=False)
    first = g.cumcount() == 0
    prev = lambda c: g[c].shift(1)  # noqa: E731
    set_end_prev = prev("SetWinner").fillna(0) != 0
    # Games before the point: previous row, reset after a set ended.
    for k in ("1", "2"):
        gb = prev(f"P{k}GamesWon").fillna(0)
        d[f"g{k}"] = np.where(first | set_end_prev, 0, gb).astype(int)
        sw = (d.SetWinner == int(k)).astype(int)
        d[f"s{k}"] = (sw.groupby(d.match_id).cumsum() - sw).astype(int)
        ps = prev(f"P{k}Score").fillna("0").astype(str)
        d[f"raw{k}"] = np.where(first, "0", ps)
    return d


def classify(d):
    n = len(d)
    rules = [final_set_rule(y, s) for y, s in zip(d.year, d.slam)]
    fifth = (d.s1 + d.s2) == 4
    tb_at = np.array([6 if (not f or r is None) else r[0]
                      for f, r in zip(fifth, rules)])
    tb_target = np.array([7 if (not f or r is None) else r[1]
                          for f, r in zip(fifth, rules)])
    adv_set = np.array([bool(f and r is None) for f, r in zip(fifth, rules)])
    in_tb = (~adv_set) & (d.g1.values == tb_at) & (d.g2.values == tb_at)

    def points(raw, tb):
        out = np.zeros(n, int)
        for i, (x, t) in enumerate(zip(raw, tb)):
            if t:
                out[i] = int(x) if str(x).isdigit() else 0
            else:
                out[i] = SCORE.get(str(x), -1)
        return out

    a = points(d.raw1.values, in_tb)
    b = points(d.raw2.values, in_tb)
    bad_score = (a < 0) | (b < 0)

    def game_point(x, y, tb):
        # Regular game: 40 against <= 30, or advantage.  Tie-break: race to
        # target, win by two.
        regular = ((x == 3) & (y <= 2)) | (x == 4)
        tiebreak = (x + 1 >= tb_target) & (x + 1 - y >= 2)
        return np.where(tb, tiebreak, regular)

    gp1 = game_point(a, b, in_tb)
    gp2 = game_point(b, a, in_tb)
    g1, g2 = d.g1.values, d.g2.values

    def set_point(gp, gx, gy):
        wins_set = (gx + 1 >= 6) & (gx + 1 - gy >= 2)
        return gp & (in_tb | wins_set)

    sp1 = set_point(gp1, g1, g2)
    sp2 = set_point(gp2, g2, g1)
    mp1 = sp1 & (d.s1.values + 1 == 3)
    mp2 = sp2 & (d.s2.values + 1 == 3)
    server = d.PointServer.values
    d = d.assign(in_tb=in_tb, bad_score=bad_score,
                 gp1=gp1, gp2=gp2, sp1=sp1, sp2=sp2, mp1=mp1, mp2=mp2,
                 crucial_game=gp1 | gp2, crucial_set=sp1 | sp2,
                 crucial_match=mp1 | mp2,
                 # Break point: game point of the receiver.
                 break_point=(gp1 & (server == 2)) | (gp2 & (server == 1)),
                 hold_point=(gp1 & (server == 1)) | (gp2 & (server == 2)))
    return d


def validate(d):
    w = d.PointWinner.values
    ended_game = d.GameWinner.values != 0
    ended_set = d.SetWinner.values != 0
    gp_w = np.where(w == 1, d.gp1, d.gp2)
    sp_w = np.where(w == 1, d.sp1, d.sp2)
    v_game = (ended_game & ~gp_w).mean() / ended_game.mean()
    v_set = (ended_set & ~sp_w).mean() / ended_set.mean()
    # Converse: a game point converted must end the game.
    conv = gp_w & ~ended_game
    print(f"games ending on a non-game point: {v_game:.4%}; "
          f"sets ending on a non-set point: {v_set:.4%}; "
          f"converted game points not ending the game: "
          f"{conv.mean() / gp_w.mean():.4%}; bad scores {d.bad_score.mean():.4%}")
    bad = d.groupby("match_id").apply(
        lambda g: bool(((g.GameWinner != 0) & ~np.where(
            g.PointWinner == 1, g.gp1, g.gp2)).any()
            | ((g.GameWinner == 0) & np.where(
                g.PointWinner == 1, g.gp1, g.gp2)).any() | g.bad_score.any()))
    return set(bad[bad].index)


def complete_matches(d):
    last = d.groupby("match_id").agg(s1=("s1", "max"), s2=("s2", "max"))
    sw = d[d.SetWinner != 0].groupby(["match_id", "SetWinner"]).size() \
        .unstack(fill_value=0)
    sw = sw.reindex(columns=[1, 2], fill_value=0)
    winner = np.where(sw[1] == 3, 1, np.where(sw[2] == 3, 2, 0))
    return pd.Series(winner, index=sw.index, name="match_winner")


def player_match_table(d):
    rows = []
    levels = ("game", "set", "match")
    for k, o in ((1, 2), (2, 1)):
        won = (d.PointWinner == k)
        serving = d.PointServer == k
        t = pd.DataFrame({
            "match_id": d.match_id, "year": d.year, "slam": d.slam,
            "player": d[f"player{k}"], "opponent": d[f"player{o}"],
            "won_pt": won, "serving": serving,
            "bp_for": d.break_point & ~serving,      # break point on return
            "bp_against": d.break_point & serving,   # break point on serve
            "hold_pt": d[f"gp{k}"] & serving,        # own game point on serve
            "set_pt_for": d[f"sp{k}"], "set_pt_against": d[f"sp{o}"],
            "match_pt_for": d[f"mp{k}"], "match_pt_against": d[f"mp{o}"],
        })
        for lv in levels:
            t[f"cr_{lv}"] = d[f"crucial_{lv}"]
        t["match_won"] = (d.match_winner == k)
        rows.append(t)
    t = pd.concat(rows, ignore_index=True)

    def agg(g):
        out = {"match_won": g.match_won.iloc[0], "points": len(g),
               "p": g.won_pt.mean()}
        nc = ~g.cr_game
        sv_rate = g.won_pt[nc & g.serving].mean()
        rt_rate = g.won_pt[nc & ~g.serving].mean()
        for lv in levels:
            c = g[f"cr_{lv}"]
            out[f"n_{lv}"] = c.sum()
            out[f"won_{lv}"] = g.won_pt[c].sum()
            out[f"p1_{lv}"] = g.won_pt[~c].mean()
            # Expected crucial points won at the player's normal serve and
            # return rates (non-crucial points of the same match).
            out[f"exp_{lv}"] = ((c & g.serving).sum() * sv_rate
                                + (c & ~g.serving).sum() * rt_rate)
        for name in ("bp_for", "bp_against", "hold_pt", "set_pt_for",
                     "set_pt_against", "match_pt_for", "match_pt_against"):
            out[f"n_{name}"] = g[name].sum()
            out[f"won_{name}"] = g.won_pt[g[name]].sum()
        out["sv_rate_normal"], out["rt_rate_normal"] = sv_rate, rt_rate
        return pd.Series(out)

    return (t.groupby(["match_id", "year", "slam", "player", "opponent"])
            .apply(agg).reset_index())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = classify(reconstruct(load()))
    bad = validate(d)
    winners = complete_matches(d)
    d = d.join(winners, on="match_id")
    keep = (d.match_winner > 0) & ~d.match_id.isin(bad)
    print(f"{d.match_id.nunique()} men's matches; {len(bad)} with score "
          f"inconsistencies and {(winners == 0).sum()} unfinished removed; "
          f"{d[keep].match_id.nunique()} kept")
    d = d[keep]
    d.to_csv(OUT / "slam_points.csv", index=False)
    pm = player_match_table(d)
    pm.to_csv(OUT / "slam_player_matches.csv", index=False,
              float_format="%.6g")
    print(f"{len(pm)} player-match rows")


if __name__ == "__main__":
    main()
