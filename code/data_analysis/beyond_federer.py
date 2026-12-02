"""Beyond the Federer paradox: players who win more (or fewer) matches than
the points they win imply.

For every ATP player with >= 200 matches (1991-2025):
  - close-match balance: (paradoxical matches won - lost) minus its
    expectation under the i.i.d. model given the share of points won in
    each match; z-score from the Poisson-binomial variance; BH q-values;
  - career-level paradox: share of points < 1/2 but share of matches > 1/2;
  - how sets are won and lost (from the scores): share of close sets won
    (margin <= 2 games: 6-4, 7-5, 7-6), mean margin of sets won and lost,
    set-margin asymmetry (lost - won), share of sets lost 6-0 or 6-1;
  - a regression across players of the close-match balance on the
    pressure index, the tie-break over-performance and the set-margin
    asymmetry (standardised coefficients).

Outputs (results/data/): beyond_players.csv, beyond_stats.json,
set_scores_examples.csv
"""

from pathlib import Path
import json
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats_tools import bh_fdr, pearson_ci  # noqa: E402

D = ROOT / "results" / "data"
ATP = ROOT / "data" / "atp"
SET = re.compile(r"^(\d+)-(\d+)(\(\d+\))?$")
MIN = 200


def balance(r):
    rows = []
    for (pid, name), f in r.groupby(["player_id", "player"]):
        if len(f) < MIN:
            continue
        hi, lo = f[f.f > 0.5], f[f.f < 0.5]
        l_obs, l_exp = int((hi.won == 0).sum()), (1 - hi.exp_win_pts).sum()
        w_obs, w_exp = int(lo.won.sum()), lo.exp_win_pts.sum()
        var = ((hi.exp_win_pts * (1 - hi.exp_win_pts)).sum()
               + (lo.exp_win_pts * (1 - lo.exp_win_pts)).sum())
        net = (w_obs - l_obs) - (w_exp - l_exp)
        z = net / np.sqrt(var)
        rows.append({
            "player_id": pid, "player": name, "matches": len(f),
            "first": f.season.min(), "last": f.season.max(),
            "points_won": int(f.pts_won.sum()), "points": int(f.pts.sum()),
            "p": f.pts_won.sum() / f.pts.sum(), "wins": int(f.won.sum()),
            "win_rate": f.won.mean(),
            "exp_win_rate": f.exp_win_pts.mean(),
            "n_more": len(hi), "lost_more": l_obs, "lost_more_exp": l_exp,
            "n_fewer": len(lo), "won_fewer": w_obs, "won_fewer_exp": w_exp,
            "net": net, "net_sd": np.sqrt(var), "z": z,
            "pval": 2 * stats.norm.sf(abs(z))})
    b = pd.DataFrame(rows)
    b["q"] = bh_fdr(b.pval)
    # significance of a share of points below 1/2 (binomial on points)
    b["z_points"] = (b.points_won - b.points / 2) / np.sqrt(b.points / 4)
    b["career_paradox"] = (b.p < 0.5) & (b.win_rate > 0.5)
    return b


def set_table():
    rows = []
    for y in range(1991, 2026):
        m = pd.read_csv(ATP / f"atp_matches_{y}.csv", low_memory=False,
                        usecols=["winner_id", "loser_id", "score"])
        for w, l, sc in m.itertuples(index=False):
            if not isinstance(sc, str) or re.search("RET|W/O|DEF", sc):
                continue
            for tok in sc.split():
                mm = SET.match(tok)
                if not mm:
                    break
                a, b_ = int(mm.group(1)), int(mm.group(2))
                rows.append((w, a, b_))
                rows.append((l, b_, a))
    s = pd.DataFrame(rows, columns=["player_id", "g_for", "g_ag"])
    s = s[s.g_for != s.g_ag]
    s["won"] = s.g_for > s.g_ag
    s["margin"] = (s.g_for - s.g_ag).abs()
    return s


def set_stats(s):
    g = s.groupby("player_id")
    out = pd.DataFrame({
        "sets": g.size(), "set_win": g.won.mean(),
        "close_sets": g.apply(lambda x: (x.margin <= 2).sum()),
        "close_set_win": g.apply(lambda x: x[x.margin <= 2].won.mean()),
        "margin_won": g.apply(lambda x: x[x.won].margin.mean()),
        "margin_lost": g.apply(lambda x: x[~x.won].margin.mean()),
        "heavy_losses": g.apply(lambda x: ((~x.won) & (x.g_for <= 1)).sum()
                                / (~x.won).sum()),
    })
    out["margin_asym"] = out.margin_lost - out.margin_won
    return out.reset_index()


def main():
    r = pd.read_csv(D / "atp_player_matches.csv")
    b = balance(r)
    s = set_table()
    ss = set_stats(s)
    k = pd.read_csv(D / "rankings.csv")[["player", "conversion", "conv_lo",
                                         "conv_hi", "pressure", "tb_over",
                                         "tb_played"]]
    b = b.merge(ss, on="player_id", how="left").merge(k, on="player",
                                                      how="left")
    b["net_per100"] = 100 * b.net / b.matches
    b.to_csv(D / "beyond_players.csv", index=False, float_format="%.6g")

    T = {}
    T["players"] = int(len(b))
    T["significant_q05"] = {"n": int((b.q < 0.05).sum()),
                            "positive": int(((b.q < 0.05) & (b.net > 0)).sum()),
                            "negative": int(((b.q < 0.05) & (b.net < 0)).sum())}
    T["sd_net_per100"] = float(b.net_per100.std())
    exp_sd = float(np.sqrt(((b.net_sd / b.matches * 100) ** 2).mean()))
    T["noise_sd_net_per100"] = exp_sd
    T["career_paradox"] = {
        "n": int(b.career_paradox.sum()),
        "players": b[b.career_paradox].sort_values("p").player.tolist()}
    for col in ("margin_asym", "close_set_win", "pressure", "tb_over",
                "heavy_losses"):
        x = b[[col, "net_per100"]].dropna()
        T[f"corr_net_{col}"] = dict(zip(["r", "lo", "hi", "p", "n"],
                                        pearson_ci(x[col], x.net_per100)))
    # standardised multiple regression across players
    x = b[["pressure", "tb_over", "margin_asym", "net_per100"]].dropna()
    Z = (x - x.mean()) / x.std()
    X = np.column_stack([np.ones(len(Z)), Z[["pressure", "tb_over",
                                             "margin_asym"]].values])
    y = Z.net_per100.values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    T["regression_std"] = {n: {"beta": beta[i], "se": se[i],
                               "p": 2 * stats.t.sf(abs(beta[i] / se[i]), dof)}
                           for i, n in enumerate(["intercept", "pressure",
                                                  "tb_over", "margin_asym"])}
    T["regression_std"]["r2"] = r2
    T["regression_std"]["n"] = int(len(y))

    # Fognini and Federer in detail
    for name in ("Fabio Fognini", "Roger Federer"):
        q = b[b.player == name].iloc[0]
        T[name] = {c: (q[c].item() if hasattr(q[c], "item") else q[c])
                   for c in ["matches", "points_won", "points", "p", "wins",
                             "win_rate", "exp_win_rate", "net", "z", "q",
                             "z_points", "set_win", "close_set_win",
                             "margin_won", "margin_lost", "heavy_losses",
                             "pressure", "tb_over"]}
    (D / "beyond_stats.json").write_text(json.dumps(T, indent=1,
                                                    default=float))

    # distribution of set scores lost, for the figure
    ids = dict(zip(b.player, b.player_id))
    rows = []
    for name in ("Fabio Fognini", "Roger Federer", "Rafael Nadal",
                 "Novak Djokovic"):
        x = s[(s.player_id == ids[name]) & (~s.won)]
        for g_for in range(0, 7):
            share = (x.g_for == g_for).mean()
            rows.append({"player": name, "games_won_in_lost_set": g_for,
                         "share": share, "n_lost_sets": len(x)})
    pd.DataFrame(rows).to_csv(D / "set_scores_examples.csv", index=False,
                              float_format="%.6g")
    print(json.dumps(T, indent=1, default=float)[:3500])


if __name__ == "__main__":
    main()
