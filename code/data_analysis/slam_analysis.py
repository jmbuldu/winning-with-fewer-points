"""Analysis of Grand Slam men's singles with the exact crucial-point
definition (game level, "both" perspective unless stated).

1. Match level: does the model with the realised (p1, p2) of a match
   predict its winner better than the model with p alone?  Both predictions
   use the exact best-of-five model (crucialsim).  Reported overall and for
   close matches (share of points between 0.48 and 0.52).
2. Paradox matches (winner won < 50% of the points): difference p2 - p1 of
   the winner and of the loser.
3. Players (>= MIN_MATCHES matches): p, p1, p2 at game / set level, raw
   and serve-adjusted pressure index (crucial points won minus the
   expectation at the player's normal serve and return rates of the same
   matches), by type (break points for / against, hold points, set points).
   Stability: correlation of the index between odd and even years.

Outputs (results/data/): slam_match_predictions.csv, slam_players.csv
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from crucialsim import FORMATS  # noqa: E402
from crucialsim.exact import match_stats  # noqa: E402

OUT = ROOT / "results" / "data"
MIN_MATCHES = 30
BO5 = FORMATS["tennis_bo5"]


def predictions(pm):
    rows = []
    for _, r in pm.iterrows():
        p1 = float(np.clip(r.p1_game, 0.02, 0.98))
        p2 = float(np.clip(r.won_game / r.n_game, 0.02, 0.98)) \
            if r.n_game else p1
        p = float(np.clip(r.p, 0.02, 0.98))
        rows.append({
            "pred_p": match_stats(BO5, p)["p_win"],
            "pred_p1p2": match_stats(BO5, p1, p2, "game", "both")["p_win"],
        })
    return pd.concat([pm.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def scores(df):
    y = df.match_won.astype(float)
    out = {}
    for c in ("pred_p", "pred_p1p2"):
        q = df[c].clip(1e-6, 1 - 1e-6)
        out[c] = {"accuracy": ((q > 0.5) == (y == 1)).mean(),
                  "brier": ((q - y) ** 2).mean(),
                  "log_loss": -(y * np.log(q) + (1 - y) * np.log(1 - q))
                  .mean()}
    return pd.DataFrame(out)


def players(pm):
    def agg(g):
        o = {"matches": len(g), "win_rate": g.match_won.mean(),
             "points": g.points.sum(),
             "p": (g.p * g.points).sum() / g.points.sum()}
        for lv in ("game", "set"):
            n, w, e = g[f"n_{lv}"].sum(), g[f"won_{lv}"].sum(), \
                g[f"exp_{lv}"].sum()
            o[f"p2_{lv}"] = w / n
            o[f"p1_{lv}"] = ((g.p * g.points).sum() - w) / (g.points.sum()
                                                             - n)
            o[f"clutch_{lv}"] = (w - e) / n
            o[f"n_{lv}"] = n
        for t in ("bp_for", "bp_against", "hold_pt", "set_pt_for",
                  "set_pt_against"):
            o[f"rate_{t}"] = g[f"won_{t}"].sum() / max(g[f"n_{t}"].sum(), 1)
            o[f"n_{t}"] = g[f"n_{t}"].sum()
        o["serve_rate_normal"] = g.sv_rate_normal.mean()
        o["return_rate_normal"] = g.rt_rate_normal.mean()
        return pd.Series(o)

    pl = pm.groupby("player").filter(lambda g: len(g) >= MIN_MATCHES)
    out = pl.groupby("player").apply(agg)
    for par, name in ((1, "odd"), (0, "even")):
        sub = pl[pl.year % 2 == par].groupby("player")
        out[f"clutch_game_{name}"] = ((sub.won_game.sum() - sub.exp_game.sum())
                                      / sub.n_game.sum())
    return out.reset_index()


def main():
    pm = pd.read_csv(OUT / "slam_player_matches.csv")
    pm = predictions(pm)
    pm.to_csv(OUT / "slam_match_predictions.csv", index=False,
              float_format="%.6g")
    close = pm[pm.p.between(0.48, 0.52)]
    print("All player-matches:\n", scores(pm).round(4))
    print(f"Close matches (0.48 <= p <= 0.52, n={len(close)}):\n",
          scores(close).round(4))

    pm["p2_game"] = pm.won_game / pm.n_game
    win = pm[pm.match_won == 1]
    par = win[win.p < 0.5]
    lose = pm[(pm.match_won == 0) & pm.match_id.isin(par.match_id)]
    print(f"\nParadox matches: {len(par)} of {len(win)} "
          f"({len(par) / len(win):.2%})")
    print(f"  winner p2-p1: {(par.p2_game - par.p1_game).mean():+.3f}; "
          f"loser p2-p1: {(lose.p2_game - lose.p1_game).mean():+.3f}; "
          f"winner p2 > 0.5 in {(par.p2_game > 0.5).mean():.1%}")

    pl = players(pm)
    pl.to_csv(OUT / "slam_players.csv", index=False, float_format="%.6g")
    print(f"\n{len(pl)} players with >= {MIN_MATCHES} matches")


if __name__ == "__main__":
    main()
