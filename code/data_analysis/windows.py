"""Evolution 1991-2025 in sliding windows of 10 seasons (step 1 season).

Per window (results/data/atp_windows.csv):
    matches               finished matches with statistics
    paradox_rate_obs      share of matches won by the player who won fewer
                          than 50% of the points
    paradox_rate_iid      the same share predicted by the i.i.d. model for
                          the same pairings: each match is re-simulated with
                          p = 1/2 + p_A - p_B (season point shares of the
                          two players) and its best-of format
    slope_win_p           slope of win rate against p across players with
                          >= MIN_PLAYER matches in the window
    sd_p                  standard deviation of p across those players
    clutch_sd_true        across-player SD of the serve-adjusted pressure
                          index after subtracting the binomial noise
    clutch_reliability    correlation of the index between odd and even
                          seasons of the window
    corr_clutch_p         correlation between pressure index and p
    conversion_sd         SD across players of wins above points-implied
    bp_share              share of points that are break points
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from crucialsim import FORMATS, simulate  # noqa: E402

OUT = ROOT / "results" / "data"
WINDOW = 10
MIN_PLAYER = 50
SEED = 99


def clutch_stats(g):
    sv_n = g.sv_pts.sum() - g.bp_sv_pts.sum()
    rt_n = g.rt_pts.sum() - g.bp_rt_pts.sum()
    sv = (g.sv_won.sum() - g.bp_sv_won.sum()) / sv_n
    rt = (g.rt_won.sum() - g.bp_rt_won.sum()) / rt_n
    exp = g.bp_sv_pts.sum() * sv + g.bp_rt_pts.sum() * rt
    var = g.bp_sv_pts.sum() * sv * (1 - sv) + g.bp_rt_pts.sum() * rt * (1 - rt)
    bp = g.bp_pts.sum()
    return pd.Series({"clutch": (g.bp_won.sum() - exp) / bp,
                      "clutch_se": np.sqrt(var) / bp})


def iid_paradox_rate(r, rng):
    """Re-simulate every match of `r` (one row per match, winner's view)
    with p = 1/2 + p_winner - p_loser from season point shares."""
    rates = []
    p = (0.5 + r.p_season - r.opp_p_season).clip(0.02, 0.98).values
    paradox = np.zeros(len(r), bool)
    for bo, name in ((3, "tennis_bo3"), (5, "tennis_bo5")):
        m = (r.best_of == bo).values
        if m.any():
            s = simulate(FORMATS[name], p[m], rng=rng)
            f = s["pts_a"] / (s["pts_a"] + s["pts_b"])
            # Paradox: the match winner won fewer than half of the points.
            paradox[m] = np.where(s["a_wins"], f < 0.5, f > 0.5)
    return paradox.mean()


def main():
    rng = np.random.default_rng(SEED)
    r = pd.read_csv(OUT / "atp_player_matches.csv")
    sp = (r.groupby(["player_id", "season"])
          .apply(lambda g: g.pts_won.sum() / g.pts.sum()).rename("p_season"))
    r = r.join(sp, on=["player_id", "season"])
    opp = sp.rename("opp_p_season")
    opp.index = opp.index.set_names(["opponent_id", "season"])
    r = r.join(opp, on=["opponent_id", "season"])
    winners = r[r.won == 1]

    rows = []
    seasons = sorted(r.season.unique())
    for start in range(seasons[0], seasons[-1] - WINDOW + 2):
        end = start + WINDOW - 1
        w = r[r.season.between(start, end)]
        wm = winners[winners.season.between(start, end)]
        players = w.groupby("player_id").filter(lambda g: len(g) >= MIN_PLAYER)
        pl = players.groupby("player_id").agg(
            n=("won", "size"), win=("won", "mean"),
            pts=("pts", "sum"), won_pts=("pts_won", "sum"),
            wins=("won", "sum"), exp=("exp_win_pts", "sum"))
        pl["p"] = pl.won_pts / pl.pts
        pl["conversion"] = (pl.wins - pl.exp) / pl.n
        cl = players.groupby("player_id").apply(clutch_stats)
        odd = players[players.season % 2 == 1].groupby("player_id").apply(
            clutch_stats).clutch
        even = players[players.season % 2 == 0].groupby("player_id").apply(
            clutch_stats).clutch
        pl = pl.join(cl).join(odd.rename("c_odd")).join(even.rename("c_even"))
        slope = np.polyfit(pl.p, pl.win, 1)[0]
        true_var = pl.clutch.var() - (pl.clutch_se ** 2).mean()
        rows.append({
            "window": f"{start}-{end}", "start": start, "end": end,
            "mid": start + (WINDOW - 1) / 2,
            "matches": len(wm), "players": len(pl),
            "paradox_rate_obs": (wm.pts_won / wm.pts < 0.5).mean(),
            "paradox_rate_iid": iid_paradox_rate(
                wm.dropna(subset=["p_season", "opp_p_season"]), rng),
            "slope_win_p": slope, "sd_p": pl.p.std(),
            "clutch_sd_true": np.sqrt(max(true_var, 0.0)),
            "clutch_reliability": pl[["c_odd", "c_even"]].corr().iloc[0, 1],
            "corr_clutch_p": pl[["clutch", "p"]].corr().iloc[0, 1],
            "conversion_sd": pl.conversion.std(),
            "corr_conversion_clutch": pl[["conversion", "clutch"]]
            .corr().iloc[0, 1],
            "bp_share": w.bp_pts.sum() / w.pts.sum(),
        })
        print(rows[-1]["window"], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "atp_windows.csv", index=False,
                              float_format="%.6g")


if __name__ == "__main__":
    main()
