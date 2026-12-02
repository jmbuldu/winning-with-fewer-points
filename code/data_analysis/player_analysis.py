"""Player-level analysis of the ATP data (1991-2025).

Quantities per player (career, players with >= MIN_MATCHES matches):

p             share of points won
win_rate      share of matches won
model_win     win rate predicted by the i.i.d. model with the player's p,
              averaged over his best-of-3 / best-of-5 mix
p_overperf    win_rate - model_win
exp_win_pts   expected wins given the points won in each match: sum over
              matches of P(win | share of points f, best_of) under the
              i.i.d. model (see `conversion_curve`)
conversion    (wins - exp_win_pts) / matches: wins above (or below) what
              the points won imply
p1, p2        share of non-break points / break points won (break points
              on serve and on return together)
clutch        serve-adjusted pressure index: (break points won - expected)
              / break points, where the expectation uses the player's own
              non-break-point serve and return rates.  Positive = better
              under pressure than his normal level.
clutch_z      clutch / its binomial standard error
clutch_odd, clutch_even   the same index in odd and even seasons, to test
              whether pressure performance is a stable trait

Outputs (results/data/):
    conversion_curve.csv   P(win | f, best_of) from the i.i.d. model
    atp_players_career.csv one row per player
    atp_players_season.csv one row per player-season (>= 20 matches)
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from crucialsim import FORMATS, simulate, win_probability  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import build_curve, lookup  # noqa: E402

OUT = ROOT / "results" / "data"
MIN_MATCHES = 200
MIN_SEASON = 20


def conversion_curve(n=4_000_000, seed=11):
    """P(win | realised share of points f) for best-of-3 and best-of-5
    under the i.i.d. model, with the true p spread uniformly in
    [0.30, 0.70] (ties kept apart and curve symmetrised, see benchmark)."""
    rng = np.random.default_rng(seed)
    curves, ties = [], []
    for bo, fmt in ((3, FORMATS["tennis_bo3"]), (5, FORMATS["tennis_bo5"])):
        p = rng.uniform(0.30, 0.70, n)
        r = simulate(fmt, p, rng=rng)
        f = r["pts_a"] / (r["pts_a"] + r["pts_b"])
        c, t = build_curve(f, r["a_wins"], bo)
        curves.append(c); ties.append(t)
    return pd.concat(curves + ties, ignore_index=True)


def add_expected_wins(r, curve):
    r = r.copy()
    r["f"] = r.pts_won / r.pts
    r["exp_win_pts"] = np.nan
    for bo in (3, 5):
        m = r.best_of == bo
        r.loc[m, "exp_win_pts"] = lookup(curve, bo, r.loc[m, "f"].values)
    return r


def empirical_conversion(r):
    """Observed P(win | f) in bins of 0.01, and the benchmark mean."""
    e = r[r.f != 0.5].copy()
    e["fb"] = (np.floor(e.f / 0.01) * 0.01 + 0.005).round(3)
    out = e.groupby(["best_of", "fb"]).agg(
        p_win_obs=("won", "mean"), n=("won", "size"),
        p_win_iid=("exp_win_pts", "mean")).reset_index()
    return out[out.n >= 300]


_MODEL_CACHE = {}


def model_win(p, bo):
    key = (round(p, 4), bo)
    if key not in _MODEL_CACHE:
        fmt = FORMATS["tennis_bo3" if bo == 3 else "tennis_bo5"]
        _MODEL_CACHE[key] = win_probability(fmt, key[0])
    return _MODEL_CACHE[key]


def summarise(g):
    """Statistics of a group of player-match rows."""
    pts, won = g.pts.sum(), g.pts_won.sum()
    bp, bpw = g.bp_pts.sum(), g.bp_won.sum()
    n = len(g)
    p = won / pts
    share5 = (g.best_of == 5).mean()
    mw = (1 - share5) * model_win(p, 3) + share5 * model_win(p, 5)
    sv_n = g.sv_pts.sum() - g.bp_sv_pts.sum()
    rt_n = g.rt_pts.sum() - g.bp_rt_pts.sum()
    sv_rate = (g.sv_won.sum() - g.bp_sv_won.sum()) / sv_n
    rt_rate = (g.rt_won.sum() - g.bp_rt_won.sum()) / rt_n
    exp_bp = g.bp_sv_pts.sum() * sv_rate + g.bp_rt_pts.sum() * rt_rate
    var_bp = (g.bp_sv_pts.sum() * sv_rate * (1 - sv_rate)
              + g.bp_rt_pts.sum() * rt_rate * (1 - rt_rate))
    return pd.Series({
        "matches": n, "wins": g.won.sum(), "win_rate": g.won.mean(),
        "points": pts, "p": p, "share_bo5": share5, "model_win": mw,
        "p_overperf": g.won.mean() - mw,
        "exp_win_pts": g.exp_win_pts.sum(),
        "conversion": (g.won.sum() - g.exp_win_pts.sum()) / n,
        "bp_points": bp, "bp_share": bp / pts,
        "p1": (won - bpw) / (pts - bp), "p2": bpw / bp,
        "p2_serve": g.bp_sv_won.sum() / g.bp_sv_pts.sum(),
        "p2_return": g.bp_rt_won.sum() / g.bp_rt_pts.sum(),
        "serve_rate_nonbp": sv_rate, "return_rate_nonbp": rt_rate,
        "clutch": (bpw - exp_bp) / bp,
        "clutch_z": (bpw - exp_bp) / np.sqrt(var_bp),
        "first_season": g.season.min(), "last_season": g.season.max(),
    })


def clutch_only(g):
    sv_n = g.sv_pts.sum() - g.bp_sv_pts.sum()
    rt_n = g.rt_pts.sum() - g.bp_rt_pts.sum()
    sv_rate = (g.sv_won.sum() - g.bp_sv_won.sum()) / sv_n
    rt_rate = (g.rt_won.sum() - g.bp_rt_won.sum()) / rt_n
    exp_bp = g.bp_sv_pts.sum() * sv_rate + g.bp_rt_pts.sum() * rt_rate
    return (g.bp_won.sum() - exp_bp) / g.bp_pts.sum()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    curve = conversion_curve()
    curve.to_csv(OUT / "conversion_curve.csv", index=False,
                 float_format="%.6g")
    r = pd.read_csv(OUT / "atp_player_matches.csv")
    r = add_expected_wins(r, curve)
    r.to_csv(OUT / "atp_player_matches.csv", index=False)
    empirical_conversion(r).to_csv(OUT / "empirical_conversion.csv",
                                   index=False, float_format="%.6g")

    keys = ["player_id", "player"]
    car = r.groupby(keys).filter(lambda g: len(g) >= MIN_MATCHES)
    career = car.groupby(keys).apply(summarise).reset_index()
    odd = car[car.season % 2 == 1].groupby(keys).apply(clutch_only)
    even = car[car.season % 2 == 0].groupby(keys).apply(clutch_only)
    career = career.merge(odd.rename("clutch_odd").reset_index(), on=keys)
    career = career.merge(even.rename("clutch_even").reset_index(), on=keys)
    career.sort_values("matches", ascending=False).to_csv(
        OUT / "atp_players_career.csv", index=False, float_format="%.6g")

    season = (r.groupby(keys + ["season"])
              .filter(lambda g: len(g) >= MIN_SEASON)
              .groupby(keys + ["season"]).apply(summarise).reset_index())
    season.to_csv(OUT / "atp_players_season.csv", index=False,
                  float_format="%.6g")
    print(f"{len(career)} players with >= {MIN_MATCHES} matches; "
          f"{len(season)} player-seasons with >= {MIN_SEASON} matches")


if __name__ == "__main__":
    main()
