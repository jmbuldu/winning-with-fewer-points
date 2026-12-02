"""History of the paradox and statistical tests on the ATP data.

Outputs (results/data/):
  paradox_by_season.csv  per season:
      points paradox (1991-2025): share of matches won by the player who
      won fewer than half of the points, its expectation under the i.i.d.
      model given the observed point shares (Poisson-binomial mean and
      variance), excess = observed - expected, share of close matches;
      games paradox (1968-2025): share of matches won by the player who won
      fewer games, from the score.
  stats_tests.json       results of all tests quoted in the manuscript.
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
from benchmark import lookup  # noqa: E402
from stats_tools import logistic_regression, weighted_trend, pearson_ci  # noqa: E402

DATA = ROOT / "data" / "atp"
OUT = ROOT / "results" / "data"
SET_RE = re.compile(r"^(\d+)-(\d+)(\(\d+\))?$")


def games_from_score(score):
    """Games of winner and loser from a completed score string, or None."""
    if not isinstance(score, str) or re.search(r"RET|W/O|DEF|unfinished|Def|In Progress|\[", score):
        return None
    gw = gl = 0
    sets = score.split()
    if not sets:
        return None
    for s in sets:
        m = SET_RE.match(s)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(2))
        gw += a
        gl += b
    return gw, gl


def games_paradox():
    rows = []
    for y in range(1968, 2026):
        d = pd.read_csv(DATA / f"atp_matches_{y}.csv", low_memory=False,
                        usecols=["score", "best_of", "tourney_level"])
        g = d.score.map(games_from_score).dropna()
        gw = np.array([a for a, _ in g]); gl = np.array([b for _, b in g])
        rows.append({"season": y, "games_matches": len(g),
                     "games_paradox": np.mean(gw < gl),
                     "games_tie": np.mean(gw == gl)})
    return pd.DataFrame(rows)


def main():
    r = pd.read_csv(OUT / "atp_player_matches.csv")
    cur = pd.read_csv(OUT / "conversion_curve.csv")
    w = r[r.won == 1].copy()                       # one row per match
    # Point share of the player with fewer points and iid probability that
    # he wins: pi(f_low) for the format.
    w["f_low"] = np.minimum(w.f, 1 - w.f)
    w["pi_low"] = np.nan
    for bo, g in cur.groupby("best_of"):
        m = w.best_of == bo
        w.loc[m, "pi_low"] = lookup(cur, bo, w.loc[m, "f_low"].values)
    w = w[w.f != 0.5]                             # exact ties excluded
    w["paradox"] = (w.f < 0.5).astype(int)
    w["close"] = (w.f_low > 0.49).astype(int)

    by = w.groupby("season").agg(
        matches=("paradox", "size"), obs=("paradox", "mean"),
        exp=("pi_low", "mean"),
        pvar=("pi_low", lambda x: (x * (1 - x)).sum()),
        close=("close", "mean"))
    by["se_obs"] = np.sqrt(by.pvar) / by.matches       # Poisson-binomial
    by["excess"] = by.obs - by.exp
    by["ratio"] = by.obs / by.exp
    gp = games_paradox().set_index("season")
    out = gp.join(by, how="left").reset_index()
    out.to_csv(OUT / "paradox_by_season.csv", index=False, float_format="%.6g")

    T = {}
    # 1. Overall excess of paradoxes over the iid expectation (1991-2025).
    n = len(w); obs = w.paradox.sum(); exp = w.pi_low.sum()
    sd = np.sqrt((w.pi_low * (1 - w.pi_low)).sum())
    T["overall_points_paradox"] = {
        "matches": int(n), "observed": int(obs), "expected_iid": exp,
        "rate_obs": obs / n, "rate_exp": exp / n, "ratio": obs / exp,
        "z": (obs - exp) / sd, "p": 2 * stats.norm.sf(abs(obs - exp) / sd)}
    for bo in (3, 5):
        s = w[w.best_of == bo]
        o, e = s.paradox.sum(), s.pi_low.sum()
        v = np.sqrt((s.pi_low * (1 - s.pi_low)).sum())
        T[f"points_paradox_bo{bo}"] = {"matches": int(len(s)),
                                       "rate_obs": o / len(s),
                                       "rate_exp": e / len(s),
                                       "ratio": o / e, "z": (o - e) / v,
                                       "p": 2 * stats.norm.sf(abs(o - e) / v)}

    # 2. Trends in time (logistic regression on the season, per decade).
    x = (w.season - 2008) / 10
    res, _ = logistic_regression(x.values[:, None], w.paradox.values,
                                 ["decade"])
    T["trend_points_paradox_logit_per_decade"] = res["decade"]
    # Controlled for the closeness of matches: add logit(pi_low).
    lp = np.log(w.pi_low.clip(1e-6, 1 - 1e-6) /
                (1 - w.pi_low.clip(1e-6, 1 - 1e-6)))
    res2, _ = logistic_regression(np.column_stack([x, lp]),
                                  w.paradox.values, ["decade", "logit_iid"])
    T["trend_points_paradox_given_iid_per_decade"] = res2["decade"]
    T["logit_iid_coefficient"] = res2["logit_iid"]
    # Trend of the excess and of the share of close matches (WLS on seasons).
    b = by.reset_index()
    T["trend_excess_per_decade"] = dict(zip(
        ["slope", "se", "p"],
        [v * 10 if k < 2 else v for k, v in enumerate(
            weighted_trend(b.season, b.excess, 1 / b.se_obs ** 2))]))
    se_close = np.sqrt(b.close * (1 - b.close) / b.matches)
    T["trend_close_share_per_decade"] = dict(zip(
        ["slope", "se", "p"],
        [v * 10 if k < 2 else v for k, v in enumerate(
            weighted_trend(b.season, b.close, 1 / se_close ** 2))]))
    # U shape: quadratic logistic fit.
    res3, _ = logistic_regression(np.column_stack([x, x ** 2]),
                                  w.paradox.values, ["decade", "decade2"])
    T["points_paradox_quadratic"] = {k: res3[k] for k in ("decade", "decade2")}
    vertex = 2008 - 10 * res3["decade"][0] / (2 * res3["decade2"][0])
    T["points_paradox_quadratic"]["minimum_year"] = vertex

    # Games paradox 1968-2025: logistic trend per decade on all matches.
    gm = []
    for y in range(1968, 2026):
        d = pd.read_csv(DATA / f"atp_matches_{y}.csv", low_memory=False,
                        usecols=["score"])
        g = d.score.map(games_from_score).dropna()
        gm.append(pd.DataFrame({"season": y,
                                "par": [int(a < b_) for a, b_ in g]}))
    gm = pd.concat(gm)
    xg = (gm.season - 1996) / 10
    rg, _ = logistic_regression(np.column_stack([xg, xg ** 2]),
                                gm.par.values, ["decade", "decade2"])
    T["games_paradox_quadratic"] = {k: rg[k] for k in ("decade", "decade2")}
    T["games_paradox_quadratic"]["minimum_year"] = \
        1996 - 10 * rg["decade"][0] / (2 * rg["decade2"][0])
    rl, _ = logistic_regression(xg.values[:, None], gm.par.values, ["decade"])
    T["games_paradox_linear_per_decade"] = rl["decade"]
    for a, bb in ((1968, 1990), (1991, 2007), (2008, 2025)):
        s = gm[gm.season.between(a, bb)]
        T[f"games_paradox_{a}_{bb}"] = {"matches": int(len(s)),
                                        "rate": s.par.mean()}
    # Agreement of games and points paradox where both exist.
    both = out.dropna(subset=["obs"])
    T["corr_games_points_paradox_by_season"] = dict(zip(
        ["r", "lo", "hi", "p", "n"],
        pearson_ci(both.games_paradox, both.obs)))

    (OUT / "stats_tests.json").write_text(json.dumps(
        T, indent=1, default=lambda o: float(o) if hasattr(o, "__float__")
        else str(o)))
    print(json.dumps(T, indent=1, default=float))


if __name__ == "__main__":
    main()
