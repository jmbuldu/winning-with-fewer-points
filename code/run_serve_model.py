"""The model with the serve, for every sport (Supplementary Section S12).

Player A wins a point with probability p + sigma on his serve and
p - sigma on the opponent's serve (p = p1 or p2), with the serve rules of
each sport (crucialsim.exact_serve).  For a range of server advantages
sigma this script computes, exactly:

  * the amplification: slope dP/dp at p1 = p2 = 1/2, the mean number of
    points per match N, and the random-walk estimate including the serve,
    (2N/pi)^(1/2) / (1 - 4 sigma^2)^(1/2) (the variance of a point is
    1/4 - sigma^2 instead of 1/4);
  * the paradox criterion: partial derivatives of P and F at (1/2, 1/2),
    the ratios P2/P1 and F2/F1 and the opening angle of the paradox wedge,
    for every crucial-point level (perspective "both");
  * the probability of winning P(p) at the typical server advantage of
    each sport.

Outputs: results/serve_model.csv, results/serve_model_curves.csv
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import math

import numpy as np
import pandas as pd

from crucialsim import FORMATS
from crucialsim.exact_serve import match_stats_serve

OUT = Path(__file__).resolve().parent.parent / "results"
SIGMAS = np.round(np.arange(-0.20, 0.2001, 0.01), 3)
H = 1e-4
# Indicative server advantage (share of points won by the server - 1/2).
# Tennis: ATP 1991-2025 (this work, 62.7%); volleyball: serving team wins
# about a third of the rallies (Ferrante and Fonseca 2014, Ogawa and Kurogo
# 2005); table tennis: the server won 52.8% (men) and 53.3% (women) of the
# points at the Rio 2016 Olympic Games (Gomez-Ruano et al. 2017, Table 3);
# badminton: close to zero (49.6% in Gomez-Ruano et al. 2020).
TYPICAL = {"tennis_bo3": 0.127, "tennis_bo5": 0.127, "badminton": -0.03,
           "volleyball": -0.16, "table_tennis_bo5": 0.03,
           "table_tennis_bo7": 0.03}
LEVELS = {"tennis": ("game", "set", "match"), "rally": ("set", "match")}


def _task(args):
    name, sigma = args
    fmt = FORMATS[name]

    def st(p1, p2, level="none"):
        s = match_stats_serve(fmt, p1, p2, sigma, level)
        return np.array([s["p_win"], s["frac_points"],
                         s["exp_pts_a"] + s["exp_pts_b"]])

    base = st(0.5, 0.5)
    slope = (st(0.5 + H, 0.5 + H)[0] - st(0.5 - H, 0.5 - H)[0]) / (2 * H)
    n = base[2]
    row = {"format": name, "sport": fmt.sport, "sigma": sigma,
           "mean_points": n, "slope": slope,
           "slope_rw": math.sqrt(2 * n / math.pi),
           "slope_rw_serve": math.sqrt(2 * n / math.pi)
           / math.sqrt(1 - 4 * sigma ** 2)}
    for level in LEVELS["tennis" if fmt.sport == "tennis" else "rally"]:
        d1 = (st(0.5 + H, 0.5, level) - st(0.5 - H, 0.5, level)) / (2 * H)
        d2 = (st(0.5, 0.5 + H, level) - st(0.5, 0.5 - H, level)) / (2 * H)
        P1, F1, P2, F2 = d1[0], d1[1], d2[0], d2[1]
        ang_p = math.degrees(math.atan2(P1 / P2, -1.0))
        ang_f = math.degrees(math.atan2(F1 / F2, -1.0))
        row |= {f"{level}_P1": P1, f"{level}_P2": P2, f"{level}_F1": F1,
                f"{level}_F2": F2, f"{level}_ratio_P": P2 / P1,
                f"{level}_ratio_F": F2 / F1,
                f"{level}_exists": P2 / P1 > F2 / F1,
                f"{level}_angle": abs(ang_p - ang_f)}
    return row


def _curve(args):
    name, sigma = args
    fmt = FORMATS[name]
    return [(name, sigma, p, match_stats_serve(fmt, p, p, sigma)["p_win"])
            for p in np.round(np.arange(0.40, 0.6001, 0.0025), 4)]


def main():
    tasks = [(n, s) for n in FORMATS for s in SIGMAS]
    tasks += [(n, s) for n, s in TYPICAL.items() if s not in SIGMAS]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(_task, tasks, chunksize=4))
        curves = [r for c in pool.map(
            _curve, [(n, s) for n, s in TYPICAL.items()]
            + [(n, 0.0) for n in FORMATS]) for r in c]
    df = pd.DataFrame(rows).sort_values(["format", "sigma"])
    df["typical"] = [abs(s - TYPICAL[f]) < 1e-9 for f, s in
                     zip(df.format, df.sigma)]
    df.to_csv(OUT / "serve_model.csv", index=False, float_format="%.6g")
    pd.DataFrame(curves, columns=["format", "sigma", "p", "p_win"]).to_csv(
        OUT / "serve_model_curves.csv", index=False, float_format="%.6g")
    print(df[df.typical | (df.sigma == 0)].to_string())


if __name__ == "__main__":
    main()
