"""Exact (p1, p2) maps and the analytic criterion for the paradox.

For every format, crucial-point level and perspective this script writes:

results/exact_grid.csv   p1, p2 in [0.01, 0.99], step 0.01
results/exact_zoom.csv   p1 in [0.40, 0.52], p2 in [0.48, 0.80], step 0.002
    columns: p_win (exact P(A wins the match)), frac_points (expected share
    of points won by A, E[A]/(E[A]+E[B])), exp_points (expected points per
    match), paradox (p_win > 0.5 and frac_points < 0.5)

results/paradox_criterion.csv
    Both boundaries, P(win) = 1/2 and frac_points = 1/2, pass through
    (p1, p2) = (1/2, 1/2).  Near that point
        P - 1/2 ~ P1 (p1 - 1/2) + P2 (p2 - 1/2)
        F - 1/2 ~ F1 (p1 - 1/2) + F2 (p2 - 1/2)
    and a paradox wedge (P > 1/2 with F < 1/2) opens towards p1 < 1/2,
    p2 > 1/2 if and only if P2/P1 > F2/F1: crucial points carry a larger
    share of the influence on the match than their share of the points.
    Columns: the four partial derivatives, both ratios, the slopes
    dp2/dp1 of the two boundaries, and the opening angle of the wedge in
    degrees.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import itertools
import math

import numpy as np
import pandas as pd

from crucialsim import FORMATS
from crucialsim.exact import match_stats

OUT = Path(__file__).resolve().parent.parent / "results"
TENNIS_LEVELS = ("game", "set", "match")
RALLY_LEVELS = ("game", "match")
PERSPECTIVES = ("both", "own")

FULL = np.round(np.arange(0.01, 0.9901, 0.01), 4)
ZOOM_P1 = np.round(np.arange(0.40, 0.5201, 0.002), 4)
ZOOM_P2 = np.round(np.arange(0.48, 0.8001, 0.002), 4)
H = 1e-4                     # finite-difference step for the derivatives


def configs():
    for name, fmt in FORMATS.items():
        levels = TENNIS_LEVELS if fmt.sport == "tennis" else RALLY_LEVELS
        for level, persp in itertools.product(levels, PERSPECTIVES):
            yield name, level, persp


def _grid(task):
    name, level, persp, p1s, p2s = task
    fmt = FORMATS[name]
    rows = []
    for p1 in p1s:
        for p2 in p2s:
            s = match_stats(fmt, p1, p2, level, persp)
            rows.append((name, fmt.sport, level, persp, p1, p2, s["p_win"],
                         s["frac_points"], s["exp_pts_a"] + s["exp_pts_b"]))
    return rows


def _criterion(task):
    name, level, persp = task
    fmt = FORMATS[name]

    def stats(p1, p2):
        s = match_stats(fmt, p1, p2, level, persp)
        return np.array([s["p_win"], s["frac_points"]])

    d1 = (stats(0.5 + H, 0.5) - stats(0.5 - H, 0.5)) / (2 * H)
    d2 = (stats(0.5, 0.5 + H) - stats(0.5, 0.5 - H)) / (2 * H)
    P1, F1 = d1
    P2, F2 = d2
    slope_p = -P1 / P2          # dp2/dp1 along P(win) = 1/2
    slope_f = -F1 / F2          # dp2/dp1 along frac_points = 1/2
    # Directions of the two boundaries into the quadrant p1 < 1/2, p2 > 1/2.
    ang_p = math.degrees(math.atan2(-slope_p, -1.0))
    ang_f = math.degrees(math.atan2(-slope_f, -1.0))
    return {"format": name, "sport": fmt.sport, "level": level,
            "perspective": persp, "dP_dp1": P1, "dP_dp2": P2,
            "dF_dp1": F1, "dF_dp2": F2, "ratio_P": P2 / P1,
            "ratio_F": F2 / F1, "paradox_exists": P2 / P1 > F2 / F1,
            "slope_boundary_pwin": slope_p, "slope_boundary_frac": slope_f,
            "wedge_angle_deg": abs(ang_p - ang_f)}


def run_grid(p1s, p2s, path, pool):
    tasks = [(n, l, p, [p1], p2s) for n, l, p in configs() for p1 in p1s]
    rows = [r for chunk in pool.map(_grid, tasks, chunksize=4)
            for r in chunk]
    df = pd.DataFrame(rows, columns=["format", "sport", "level",
                                     "perspective", "p1", "p2", "p_win",
                                     "frac_points", "exp_points"])
    df["paradox"] = (df.p_win > 0.5) & (df.frac_points < 0.5)
    df.to_csv(path, index=False, float_format="%.6g")
    print(f"written {path} ({len(df)} rows)", flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as pool:
        crit = list(pool.map(_criterion, list(configs())))
        pd.DataFrame(crit).to_csv(OUT / "paradox_criterion.csv",
                                  index=False, float_format="%.6g")
        print("written paradox_criterion.csv", flush=True)
        run_grid(ZOOM_P1, ZOOM_P2, OUT / "exact_zoom.csv", pool)
        run_grid(FULL, FULL, OUT / "exact_grid.csv", pool)


if __name__ == "__main__":
    main()
