"""Part 2: player A wins normal points with probability p1 and crucial
points with probability p2.  For every sport, crucial-point level and
perspective, the (p1, p2) plane is scanned.

Output: results/crucial_grid.csv, one row per
(format, level, perspective, p1, p2).

Columns
    p_win_exact        exact P(A wins the match)
    p_win_mc           Monte Carlo estimate of the same quantity
    frac_points_pooled share of all simulated points won by A (as in
                       Federer's career figure)
    frac_points_mean   mean over matches of the share of points won by A
    p_frac_below_half  P(A wins fewer than 50% of the points of a match)
    p_win_and_below    P(A wins the match AND fewer than 50% of its points)
    p_win_given_below  P(A wins the match | A wins < 50% of its points)
    crucial_share      mean share of crucial points in a match
    paradox            p_win_exact > 0.5 and frac_points_pooled < 0.5
"""

from pathlib import Path
import itertools
import sys

import numpy as np
import pandas as pd

from crucialsim import FORMATS, simulate, win_probability

N_MATCHES = 2_000            # Monte Carlo matches per (p1, p2) cell
# p1 = 1, p2 = 0 (or p1 = 0, p2 = 1) would make deuces never end, so the
# boundaries 0 and 1 are excluded.
GRID = np.round(np.arange(0.02, 0.9801, 0.02), 2)
CHUNK = 1_000_000            # matches simulated at once (memory)
SEED = 20261006
OUT = Path(__file__).resolve().parent.parent / "results" / "crucial_grid.csv"

TENNIS_LEVELS = ("game", "set", "match")
RALLY_LEVELS = ("game", "match")   # "game" = the point closes a set/game
PERSPECTIVES = ("both", "own")


def scan(fmt, level, perspective, rng):
    P1, P2 = np.meshgrid(GRID, GRID, indexing="ij")
    P1, P2 = P1.ravel(), P2.ravel()
    p1 = np.repeat(P1, N_MATCHES)
    p2 = np.repeat(P2, N_MATCHES)
    parts = []
    for start in range(0, p1.size, CHUNK):
        parts.append(simulate(fmt, p1[start:start + CHUNK],
                              p2[start:start + CHUNK], level, perspective,
                              rng))
    r = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    shape = (-1, N_MATCHES)
    wins = r["a_wins"].reshape(shape)
    pa = r["pts_a"].reshape(shape)
    pb = r["pts_b"].reshape(shape)
    tot = pa + pb
    frac = pa / tot
    below = frac < 0.5
    crucial_share = (r["crucial"].reshape(shape) / tot).mean(1)

    rows = []
    for k in range(P1.size):
        exact = win_probability(fmt, P1[k], P2[k], level, perspective)
        n_below = below[k].sum()
        pooled = pa[k].sum() / tot[k].sum()
        rows.append({
            "format": fmt.name, "sport": fmt.sport, "level": level,
            "perspective": perspective, "p1": P1[k], "p2": P2[k],
            "n_matches": N_MATCHES,
            "p_win_exact": exact,
            "p_win_mc": wins[k].mean(),
            "frac_points_pooled": pooled,
            "frac_points_mean": frac[k].mean(),
            "p_frac_below_half": below[k].mean(),
            "p_win_and_below": (wins[k] & below[k]).mean(),
            "p_win_given_below": ((wins[k] & below[k]).sum() / n_below
                                  if n_below else np.nan),
            "crucial_share": crucial_share[k],
            "mean_points_per_match": tot[k].mean(),
            "paradox": bool(exact > 0.5 and pooled < 0.5),
        })
    return rows


def main(selected=None):
    rng = np.random.default_rng(SEED)
    rows = []
    for name, fmt in FORMATS.items():
        if selected and name not in selected:
            continue
        levels = TENNIS_LEVELS if fmt.sport == "tennis" else RALLY_LEVELS
        for level, persp in itertools.product(levels, PERSPECTIVES):
            rows += scan(fmt, level, persp, rng)
            print(f"{name} {level} {persp}: done", flush=True)
            # Write after every scan so that partial results are kept.
            OUT.parent.mkdir(exist_ok=True)
            pd.DataFrame(rows).to_csv(OUT, index=False, float_format="%.6g")
    print(f"written {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
