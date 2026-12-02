"""Part 1: match-win probability as a function of the point-win probability
p, for every sport and format (no crucial-point effect).

Output: results/single_p.csv, one row per (format, p).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from crucialsim import FORMATS, simulate, win_probability

N_MATCHES = 20_000          # Monte Carlo matches per value of p
P_VALUES = np.round(np.arange(0.0, 1.0001, 0.005), 3)
SEED = 20261005
OUT = Path(__file__).resolve().parent.parent / "results" / "single_p.csv"


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for name, fmt in FORMATS.items():
        p = np.repeat(P_VALUES, N_MATCHES)
        r = simulate(fmt, p, rng=rng)
        wins = r["a_wins"].reshape(-1, N_MATCHES)
        pa = r["pts_a"].reshape(-1, N_MATCHES)
        pb = r["pts_b"].reshape(-1, N_MATCHES)
        tot = pa + pb
        for k, pv in enumerate(P_VALUES):
            w = wins[k].mean()
            rows.append({
                "format": name, "sport": fmt.sport, "p": pv,
                "n_matches": N_MATCHES,
                "p_win_exact": win_probability(fmt, pv),
                "p_win_mc": w,
                "p_win_mc_se": np.sqrt(w * (1 - w) / N_MATCHES),
                "frac_points_pooled": pa[k].sum() / tot[k].sum(),
                "mean_points_per_match": tot[k].mean(),
                "sd_points_per_match": tot[k].std(ddof=1),
            })
        print(f"{name}: done")
    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False, float_format="%.6g")
    print(f"written {OUT}")


if __name__ == "__main__":
    main()
