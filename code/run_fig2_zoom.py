"""Fine exact grid near (1/2, 1/2) for the enlargements of Figure 2
(best-of-three tennis, crucial points of both players).

p1 in [0.475, 0.525] (step 0.0005); p2 in [0.48, 0.60] (step 0.0005) for
the game level and in [0.48, 0.80] (step 0.001) for the set and match
levels.  Output: results/exact_zoom_fig2.csv
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from crucialsim import FORMATS
from crucialsim.exact import match_stats

OUT = Path(__file__).resolve().parent.parent / "results"
P1 = np.round(np.arange(0.475, 0.52501, 0.0005), 5)
P2 = {"game": np.round(np.arange(0.48, 0.60001, 0.0005), 5),
      "set": np.round(np.arange(0.48, 0.80001, 0.001), 5),
      "match": np.round(np.arange(0.48, 0.80001, 0.001), 5)}


def _row(task):
    level, p1 = task
    fmt = FORMATS["tennis_bo3"]
    out = []
    for p2 in P2[level]:
        s = match_stats(fmt, p1, p2, level, "both")
        out.append((level, p1, p2, s["p_win"], s["frac_points"]))
    return out


def main():
    tasks = [(lv, p1) for lv in P2 for p1 in P1]
    with ProcessPoolExecutor() as pool:
        rows = [r for c in pool.map(_row, tasks, chunksize=4) for r in c]
    df = pd.DataFrame(rows, columns=["level", "p1", "p2", "p_win",
                                     "frac_points"])
    df["paradox"] = (df.p_win > 0.5) & (df.frac_points < 0.5)
    df.to_csv(OUT / "exact_zoom_fig2.csv", index=False, float_format="%.7g")
    print(len(df), "rows;", df.groupby("level").paradox.sum().to_dict())


if __name__ == "__main__":
    main()
