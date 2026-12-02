"""The i.i.d. benchmark pi(f): probability of winning a match given the
share f of the points won in it.

Estimated from simulated i.i.d. matches.  Two details matter near f = 1/2:
  * matches in which both players win the same number of points (f = 1/2
    exactly) are kept apart: they form their own category ("tie"), instead
    of contaminating the bin [0.5, 0.5 + BIN);
  * the curve is symmetrised, pi(f) = 1 - pi(1 - f), as it must be by
    construction (A and B are exchangeable once f is given).
Between bin centres pi is interpolated linearly; exact ties use the tie
estimate.

This module is used by every analysis that needs the benchmark, so that
all of them use exactly the same curve.
"""

import numpy as np
import pandas as pd

BIN = 0.005
NBINS = int(round(1 / BIN))      # 200 bins on [0, 1)


def build_curve(f, win, best_of):
    """Curve from simulated matches (arrays f, win) of one format."""
    f = np.asarray(f, float)
    win = np.asarray(win, bool)
    tie = f == 0.5
    k = np.floor(f[~tie] / BIN).astype(int).clip(0, NBINS - 1)
    s = np.bincount(k, weights=win[~tie], minlength=NBINS)
    n = np.bincount(k, minlength=NBINS).astype(float)
    # symmetrise: bin k mirrors bin NBINS-1-k (wins of A in k are losses
    # of B in the mirror bin)
    km = NBINS - 1 - np.arange(NBINS)
    s_sym = s + (n[km] - s[km])
    n_sym = n + n[km]
    centre = (np.arange(NBINS) + 0.5) * BIN
    ok = n_sym >= 400
    curve = pd.DataFrame({"best_of": best_of, "f": centre[ok],
                          "p_win_given_f": s_sym[ok] / n_sym[ok],
                          "n_sim": n_sym[ok].astype(int)})
    tie_rate = win[tie].mean() if tie.any() else 0.5
    tie_row = pd.DataFrame({"best_of": [best_of], "f": [0.5],
                            "p_win_given_f": [0.5], "n_sim": [int(tie.sum())]})
    # by symmetry the tie probability is exactly 1/2; tie_rate is reported
    # only as a check
    tie_row["check_tie_rate"] = tie_rate
    return curve, tie_row


def lookup(curve, best_of, f):
    """pi(f) for an array of shares f (best_of 3 or 5)."""
    g = curve[(curve.best_of == best_of) & (curve.f != 0.5)].sort_values("f")
    f = np.asarray(f, float)
    out = np.interp(f, g.f.values, g.p_win_given_f.values)
    out[f == 0.5] = 0.5
    return out
