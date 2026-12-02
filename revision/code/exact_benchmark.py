"""Exact i.i.d. benchmark (Reviewer 1, comment 2).

Under independent points with a constant probability p, all the point
sequences of a match in which A wins i points and B wins j points have the
same probability p^i q^j.  The probability that A wins the match given
(i, j) is therefore

    pi_exact(i, j) = W(i, j) / (W(i, j) + L(i, j)),

where W and L count the complete sequences won and lost by A, and it does
not depend on p.  It replaces the simulated curve pi(f), which assumed p
uniform in [0.3, 0.7] and bins of width 0.005 in f.

W and L are built with bivariate generating functions (game -> set ->
match), stored as 2D arrays indexed by (points of A, points of B).  The
counts are astronomically large, so each table is computed with the
weights p^i q^j for a grid of tilts p (the ratio does not depend on p) and
every cell is read from the tilt closest to its share i/(i+j), where the
weights of the relevant cells are largest and the FFT convolutions keep
full relative precision.  Cells whose total weight is below 1e-13 at their
tilt (absurdly long matches) are flagged and left to the simulated curve.

Format: sets to six games with a 7 point tie-break at 6-6 in every set,
as in the simulated benchmark of the manuscript.

Output: ../results/exact_pi.csv (match_key, player_id, pi_exact, ok)
        ../results/exact_tables.npz (pi tables for best of 3 and 5)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "results"
N = {3: 400, 5: 640}               # table size (points of each player)
K_DEUCE = 60                       # deuce cycles kept in a game / tie-break
TILTS = np.round(np.arange(0.25, 0.7501, 0.0125), 4)
MIN_W = 1e-13


def conv(a, b, n):
    c = fftconvolve(a, b)[:n, :n]
    c[c < 0] = 0.0                 # FFT round-off
    return c


def race(target, p, n):
    """GF of a race to `target` points, win by two (game: 4, tie-break: 7).
    Returns arrays (A wins, B wins) with weights count * p^i q^j."""
    from math import comb
    q = 1 - p
    size = target + K_DEUCE + 3
    wa, wb = np.zeros((size, size)), np.zeros((size, size))
    for j in range(target - 1):                    # target - (0..target-2)
        c = comb(target - 1 + j, j)
        wa[target, j] = c * p ** target * q ** j
        wb[j, target] = c * q ** target * p ** j
    d = target - 1
    cd = comb(2 * d, d)                            # paths to deuce
    for k in range(K_DEUCE):
        c = cd * 2 ** k
        i, j = d + 2 + k, d + k
        wa[i, j] = c * p ** i * q ** j
        wb[j, i] = c * q ** i * p ** j
    return wa[:n, :n], wb[:n, :n]


def set_gf(p, n):
    ga, gb = race(4, p, n)
    ta, tb = race(7, p, n)
    start = np.zeros((n, n)); start[0, 0] = 1.0
    S = {(0, 0): start}
    win, lose = np.zeros((n, n)), np.zeros((n, n))
    for tot in range(0, 13):
        for a in range(0, 7):
            b = tot - a
            if b < 0 or b > 6 or (a, b) not in S:
                continue
            x = S.pop((a, b))
            if (a, b) == (6, 6):
                win += conv(x, ta, n); lose += conv(x, tb, n)
                continue
            for (na, nb, g) in ((a + 1, b, ga), (a, b + 1, gb)):
                y = conv(x, g, n)
                if (na >= 6 and na - nb >= 2) or na == 7:
                    win += y
                elif (nb >= 6 and nb - na >= 2) or nb == 7:
                    lose += y
                else:
                    S[(na, nb)] = S.get((na, nb), 0) + y
    return win, lose


def match_gf(p, best_of):
    n = N[best_of]
    sa, sb = set_gf(p, n)
    if best_of == 3:          # AA, ABA, BAA
        a2 = conv(sa, sa, n)
        W = a2 + 2 * conv(a2, sb, n)
        b2 = conv(sb, sb, n)
        L = b2 + 2 * conv(b2, sa, n)
    else:                     # three set wins with 0, 1 or 2 losses before
        a3 = conv(conv(sa, sa, n), sa, n)
        b1, b2 = sb, conv(sb, sb, n)
        W = a3 + 3 * conv(a3, b1, n) + 6 * conv(a3, b2, n)
        b3 = conv(b2, sb, n)
        a1, a2 = sa, conv(sa, sa, n)
        L = b3 + 3 * conv(b3, a1, n) + 6 * conv(b3, a2, n)
    return W, L


def tables(best_of):
    n = N[best_of]
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(i + j > 0, i / (i + j), 0.5)
    pick = np.abs(share[..., None] - TILTS).argmin(-1)
    pi = np.full((n, n), np.nan); wt = np.zeros((n, n))
    for k, p in enumerate(TILTS):
        W, L = match_gf(p, best_of)
        m = pick == k
        tot = W + L
        with np.errstate(invalid="ignore", divide="ignore"):
            pi[m] = (W / tot)[m]
        wt[m] = tot[m]
        print(f"  best of {best_of}, tilt {p:.4f} done", flush=True)
    ok = wt > MIN_W
    return pi, ok


def main():
    OUT.mkdir(exist_ok=True)
    T = {}
    for bo in (3, 5):
        pi, ok = tables(bo)
        # symmetry check: pi(i, j) = 1 - pi(j, i)
        both = ok & ok.T
        err = np.nanmax(np.abs(pi + pi.T - 1)[both])
        print(f"best of {bo}: symmetry error {err:.2e}, valid cells {ok.sum()}")
        T[f"pi{bo}"], T[f"ok{bo}"] = pi, ok
    np.savez_compressed(OUT / "exact_tables.npz", **T)
    r = pd.read_csv(ROOT / "results" / "data" / "atp_player_matches.csv",
                    usecols=["match_key", "player_id", "best_of", "pts", "pts_won"])
    a = r.pts_won.astype(int).values; b = (r.pts - r.pts_won).astype(int).values
    pi = np.full(len(r), np.nan); ok = np.zeros(len(r), bool)
    for bo in (3, 5):
        m = (r.best_of == bo).values & (a < N[bo]) & (b < N[bo])
        pi[m] = T[f"pi{bo}"][a[m], b[m]]
        ok[m] = T[f"ok{bo}"][a[m], b[m]] & np.isfinite(pi[m])
    pi[(a == b)] = 0.5
    r["pi_exact"], r["ok"] = pi, ok | (a == b)
    r[["match_key", "player_id", "pi_exact", "ok"]].to_csv(
        OUT / "exact_pi.csv", index=False, float_format="%.8g")
    print("player-matches without a valid exact value:", int((~r.ok).sum()))


if __name__ == "__main__":
    main()
