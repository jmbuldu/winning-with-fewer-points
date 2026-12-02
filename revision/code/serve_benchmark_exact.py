"""Serve benchmark anchored on the exact i.i.d. benchmark.

The exact count of sequences (exact_benchmark.py) cannot be extended to the
serve: conditioning on the points won and lost by each player on serve
needs four dimensional tables.  Instead the serve enters as a correction in
log-odds to the exact i.i.d. probability,

    logit pi_xs = logit pi_exact(i, j) + delta(f, g),

where g is the serve dominance of the match (share of service points won by
A plus that of B), and delta is estimated from matches simulated with the
serve, in bins of f (width 0.005), g (width 0.05) and match length (25 points), so that the expected
number of wins equals the simulated one in every bin.  The exact part keeps
the dependence on the length of the match that the binned curves of the
manuscript ignored.

Calibration is checked on an independent set of simulated serve matches,
by bins of f and of match length.

Output: ../results/serve_exact_pi.csv, ../results/serve_exact_check.csv
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import optimize

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(ROOT / "code"))
from crucialsim import FORMATS  # noqa: E402
from crucialsim.serve import simulate_serve  # noqa: E402

FB, GB, NB = 0.005, 0.05, 25
N_FIT = {3: 6_000_000, 5: 3_000_000}
N_CHECK = {3: 2_000_000, 5: 1_000_000}
T = np.load(OUT / "exact_tables.npz")


def logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def sims(bo, n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for s in range(0, n, 1_000_000):
        m = min(1_000_000, n - s)
        sa, sb = rng.uniform(0.48, 0.82, m), rng.uniform(0.48, 0.82, m)
        r = simulate_serve(FORMATS[f"tennis_bo{bo}"], sa, sb, rng)
        a, b = r["pts_a"].astype(int), r["pts_b"].astype(int)
        nmax = T[f"pi{bo}"].shape[0]
        ok = (a < nmax) & (b < nmax) & (a != b)
        a, b = a[ok], b[ok]
        pi = T[f"pi{bo}"][a, b]
        good = T[f"ok{bo}"][a, b] & np.isfinite(pi)
        g = (r["sv_won_a"] / r["sv_pts_a"] + r["sv_won_b"] / r["sv_pts_b"])[ok]
        d = pd.DataFrame({"a": a, "b": b, "g": g, "pi": pi,
                          "win": r["a_wins"][ok]})[good]
        # count each match from both sides (symmetry)
        e = d.rename(columns={"a": "b", "b": "a"}).copy()
        e["pi"] = 1 - d.pi.values; e["win"] = ~d.win.values
        out += [d, e]
    d = pd.concat(out, ignore_index=True)
    d["f"] = d.a / (d.a + d.b)
    return d


def fit_delta(d, keys=("fb", "gb", "nb")):
    d = d.assign(fb=np.floor(d.f / FB).astype(int), gb=np.floor(d.g / GB).astype(int),
                 nb=((d.a + d.b) // NB).astype(int))
    rows = []
    for key, q in d.groupby(list(keys)):
        if len(q) < 200 or q.win.all() or (~q.win).all():
            continue
        lp, w = logit(q.pi.values), q.win.sum()
        h = lambda x: (1 / (1 + np.exp(-(lp + x)))).sum() - w
        try:
            x = optimize.brentq(h, -8, 8)
        except ValueError:
            continue
        rows.append((*key, x, len(q)))
    return pd.DataFrame(rows, columns=list(keys) + ["delta", "n"])


def apply_delta(delta, f, g, pi, n):
    """delta3: cells (f, g, length); delta2: cells (f, g), used where the
    three-way cell has fewer than 200 simulated matches; then the g bin."""
    d3, d2 = delta
    fb, gb = np.floor(f / FB).astype(int), np.floor(g / GB).astype(int)
    nb = (np.asarray(n) // NB).astype(int)
    t3 = d3.set_index(["fb", "gb", "nb"]).delta.to_dict()
    t2 = d2.set_index(["fb", "gb"]).delta.to_dict()
    gmean = d2.groupby("gb").apply(lambda q: np.average(q.delta, weights=q.n)).to_dict()
    x = np.array([t3.get((a, b, c), t2.get((a, b), gmean.get(b, 0.0)))
                  for a, b, c in zip(fb, gb, nb)])
    return 1 / (1 + np.exp(-(logit(pi) + x)))


def main():
    rows, checks, deltas = [], [], {}
    for bo in (3, 5):
        fit = sims(bo, N_FIT[bo], 100 + bo)
        delta = (fit_delta(fit), fit_delta(fit, ("fb", "gb")))
        rows.append(delta[0].assign(best_of=bo))
        deltas[bo] = delta
        chk = sims(bo, N_CHECK[bo], 200 + bo)
        chk["pi_xs"] = apply_delta(delta, chk.f.values, chk.g.values, chk.pi.values,
                                   (chk.a + chk.b).values)
        chk = chk[chk.f < 0.5]
        chk["fbin"] = pd.cut(chk.f, [0.40, 0.46, 0.48, 0.49, 0.495, 0.4999])
        chk["nq"] = pd.qcut(chk.a + chk.b, 4, labels=False)
        c = chk.groupby(["fbin", "nq"], observed=True).agg(
            n=("win", "size"), obs=("win", "mean"), pi_xs=("pi_xs", "mean"),
            pi_exact_iid=("pi", "mean")).reset_index()
        c["best_of"] = bo
        checks.append(c)
        tot = chk[chk.f > 0.40]
        print(f"bo{bo}: wins with f<0.5 observed {tot.win.sum()}, "
              f"expected {tot.pi_xs.sum():.1f} (serve-exact), "
              f"{tot.pi.sum():.1f} (exact iid)", flush=True)
    pd.concat(rows).to_csv(OUT / "serve_delta.csv", index=False)
    pd.concat(checks).to_csv(OUT / "serve_exact_check.csv", index=False, float_format="%.5g")
    # real matches
    r = pd.read_csv(ROOT / "results" / "data" / "atp_player_matches.csv")
    ex = pd.read_csv(OUT / "exact_pi.csv")
    r = r.merge(ex, on=["match_key", "player_id"])
    r["g"] = r.sv_won / r.sv_pts + (r.rt_pts - r.rt_won) / r.rt_pts
    r["pi_xs"] = np.nan
    for bo in (3, 5):
        m = (r.best_of == bo).values & r.ok.values & (r.f != 0.5).values
        r.loc[m, "pi_xs"] = apply_delta(deltas[bo], r.f.values[m], r.g.values[m],
                                        r.pi_exact.values[m], r.pts.values[m])
    r.loc[r.f == 0.5, "pi_xs"] = 0.5
    r[["match_key", "player_id", "pi_xs"]].to_csv(OUT / "serve_exact_pi.csv", index=False,
                                                  float_format="%.8g")


if __name__ == "__main__":
    main()
