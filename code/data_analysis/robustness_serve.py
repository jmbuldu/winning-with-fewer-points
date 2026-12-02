"""Robustness of the empirical results to the serve.

The i.i.d. benchmark pi(f), the probability of winning a match given the
share of points won in it, ignores the serve.  Here it is replaced by
pi_s(f, g): the probability of winning given the share of points f AND the
serve dominance of the match, g = (serve points won by A / served by A) +
(serve points won by B / served by B), estimated from matches simulated
with the serve (crucialsim.serve) and players' serve probabilities spread
over the range observed in the ATP.

All the analyses that depend on the benchmark are repeated with pi_s:
excess of matches won with fewer points (overall, by format, by surface),
its trend, conversion and close-match balance of every player, the ex-ante
test of the pressure index and the regression of the balance on the three
channels.

Outputs: results/data/serve_curve.csv, serve_players.csv,
serve_robustness.json
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from crucialsim import FORMATS  # noqa: E402
from crucialsim.serve import simulate_serve  # noqa: E402
from stats_tools import logistic_regression, bh_fdr, pearson_ci  # noqa: E402

D = ROOT / "results" / "data"
FBIN, GBIN = 0.005, 0.05
N_SIM = {3: 6_000_000, 5: 3_000_000}
SEED = 777


def serve_curve():
    rng = np.random.default_rng(SEED)
    rows = []
    for bo, name in ((3, "tennis_bo3"), (5, "tennis_bo5")):
        chunks = []
        n = N_SIM[bo]
        for start in range(0, n, 1_000_000):
            m = min(1_000_000, n - start)
            sa = rng.uniform(0.48, 0.82, m)
            sb = rng.uniform(0.48, 0.82, m)
            r = simulate_serve(FORMATS[name], sa, sb, rng)
            f = r["pts_a"] / (r["pts_a"] + r["pts_b"])
            g = r["sv_won_a"] / r["sv_pts_a"] + r["sv_won_b"] / r["sv_pts_b"]
            keep = f != 0.5                      # exact ties kept apart
            f, g, win = f[keep], g[keep], r["a_wins"][keep]
            # symmetrise: every match is also counted from B's side
            f2 = np.concatenate([f, 1 - f]); g2 = np.concatenate([g, g])
            w2 = np.concatenate([win, ~win])
            chunks.append(pd.DataFrame({"fb": np.floor(f2 / FBIN).astype(int),
                                        "gb": np.floor(g2 / GBIN).astype(int),
                                        "win": w2}))
        df = pd.concat(chunks)
        c = df.groupby(["fb", "gb"]).win.agg(["sum", "size"]).reset_index()
        c["best_of"] = bo
        rows.append(c)
        print(f"serve curve bo{bo}: {n} matches", flush=True)
    c = pd.concat(rows, ignore_index=True)
    c["f"] = (c.fb + 0.5) * FBIN
    c["g"] = (c.gb + 0.5) * GBIN
    return c


def lookup(curve, bo, f, g):
    """pi_s(f, g) with shrinkage to the f-only curve in sparse cells."""
    cb = curve[curve.best_of == bo]
    cell = cb.set_index(["fb", "gb"])
    fonly = cb.groupby("fb")[["sum", "size"]].sum()
    fb = np.floor(f / FBIN).astype(int)
    gb = np.floor(g / GBIN).astype(int)
    out = np.empty(len(f))
    for k, (a, b) in enumerate(zip(fb, gb)):
        if f[k] == 0.5:
            out[k] = 0.5
            continue
        prior = fonly.loc[a, "sum"] / fonly.loc[a, "size"] if a in fonly.index else (1.0 if f[k] > 0.5 else 0.0)
        if (a, b) in cell.index:
            s, n = cell.loc[(a, b), ["sum", "size"]]
            out[k] = (s + 20 * prior) / (n + 20)
        else:
            out[k] = prior
    return out


def main():
    curve = serve_curve()
    curve.to_csv(D / "serve_curve.csv", index=False)
    r = pd.read_csv(D / "atp_player_matches.csv")
    r["g"] = r.sv_won / r.sv_pts + (r.rt_pts - r.rt_won) / r.rt_pts
    r["pi_s"] = np.nan
    for bo in (3, 5):
        m = r.best_of == bo
        r.loc[m, "pi_s"] = lookup(curve, bo, r.loc[m, "f"].values,
                                  r.loc[m, "g"].values)
    r[["match_key", "player_id", "pi_s", "g"]].to_csv(D / "serve_pi.csv",
                                                       index=False)
    T = {}

    # 1. excess of paradoxical matches
    w = r[(r.won == 1) & (r.f != 0.5)].copy()
    lo = w.f < 0.5
    # pi of the player with fewer points winning: for winners with f<0.5 it
    # is their pi_s; for winners with f>0.5 it is 1 - their pi_s.
    w["pi_low_s"] = np.where(lo, w.pi_s, 1 - w.pi_s)
    w["pi_low_iid"] = np.where(lo, w.exp_win_pts, 1 - w.exp_win_pts)
    for lab, s in [("all", w), ("bo3", w[w.best_of == 3]),
                   ("bo5", w[w.best_of == 5])] + \
            [(f"surface_{k}", g) for k, g in w.groupby("surface")]:
        o = (s.f < 0.5).sum()
        out = {"matches": int(len(s)), "observed": int(o)}
        for key in ("iid", "s"):
            e = s[f"pi_low_{key}"].sum()
            v = (s[f"pi_low_{key}"] * (1 - s[f"pi_low_{key}"])).sum()
            out[f"expected_{key}"] = e
            out[f"ratio_{key}"] = o / e
            out[f"z_{key}"] = (o - e) / np.sqrt(v)
        T[f"excess_{lab}"] = out
    # trend of the excess per decade (match-level logistic with offset-like
    # covariate)
    x = (w.season - 2008) / 10
    lp = np.log(w.pi_low_s.clip(1e-6, 1 - 1e-6) / (1 - w.pi_low_s.clip(1e-6, 1 - 1e-6)))
    res, _ = logistic_regression(np.column_stack([x, lp]),
                                 (w.f < 0.5).astype(int).values,
                                 ["decade", "logit_pi_s"])
    T["trend_given_pi_s"] = res["decade"]

    # 2. players: conversion and close-match balance with pi_s
    b = pd.read_csv(D / "beyond_players.csv")
    rows = []
    for (pid, name), f in r.groupby(["player_id", "player"]):
        if len(f) < 200:
            continue
        hi, lo_ = f[f.f > 0.5], f[f.f < 0.5]
        l_obs, w_obs = int((hi.won == 0).sum()), int(lo_.won.sum())
        l_e, w_e = (1 - hi.pi_s).sum(), lo_.pi_s.sum()
        var = (hi.pi_s * (1 - hi.pi_s)).sum() + (lo_.pi_s * (1 - lo_.pi_s)).sum()
        net = (w_obs - l_obs) - (w_e - l_e)
        rows.append({"player_id": pid, "player": name, "matches": len(f),
                     "conversion_s": (f.won - f.pi_s).mean(),
                     "net_s": net, "z_s": net / np.sqrt(var),
                     "lost_exp_s": l_e, "won_exp_s": w_e,
                     "serve_rate": f.sv_won.sum() / f.sv_pts.sum()})
    ps = pd.DataFrame(rows)
    ps["q_s"] = bh_fdr(2 * stats.norm.sf(ps.z_s.abs()))
    ps = ps.merge(b[["player_id", "net", "z", "q", "pressure", "tb_over",
                     "margin_asym", "conversion"]], on="player_id")
    ps.to_csv(D / "serve_players.csv", index=False, float_format="%.6g")
    T["players"] = {
        "corr_net_iid_vs_serve": dict(zip(["r", "lo", "hi", "p", "n"],
                                          pearson_ci(ps.net, ps.net_s))),
        "corr_conversion_iid_vs_serve": dict(zip(
            ["r", "lo", "hi", "p", "n"], pearson_ci(ps.conversion, ps.conversion_s))),
        "significant_q05_serve": int((ps.q_s < 0.05).sum()),
        "significant_q05_iid": int((ps.q < 0.05).sum()),
        "corr_shift_with_serve_rate": dict(zip(
            ["r", "lo", "hi", "p", "n"],
            pearson_ci(ps.serve_rate, ps.net_s / ps.matches - ps.net / ps.matches))),
    }
    for name in ("Fabio Fognini", "Roger Federer", "John Isner",
                 "Pete Sampras", "Rafael Nadal", "Novak Djokovic",
                 "Ivo Karlovic", "Goran Ivanisevic"):
        q = ps[ps.player == name]
        if len(q):
            q = q.iloc[0]
            T["players"][name] = {"net_iid": q.net, "z_iid": q.z,
                                  "net_serve": q.net_s, "z_serve": q.z_s,
                                  "q_serve": q.q_s, "rank_serve": int(
                                      ps.net_s.rank(ascending=False)[q.name]),
                                  "lost_exp_s": q.lost_exp_s,
                                  "won_exp_s": q.won_exp_s}
    T["top10_serve"] = ps.sort_values("net_s", ascending=False).player.head(10).tolist()
    T["bottom10_serve"] = ps.sort_values("net_s").player.head(10).tolist()
    # regression of the serve-based balance on the three channels
    x = ps.assign(net_per100=100 * ps.net_s / ps.matches)[
        ["pressure", "tb_over", "margin_asym", "net_per100"]].dropna()
    Z = (x - x.mean()) / x.std()
    X = np.column_stack([np.ones(len(Z)), Z[["pressure", "tb_over", "margin_asym"]].values])
    beta, *_ = np.linalg.lstsq(X, Z.net_per100.values, rcond=None)
    res_ = Z.net_per100.values - X @ beta
    s2 = res_ @ res_ / (len(Z) - 4)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    T["regression_serve"] = {n: {"beta": beta[i], "se": se[i]}
                             for i, n in enumerate(["intercept", "pressure",
                                                    "tb_over", "margin_asym"])}
    T["regression_serve"]["r2"] = 1 - res_ @ res_ / (Z.net_per100.values ** 2).sum()

    # 3. ex-ante test with pi_s
    ante = json.loads((D / "stats_tests.json").read_text())["ex_ante_pressure_test"]
    T["ex_ante_iid"] = ante["all"]["dpress_pp"]
    # recompute with pi_s using the same construction as rankings_stats
    from rankings_stats import ex_ante_test  # noqa: E402
    r2 = r.copy()
    r2["exp_win_pts"] = r2.pi_s
    T["ex_ante_serve"] = ex_ante_test(r2)["all"]["dpress_pp"]

    (D / "serve_robustness.json").write_text(json.dumps(T, indent=1,
                                                        default=float))
    print(json.dumps(T, indent=1, default=float))


if __name__ == "__main__":
    main()
