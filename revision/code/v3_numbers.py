"""Every number of manuscript v3 that depends on the benchmark, recomputed
with the main benchmark (serve correction anchored on the exact i.i.d.
benchmark, pi_xs).  Run after exact_benchmark.py, serve_benchmark_exact.py
and revision_analyses.py.

Outputs (../results/): v3_numbers.json, v3_players.csv, v3_table1.json,
v3_fig_*.csv (data of the new figures)
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
REV = Path(__file__).resolve().parents[1]
OUT = REV / "results"
D = ROOT / "results" / "data"
sys.path.insert(0, str(ROOT / "code" / "data_analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats_tools import pearson_ci, bh_fdr  # noqa: E402
from revision_analyses import (logit, logistic, dyadic_var, add_parts, pressure_from,  # noqa: E402
                               PCOLS, clean)

N = {}
ci = lambda a, b: dict(zip(["r", "lo", "hi", "p", "n"], pearson_ci(a, b)))


def load():
    r = pd.read_csv(D / "atp_player_matches.csv")
    xs = pd.read_csv(OUT / "serve_exact_pi.csv")
    sv = pd.read_csv(D / "serve_pi.csv")[["match_key", "player_id", "pi_s"]]
    ex = pd.read_csv(OUT / "exact_pi.csv")
    r = r.merge(xs, on=["match_key", "player_id"], how="left").merge(
        sv, on=["match_key", "player_id"]).merge(ex, on=["match_key", "player_id"])
    r["pi"] = r.pi_xs.fillna(r.pi_s)
    r["pi_x"] = np.where(r.ok, r.pi_exact, r.exp_win_pts)
    return r


def by_group(r):
    w = r[(r.won == 1) & (r.f != 0.5)].copy()
    w["par"] = (w.f < 0.5).astype(int)
    w["low"] = np.where(w.f < 0.5, w.pi, 1 - w.pi)
    lev = {"G": "Grand Slam", "M": "Masters 1000", "A": "Other main tour"}
    out = []
    for col, vals in (("surface", ["Hard", "Clay", "Grass", "Carpet"]),
                      ("tourney_level", ["G", "M", "A"]), ("best_of", [3, 5])):
        for v in vals:
            g = w[w[col] == v]
            o, e = g.par.sum(), g.low.sum()
            sd = np.sqrt(dyadic_var(g.par - g.low - (g.par - g.low).mean(),
                                    g.player_id.values, g.opponent_id.values))
            out.append({"group": col, "value": lev.get(v, v), "matches": len(g),
                        "observed": int(o), "expected": e, "ratio": o / e,
                        "lo": (o - 1.96 * sd) / e, "hi": (o + 1.96 * sd) / e,
                        "z": (o - e) / sd})
    return pd.DataFrame(out)


def history(r):
    w = r[(r.won == 1) & (r.f != 0.5)].copy()
    w["par"] = (w.f < 0.5).astype(int)
    w["low"] = np.where(w.f < 0.5, w.pi, 1 - w.pi)
    w["lowx"] = np.where(w.f < 0.5, w.pi_x, 1 - w.pi_x)
    s = w.groupby("season").agg(n=("par", "size"), obs=("par", "sum"), exp=("low", "sum"),
                                expx=("lowx", "sum"))
    s["pvar"] = w.groupby("season").low.apply(lambda e: (e * (1 - e)).sum())
    s["close"] = w.assign(c=(w.f - 0.5).abs() < 0.01).groupby("season").c.mean()
    s.reset_index().to_csv(OUT / "v3_fig_history.csv", index=False, float_format="%.6g")
    # curvature of the observed rate controlled for the benchmark
    x = (w.season - 2008) / 10
    res = logistic(np.column_stack([x, x ** 2, logit(w.low.values)]), w.par.values,
                   ["decade", "decade2", "logit_benchmark"],
                   clusters=[w.player_id.values, w.opponent_id.values])
    return {"quadratic_given_benchmark": res}


def winprob_curve(r):
    rows = []
    for bo in (3, 5):
        g = r[(r.best_of == bo) & (r.f != 0.5)]
        b = np.floor(g.f / 0.01) * 0.01 + 0.005
        t = g.assign(b=b).groupby("b").agg(n=("won", "size"), obs=("won", "mean"),
                                         exp=("pi", "mean"), expx=("pi_x", "mean"))
        t["best_of"] = bo
        rows.append(t.reset_index())
    pd.concat(rows).to_csv(OUT / "v3_fig_winprob.csv", index=False, float_format="%.6g")


def players(r):
    rv = pd.read_csv(OUT / "players_revision.csv")
    bp = pd.read_csv(D / "beyond_players.csv")[[
        "player_id", "points_won", "points", "p", "wins", "win_rate", "z_points",
        "career_paradox", "set_win", "close_sets", "close_set_win", "margin_won",
        "margin_lost", "heavy_losses", "margin_asym", "tb_over", "tb_played"]]
    rows = []
    for pid, g in r.groupby("player_id"):
        if len(g) < 200:
            continue
        hi, lo = g[g.f > 0.5], g[g.f < 0.5]
        rows.append({"player_id": pid, "conversion": (g.won - g.pi).mean(),
                     "exp_win_rate": g.pi.mean(),
                     "n_more": len(hi), "lost_more": int((hi.won == 0).sum()),
                     "lost_more_exp": (1 - hi.pi).sum(),
                     "n_fewer": len(lo), "won_fewer": int(lo.won.sum()),
                     "won_fewer_exp": lo.pi.sum()})
    P = pd.DataFrame(rows).merge(rv, on="player_id").merge(bp, on="player_id")
    P["net100"] = 100 * P.net_xs / P.matches
    # pressure index in odd and even seasons, conversion in odd and even seasons
    q = add_parts(r[r.player_id.isin(P.player_id)].copy())
    for par, m in (("odd", q.season % 2 == 1), ("even", q.season % 2 == 0)):
        s = q[m].groupby("player_id")[PCOLS].sum()
        P = P.merge(pd.DataFrame({f"press_{par}": pressure_from(s.values)}, index=s.index),
                    left_on="player_id", right_index=True, how="left")
        c = q[m].groupby("player_id").apply(lambda h: (h.won - h.pi).mean())
        P = P.merge(c.rename(f"conv_{par}"), left_on="player_id", right_index=True, how="left")
    P.to_csv(OUT / "v3_players.csv", index=False, float_format="%.6g")
    return P


def player_stats(P):
    o = {}
    o["corr_win_rate_p"] = ci(P.win_rate, P.p)
    o["corr_conversion_p"] = ci(P.conversion, P.p)
    o["corr_conversion_pressure"] = ci(P.conversion, P.pressure)
    o["corr_conversion_tb_over"] = ci(P.conversion, P.tb_over.fillna(0))
    o["corr_pressure_tb_over"] = ci(P.pressure, P.tb_over.fillna(0))
    o["corr_net100_margin_asym"] = ci(P.net100, P.margin_asym)
    o["corr_net100_pressure"] = ci(P.net100, P.pressure)
    o["corr_net100_close_set_win"] = ci(P.net100, P.close_set_win)
    h = P[(P.n_odd >= 60) & (P.n_even >= 60)]
    o["corr_press_odd_conv_even"] = ci(h.press_odd, h.conv_even)
    o["corr_conv_odd_even"] = ci(h.conv_odd, h.conv_even)
    o["corr_press_odd_even"] = ci(h.press_odd, h.press_even)
    h5 = h[h.matches >= 500]
    o["corr_press_odd_even_500"] = ci(h5.press_odd, h5.press_even)
    o["sd_net100"] = P.net100.std()
    o["noise_sd_net100"] = np.sqrt(((100 * P.sd_pb_xs / P.matches) ** 2).mean())
    o["true_sd_net100"] = np.sqrt(max(o["sd_net100"] ** 2 - o["noise_sd_net100"] ** 2, 0))
    o["career_paradox_players"] = int(P.career_paradox.sum())
    # three channels: standardised regression (descriptive)
    x = P[["pressure", "tb_over", "margin_asym", "net100"]].dropna()
    Z = (x - x.mean()) / x.std()
    X = np.column_stack([np.ones(len(Z)), Z[["pressure", "tb_over", "margin_asym"]].values])
    beta, *_ = np.linalg.lstsq(X, Z.net100.values, rcond=None)
    res = Z.net100.values - X @ beta
    o["three_channels"] = {"beta_pressure": beta[1], "beta_tb": beta[2], "beta_asym": beta[3],
                           "r2": 1 - res @ res / ((Z.net100 - Z.net100.mean()) ** 2).sum()}
    for name in ("Roger Federer", "Fabio Fognini", "Pete Sampras", "Andre Agassi",
                 "Andy Murray", "Rafael Nadal", "Novak Djokovic", "John Isner"):
        q = P[P.player == name].iloc[0]
        o[name] = {c: q[c] for c in ["matches", "p", "win_rate", "exp_win_rate", "conversion",
                                     "n_more", "lost_more", "lost_more_exp", "n_fewer",
                                     "won_fewer", "won_fewer_exp", "net_xs", "z_xs", "zb_xs",
                                     "qb_xs", "net100", "net100_xs_shrunk", "rank_shrunk",
                                     "net100_odd", "net100_even", "pressure",
                                     "pressure_pp_shrunk", "close_set_win", "set_win",
                                     "margin_won", "margin_lost", "heavy_losses"]}
    U = pd.read_csv(OUT / "atp_under_pressure.csv")[["player_id", "atp_rating_resid", "atp_under_pressure"]]
    U = U.merge(P[["player_id", "conversion", "net100", "pressure", "p"]], on="player_id")
    o["atp_rating_p"] = ci(U.atp_under_pressure, U.p)
    for c in ("conversion", "net100", "pressure"):
        o[f"atp_rating_resid_{c}"] = ci(U.atp_rating_resid, U[c])
    o["rank_total_shrunk_federer"] = int(P.net_xs_shrunk.rank().loc[P.player == "Roger Federer"].iloc[0])
    o["rank_total_shrunk_fognini"] = int(P.net_xs_shrunk.rank(ascending=False).loc[P.player == "Fabio Fognini"].iloc[0])
    return o


def table1(P):
    names = json.loads((ROOT / "manuscript" / "display_names.json").read_text())
    pick = pd.concat([P.nlargest(10, "net_xs_shrunk"), P.nsmallest(10, "net_xs_shrunk")])
    rows = []
    for _, q in pick.iterrows():
        star = "*" if q.qb_xs < 0.05 else ""
        rows.append([names.get(q.player, q.player), f"{q.matches:,}", f"{100 * q.p:.1f}",
                     f"{100 * q.win_rate:.1f} ({100 * q.exp_win_rate:.1f})",
                     f"{q.won_fewer} ({q.won_fewer_exp:.1f})",
                     f"{q.lost_more} ({q.lost_more_exp:.1f})",
                     f"{q.net_xs:+.1f}{star} ({q.zb_xs:+.1f})".replace("-", "−"),
                     f"{q.net_xs_shrunk:+.1f}".replace("-", "−"),
                     f"{100 * q.close_set_win:.1f}",
                     f"{q.margin_asym:+.2f}".replace("-", "−"),
                     f"{q.pressure_pp_shrunk:+.1f}".replace("-", "−")])
    (OUT / "v3_table1.json").write_text(json.dumps({"top": rows[:10], "bottom": rows[10:]},
                                                   ensure_ascii=False, indent=1))


def main():
    r = load()
    N["fallback_player_matches"] = int(r.pi_xs.isna().sum())
    g = by_group(r)
    g.to_csv(OUT / "v3_by_group.csv", index=False, float_format="%.5g")
    N["by_group"] = g.to_dict("records")
    N["history"] = history(r)
    winprob_curve(r)
    P = players(r)
    N["players"] = player_stats(P)
    table1(P)
    (OUT / "v3_numbers.json").write_text(json.dumps(clean(N), indent=1, default=str))
    print(json.dumps(clean(N), indent=1, default=str)[:12000])


if __name__ == "__main__":
    main()
