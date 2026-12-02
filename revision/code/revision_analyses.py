"""New analyses requested by the reviewers (JPAS, first round, Dec 2026).

Run after exact_benchmark.py.  Reads the processed data of the manuscript
(results/data/) and the raw ATP files (data/atp/), writes
../results/revision_results.json and a few tables.

R1.2 / R2.4  exact benchmark, serve benchmark as the main one
R2.4        inference robust to the dependence between matches of the same
            player (dyadic cluster-robust variance, Fafchamps & Gubert 2007;
            season-block bootstrap within players)
R2.4        equivalence test of the "constant excess"
R2.4 / R1.4 effect size of the pressure index per SD, predictive metrics
            with seasons held out (AUC, log loss, Brier)
R2.4        empirical Bayes shrinkage of player measures, persistence of
            extreme players out of sample (odd vs even seasons)
R2.5        multivariable model with surface, level, round, format,
            ranking difference and season; data checks; excluded matches
R2.6        comparison with the ATP Under Pressure rating
R2 minor    Federer match counts
"""
from pathlib import Path
import hashlib
import json
import re
import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[2]
REV = Path(__file__).resolve().parents[1]
OUT = REV / "results"
D = ROOT / "results" / "data"
ATP = ROOT / "data" / "atp"
sys.path.insert(0, str(ROOT / "code" / "data_analysis"))
from stats_tools import bh_fdr, pearson_ci  # noqa: E402

RNG = np.random.default_rng(20261201)
MIN = 200
RES = {}


# ---------------------------------------------------------------- helpers
def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def logistic(X, y, names, clusters=None):
    """Logistic regression (intercept added).  Standard errors: model based
    and, if `clusters` (list of two id arrays, the two players of each
    match) is given, dyadic cluster-robust (each match belongs to the
    clusters of both its players)."""
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    y = np.asarray(y, float)
    f = lambda b: np.sum(np.logaddexp(0, X @ b) - y * (X @ b))
    g = lambda b: X.T @ (1 / (1 + np.exp(-(X @ b))) - y)
    b = optimize.minimize(f, np.zeros(X.shape[1]), jac=g, method="BFGS",
                          options={"gtol": 1e-9, "maxiter": 5000}).x
    mu = 1 / (1 + np.exp(-(X @ b)))
    Hinv = np.linalg.inv(X.T @ (X * (mu * (1 - mu))[:, None]))
    out = {"n": int(len(y)), "loglik": float(-f(b))}
    se = np.sqrt(np.diag(Hinv))
    if clusters is not None:
        s = X * (y - mu)[:, None]
        meat = -(s.T @ s)                          # remove double counting
        for ids in clusters:
            G = pd.DataFrame(s).groupby(np.asarray(ids)).sum().values
            meat += G.T @ G
        V = Hinv @ meat @ Hinv
        se_r = np.sqrt(np.diag(V))
    for k, n in enumerate(["intercept"] + list(names)):
        d = {"coef": b[k], "se": se[k], "z": b[k] / se[k],
             "p": 2 * stats.norm.sf(abs(b[k] / se[k]))}
        if clusters is not None:
            d.update({"se_robust": se_r[k], "z_robust": b[k] / se_r[k],
                      "p_robust": 2 * stats.norm.sf(abs(b[k] / se_r[k]))})
        out[n] = d
    out["_beta"] = b
    return out


def dyadic_var(e, a, b):
    """Variance of sum(e) allowing for correlation between matches that
    share a player (a, b: ids of the two players of each match)."""
    e = np.asarray(e, float)
    v = -np.sum(e ** 2)
    for ids in (a, b):
        v += (pd.Series(e).groupby(np.asarray(ids)).sum() ** 2).sum()
    # matches in which a player appears as `a` and others as `b` are linked
    # too: add the cross terms
    sa = pd.Series(e).groupby(np.asarray(a)).sum()
    sb = pd.Series(e).groupby(np.asarray(b)).sum()
    common = sa.index.intersection(sb.index)
    v += 2 * (sa[common] * sb[common]).sum()
    return v


def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    r = stats.rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------- data
def load():
    r = pd.read_csv(D / "atp_player_matches.csv")
    ex = pd.read_csv(OUT / "exact_pi.csv")
    sv = pd.read_csv(D / "serve_pi.csv")
    r = r.merge(ex, on=["match_key", "player_id"]).merge(
        sv[["match_key", "player_id", "pi_s", "g"]], on=["match_key", "player_id"])
    RES["exact_fallback_player_matches"] = int((~r.ok).sum())
    r["pi_x"] = np.where(r.ok, r.pi_exact, r.exp_win_pts)   # exact benchmark
    r["pi_sim"] = r.exp_win_pts                             # manuscript
    xs = pd.read_csv(OUT / "serve_exact_pi.csv")             # main benchmark
    r = r.merge(xs, on=["match_key", "player_id"], how="left")
    RES["serve_exact_fallback_player_matches"] = int(r.pi_xs.isna().sum())
    r["pi_xs"] = r.pi_xs.fillna(r.pi_s)
    raw = []
    for y in range(1991, 2026):
        m = pd.read_csv(ATP / f"atp_matches_{y}.csv", low_memory=False,
                        usecols=["tourney_id", "match_num", "round", "score"])
        m["match_key"] = m.tourney_id.astype(str) + "_" + m.match_num.astype(str)
        raw.append(m[["match_key", "round", "score"]])
    raw = pd.concat(raw).drop_duplicates("match_key")
    r = r.merge(raw, on="match_key", how="left")
    return r


def winner_view(r):
    w = r[(r.won == 1) & (r.f != 0.5)].copy()
    w["paradox"] = (w.f < 0.5).astype(int)
    for k in ("x", "sim", "s", "xs"):
        p = w[f"pi_{k}"]
        w[f"low_{k}"] = np.where(w.f < 0.5, p, 1 - p)
    return w


# ---------------------------------------------------------------- R1.2, R2.4
def excess(w):
    out = {}
    for name, sel in (("all", slice(None)), ("bo3", w.best_of == 3),
                      ("bo5", w.best_of == 5)):
        g = w[sel]
        d = {"matches": len(g), "observed": int(g.paradox.sum())}
        for k, lab in (("sim", "iid_simulated"), ("x", "iid_exact"), ("s", "serve_simulated"),
                       ("xs", "serve_exact")):
            e = g[f"low_{k}"].values
            o, ex_ = g.paradox.values, e.sum()
            pb = np.sqrt((e * (1 - e)).sum())
            dy = np.sqrt(dyadic_var(o - e - (o - e).mean() + (o.sum() - ex_) / len(o) * 0,
                                    g.player_id.values, g.opponent_id.values))
            tvar = (pd.Series(o - e).groupby(g.match_key.str.split("_").str[0].values)
                    .sum() ** 2).sum()
            d[lab] = {"expected": ex_, "ratio": o.sum() / ex_,
                      "excess_pct": 100 * (o.sum() / ex_ - 1),
                      "z_poisson_binomial": (o.sum() - ex_) / pb,
                      "z_dyadic": (o.sum() - ex_) / dy,
                      "z_tournament_cluster": (o.sum() - ex_) / np.sqrt(tvar),
                      "ratio_ci95_dyadic": [(o.sum() - 1.96 * dy) / ex_,
                                            (o.sum() + 1.96 * dy) / ex_]}
        out[name] = d
    return out


# ---------------------------------------------------------------- R2.4 trend
def trend(w):
    out = {}
    for k in ("x", "s", "xs"):
        s = w.groupby("season").agg(obs=("paradox", "sum"), exp=(f"low_{k}", "sum"),
                                    n=("paradox", "size"))
        s["pvar"] = w.groupby("season")[f"low_{k}"].apply(lambda e: (e * (1 - e)).sum())
        y = 100 * (s.obs - s.exp) / s.n              # excess, percentage points
        var = (100 / s.n) ** 2 * s.pvar
        x = (s.index.values - 2008) / 10
        W = 1 / var.values
        X = np.column_stack([np.ones_like(x), x])
        cov = np.linalg.inv(X.T @ (X * W[:, None]))
        beta = cov @ X.T @ (W * y.values)
        res = y.values - X @ beta
        s2 = max((W * res ** 2).sum() / (len(x) - 2), 1.0)
        se = np.sqrt(np.diag(cov) * s2)
        tq = stats.t.ppf(0.975, len(x) - 2)
        mean_excess = (s.obs.sum() - s.exp.sum()) / s.n.sum() * 100
        margin = 0.5 * mean_excess                   # +-50% of the mean per decade
        t_lo = (beta[1] + margin) / se[1]; t_hi = (beta[1] - margin) / se[1]
        p_tost = max(stats.t.sf(t_lo, len(x) - 2), stats.t.cdf(t_hi, len(x) - 2))
        out[{"x": "iid_exact", "s": "serve_simulated", "xs": "serve_exact"}[k]] = {
            "mean_excess_pp": mean_excess, "slope_pp_per_decade": beta[1],
            "slope_se": se[1], "slope_ci95": [beta[1] - tq * se[1], beta[1] + tq * se[1]],
            "p_slope": 2 * stats.t.sf(abs(beta[1] / se[1]), len(x) - 2),
            "equivalence_margin_pp_per_decade": margin, "p_tost": p_tost,
            "ci90_slope": [beta[1] - stats.t.ppf(0.95, len(x) - 2) * se[1],
                           beta[1] + stats.t.ppf(0.95, len(x) - 2) * se[1]]}
    return out


# ---------------------------------------------------------------- pressure
PCOLS = ["c0", "c1", "c2", "c3", "c4", "c5", "c6"]


def pressure_from(s):
    s = np.asarray(s, float).T
    sv, rt = s[0] / s[1], s[2] / s[3]
    return (s[6] - (s[4] * sv + s[5] * rt)) / (s[4] + s[5])


def add_parts(r):
    r["c0"] = r.sv_won - r.bp_sv_won; r["c1"] = r.sv_pts - r.bp_sv_pts
    r["c2"] = r.rt_won - r.bp_rt_won; r["c3"] = r.rt_pts - r.bp_rt_pts
    r["c4"] = r.bp_sv_pts; r["c5"] = r.bp_rt_pts; r["c6"] = r.bp_won
    return r


def ex_ante(r):
    r = add_parts(r.copy())
    tot = r.groupby("player_id")[PCOLS].sum()
    per = r.groupby(["player_id", "season"])[PCOLS].sum()
    loso = tot.reindex(per.index.get_level_values(0)).values - per.values
    keep = (loso[:, 4] + loso[:, 5]) >= 200
    cl = pd.Series(np.where(keep, pressure_from(loso), np.nan), index=per.index,
                   name="press")
    r = r.join(cl, on=["player_id", "season"])
    opp = cl.rename("opp_press"); opp.index = opp.index.set_names(["opponent_id", "season"])
    r = r.join(opp, on=["opponent_id", "season"]).dropna(subset=["press", "opp_press"])
    pick = r.groupby("match_key").sample(1, random_state=7)
    dp = 100 * (pick.press - pick.opp_press).values
    out = {}
    # SD across players of the career pressure index (players >= 200 matches)
    k = pd.read_csv(D / "rankings.csv")
    sd_obs = 100 * k.pressure.std()
    se_b = 100 * (k.press_hi - k.press_lo) / 3.92
    sd_true = np.sqrt(max(sd_obs ** 2 - (se_b ** 2).mean(), 0))
    out["sd_pressure_pp_observed"] = sd_obs
    out["sd_pressure_pp_noise_corrected"] = sd_true
    for k_, col in (("iid_simulated", "pi_sim"), ("iid_exact", "pi_x"), ("serve_simulated", "pi_s"),
                    ("serve_exact", "pi_xs")):
        X = np.column_stack([logit(pick[col].values), dp])
        res = logistic(X, pick.won.values, ["logit_benchmark", "dpress_pp"],
                       clusters=[pick.player_id.values, pick.opponent_id.values])
        b = res["dpress_pp"]["coef"]
        res["odds_ratio_per_pp"] = np.exp(b)
        res["odds_ratio_per_sd_observed"] = np.exp(b * sd_obs)
        res["odds_ratio_per_sd_true"] = np.exp(b * sd_true)
        close = (pick.f - 0.5).abs().values < 0.02
        rc = logistic(X[close], pick.won.values[close], ["logit_benchmark", "dpress_pp"],
                      clusters=[pick.player_id.values[close], pick.opponent_id.values[close]])
        res["close_matches"] = rc
        out[k_] = res
    # predictive value: seasons held out (leave one season out)
    y = pick.won.values
    preds = {"benchmark": np.zeros(len(y)), "benchmark+pressure": np.zeros(len(y))}
    for s in sorted(pick.season.unique()):
        tr, te = (pick.season != s).values, (pick.season == s).values
        for name, X in (("benchmark", logit(pick.pi_xs.values)[:, None]),
                        ("benchmark+pressure", np.column_stack([logit(pick.pi_xs.values), dp]))):
            b = logistic(X[tr], y[tr], [f"x{i}" for i in range(X.shape[1])])["_beta"]
            preds[name][te] = 1 / (1 + np.exp(-(b[0] + X[te] @ b[1:])))
    pm = {}
    for name, p in preds.items():
        pm[name] = {"auc": auc(y, p),
                    "log_loss": -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
                    "brier": np.mean((p - y) ** 2)}
        # calibration: slope and intercept of y on logit(p)
        c = logistic(logit(p)[:, None], y, ["slope"])
        pm[name]["calibration_intercept"] = c["intercept"]["coef"]
        pm[name]["calibration_slope"] = c["slope"]["coef"]
    # pressure alone (without points): what a pre-match prediction gains
    for name, X in (("pressure_only", dp[:, None]),):
        pr = np.zeros(len(y))
        for s in sorted(pick.season.unique()):
            tr, te = (pick.season != s).values, (pick.season == s).values
            b = logistic(X[tr], y[tr], ["x0"])["_beta"]
            pr[te] = 1 / (1 + np.exp(-(b[0] + X[te] @ b[1:])))
        pm[name] = {"auc": auc(y, pr), "brier": np.mean((pr - y) ** 2)}
    out["prediction_leave_one_season_out"] = pm
    out["n_matches"] = int(len(pick))
    return out


# ---------------------------------------------------------------- players
def players(r):
    r = add_parts(r.copy())
    big = r.groupby("player_id").filter(lambda g: len(g) >= MIN)
    rows = []
    for (pid, name), g in big.groupby(["player_id", "player"]):
        nt = g[g.f != 0.5]
        row = {"player_id": pid, "player": name, "matches": len(g)}
        for k in ("x", "s", "sim", "xs"):
            e = nt[f"pi_{k}"].values; o = nt.won.values
            row[f"net_{k}"] = (o - e).sum()
            row[f"sd_pb_{k}"] = np.sqrt((e * (1 - e)).sum())
        # season-block bootstrap of the balance (exact and serve benchmarks)
        seas = nt.groupby("season")
        sums = pd.DataFrame({"x": seas.apply(lambda q: (q.won - q.pi_x).sum()),
                             "s": seas.apply(lambda q: (q.won - q.pi_s).sum()),
                             "xs": seas.apply(lambda q: (q.won - q.pi_xs).sum())})
        idx = RNG.integers(0, len(sums), size=(2000, len(sums)))
        for k in ("x", "s", "xs"):
            bs = sums[k].values[idx].sum(1)
            row[f"sd_block_{k}"] = bs.std()
        # pressure index and its season-block bootstrap
        ps = g.groupby("season")[PCOLS].sum().values
        row["pressure"] = pressure_from(ps.sum(0)[None, :])[0]
        row["pressure_sd_block"] = np.std(pressure_from(ps[idx].sum(1)))
        # odd and even seasons
        for par, sel in (("odd", g.season % 2 == 1), ("even", g.season % 2 == 0)):
            h = g[sel & (g.f != 0.5)]
            row[f"n_{par}"] = int(sel.sum())
            row[f"net100_{par}"] = 100 * (h.won - h.pi_xs).sum() / max(sel.sum(), 1)
        rows.append(row)
    P = pd.DataFrame(rows)
    for k in ("x", "s", "xs"):
        P[f"z_{k}"] = P[f"net_{k}"] / P[f"sd_pb_{k}"]
        P[f"zb_{k}"] = P[f"net_{k}"] / P[f"sd_block_{k}"]
        P[f"q_{k}"] = bh_fdr(2 * stats.norm.sf(P[f"z_{k}"].abs()))
        P[f"qb_{k}"] = bh_fdr(2 * stats.norm.sf(P[f"zb_{k}"].abs()))
    out = {"players": int(len(P))}
    out["sd_ratio_block_over_poisson_binomial_median"] = {
        k: float(np.median(P[f"sd_block_{k}"] / P[f"sd_pb_{k}"])) for k in ("x", "s", "xs")}
    for k in ("x", "s", "xs"):
        out[f"significant_{k}"] = {
            "poisson_binomial": int((P[f"q_{k}"] < 0.05).sum()),
            "season_block_bootstrap": int((P[f"qb_{k}"] < 0.05).sum()),
            "positive_block": int(((P[f"qb_{k}"] < 0.05) & (P[f"net_{k}"] > 0)).sum())}
    # empirical Bayes shrinkage of the balance per 100 matches (serve benchmark)
    x = 100 * P.net_xs / P.matches
    se = 100 * P.sd_block_xs / P.matches
    tau2 = max(np.var(x, ddof=1) - np.mean(se ** 2), 0)
    mu = np.average(x, weights=1 / (tau2 + se ** 2))
    P["net100_xs"] = x
    P["net100_xs_shrunk"] = mu + tau2 / (tau2 + se ** 2) * (x - mu)
    P["net_xs_shrunk"] = P.net100_xs_shrunk * P.matches / 100
    P["post_sd100"] = np.sqrt(tau2 * se ** 2 / (tau2 + se ** 2))
    P["prob_positive"] = stats.norm.sf(0, P.net100_xs_shrunk, P.post_sd100)
    out["eb_balance"] = {"tau_per100": np.sqrt(tau2), "mean_per100": mu,
                         "mean_shrinkage_factor": float(np.mean(tau2 / (tau2 + se ** 2)))}
    # shrinkage of the pressure index
    xp, sp = 100 * P.pressure, 100 * P.pressure_sd_block
    t2 = max(np.var(xp, ddof=1) - np.mean(sp ** 2), 0)
    mp = np.average(xp, weights=1 / (t2 + sp ** 2))
    P["pressure_pp_shrunk"] = mp + t2 / (t2 + sp ** 2) * (xp - mp)
    P["pressure_post_sd"] = np.sqrt(t2 * sp ** 2 / (t2 + sp ** 2))
    out["eb_pressure"] = {"tau_pp": np.sqrt(t2), "mean_pp": mp,
                          "mean_shrinkage_factor": float(np.mean(t2 / (t2 + sp ** 2)))}
    # persistence: odd vs even seasons (>= 60 matches in each half)
    h = P[(P.n_odd >= 60) & (P.n_even >= 60)]
    out["persistence_odd_even"] = dict(zip(["r", "lo", "hi", "p", "n"],
                                           pearson_ci(h.net100_odd, h.net100_even)))
    top = h.nlargest(10, "net100_odd"); bot = h.nsmallest(10, "net100_odd")
    out["extremes_odd_to_even"] = {
        "top10_odd_mean": top.net100_odd.mean(), "top10_even_mean": top.net100_even.mean(),
        "bottom10_odd_mean": bot.net100_odd.mean(), "bottom10_even_mean": bot.net100_even.mean(),
        "slope_even_on_odd": np.polyfit(h.net100_odd, h.net100_even, 1)[0]}
    for name in ("Fabio Fognini", "Roger Federer", "John Isner"):
        q = P[P.player == name].iloc[0]
        out[name] = {c: q[c] for c in ["matches", "net_x", "z_x", "zb_x", "qb_x", "net_s",
                                       "z_s", "zb_s", "qb_s", "net_xs", "z_xs", "zb_xs", "qb_xs", "net100_xs", "net100_xs_shrunk",
                                       "post_sd100", "prob_positive", "net100_odd",
                                       "net100_even", "pressure", "pressure_pp_shrunk"]}
    P["rank_raw"] = P.net100_xs.rank(ascending=False)
    P["rank_shrunk"] = P.net100_xs_shrunk.rank(ascending=False)
    P.to_csv(OUT / "players_revision.csv", index=False, float_format="%.6g")
    out["top10_shrunk"] = P.nlargest(10, "net_xs_shrunk")[
        ["player", "matches", "net_xs", "net_xs_shrunk", "prob_positive"]].values.tolist()
    out["bottom10_shrunk"] = P.nsmallest(10, "net_xs_shrunk")[
        ["player", "matches", "net_xs", "net_xs_shrunk", "prob_positive"]].values.tolist()
    out["top10_pressure_shrunk"] = P.nlargest(10, "pressure_pp_shrunk")[
        ["player", "pressure", "pressure_pp_shrunk", "pressure_post_sd"]].values.tolist()
    return out, P


# ---------------------------------------------------------------- R2.5 multivariable
def multivariable(w):
    g = w.dropna(subset=["rank", "opp_rank", "round"]).copy()
    g = g[g.tourney_level.isin(["A", "M", "G", "F"])]
    X = pd.DataFrame({"logit_benchmark": logit(g.low_xs.values)}, index=g.index)
    # rank of the player who won fewer points minus that of the other
    low_rank = np.where(g.f < 0.5, g["rank"], g.opp_rank)
    high_rank = np.where(g.f < 0.5, g.opp_rank, g["rank"])
    X["log_rank_ratio_low_high"] = np.log(low_rank / high_rank)
    X["decade_from_2008"] = (g.season.values - 2008) / 10
    X["best_of_5"] = (g.best_of == 5).astype(float)
    for s in ("Clay", "Grass", "Carpet"):
        X[f"surface_{s}"] = (g.surface == s).astype(float)          # ref Hard
    for lv in ("M", "G", "F"):
        X[f"level_{lv}"] = (g.tourney_level == lv).astype(float)    # ref ATP 250/500
    rd = g["round"].replace({"R128": "early", "R64": "early", "R32": "early",
                             "RR": "early", "BR": "late", "ER": "early"})
    for k in ("R16", "QF", "SF", "F"):
        X[f"round_{k}"] = (rd == k).astype(float)                   # ref early rounds
    res = logistic(X.values, g.paradox.values, list(X.columns),
                   clusters=[g.player_id.values, g.opponent_id.values])
    # the excess is the intercept relative to the benchmark: compare with a
    # model with the benchmark as an offset only
    base = logistic(logit(g.low_xs.values)[:, None], g.paradox.values, ["logit_benchmark"],
                    clusters=[g.player_id.values, g.opponent_id.values])
    return {"full": res, "benchmark_only": base, "n": int(len(g))}


# ---------------------------------------------------------------- R2.5 data
def data_checks(r):
    out = {}
    tot = ret = nostat = 0
    for y in range(1991, 2026):
        m = pd.read_csv(ATP / f"atp_matches_{y}.csv", low_memory=False)
        m = m[m.tourney_level.isin(["A", "M", "G", "F", "D", "O"])]
        tot += len(m)
        unf = m.score.astype(str).str.contains("RET|W/O|DEF|unfinished", case=False)
        ret += int(unf.sum())
        nostat += int((~unf & m.w_svpt.isna()).sum())
    out["raw_matches_1991_2025"] = tot
    out["retired_walkover_default"] = ret
    out["finished_without_statistics"] = nostat
    out["analysed"] = int(r.match_key.nunique())
    # internal consistency of the statistics of every analysed match
    a = r.sort_values(["match_key", "won"]).groupby("match_key")
    w, l = a.last(), a.first()
    out["consistency"] = {
        "serve_points_won_le_played": float(((r.sv_won <= r.sv_pts) & (r.rt_won <= r.rt_pts)).mean()),
        "break_points_saved_le_faced": float((r.bp_sv_won <= r.bp_sv_pts).mean()),
        "points_symmetric": float((np.abs(w.sv_pts - l.rt_pts) < 0.5).mean()),
    }
    # minimum points needed for the games recorded in the score
    sc = w.score.astype(str)
    gw = sc.str.findall(r"(\d+)-(\d+)").apply(lambda s: sum(int(x) for x, _ in s))
    gl = sc.str.findall(r"(\d+)-(\d+)").apply(lambda s: sum(int(y) for _, y in s))
    out["consistency"]["points_ge_4x_games_winner"] = float((w.pts_won >= 4 * gw - 4 * 5).mean())
    out["consistency"]["points_ge_4x_games_loser"] = float((l.pts_won >= 4 * gl - 4 * 5).mean())
    # checksums of the raw files used
    h = {}
    for p in sorted(ATP.glob("atp_matches_*.csv")):
        h[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT / "data_sha256.txt").write_text("\n".join(f"{v}  {k}" for k, v in h.items()) + "\n")
    # Federer and Nadal: complete main-tour record in the raw files (with and
    # without statistics) against the official ATP records
    rec = {}
    for name in ("Roger Federer", "Rafael Nadal"):
        wv = lv = 0
        for y in range(1998, 2026):
            m = pd.read_csv(ATP / f"atp_matches_{y}.csv", low_memory=False,
                            usecols=["winner_name", "loser_name", "score", "tourney_level"])
            wo = m.score.astype(str).str.contains("W/O", case=False)
            wv += int(((m.winner_name == name) & ~wo).sum())
            lv += int(((m.loser_name == name) & ~wo).sum())
        rec[name] = {"wins_raw": wv, "losses_raw": lv,
                     "with_statistics_analysed": int((r.player == name).sum())}
    out["records"] = rec
    return out


# ---------------------------------------------------------------- R2.6 ATP rating
def under_pressure(r, P):
    """ATP Under Pressure rating: % break points converted + % break points
    saved + % tie-breaks won + % deciding sets won (career)."""
    rk = pd.read_csv(D / "rankings.csv")[["player", "tb_won", "tb_played", "conversion", "p"]]
    rows = []
    for (pid, name), g in r.groupby(["player_id", "player"]):
        if len(g) < MIN:
            continue
        nsets = g.score.astype(str).str.findall(r"\d+-\d+").str.len()
        dec = g[nsets == g.best_of]
        rows.append({"player_id": pid, "player": name,
                     "bp_conv": g.bp_rt_won.sum() / g.bp_rt_pts.sum(),
                     "bp_saved": g.bp_sv_won.sum() / g.bp_sv_pts.sum(),
                     "dec_won": dec.won.mean(), "dec_n": len(dec)})
    U = pd.DataFrame(rows).merge(rk, on="player")
    U["tb_pct"] = U.tb_won / U.tb_played
    U["atp_under_pressure"] = 100 * (U.bp_conv + U.bp_saved + U.tb_pct + U.dec_won)
    U = U.merge(P[["player_id", "net100_xs", "pressure"]], on="player_id")
    out = {}
    for c in ("p", "conversion", "net100_xs", "pressure"):
        x = U[["atp_under_pressure", c]].dropna()
        out[f"corr_atp_rating_{c}"] = dict(zip(["r", "lo", "hi", "p", "n"],
                                               pearson_ci(x.atp_under_pressure, x[c])))
    # rating adjusted for the share of points won
    b = np.polyfit(U.p, U.atp_under_pressure, 1)
    U["atp_rating_resid"] = U.atp_under_pressure - np.polyval(b, U.p)
    for c in ("conversion", "net100_xs", "pressure"):
        out[f"corr_atp_rating_resid_{c}"] = dict(zip(["r", "lo", "hi", "p", "n"],
                                                     pearson_ci(U.atp_rating_resid, U[c])))
    U.to_csv(OUT / "atp_under_pressure.csv", index=False, float_format="%.6g")
    return out


# ---------------------------------------------------------------- correlations
def correlations():
    k = pd.read_csv(D / "rankings.csv")
    T = json.loads((D / "stats_tests.json").read_text())
    return {"conversion_pressure": dict(zip(["r", "lo", "hi", "p", "n"],
                                            pearson_ci(k.conversion, k.pressure))),
            "manuscript_ex_ante": T.get("ex_ante_pressure_test", {}).get("n_matches")}


def main():
    r = load()
    w = winner_view(r)
    RES["excess"] = excess(w)
    print("excess done", flush=True)
    RES["trend"] = trend(w)
    RES["pressure_ex_ante"] = ex_ante(r)
    print("ex ante done", flush=True)
    RES["players"], P = players(r)
    print("players done", flush=True)
    RES["multivariable"] = multivariable(w)
    RES["under_pressure"] = under_pressure(r, P)
    RES["correlations"] = correlations()
    RES["data"] = data_checks(r)
    (OUT / "revision_results.json").write_text(json.dumps(clean(RES), indent=1, default=str))
    print(json.dumps(clean(RES), indent=1, default=str)[:20000])


if __name__ == "__main__":
    main()
