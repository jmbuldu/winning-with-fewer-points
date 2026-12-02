"""Player rankings with bootstrap uncertainty, ex-ante test of pressure
performance, and additional analyses for the Supplementary Information.

Outputs (results/data/):
  rankings.csv           players with >= 200 ATP matches (1991-2025):
      p, win rate, conversion C and pressure index with bootstrap 95% CIs
      (resampling matches), Benjamini-Hochberg q-values, paradox wins
      (matches won with < 50% of the points) and losses (lost with > 50%),
      tie-break record and tie-break over-performance.
  paradox_by_group.csv   observed vs i.i.d.-expected paradox rate by
      surface, tournament level and best-of format.
  slam_players_p1p2.csv  Grand Slam players (>= 30 matches): p1 and p2 at
      the set level, for the (p1, p2) map.
  stats_tests.json       updated with the ex-ante logistic test, the
      quadratic trend controlled for closeness and other tests.
"""

from pathlib import Path
import json
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "code"))
from benchmark import lookup  # noqa: E402
from stats_tools import logistic_regression, bh_fdr, pearson_ci  # noqa: E402
from crucialsim.exact import _unit  # noqa: E402

OUT = ROOT / "results" / "data"
DATA = ROOT / "data" / "atp"
MIN_MATCHES = 200
N_BOOT = 2000
RNG = np.random.default_rng(2026)
TB_RE = re.compile(r"^(\d+)-(\d+)(\((\d+)\))?$")


def clutch_parts(g):
    """Sums needed for the pressure index of a group of player-matches."""
    return np.array([g.sv_won.sum() - g.bp_sv_won.sum(),
                     g.sv_pts.sum() - g.bp_sv_pts.sum(),
                     g.rt_won.sum() - g.bp_rt_won.sum(),
                     g.rt_pts.sum() - g.bp_rt_pts.sum(),
                     g.bp_sv_pts.sum(), g.bp_rt_pts.sum(), g.bp_won.sum()])


def clutch_from_parts(s):
    sv, rt = s[0] / s[1], s[2] / s[3]
    exp = s[4] * sv + s[5] * rt
    return (s[6] - exp) / (s[4] + s[5])


def tiebreaks(m):
    """Tie-breaks (winner perspective) of a match table: list of
    (won_by_match_winner) for every 7-6 / 6-7 set."""
    out = []
    for sc in m.score.astype(str):
        tb_w = tb_l = 0
        if re.search(r"RET|W/O|DEF", sc):
            out.append((0, 0)); continue
        for s in sc.split():
            mm = TB_RE.match(s)
            if mm:
                a, b = int(mm.group(1)), int(mm.group(2))
                if (a, b) == (7, 6):
                    tb_w += 1
                elif (a, b) == (6, 7):
                    tb_l += 1
        out.append((tb_w, tb_l))
    return out


def load():
    r = pd.read_csv(OUT / "atp_player_matches.csv")
    # tie-breaks per match from the original files
    tbs = []
    for y in range(1991, 2026):
        d = pd.read_csv(DATA / f"atp_matches_{y}.csv", low_memory=False,
                        usecols=["tourney_id", "match_num", "score"])
        d["match_key"] = d.tourney_id.astype(str) + "_" + d.match_num.astype(str)
        tb = tiebreaks(d)
        d["tb_w"] = [a for a, _ in tb]; d["tb_l"] = [b for _, b in tb]
        tbs.append(d[["match_key", "tb_w", "tb_l"]])
    tb = pd.concat(tbs).drop_duplicates("match_key")
    r = r.merge(tb, on="match_key", how="left")
    r["tb_won"] = np.where(r.won == 1, r.tb_w, r.tb_l)
    r["tb_played"] = r.tb_w + r.tb_l
    # expected tie-breaks won at the match point share (iid 7-point TB)
    cache = {}

    def tbp(f):
        k = round(f, 3)
        if k not in cache:
            cache[k] = _unit(7, None, set(), set(), k, k, "none", "both")[0]
        return cache[k]
    r["tb_exp"] = r.f.map(tbp) * r.tb_played
    return r


def rankings(r):
    rows = []
    for (pid, name), g in r.groupby(["player_id", "player"]):
        if len(g) < MIN_MATCHES:
            continue
        n = len(g)
        conv_m = (g.won - g.exp_win_pts).values
        parts = np.array([clutch_parts(g.iloc[[i]]) for i in range(n)]) \
            if False else None
        # per-match components for the bootstrap of the pressure index
        comp = np.column_stack([
            g.sv_won - g.bp_sv_won, g.sv_pts - g.bp_sv_pts,
            g.rt_won - g.bp_rt_won, g.rt_pts - g.bp_rt_pts,
            g.bp_sv_pts, g.bp_rt_pts, g.bp_won]).astype(float)
        idx = RNG.integers(0, n, size=(N_BOOT, n))
        conv_b = conv_m[idx].mean(axis=1)
        comp_b = comp[idx].sum(axis=1)
        cl_b = clutch_from_parts(comp_b.T)
        cl = clutch_from_parts(comp.sum(axis=0))
        conv = conv_m.mean()
        tbp, tbw, tbe = g.tb_played.sum(), g.tb_won.sum(), g.tb_exp.sum()
        rows.append({
            "player": name, "matches": n, "first": g.season.min(),
            "last": g.season.max(), "win_rate": g.won.mean(),
            "p": g.pts_won.sum() / g.pts.sum(),
            "conversion": conv, "conv_lo": np.percentile(conv_b, 2.5),
            "conv_hi": np.percentile(conv_b, 97.5),
            "conv_p": 2 * stats.norm.sf(abs(conv) / conv_b.std()),
            "pressure": cl, "press_lo": np.percentile(cl_b, 2.5),
            "press_hi": np.percentile(cl_b, 97.5),
            "press_p": 2 * stats.norm.sf(abs(cl) / cl_b.std()),
            "paradox_wins": int(((g.won == 1) & (g.f < 0.5)).sum()),
            "paradox_losses": int(((g.won == 0) & (g.f > 0.5)).sum()),
            "tb_played": int(tbp), "tb_won": int(tbw),
            "tb_rate": tbw / tbp if tbp else np.nan,
            "tb_over": (tbw - tbe) / tbp if tbp else np.nan,
        })
    k = pd.DataFrame(rows)
    k["paradox_net"] = k.paradox_wins - k.paradox_losses
    k["conv_q"] = bh_fdr(k.conv_p)
    k["press_q"] = bh_fdr(k.press_p)
    return k.sort_values("conversion", ascending=False)


def ex_ante_test(r):
    """Does a player's pressure index measured in OTHER seasons predict the
    outcome of a match beyond the points won in it?"""
    # leave-one-season-out pressure index per player and season
    comp_cols = ["c0", "c1", "c2", "c3", "c4", "c5", "c6"]
    r = r.copy()
    r["c0"] = r.sv_won - r.bp_sv_won; r["c1"] = r.sv_pts - r.bp_sv_pts
    r["c2"] = r.rt_won - r.bp_rt_won; r["c3"] = r.rt_pts - r.bp_rt_pts
    r["c4"] = r.bp_sv_pts; r["c5"] = r.bp_rt_pts; r["c6"] = r.bp_won
    tot = r.groupby("player_id")[comp_cols].sum()
    per = r.groupby(["player_id", "season"])[comp_cols].sum()
    loso = tot.reindex(per.index.get_level_values(0)).values - per.values
    keep = (loso[:, 4] + loso[:, 5]) >= 200          # >= 200 break points
    cl = pd.Series(np.where(keep, clutch_from_parts(loso.T), np.nan),
                   index=per.index, name="press_loso")
    r = r.join(cl, on=["player_id", "season"])
    opp = cl.rename("opp_press_loso")
    opp.index = opp.index.set_names(["opponent_id", "season"])
    r = r.join(opp, on=["opponent_id", "season"])
    # one random orientation per match
    r = r.dropna(subset=["press_loso", "opp_press_loso"])
    pick = r.groupby("match_key").sample(1, random_state=7)
    pi = pick.exp_win_pts.clip(1e-6, 1 - 1e-6)
    logit_pi = np.log(pi / (1 - pi))
    dpress = 100 * (pick.press_loso - pick.opp_press_loso)   # pp
    res, ll = logistic_regression(np.column_stack([logit_pi, dpress]),
                                  pick.won.values, ["logit_iid", "dpress_pp"])
    # close matches only
    close = (pick.f - 0.5).abs() < 0.02
    res_c, _ = logistic_regression(
        np.column_stack([logit_pi[close], dpress[close]]),
        pick.won.values[close], ["logit_iid", "dpress_pp"])
    return {"n_matches": int(len(pick)), "all": res,
            "n_close": int(close.sum()), "close_matches": res_c}


def by_group(r):
    cur = pd.read_csv(OUT / "conversion_curve.csv")
    w = r[(r.won == 1) & (r.f != 0.5)].copy()
    w["f_low"] = np.minimum(w.f, 1 - w.f)
    w["pi_low"] = np.nan
    for bo, g in cur.groupby("best_of"):
        m = w.best_of == bo
        w.loc[m, "pi_low"] = lookup(cur, bo, w.loc[m, "f_low"].values)
    w["paradox"] = (w.f < 0.5).astype(int)
    lev = {"G": "Grand Slam", "M": "Masters 1000", "A": "Other main tour",
           "F": "Tour finals", "D": "Davis Cup", "O": "Olympics"}
    rows = []
    for col, mapper in (("surface", None), ("tourney_level", lev),
                        ("best_of", None)):
        for k, g in w.groupby(col):
            if len(g) < 1000:
                continue
            o, e = g.paradox.sum(), g.pi_low.sum()
            sd = np.sqrt((g.pi_low * (1 - g.pi_low)).sum())
            rows.append({"group": col, "value": mapper.get(k, k) if mapper else k,
                         "matches": len(g), "rate_obs": o / len(g),
                         "rate_iid": e / len(g), "ratio": o / e,
                         "z": (o - e) / sd,
                         "p": 2 * stats.norm.sf(abs(o - e) / sd)})
    return pd.DataFrame(rows)


def main():
    r = load()
    k = rankings(r)
    k.to_csv(OUT / "rankings.csv", index=False, float_format="%.6g")
    g = by_group(r)
    g.to_csv(OUT / "paradox_by_group.csv", index=False, float_format="%.6g")

    T = json.loads((OUT / "stats_tests.json").read_text())
    T["ex_ante_pressure_test"] = ex_ante_test(r)
    T["rankings"] = {
        "players": int(len(k)),
        "conv_significant_q05": int((k.conv_q < 0.05).sum()),
        "press_significant_q05": int((k.press_q < 0.05).sum()),
        "corr_conversion_pressure": dict(zip(
            ["r", "lo", "hi", "p", "n"], pearson_ci(k.conversion, k.pressure))),
        "corr_conversion_tb_over": dict(zip(
            ["r", "lo", "hi", "p", "n"],
            pearson_ci(k.conversion, k.tb_over.fillna(0)))),
        "corr_pressure_tb_over": dict(zip(
            ["r", "lo", "hi", "p", "n"],
            pearson_ci(k.pressure, k.tb_over.fillna(0)))),
        "corr_win_rate_p": dict(zip(
            ["r", "lo", "hi", "p", "n"], pearson_ci(k.win_rate, k.p))),
        "corr_pressure_p": dict(zip(
            ["r", "lo", "hi", "p", "n"], pearson_ci(k.pressure, k.p))),
        "corr_conversion_p": dict(zip(
            ["r", "lo", "hi", "p", "n"], pearson_ci(k.conversion, k.p))),
    }
    # quadratic trend of the points paradox controlled for closeness
    cur = pd.read_csv(OUT / "conversion_curve.csv")
    w = r[(r.won == 1) & (r.f != 0.5)].copy()
    w["f_low"] = np.minimum(w.f, 1 - w.f)
    w["pi_low"] = np.nan
    for bo, gg in cur.groupby("best_of"):
        m = w.best_of == bo
        w.loc[m, "pi_low"] = lookup(cur, bo, w.loc[m, "f_low"].values)
    x = (w.season - 2008) / 10
    lp = np.log(w.pi_low.clip(1e-6, 1 - 1e-6) / (1 - w.pi_low.clip(1e-6, 1 - 1e-6)))
    res, _ = logistic_regression(np.column_stack([x, x ** 2, lp]),
                                 (w.f < 0.5).astype(int).values,
                                 ["decade", "decade2", "logit_iid"])
    T["points_paradox_quadratic_given_iid"] = res
    (OUT / "stats_tests.json").write_text(json.dumps(
        T, indent=1, default=lambda o: float(o) if hasattr(o, "__float__") else str(o)))
    print(json.dumps({kk: T[kk] for kk in ("ex_ante_pressure_test", "rankings",
                                            "points_paradox_quadratic_given_iid")},
                     indent=1, default=float))
    print(g.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
