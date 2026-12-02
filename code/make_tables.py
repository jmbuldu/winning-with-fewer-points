"""Rows of the ranking tables (main Table 1 and Supplementary Tables),
written as JSON for the document builders (manuscript/build_*.js)."""

from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "results" / "data"
k = pd.read_csv(D / "rankings.csv")
gr = pd.read_csv(D / "paradox_by_group.csv")
CHAMPS = ["Roger Federer", "Rafael Nadal", "Novak Djokovic", "Pete Sampras",
          "Andre Agassi", "Andy Murray", "Carlos Alcaraz", "Jannik Sinner"]


def row(r):
    star_c = "*" if r.conv_q < 0.05 else ""
    star_p = "*" if r.press_q < 0.05 else ""
    return [r.player, f"{r.matches:,}", f"{100 * r.p:.1f}",
            f"{100 * r.win_rate:.1f}",
            f"{100 * r.conversion:+.1f}{star_c} ({100 * r.conv_lo:+.1f}, {100 * r.conv_hi:+.1f})",
            f"{100 * r.pressure:+.1f}{star_p} ({100 * r.press_lo:+.1f}, {100 * r.press_hi:+.1f})",
            f"{r.paradox_wins}–{r.paradox_losses}",
            f"{100 * r.tb_over:+.1f}"]


out = {}
s = k.sort_values("conversion", ascending=False)
out["top_conversion"] = [row(r) for r in s.head(8).itertuples()]
out["bottom_conversion"] = [row(r) for r in s.tail(5).iloc[::-1].itertuples()]
out["champions"] = [row(r) for r in
                    k.set_index("player").loc[CHAMPS].reset_index().itertuples()]
car = pd.read_csv(D / "atp_players_career.csv")[["player", "p1", "p2"]]
sp = k.merge(car, on="player").sort_values("pressure", ascending=False)


def prow(r):
    star = "*" if r.press_q < 0.05 else ""
    return [r.player, f"{r.matches:,}", f"{100 * r.p1:.1f}", f"{100 * r.p2:.1f}",
            f"{100 * (r.p2 - r.p1):+.1f}", f"{100 * (r.p2 - r.pressure):.1f}",
            f"{100 * r.pressure:+.1f}{star} ({100 * r.press_lo:+.1f}, {100 * r.press_hi:+.1f})",
            f"{r.press_q:.2f}"]


out["top_pressure"] = [prow(r) for r in sp.head(10).itertuples()]
out["bottom_pressure"] = [prow(r) for r in sp.tail(10).itertuples()]
out["top_paradox_net"] = [[r.player, f"{r.matches:,}", str(r.paradox_wins),
                           str(r.paradox_losses), f"{r.paradox_net:+d}"]
                          for r in k.sort_values("paradox_net", ascending=False)
                          .head(10).itertuples()]
out["bottom_paradox_net"] = [[r.player, f"{r.matches:,}", str(r.paradox_wins),
                              str(r.paradox_losses), f"{r.paradox_net:+d}"]
                             for r in k.sort_values("paradox_net").head(10)
                             .itertuples()]
out["top_tiebreak"] = [[r.player, f"{r.tb_played:,}", f"{100 * r.tb_rate:.1f}",
                        f"{100 * r.tb_over:+.1f}", f"{100 * r.conversion:+.1f}"]
                       for r in k[k.tb_played >= 100].sort_values(
                           "tb_over", ascending=False).head(10).itertuples()]
out["groups"] = [[r.group.replace("tourney_level", "Level").replace(
                      "surface", "Surface").replace("best_of", "Best of"),
                  str(r.value), f"{r.matches:,}", f"{100 * r.rate_obs:.2f}",
                  f"{100 * r.rate_iid:.2f}", f"{r.ratio:.2f}",
                  f"{r.z:.1f}", ("< 10^{−4}" if r.p < 1e-4 else f"{r.p:.3f}")]
                 for r in gr.itertuples()]
import re
out = json.loads(re.sub(r'(?<![\w])-(?=\d)', '\u2212', json.dumps(out, ensure_ascii=False)))
(D / "tables.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print({k_: len(v) for k_, v in out.items()})


# ---- Paradoxical matches of selected champions: observed vs expected
# under the i.i.d. model given the share of points won in each match.
import numpy as np  # noqa: E402

r = pd.read_csv(D / "atp_player_matches.csv")
PLAYERS = ["Roger Federer", "Rafael Nadal", "Novak Djokovic", "Pete Sampras",
           "Andre Agassi", "Andy Murray", "Carlos Alcaraz", "Jannik Sinner",
           "John Isner"]
rows, stats = [], {}
for name in PLAYERS:
    f = r[r.player == name]
    hi, lo = f[f.f > 0.5], f[f.f < 0.5]
    l_obs, l_exp = int((hi.won == 0).sum()), (1 - hi.exp_win_pts).sum()
    l_var = (hi.exp_win_pts * (1 - hi.exp_win_pts)).sum()
    w_obs, w_exp = int(lo.won.sum()), lo.exp_win_pts.sum()
    w_var = (lo.exp_win_pts * (1 - lo.exp_win_pts)).sum()
    net = (w_obs - l_obs) - (w_exp - l_exp)      # wins gained in close calls
    z_net = net / np.sqrt(l_var + w_var)
    stats[name] = {"more": len(hi), "lost": l_obs, "lost_exp": l_exp,
                   "z_lost": (l_obs - l_exp) / np.sqrt(l_var),
                   "fewer": len(lo), "won": w_obs, "won_exp": w_exp,
                   "z_won": (w_obs - w_exp) / np.sqrt(w_var),
                   "net": net, "z_net": z_net}
    rows.append([name, f"{len(hi):,}", f"{l_obs} ({l_exp:.1f})",
                 f"{(l_obs - l_exp) / np.sqrt(l_var):+.1f}", f"{len(lo):,}",
                 f"{w_obs} ({w_exp:.1f})",
                 f"{(w_obs - w_exp) / np.sqrt(w_var):+.1f}",
                 f"{net:+.1f}", f"{z_net:+.1f}"])
out2 = json.loads((D / "tables.json").read_text())
out2["paradox_expected"] = json.loads(re.sub(r'(?<![\w])-(?=\d)', '−',
                                             json.dumps(rows, ensure_ascii=False)))
(D / "tables.json").write_text(json.dumps(out2, indent=1, ensure_ascii=False))
(D / "champions_paradox.json").write_text(json.dumps(stats, indent=1, default=float))
for k_, v in stats.items():
    print(f"{k_:16s} lost {v['lost']} exp {v['lost_exp']:.1f} z {v['z_lost']:+.2f} | won {v['won']} exp {v['won_exp']:.1f} z {v['z_won']:+.2f} | net {v['net']:+.1f} z {v['z_net']:+.2f}")


# ---- Beyond the Federer paradox: close-match balance and career paradox
bp = pd.read_csv(D / "beyond_players.csv")


def brow(q):
    star = "*" if q.q < 0.05 else ""
    return [q.player, f"{q.matches:,}", f"{100 * q.p:.1f}",
            f"{100 * q.win_rate:.1f} ({100 * q.exp_win_rate:.1f})",
            f"{q.won_fewer} ({q.won_fewer_exp:.1f})",
            f"{q.lost_more} ({q.lost_more_exp:.1f})",
            f"{q.net:+.1f}{star} ({q.z:+.1f})",
            f"{100 * q.close_set_win:.1f}", f"{q.margin_asym:+.2f}",
            f"{100 * q.pressure:+.1f}", f"{100 * q.tb_over:+.1f}"]


sb = bp.sort_values("net", ascending=False)
out3 = json.loads((D / "tables.json").read_text())
out3["beyond_top"] = [brow(q) for q in sb.head(10).itertuples()]
out3["beyond_bottom"] = [brow(q) for q in sb.tail(10).iloc[::-1].itertuples()]
cp = bp[bp.career_paradox].sort_values("p")
out3["career_paradox"] = [[q.player, f"{q.matches:,}", f"{q.first}–{q.last}",
                           f"{100 * q.p:.2f}", f"{100 * q.win_rate:.1f}",
                           f"{100 * q.exp_win_rate:.1f}", f"{q.net:+.1f}",
                           f"{q.z:+.1f}", f"{q.q:.3f}"] for q in cp.itertuples()]
out3 = json.loads(re.sub(r'(?<![\w])-(?=\d)', '−', json.dumps(out3, ensure_ascii=False)))
(D / "tables.json").write_text(json.dumps(out3, indent=1, ensure_ascii=False))
print("beyond rows", len(out3["beyond_top"]), len(out3["beyond_bottom"]), "career paradox", len(out3["career_paradox"]))
print(out3["beyond_top"][0]); print(out3["beyond_bottom"][0])


# ---- Clean-up: a signed zero ("−0.0", "+0.0") is printed as "0.0".
_t = json.loads((D / "tables.json").read_text())
_t = json.loads(re.sub(r'[−+]0\.0(?![0-9])', '0.0', json.dumps(_t, ensure_ascii=False)))
(D / "tables.json").write_text(json.dumps(_t, indent=1, ensure_ascii=False))
