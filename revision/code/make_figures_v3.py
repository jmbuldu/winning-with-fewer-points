"""Figures of manuscript v3 (JPAS revision).  Same style as code/make_figures.py.

  fig1  RQ1, matches won with fewer points against the benchmarks
  fig2  the model (copy of figures/fig2: crucial points in tennis)
  fig3  RQ2, pressure index (shrinkage caterpillar, conversion, out of sample)
  fig4  RQ3, close match balance (caterpillar, persistence, career paradox,
        set margin asymmetry)
Output: ../figures/ (PNG 300 dpi and PDF)
"""
from pathlib import Path
import json
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import make_figures as mf  # noqa: E402  (style, helpers)
from make_figures import (BLUE, ORANGE, AQUA, INK, INK2, MUTED, GRID, DOUBLE,  # noqa: E402
                          label, panel)

RES = REV / "results"
OUT = REV / "figures"
OUT.mkdir(exist_ok=True)
NAMES = json.loads((ROOT / "manuscript" / "display_names.json").read_text())
disp = lambda n: NAMES.get(n, n)
short = lambda n: disp(n).split()[-1]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("written", name)


def fig_model():
    for ext in ("png", "pdf"):
        shutil.copy(ROOT / "figures" / f"fig2.{ext}", OUT / f"fig2.{ext}")


def fig_rq1():
    w = pd.read_csv(RES / "v3_fig_winprob.csv")
    g = pd.read_csv(RES / "v3_by_group.csv")
    h = pd.read_csv(RES / "v3_fig_history.csv")
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 0.72 * DOUBLE))
    for ax, bo, let in ((axes[0, 0], 3, "a"), (axes[0, 1], 5, "b")):
        q = w[(w.best_of == bo) & (w.b > 0.45) & (w.b < 0.50) & (w.n >= 30)]
        se = np.sqrt(q.obs * (1 - q.obs) / q.n)
        ax.errorbar(q.b, q.obs, yerr=1.96 * se, fmt="o", ms=2.6, color=INK, lw=0.6,
                    capsize=0, label="Observed", zorder=3)
        ax.plot(q.b, q.exp, color=BLUE, label="Benchmark with serve")
        ax.plot(q.b, q.expx, color=ORANGE, ls="--", lw=1.1, label="Independent points")
        ax.set_xlabel("Share of points won in the match, $f$")
        ax.set_ylabel("Probability of winning the match")
        ax.set_xlim(0.45, 0.50)
        ax.set_title(f"Matches over {'three' if bo == 3 else 'five'} sets")
        if bo == 3:
            ax.legend(loc="upper left")
        panel(ax, let)
    ax = axes[1, 0]
    lab = {"Hard": "Hard", "Clay": "Clay", "Grass": "Grass", "Carpet": "Carpet",
           "Grand Slam": "Grand Slams", "Masters 1000": "Masters 1000",
           "Other main tour": "Other tournaments", "3": "Best of three", "5": "Best of five"}
    g["value"] = g.value.astype(str)
    y = np.arange(len(g))[::-1]
    col = {"surface": BLUE, "tourney_level": ORANGE, "best_of": AQUA}
    for yy, (_, q) in zip(y, g.iterrows()):
        ax.plot([q.lo, q.hi], [yy, yy], color=col[q.group], lw=1.2)
        ax.plot(q.ratio, yy, "o", color=col[q.group], ms=3.5)
    ax.axvline(1, color=MUTED, lw=0.6, ls=":")
    ax.set_yticks(y); ax.set_yticklabels([lab[v] for v in g.value])
    ax.set_xlabel("Observed / expected matches won with fewer points")
    ax.grid(axis="y", visible=False)
    panel(ax, "c")
    ax = axes[1, 1]
    rate, exp = h.obs / h.n, h.exp / h.n
    se = np.sqrt(h.pvar) / h.n
    ax.errorbar(h.season, 100 * rate, yerr=196 * se, fmt="o", ms=2.6, color=INK, lw=0.6,
                capsize=0, label="Observed")
    ax.plot(h.season, 100 * exp, color=BLUE, label="Benchmark with serve")
    ax.plot(h.season, 100 * h.expx / h.n, color=ORANGE, ls="--", lw=1.1,
            label="Independent points")
    ax.set_xlabel("Season"); ax.set_ylabel("Matches won with fewer points (%)")
    ax.set_ylim(3, 7.6)
    ax.legend(loc="upper center", ncol=3, fontsize=6, handlelength=1.6, columnspacing=1)
    panel(ax, "d")
    fig.tight_layout()
    save(fig, "fig1")


def caterpillar(ax, est, lo, hi, raw, names, labels, xlabel, colour):
    """labels: dict player -> label offset (points)."""
    o = np.argsort(est.values)
    x = np.arange(len(o))
    ax.vlines(x, lo.values[o], hi.values[o], color=GRID, lw=0.9, zorder=1)
    ax.plot(x, raw.values[o], ".", color=MUTED, ms=1.6, zorder=2, label="Raw estimate")
    ax.plot(x, est.values[o], "o", color=colour, ms=1.8, zorder=3, label="Shrunk estimate")
    ax.axhline(0, color=INK2, lw=0.6)
    nm = names.values[o]
    for k, off in labels.items():
        i = int(np.where(nm == k)[0][0])
        label(ax, short(k), (x[i], est.values[o][i]), off,
              ha="right" if off[0] < 0 else "left", leader=True)
    ax.set_xlabel("Players ranked by shrunk estimate"); ax.set_ylabel(xlabel)
    ax.set_xticks([]); ax.legend(loc="upper left", markerscale=3)


def fig3():
    P = pd.read_csv(RES / "v3_players.csv")
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 0.36 * DOUBLE),
                             gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax = axes[0]
    est, sd = P.pressure_pp_shrunk, P.pressure_post_sd
    top = P.nlargest(2, "pressure_pp_shrunk").player.tolist()
    bot = P.nsmallest(2, "pressure_pp_shrunk").player.tolist()
    labs = {top[0]: (-14, 26), top[1]: (-30, 10), bot[0]: (14, -24), bot[1]: (30, -10)}
    caterpillar(ax, est, est - 1.96 * sd, est + 1.96 * sd, 100 * P.pressure, P.player,
                labs, "Pressure index (percentage points)", BLUE)
    ax.set_ylim(-3, 3)
    panel(ax, "a")
    ax = axes[1]
    ax.scatter(100 * P.pressure, 100 * P.conversion, s=5, color=BLUE, alpha=0.6, lw=0)
    ax.set_xlabel("Pressure index (pp)"); ax.set_ylabel("Match conversion (wins per 100)")
    panel(ax, "b")
    ax = axes[2]
    h = P[(P.n_odd >= 60) & (P.n_even >= 60)]
    x, y = 100 * h.press_odd, 100 * h.conv_even
    ax.scatter(x, y, s=5, color=AQUA, alpha=0.7, lw=0)
    b = np.polyfit(x, y, 1); xx = np.linspace(x.min(), x.max(), 10)
    ax.plot(xx, np.polyval(b, xx), color=INK2, lw=1)
    ax.set_xlabel("Pressure index, odd seasons (pp)")
    ax.set_ylabel("Match conversion, even seasons")
    panel(ax, "c")
    fig.tight_layout()
    save(fig, "fig3")


def fig4():
    P = pd.read_csv(RES / "v3_players.csv")
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 0.72 * DOUBLE))
    ax = axes[0, 0]
    est, sd = P.net100_xs_shrunk, P.post_sd100
    lab = {"Fabio Fognini": (-12, 24), "Goran Ivanisevic": (-40, 12),
           "Roger Federer": (16, -26), "Fernando Verdasco": (40, -12)}
    caterpillar(ax, est, est - 1.96 * sd, est + 1.96 * sd, P.net100, P.player, lab,
                "Close match balance (matches per 100)", BLUE)
    ax.set_ylim(-6, 6)
    panel(ax, "a")
    ax = axes[0, 1]
    h = P[(P.n_odd >= 60) & (P.n_even >= 60)]
    ax.scatter(h.net100_odd, h.net100_even, s=5, color=BLUE, alpha=0.6, lw=0)
    lim = [-8, 8]
    ax.plot(lim, lim, color=MUTED, lw=0.6, ls=":")
    b = np.polyfit(h.net100_odd, h.net100_even, 1)
    ax.plot(lim, np.polyval(b, lim), color=INK2, lw=1)
    for n in ("Fabio Fognini", "Roger Federer"):
        q = h[h.player == n].iloc[0]
        ax.plot(q.net100_odd, q.net100_even, "o", color=ORANGE, ms=3.5)
        label(ax, short(n), (q.net100_odd, q.net100_even), (5, 6))
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Balance, odd seasons (per 100)"); ax.set_ylabel("Balance, even seasons (per 100)")
    panel(ax, "b")
    ax = axes[1, 0]
    m = P.career_paradox.astype(bool)
    near = (P.p > 0.47) & (P.p < 0.53)
    ax.axhspan(0.5, 0.62, xmin=0, xmax=0.5, color="#eaf2fd", zorder=0)
    ax.scatter(100 * P.p[near & ~m], 100 * P.win_rate[near & ~m], s=6, color=MUTED, lw=0)
    ax.scatter(100 * P.p[m], 100 * P.win_rate[m], s=8, color=BLUE, lw=0)
    ax.axvline(50, color=INK2, lw=0.6); ax.axhline(50, color=INK2, lw=0.6)
    q = P[P.player == "Fabio Fognini"].iloc[0]
    label(ax, "Fognini", (100 * q.p, 100 * q.win_rate), (-6, 8), ha="right", leader=True)
    ax.set_xlim(47, 53); ax.set_ylim(38, 62)
    ax.set_xlabel("Share of points won (%)"); ax.set_ylabel("Share of matches won (%)")
    panel(ax, "c")
    ax = axes[1, 1]
    ax.scatter(P.margin_asym, P.net100, s=5, color=AQUA, alpha=0.7, lw=0)
    b = np.polyfit(P.margin_asym, P.net100, 1); xx = np.linspace(P.margin_asym.min(), P.margin_asym.max(), 10)
    ax.plot(xx, np.polyval(b, xx), color=INK2, lw=1)
    q = P[P.player == "Fabio Fognini"].iloc[0]
    label(ax, "Fognini", (q.margin_asym, q.net100), (-8, 6), ha="right")
    ax.set_xlabel("Set margin asymmetry (games)"); ax.set_ylabel("Close match balance (per 100)")
    panel(ax, "d")
    fig.tight_layout()
    save(fig, "fig4")


if __name__ == "__main__":
    fig_model(); fig_rq1(); fig3(); fig4()
