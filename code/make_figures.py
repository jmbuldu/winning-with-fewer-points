"""Figures of the Scientific Reports manuscript and its Supplementary
Information.  Reads the CSV files in results/ and writes PNG (300 dpi) and
PDF files to figures/.

Palette: validated categorical slots (blue, orange, aqua, yellow) for the
four sports, in fixed order; format variants (best of 3 vs 5, best of 5 vs
7) are encoded with the line style and direct labels.  Probability maps use
a blue-grey-red diverging scale centred at P = 1/2.
"""

from pathlib import Path
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects  # noqa: F401
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
RED = "#e34948"
SPORT = {"tennis": BLUE, "badminton": ORANGE, "volleyball": AQUA,
         "table_tennis": YELLOW}
FMT = {  # format -> (label, colour, linestyle)
    "tennis_bo5": ("Tennis, best of 5", BLUE, "-"),
    "tennis_bo3": ("Tennis, best of 3", BLUE, "--"),
    "volleyball": ("Volleyball", AQUA, "-"),
    "table_tennis_bo7": ("Table tennis, best of 7", YELLOW, "-"),
    "badminton": ("Badminton", ORANGE, "-"),
    "table_tennis_bo5": ("Table tennis, best of 5", YELLOW, "--"),
}
DIVERGING = LinearSegmentedColormap.from_list(
    "bgr", ["#9b2423", RED, "#f2b8b5", "#f0efec", "#b7d3f6", "#3987e5",
            "#104281"])

MM = 1 / 25.4
SINGLE, DOUBLE = 88 * MM, 180 * MM

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "savefig.dpi": 300, "figure.dpi": 150,
    "legend.frameon": False, "mathtext.default": "it",
})


HALO = [mpl.patheffects.withStroke(linewidth=2.2, foreground="white")]


def label(ax, text, xy, off, ha="left", va="center", leader=False):
    kw = dict(arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5,
                              shrinkA=0, shrinkB=2)) if leader else {}
    ax.annotate(text, xy, xytext=off, textcoords="offset points", ha=ha,
                va=va, fontsize=6.3, color=INK2, path_effects=HALO, zorder=6,
                **kw)


def panel(ax, letter):
    ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left", color=INK)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("written", name)


# ---------------------------------------------------------------- Figure 1
def fig1():
    d = pd.read_csv(RES / "single_p.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 0.42 * DOUBLE),
                               gridspec_kw={"width_ratios": [1.35, 1]})
    for f, (lab, col, ls) in FMT.items():
        g = d[(d.format == f) & d.p.between(0.38, 0.62)]
        a.plot(g.p, g.p_win_exact, color=col, ls=ls, lw=1.4, zorder=3)
        m = g[np.isclose((g.p * 100) % 2, 0, atol=1e-6)]
        a.plot(m.p, m.p_win_mc, "o", ms=2.6, mfc="white", mec=col, mew=0.8,
               zorder=4)
    a.axvline(0.54, color=MUTED, lw=0.8, ls=":")
    a.text(0.541, 0.03, "Federer\n$p$ = 0.54", color=INK2, fontsize=6.5,
           va="bottom")
    a.set_xlim(0.38, 0.62); a.set_ylim(-0.01, 1.01)
    a.set_xlabel("Probability of winning a point, $p$")
    a.set_ylabel("Probability of winning the match, $P$")
    # legend (several series): lines with style
    handles = [mpl.lines.Line2D([], [], color=c, ls=s, lw=1.4, label=l)
               for l, c, s in FMT.values()]
    handles.append(mpl.lines.Line2D([], [], ls="", marker="o", ms=3,
                                    mfc="white", mec=INK2,
                                    label="Monte Carlo"))
    a.legend(handles=handles, loc="upper left", handlelength=2.2)
    panel(a, "a")

    rows = []
    for f in FMT:
        g = d[d.format == f].set_index("p")
        slope = (g.p_win_exact[0.505] - g.p_win_exact[0.495]) / 0.01
        rows.append((f, g.mean_points_per_match[0.5], slope))
    n = np.linspace(50, 300, 200)
    b.plot(n, np.sqrt(2 * n / np.pi), color=MUTED, lw=1.0, zorder=2)
    b.text(205, np.sqrt(2 * 205 / np.pi) - 1.25, r"$(2N/\pi)^{1/2}$",
           color=INK2, fontsize=7, rotation=14)
    offs = {"tennis_bo5": (-6, 6, "right"), "tennis_bo3": (-6, 6, "right"),
            "volleyball": (6, -9, "left"), "table_tennis_bo7": (6, 6, "left"),
            "badminton": (6, -7, "left"), "table_tennis_bo5": (6, -6, "left")}
    for f, N, s in rows:
        lab, col, ls = FMT[f]
        b.plot(N, s, "o", ms=5.5, color=col, mec="white", mew=1.0, zorder=4)
        dx, dy, ha = offs[f]
        b.annotate(lab, (N, s), xytext=(dx, dy), textcoords="offset points",
                   ha=ha, fontsize=6.3, color=INK2)
    b.set_xlim(50, 300); b.set_ylim(5, 15)
    b.set_xlabel("Mean points per match, $N$")
    b.set_ylabel(r"Slope d$P$/d$p$ at $p$ = 1/2")
    panel(b, "b")
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig1")


# ---------------------------------------------------------------- Figure 2
def _map(ax, g, title, cbar=False):
    piv = g.pivot(index="p2", columns="p1", values="p_win")
    fr = g.pivot(index="p2", columns="p1", values="frac_points")
    x, y = piv.columns.values, piv.index.values
    im = ax.pcolormesh(x, y, piv.values, cmap=DIVERGING, vmin=0, vmax=1,
                       shading="nearest", rasterized=True)
    ax.contour(x, y, piv.values, levels=[0.5], colors=INK, linewidths=1.0)
    ax.contour(x, y, fr.values, levels=[0.5], colors=INK, linewidths=1.0,
               linestyles=[(0, (3, 2))])
    par = g.pivot(index="p2", columns="p1", values="paradox").values
    ax.contourf(x, y, par.astype(float), levels=[0.5, 1.5], colors="none",
                hatches=["/////"])
    ax.set_title(title, color=INK)
    ax.set_aspect("equal"); ax.grid(False)
    return im


def fig2():
    g = pd.read_csv(RES / "exact_grid.csv")
    z = pd.read_csv(RES / "exact_zoom_fig2.csv")
    # enlarged windows: p1 in [0.475, 0.525]; p2 range per level
    win = {"game": (0.48, 0.60), "set": (0.48, 0.80), "match": (0.48, 0.80)}
    X0, X1 = 0.475, 0.525
    mpl.rcParams["hatch.linewidth"] = 1.0
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 0.74 * DOUBLE))
    for j, lv in enumerate(("game", "set", "match")):
        sel = (g.format == "tennis_bo3") & (g.level == lv) & \
            (g.perspective == "both")
        im = _map(axes[0, j], g[sel], f"Crucial points: {lv}")
        axes[0, j].set_xlabel("Ordinary points, $p_1$")
        if j == 0:
            axes[0, j].set_ylabel("Crucial points, $p_2$")
        axes[0, j].plot([0.5], [0.5], "o", ms=3, color=INK)
        y0, y1 = win[lv]
        axes[0, j].add_patch(plt.Rectangle((X0, y0), X1 - X0, y1 - y0,
                                           fill=False, ec=YELLOW, lw=1.8,
                                           zorder=5))
        panel(axes[0, j], "abc"[j])
        ax = axes[1, j]
        _map(ax, z[z.level == lv], "")
        ax.plot([0.5], [0.5], "o", ms=3, color=INK, clip_on=False, zorder=6)
        ax.set_aspect("auto")
        ax.set_xlim(X0, X1); ax.set_ylim(y0, y1)
        ax.set_xticks([0.48, 0.49, 0.50, 0.51, 0.52])
        for sp_ in ax.spines.values():
            sp_.set_visible(True); sp_.set_color(YELLOW); sp_.set_linewidth(1.8)
        ax.set_xlabel("Ordinary points, $p_1$")
        if j == 0:
            ax.set_ylabel("Crucial points, $p_2$")
        panel(ax, "def"[j])
    h = [mpl.lines.Line2D([], [], color=INK, lw=1, label="$P$ = 1/2"),
         mpl.lines.Line2D([], [], color=INK, lw=1, ls=(0, (3, 2)),
                          label="$F$ = 1/2 (share of points)"),
         mpl.patches.Patch(facecolor="white", edgecolor=INK, hatch="////",
                           label="Paradox region ($P$ > 1/2, $F$ < 1/2)"),
         mpl.patches.Patch(facecolor="none", edgecolor=YELLOW, lw=1.8,
                           label="Enlarged window (d–f)")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.47, -0.01))
    fig.subplots_adjust(left=0.08, right=0.9, top=0.95, bottom=0.12,
                        wspace=0.32, hspace=0.42)
    top = axes[0, 0].get_position().y1
    bot = axes[1, 0].get_position().y0
    hgt = 0.45 * (top - bot)
    cax = fig.add_axes([0.93, (top + bot) / 2 - hgt / 2, 0.012, hgt])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Probability of winning the match, $P$", fontsize=7)
    cb.outline.set_visible(False)
    save(fig, "fig2")
    mpl.rcParams["hatch.linewidth"] = 1.0


# ---------------------------------------------------------------- Figure 3
def fig3():
    z = pd.read_csv(RES / "exact_zoom.csv")
    c = pd.read_csv(RES / "paradox_criterion.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 0.42 * DOUBLE),
                               gridspec_kw={"width_ratios": [1.25, 1]})
    cases = [("tennis_bo3", "game", "Tennis (game points)"),
             ("tennis_bo3", "set", "Tennis (set points)"),
             ("table_tennis_bo5", "game", "Table tennis, best of 5"),
             ("badminton", "game", "Badminton"),
             ("volleyball", "game", "Volleyball")]
    for f, lv, lab in cases:
        g = z[(z.format == f) & (z.level == lv) & (z.perspective == "both")
              & z.paradox]
        band = g.groupby("p1").p2.agg(["min", "max"]).reset_index()
        col = SPORT[g.sport.iloc[0]]
        ls = "--" if (f, lv) == ("tennis_bo3", "set") else "-"
        a.fill_between(band.p1, band["min"], band["max"] + 0.002,
                       color=col, alpha=0.35, lw=0)
        a.plot(band.p1, band["min"], color=col, ls=ls, lw=1.2)
        a.plot([], [], color=col, ls=ls, lw=1.2, label=lab)
    a.set_xlim(0.40, 0.505); a.set_ylim(0.48, 0.80)
    a.legend(loc="lower left", handlelength=2.2)
    a.set_xlabel("Ordinary points, $p_1$")
    a.set_ylabel("Crucial points, $p_2$, in the paradox region")
    panel(a, "a")

    cc = c[c.perspective == "both"].copy()
    fmts = [("tennis_bo3", "Tennis, best of 3"), ("tennis_bo5", "Tennis, best of 5"),
            ("badminton", "Badminton"), ("volleyball", "Volleyball"),
            ("table_tennis_bo5", "Table tennis, best of 5"),
            ("table_tennis_bo7", "Table tennis, best of 7")]
    # in the rally sports the "game" level of the code is the set
    lv_col = {"game": "#104281", "set": "#3987e5", "match": "#b7d3f6"}
    hb = 0.26
    for k, (f, lab) in enumerate(fmts):
        y0 = len(fmts) - k
        rows = cc[cc.format == f]
        tennis = rows.sport.iloc[0] == "tennis"
        levels = [("game", "game"), ("set", "set"), ("match", "match")] if tennis \
            else [("set", "game"), ("match", "match")]
        for i, (shown, code) in enumerate(levels):
            r = rows[rows.level == code].iloc[0]
            y = y0 + (1 - i) * hb if tennis else y0 + (0.5 - i) * hb
            b.barh(y, r.wedge_angle_deg, height=hb * 0.9, color=lv_col[shown],
                   edgecolor="white", linewidth=0.5)
            b.text(r.wedge_angle_deg + 0.03, y, f"{r.wedge_angle_deg:.2f}°",
                   va="center", fontsize=6, color=INK2)
    b.set_yticks([len(fmts) - k for k in range(len(fmts))])
    b.set_yticklabels([lab for _, lab in fmts])
    b.tick_params(axis="y", length=0)
    b.legend(handles=[mpl.patches.Patch(color=lv_col[l], label=f"{l} points")
                      for l in ("game", "set", "match")],
             loc="center right", title="Crucial points", title_fontsize=6.5)
    b.set_xlim(0, 2.3); b.grid(axis="y", visible=False)
    b.set_xlabel("Opening angle of the paradox wedge (°)")
    panel(b, "b")
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig3")


# ---------------------------------------------------------------- Figure 4
LABELS = ["Roger Federer", "Rafael Nadal", "Novak Djokovic", "John Isner",
          "Nick Kyrgios", "Andy Murray", "Fabio Fognini", "Jannik Sinner"]


# Player names with diacritics for display (the data use ASCII names)
NAMES = json.loads((ROOT / "manuscript" / "display_names.json").read_text())


def display(n):
    return NAMES.get(n, n)


def short(n):
    return display(n).split()[-1]


def fig4_old():
    c = pd.read_csv(RES / "data" / "atp_players_career.csv")
    s = pd.read_csv(RES / "single_p.csv")
    share5 = c.share_bo5.mean()
    t3 = s[s.format == "tennis_bo3"].set_index("p").p_win_exact
    t5 = s[s.format == "tennis_bo5"].set_index("p").p_win_exact
    mix = (1 - share5) * t3 + share5 * t5
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 0.42 * DOUBLE),
                               gridspec_kw={"width_ratios": [1.35, 1]})
    a.plot(mix.index, mix.values, color=MUTED, lw=1.1, zorder=2,
           label="i.i.d. model")
    a.scatter(c.p, c.win_rate, s=9, color=BLUE, alpha=0.75, lw=0.4,
              edgecolor="white", zorder=3, label="ATP players (≥ 200 matches)")
    off_a = {"Novak Djokovic": (10, 14), "Rafael Nadal": (14, 2),
             "Roger Federer": (12, -10), "Jannik Sinner": (-10, 14),
             "John Isner": (8, -12), "Nick Kyrgios": (-8, 14),
             "Andy Murray": (8, -10), "Fabio Fognini": (-8, 16)}
    for n in LABELS:
        r = c[c.player == n]
        if len(r):
            r = r.iloc[0]
            dx, dy = off_a[n]
            label(a, short(n), (r.p, r.win_rate), (dx, dy),
                  ha="left" if dx > 0 else "right", leader=True)
    a.set_xlim(0.46, 0.56); a.set_ylim(0.2, 0.95)
    a.set_xlabel("Share of points won, $p$")
    a.set_ylabel("Share of matches won")
    a.legend(loc="upper left")
    panel(a, "a")
    b.axhline(0, color=AXIS, lw=0.8)
    b.scatter(c.p, c.conversion, s=9, color=BLUE, alpha=0.75, lw=0.4,
              edgecolor="white", zorder=3)
    off_b = {"Novak Djokovic": (6, 8), "Rafael Nadal": (6, 6),
             "Roger Federer": (6, -6), "Jannik Sinner": (2, 14),
             "John Isner": (6, -2), "Nick Kyrgios": (6, 4),
             "Andy Murray": (-8, 10), "Fabio Fognini": (-6, 8)}
    for n in LABELS:
        r = c[c.player == n]
        if len(r):
            r = r.iloc[0]
            dx, dy = off_b[n]
            label(b, short(n), (r.p, r.conversion), (dx, dy),
                  ha="left" if dx > 0 else "right", leader=True)
    b.set_xlim(0.46, 0.56)
    b.set_xlabel("Share of points won, $p$")
    b.set_ylabel("Match conversion $C$ (wins per match above\nthose implied by points)")
    panel(b, "b")
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig4_old")


# ---------------------------------------------------------------- Figure 5
def fig5_old():
    e = pd.read_csv(RES / "data" / "empirical_conversion.csv")
    cur = pd.read_csv(RES / "data" / "conversion_curve.csv")
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 0.66 * DOUBLE),
                             sharex=True,
                             gridspec_kw={"height_ratios": [1.5, 1]})
    for j, bo in enumerate((3, 5)):
        ax, dx = axes[0, j], axes[1, j]
        g = e[(e.best_of == bo) & e.fb.between(0.43, 0.57)]
        cc = cur[(cur.best_of == bo) & (cur.f != 0.5)
                 & cur.f.between(0.43, 0.57)].sort_values("f")
        ax.plot(cc.f, cc.p_win_given_f, color=MUTED, lw=1.2, zorder=2,
                label="i.i.d. model")
        err = np.sqrt(g.p_win_obs * (1 - g.p_win_obs) / g.n)
        ax.errorbar(g.fb, g.p_win_obs, yerr=1.96 * err, fmt="o", ms=3.5,
                    color=BLUE, mec="white", mew=0.6, elinewidth=0.8,
                    capsize=0, zorder=3, label="ATP matches 1991\u20132025")
        ax.axvline(0.5, color=AXIS, lw=0.8)
        ax.set_title(f"Best of {bo} sets", color=INK)
        panel(ax, "ab"[j])
        diff = 100 * (g.p_win_obs - g.p_win_iid)
        dx.axhline(0, color=MUTED, lw=1.0)
        dx.axvline(0.5, color=AXIS, lw=0.8)
        dx.errorbar(g.fb, diff, yerr=196 * err, fmt="o", ms=3.5, color=BLUE,
                    mec="white", mew=0.6, elinewidth=0.8, capsize=0,
                    zorder=3)
        dx.set_xlabel("Share of points won in the match, $f$")
        dx.set_ylim(-6, 6)
        panel(dx, "cd"[j])
    axes[0, 0].set_ylabel("Probability of winning the match")
    axes[1, 0].set_ylabel("Observed \u2212 i.i.d.\n(percentage points)")
    axes[0, 0].legend(loc="upper left")
    fig.tight_layout(w_pad=2.0, h_pad=1.0)
    save(fig, "fig5_old")


# ---------------------------------------------------------------- Figure 6
def fig6():
    c = pd.read_csv(RES / "data" / "atp_players_career.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 0.42 * DOUBLE))
    a.axhline(0, color=AXIS, lw=0.8); a.axvline(0, color=AXIS, lw=0.8)
    a.scatter(100 * c.clutch, c.conversion, s=9, color=BLUE, alpha=0.75,
              lw=0.4, edgecolor="white", zorder=3)
    for n in LABELS + ["Goran Ivanisevic", "Jo-Wilfried Tsonga"]:
        r = c[c.player == n]
        if len(r):
            r = r.iloc[0]
            a.annotate(short(n), (100 * r.clutch, r.conversion),
                       xytext=(4, 2), textcoords="offset points",
                       fontsize=6.3, color=INK2)
    rr = np.corrcoef(c.clutch, c.conversion)[0, 1]
    a.text(0.02, 0.97, f"$r$ = {rr:.2f}", transform=a.transAxes, va="top",
           fontsize=7, color=INK2)
    a.set_xlabel("Pressure index on break points (percentage points)")
    a.set_ylabel("Match conversion $C$")
    panel(a, "a")
    b.axhline(0, color=AXIS, lw=0.8); b.axvline(0, color=AXIS, lw=0.8)
    b.scatter(100 * c.clutch_odd, c.conversion_even if "conversion_even" in c
              else np.nan, s=9, color=BLUE)
    save_needed = "conversion_even" not in c
    plt.close(fig)
    return save_needed


def fig6_full():
    """(a) ranking of the serve-adjusted crucial-minus-ordinary difference,
    (b) pressure index vs conversion, (c) out-of-sample test."""
    r = pd.read_csv(RES / "data" / "atp_player_matches.csv")
    c = pd.read_csv(RES / "data" / "atp_players_career.csv")
    k = pd.read_csv(RES / "data" / "rankings.csv")
    keep = set(c.player_id)
    r = r[r.player_id.isin(keep)]

    def stats(g):
        sv = (g.sv_won.sum() - g.bp_sv_won.sum()) / (g.sv_pts.sum() - g.bp_sv_pts.sum())
        rt = (g.rt_won.sum() - g.bp_rt_won.sum()) / (g.rt_pts.sum() - g.bp_rt_pts.sum())
        exp = g.bp_sv_pts.sum() * sv + g.bp_rt_pts.sum() * rt
        return pd.Series({"clutch": (g.bp_won.sum() - exp) / g.bp_pts.sum(),
                          "conv": (g.won.sum() - g.exp_win_pts.sum()) / len(g),
                          "n": len(g)})
    odd = r[r.season % 2 == 1].groupby("player_id").apply(stats)
    even = r[r.season % 2 == 0].groupby("player_id").apply(stats)
    j = odd.join(even, lsuffix="_odd", rsuffix="_even").dropna()
    j = j[(j.n_odd >= 60) & (j.n_even >= 60)]

    fig = plt.figure(figsize=(DOUBLE, 0.78 * DOUBLE))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], hspace=0.45,
                          wspace=0.55)
    a = fig.add_subplot(gs[:, 0])
    b = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[1, 1])

    s = k.sort_values("pressure", ascending=False)
    top, bot = s.head(10), s.tail(10)
    rows = pd.concat([top, bot])
    ys = list(range(21, 11, -1)) + list(range(10, 0, -1))
    for y, q in zip(ys, rows.itertuples()):
        col = BLUE if q.pressure > 0 else RED
        a.barh(y, 100 * q.pressure, height=0.66, color=col,
               edgecolor="white", linewidth=0.6, zorder=3)
        a.plot([100 * q.press_lo, 100 * q.press_hi], [y, y], color=INK,
               lw=0.7, zorder=4)
    a.axvline(0, color=INK2, lw=0.8, zorder=2)
    a.axhline(11.25, color=AXIS, lw=0.6, ls=":")
    a.set_yticks(ys)
    a.set_yticklabels([display(n) for n in rows.player])
    a.set_ylim(0.3, 21.7); a.grid(axis="y", visible=False)
    a.text(0.02, 0.995, "Top 10", transform=a.transAxes, va="top",
           fontsize=7, color=INK2, fontweight="bold")
    a.text(0.98, 0.02, "Bottom 10", transform=a.transAxes, va="bottom",
           ha="right", fontsize=7, color=INK2, fontweight="bold")
    a.set_xlabel("Crucial minus ordinary points,\nserve-adjusted (percentage points)")
    panel(a, "a")

    b.axhline(0, color=AXIS, lw=0.8); b.axvline(0, color=AXIS, lw=0.8)
    b.scatter(100 * c.clutch, 100 * c.conversion, s=7, color=BLUE, alpha=0.75,
              lw=0.3, edgecolor="white", zorder=3)
    for n, off in (("Nick Kyrgios", (-6, 8)), ("John Isner", (-6, 10)),
                   ("Rafael Nadal", (-6, 12)), ("Roger Federer", (8, -8))):
        q = c[c.player == n]
        if len(q):
            q = q.iloc[0]
            label(b, short(n), (100 * q.clutch, 100 * q.conversion), off,
                  ha="left" if off[0] > 0 else "right", leader=True)
    rr = np.corrcoef(c.clutch, c.conversion)[0, 1]
    b.text(0.97, 0.03, f"$r$ = {rr:.2f}", transform=b.transAxes,
           va="bottom", ha="right", fontsize=7, color=INK2, path_effects=HALO)
    b.set_xlabel("Pressure index (pp)")
    b.set_ylabel("Match conversion $C$\n(wins per 100 matches)")
    panel(b, "b")

    x, y = 100 * j.clutch_odd, 100 * j.conv_even
    cax.axhline(0, color=AXIS, lw=0.8); cax.axvline(0, color=AXIS, lw=0.8)
    cax.scatter(x, y, s=7, color=BLUE, alpha=0.75, lw=0.3, edgecolor="white",
                zorder=3)
    kk, q0 = np.polyfit(x, y, 1)
    xx = np.linspace(x.min(), x.max(), 10)
    cax.plot(xx, kk * xx + q0, color=INK, lw=1.0, zorder=4)
    rr = np.corrcoef(x, y)[0, 1]
    cax.text(0.97, 0.03, f"$r$ = {rr:.2f} (out of sample)",
             transform=cax.transAxes, va="bottom", ha="right", fontsize=7,
             color=INK2, path_effects=HALO)
    cax.set_xlabel("Pressure index, odd seasons (pp)")
    cax.set_ylabel("Match conversion $C$, even\nseasons (wins per 100 matches)")
    panel(cax, "c")
    save(fig, "fig5")


# ---------------------------------------------------------------- Figure 7
def figS3():
    w = pd.read_csv(RES / "data" / "atp_windows.csv")
    x = w.mid
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 0.62 * DOUBLE),
                             sharex=True)
    a, b, c, d = axes.ravel()
    a.plot(x, 100 * w.paradox_rate_obs, color=BLUE, marker="o", ms=3)
    a.set_ylabel("Matches won with < 50%\nof the points (%)")
    panel(a, "a")
    b.plot(x, 100 * w.bp_share, color=BLUE, marker="o", ms=3)
    b.set_ylabel("Break points among\nall points (%)")
    panel(b, "b")
    c.axhline(0, color=AXIS, lw=0.8)
    c.plot(x, w.corr_conversion_clutch, color=BLUE, marker="o", ms=3)
    c.plot(x, w.corr_clutch_p, color=ORANGE, marker="s", ms=3, ls="--")
    c.legend(handles=[mpl.lines.Line2D([], [], color=BLUE, marker="o", ms=3,
                                       label="pressure index vs match conversion"),
                      mpl.lines.Line2D([], [], color=ORANGE, marker="s", ms=3,
                                       ls="--",
                                       label="pressure index vs share of points")],
             loc="upper left")
    c.set_ylabel("Correlation across players")
    c.set_ylim(-0.15, 0.55)
    panel(c, "c")
    d.plot(x, 100 * w.sd_p, color=BLUE, marker="o", ms=3)
    d.set_ylabel("SD of the share of points\nacross players (pp)")
    panel(d, "d")
    for ax in (c, d):
        ax.set_xlabel("Centre of the 10-season window")
    fig.tight_layout(h_pad=1.5, w_pad=2.5)
    save(fig, "figS3")


# ---------------------------------------------------------------- Figure 7 (history)
def fig7():
    h = pd.read_csv(RES / "data" / "paradox_by_season.csv")
    pts = h.dropna(subset=["obs"])
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 0.64 * DOUBLE))
    a, b, c, d = axes.ravel()
    a.plot(pts.season, 100 * pts.exp, color=MUTED, lw=1.2,
           label="expected (i.i.d., same point shares)")
    a.errorbar(pts.season, 100 * pts.obs, yerr=196 * pts.se_obs, fmt="o",
               ms=3.2, color=BLUE, mec="white", mew=0.5, elinewidth=0.7,
               capsize=0, label="observed")
    a.set_ylabel("Matches won with < 50%\nof the points (%)")
    a.legend(loc="upper left"); a.set_ylim(2.5, 6.5)
    panel(a, "a")
    b.axhline(0, color=AXIS, lw=0.8)
    m = np.average(pts.excess, weights=1 / pts.se_obs ** 2)
    b.axhline(100 * m, color=MUTED, lw=1.0, ls="--")
    b.text(0.98, 0.97, f"weighted mean {100 * m:.2f} pp (dashed)",
           transform=b.transAxes, ha="right", va="top", fontsize=6.3,
           color=INK2, path_effects=HALO)
    b.errorbar(pts.season, 100 * pts.excess, yerr=196 * pts.se_obs, fmt="o",
               ms=3.2, color=BLUE, mec="white", mew=0.5, elinewidth=0.7,
               capsize=0)
    b.set_ylabel("Observed − expected\n(percentage points)")
    panel(b, "b")
    c.plot(pts.season, 100 * pts.close, color=BLUE, marker="o", ms=3)
    c.set_ylabel("Close matches, |$f$ − 1/2| < 0.01 (%)")
    c.set_xlabel("Season")
    panel(c, "c")
    roll = h.set_index("season").games_paradox.rolling(5, center=True).mean()
    d.plot(h.season, 100 * h.games_paradox, "o", ms=2.6, color=BLUE,
           alpha=0.5, mec="none", label="season")
    d.plot(roll.index, 100 * roll.values, color=BLUE, lw=1.6,
           label="5-season moving average")
    d.axvline(1990.5, color=AXIS, lw=0.8, ls=":")
    d.set_ylabel("Matches won with fewer\ngames than the opponent (%)")
    d.set_xlabel("Season")
    d.legend(loc="upper left")
    panel(d, "d")
    for ax in (a, b):
        ax.set_xlim(1989.5, 2026)
    c.set_xlim(1989.5, 2026)
    fig.tight_layout(h_pad=1.5, w_pad=2.5)
    save(fig, "fig7")


def figS9():
    """The model with the serve in every sport."""
    d = pd.read_csv(RES / "serve_model.csv")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(DOUBLE, 0.36 * DOUBLE))
    for name, (lab, col, ls) in FMT.items():
        g = d[d.format == name].sort_values("sigma")
        g = g[np.isclose((g.sigma * 100).round(), g.sigma * 100)]
        t = d[(d.format == name) & d.typical].iloc[0]
        s0 = g[g.sigma == 0].slope.iloc[0]
        a.plot(g.sigma, 100 * (g.slope / s0 - 1), color=col, ls=ls, label=lab)
        a.plot(t.sigma, 100 * (t.slope / s0 - 1), "o", ms=3.5, color=col,
               mec="white", mew=0.5, zorder=4)
        b.plot(g.sigma, g.set_angle, color=col, ls=ls)
        b.plot(t.sigma, t.set_angle, "o", ms=3.5, color=col, mec="white",
               mew=0.5, zorder=4)
        c.plot(g.sigma, g.slope / g.slope_rw_serve, color=col, ls=ls)
        c.plot(t.sigma, t.slope / t.slope_rw_serve, "o", ms=3.5, color=col,
               mec="white", mew=0.5, zorder=4)
    g = d[d.format == "tennis_bo3"].sort_values("sigma")
    g = g[np.isclose((g.sigma * 100).round(), g.sigma * 100)]
    b.plot(g.sigma, g.game_angle, color=BLUE, ls=":", lw=1.1)
    label(b, "tennis, game level", (0.06, 1.2), (0, 7), ha="center")
    for ax in (a, b, c):
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_xlabel("Server advantage, $\\sigma$")
    a.axhline(0, color=AXIS, lw=0.8)
    a.set_ylabel("Change of the slope at $p$ = 1/2 (%)")
    b.set_ylabel("Paradox wedge angle (deg)")
    b.set_ylim(0, 2.2)
    c.axhline(1, color=AXIS, lw=0.8)
    c.set_ylabel("Slope / random walk estimate")
    for ax, l in zip((a, b, c), "abc"):
        panel(ax, l)
    fig.tight_layout(w_pad=1.8, rect=(0, 0.07, 1, 1))
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=6.5,
               handlelength=2.2)
    save(fig, "figS9")


# ---------------------------------------------------------------- SI figures (data)
def figS4():
    """Grand Slam players in the (p1, p2) plane, set-level crucial points."""
    pl = pd.read_csv(RES / "data" / "slam_players.csv")
    z = pd.read_csv(RES / "exact_grid.csv")
    g = z[(z.format == "tennis_bo5") & (z.level == "set") &
          (z.perspective == "both")]
    piv = g.pivot(index="p2", columns="p1", values="p_win")
    fr = g.pivot(index="p2", columns="p1", values="frac_points")
    fig, ax = plt.subplots(figsize=(SINGLE * 1.25, SINGLE * 1.05))
    x, y = piv.columns.values, piv.index.values
    ax.pcolormesh(x, y, piv.values, cmap=DIVERGING, vmin=0, vmax=1,
                  shading="gouraud", rasterized=True, alpha=0.55)
    ax.contour(x, y, piv.values, levels=[0.5], colors=INK, linewidths=1.0)
    ax.contour(x, y, fr.values, levels=[0.5], colors=INK, linewidths=1.0,
               linestyles=[(0, (3, 2))])
    se = np.sqrt(pl.p2_set * (1 - pl.p2_set) / pl.n_set)
    ax.errorbar(pl.p1_set, pl.p2_set, yerr=1.96 * se, fmt="o", ms=3.2,
                color=BLUE, mec="white", mew=0.5, elinewidth=0.5, capsize=0,
                alpha=0.9, zorder=4)
    for n, off in (("Novak Djokovic", (8, 10)), ("Rafael Nadal", (-8, 12)),
                   ("Roger Federer", (8, -10)), ("Andy Murray", (-8, -14)),
                   ("John Isner", (-8, 10))):
        q = pl[pl.player == n]
        if len(q):
            q = q.iloc[0]
            label(ax, short(n), (q.p1_set, q.p2_set), off,
                  ha="left" if off[0] > 0 else "right", leader=True)
    ax.set_xlim(0.44, 0.58); ax.set_ylim(0.30, 0.80); ax.grid(False)
    ax.set_xlabel("Ordinary points, $p_1$")
    ax.set_ylabel("Set and match points, $p_2$")
    save(fig, "figS4")


def figS5():
    gr = pd.read_csv(RES / "data" / "paradox_by_group.csv")
    gr = gr[gr.group.isin(["surface", "tourney_level"])].copy()
    gr["se"] = (gr.ratio - 1) / gr.z
    fig, ax = plt.subplots(figsize=(SINGLE * 1.3, SINGLE * 0.8))
    ys = np.arange(len(gr))[::-1]
    ax.axvline(1, color=MUTED, lw=1.0)
    ax.errorbar(gr.ratio, ys, xerr=1.96 * gr.se, fmt="o", ms=4, color=BLUE,
                mec="white", mew=0.5, elinewidth=0.8, capsize=0)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{v} ({n:,})" for v, n in zip(gr.value, gr.matches)])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Observed / expected (i.i.d.) share of matches\nwon with fewer points")
    save(fig, "figS5")


def figS6():
    k = pd.read_csv(RES / "data" / "rankings.csv")
    fig, ax = plt.subplots(figsize=(SINGLE * 1.2, SINGLE * 0.95))
    ax.axhline(0, color=AXIS, lw=0.8); ax.axvline(0, color=AXIS, lw=0.8)
    ax.scatter(100 * k.tb_over, 100 * k.conversion, s=9, color=BLUE,
               alpha=0.75, lw=0.4, edgecolor="white", zorder=3)
    for n, off in (("John Isner", (6, 4)), ("Pete Sampras", (6, -8)),
                   ("Roger Federer", (6, -6)), ("Nick Kyrgios", (6, 4)),
                   ("Fabio Fognini", (-6, 8))):
        q = k[k.player == n]
        if len(q):
            q = q.iloc[0]
            label(ax, short(n), (100 * q.tb_over, 100 * q.conversion), off,
                  ha="left" if off[0] > 0 else "right", leader=True)
    r = np.corrcoef(k.tb_over.fillna(0), k.conversion)[0, 1]
    ax.text(0.97, 0.03, f"$r$ = {r:.2f}", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=7, color=INK2, path_effects=HALO)
    ax.set_xlabel("Tiebreak overperformance (pp)")
    ax.set_ylabel("Match conversion (wins per 100 matches)")
    save(fig, "figS6")


# ---------------------------------------------------------------- Figure 4 (merged)
def fig4():
    c = pd.read_csv(RES / "data" / "atp_players_career.csv")
    s = pd.read_csv(RES / "single_p.csv")
    e = pd.read_csv(RES / "data" / "empirical_conversion.csv")
    cur = pd.read_csv(RES / "data" / "conversion_curve.csv")
    share5 = c.share_bo5.mean()
    t3 = s[s.format == "tennis_bo3"].set_index("p").p_win_exact
    t5 = s[s.format == "tennis_bo5"].set_index("p").p_win_exact
    mix = (1 - share5) * t3 + share5 * t5
    fig = plt.figure(figsize=(DOUBLE, 0.95 * DOUBLE))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.55], hspace=0.28)
    top = outer[0].subgridspec(1, 2, wspace=0.32)
    low = outer[1].subgridspec(2, 2, height_ratios=[1.0, 0.65], hspace=0.12,
                               wspace=0.32)
    a = fig.add_subplot(top[0, 0]); b = fig.add_subplot(top[0, 1])
    a.plot(mix.index, mix.values, color=MUTED, lw=1.1, zorder=2,
           label="i.i.d. model")
    a.scatter(c.p, c.win_rate, s=7, color=BLUE, alpha=0.75, lw=0.3,
              edgecolor="white", zorder=3, label="ATP players (≥ 200 matches)")
    off_a = {"Novak Djokovic": (10, 14), "Rafael Nadal": (14, 2),
             "Roger Federer": (12, -10), "John Isner": (8, -12),
             "Fabio Fognini": (-8, 16)}
    for n, off in off_a.items():
        q = c[c.player == n]
        if len(q):
            q = q.iloc[0]
            label(a, short(n), (q.p, q.win_rate), off,
                  ha="left" if off[0] > 0 else "right", leader=True)
    a.set_xlim(0.46, 0.56); a.set_ylim(0.2, 0.95)
    a.set_xlabel("Share of points won, $p$"); a.set_ylabel("Share of matches won")
    a.legend(loc="upper left"); panel(a, "a")
    b.axhline(0, color=AXIS, lw=0.8)
    b.scatter(c.p, 100 * c.conversion, s=7, color=BLUE, alpha=0.75, lw=0.3,
              edgecolor="white", zorder=3)
    for n, off in {"Novak Djokovic": (6, 8), "Rafael Nadal": (6, 6),
                   "Roger Federer": (6, -6), "John Isner": (6, -2),
                   "Fabio Fognini": (-6, 8)}.items():
        q = c[c.player == n]
        if len(q):
            q = q.iloc[0]
            label(b, short(n), (q.p, 100 * q.conversion), off,
                  ha="left" if off[0] > 0 else "right", leader=True)
    b.set_xlim(0.46, 0.56)
    b.set_xlabel("Share of points won, $p$")
    b.set_ylabel("Match conversion (wins per 100 matches\nabove those implied by points)")
    panel(b, "b")
    for j, bo in enumerate((3, 5)):
        ax = fig.add_subplot(low[0, j]); dx = fig.add_subplot(low[1, j], sharex=ax)
        g = e[(e.best_of == bo) & e.fb.between(0.43, 0.57)]
        cc = cur[(cur.best_of == bo) & (cur.f != 0.5)
                 & cur.f.between(0.43, 0.57)].sort_values("f")
        ax.plot(cc.f, cc.p_win_given_f, color=MUTED, lw=1.2, zorder=2,
                label="i.i.d. model")
        err = np.sqrt(g.p_win_obs * (1 - g.p_win_obs) / g.n)
        ax.errorbar(g.fb, g.p_win_obs, yerr=1.96 * err, fmt="o", ms=3,
                    color=BLUE, mec="white", mew=0.5, elinewidth=0.7,
                    capsize=0, zorder=3, label="ATP matches")
        ax.axvline(0.5, color=AXIS, lw=0.8)
        ax.set_title(f"Best of {bo} sets", color=INK)
        plt.setp(ax.get_xticklabels(), visible=False)
        if j == 0:
            ax.set_ylabel("Probability of\nwinning the match")
            ax.legend(loc="upper left")
        panel(ax, "cd"[j])
        dx.axhline(0, color=MUTED, lw=1.0); dx.axvline(0.5, color=AXIS, lw=0.8)
        dx.errorbar(g.fb, 100 * (g.p_win_obs - g.p_win_iid), yerr=196 * err,
                    fmt="o", ms=3, color=BLUE, mec="white", mew=0.5,
                    elinewidth=0.7, capsize=0, zorder=3)
        dx.set_ylim(-6, 6)
        dx.set_xlabel("Share of points won in the match, $f$")
        if j == 0:
            dx.set_ylabel("Observed − i.i.d.\n(pp)")
        panel(dx, "ef"[j])
    save(fig, "fig4")


# ---------------------------------------------------------------- Figure 6 (beyond Federer)
def fig6():
    b = pd.read_csv(RES / "data" / "beyond_players.csv")
    sc = pd.read_csv(RES / "data" / "set_scores_examples.csv")
    fig = plt.figure(figsize=(DOUBLE, 0.95 * DOUBLE))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], hspace=0.42,
                          wspace=0.55)
    a = fig.add_subplot(gs[:, 0])
    bb = fig.add_subplot(gs[0, 1])
    cc = fig.add_subplot(gs[1, 1])

    s = b.sort_values("net", ascending=False)
    rows = pd.concat([s.head(10), s.tail(10)])
    ys = list(range(21, 11, -1)) + list(range(10, 0, -1))
    for y, q in zip(ys, rows.itertuples()):
        col = BLUE if q.net > 0 else RED
        a.barh(y, q.net, height=0.66, color=col, edgecolor="white",
               linewidth=0.6, zorder=3)
        a.plot([q.net - 1.96 * q.net_sd, q.net + 1.96 * q.net_sd], [y, y],
               color=INK, lw=0.7, zorder=4)
    a.axvline(0, color=INK2, lw=0.8, zorder=2)
    a.axhline(11, color=AXIS, lw=0.6, ls=":")
    a.set_yticks(ys); a.set_yticklabels([display(n) for n in rows.player])
    a.set_ylim(0.3, 22.9); a.grid(axis="y", visible=False)
    a.text(1, 22.3, "Won more than their points imply", va="center",
           ha="left", fontsize=6.5, color=BLUE, fontweight="bold")
    a.text(-1, 10.78, "Won fewer than their points imply", va="center",
           ha="right", fontsize=6.5, color=RED, fontweight="bold")
    a.set_xlabel("Close matches won above (or below) the\ni.i.d. expectation, career total")
    panel(a, "a")

    bb.axhline(0.5, color=AXIS, lw=0.8); bb.axvline(0.5, color=AXIS, lw=0.8)
    bb.fill_between([0.475, 0.5], 0.5, 0.62, color=BLUE, alpha=0.08, lw=0)
    bb.text(0.4757, 0.615, "won most matches with\nfewer than half of the points",
            fontsize=6.3, color=INK2, va="top")
    other = b[~b.career_paradox]
    bb.scatter(other.p, other.win_rate, s=7, color=MUTED, alpha=0.6, lw=0,
               zorder=3)
    cp = b[b.career_paradox]
    bb.scatter(cp.p, cp.win_rate, s=12, color=BLUE, lw=0.4, edgecolor="white",
               zorder=4)
    for n, off in (("Fabio Fognini", (-14, 14)), ("Alexander Bublik", (16, 10)),
                   ("Alexander Volkov", (-14, 10))):
        q = b[b.player == n]
        if len(q):
            q = q.iloc[0]
            label(bb, short(n), (q.p, q.win_rate), off,
                  ha="left" if off[0] > 0 else "right", leader=True)
    bb.set_xlim(0.475, 0.525); bb.set_ylim(0.38, 0.62)
    bb.set_xlabel("Share of points won, $p$")
    bb.set_ylabel("Share of matches won")
    panel(bb, "b")

    cc.axhline(0, color=AXIS, lw=0.8); cc.axvline(0, color=AXIS, lw=0.8)
    cc.scatter(b.margin_asym, b.net_per100, s=7, color=BLUE, alpha=0.75,
               lw=0.3, edgecolor="white", zorder=3)
    for n, off in (("Fabio Fognini", (-8, 8)), ("Roger Federer", (8, -6)),
                   ("John Isner", (8, 6)), ("Nikoloz Basilashvili", (8, -2))):
        q = b[b.player == n]
        if len(q):
            q = q.iloc[0]
            label(cc, short(n), (q.margin_asym, q.net_per100), off,
                  ha="left" if off[0] > 0 else "right", leader=True)
    rr = np.corrcoef(b.margin_asym, b.net_per100)[0, 1]
    cc.text(0.97, 0.03, f"$r$ = {rr:.2f}", transform=cc.transAxes, ha="right",
            va="bottom", fontsize=7, color=INK2, path_effects=HALO)
    cc.set_xlabel("Set-margin asymmetry, mean margin of sets lost\nminus sets won (games)")
    cc.set_ylabel("Close matches won above\nexpectation (per 100 matches)")
    panel(cc, "c")
    save(fig, "fig6")


def figS7():
    """Games won in lost sets: Fognini against three champions."""
    sc = pd.read_csv(RES / "data" / "set_scores_examples.csv")
    names = ["Fabio Fognini", "Roger Federer", "Rafael Nadal", "Novak Djokovic"]
    cols = [BLUE, ORANGE, AQUA, YELLOW]
    fig, ax = plt.subplots(figsize=(SINGLE * 1.3, SINGLE * 0.8))
    w = 0.2
    for k, (n, col) in enumerate(zip(names, cols)):
        g = sc[sc.player == n]
        ax.bar(g.games_won_in_lost_set + (k - 1.5) * w, 100 * g.share,
               width=w, color=col, edgecolor="white", linewidth=0.5,
               label=f"{n} ({int(g.n_lost_sets.iloc[0])} sets lost)", zorder=3)
    ax.set_xticks(range(7))
    ax.set_xticklabels(["0", "1", "2", "3", "4", "5", "6\n(6\u20137, 6\u20138)"])
    ax.set_xlabel("Games won in a lost set")
    ax.set_ylabel("Share of lost sets (%)")
    ax.legend(loc="upper left"); ax.grid(axis="x", visible=False)
    save(fig, "figS7")


def figS8():
    """Robustness to the serve."""
    cur = pd.read_csv(RES / "data" / "conversion_curve.csv")
    sc = pd.read_csv(RES / "data" / "serve_curve.csv")
    sp = pd.read_csv(RES / "data" / "serve_players.csv")
    S = json.loads((RES / "data" / "serve_robustness.json").read_text())
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(DOUBLE, 0.36 * DOUBLE))
    g = cur[(cur.best_of == 3) & (cur.f != 0.5) & cur.f.between(0.44, 0.56)]
    a.plot(g.f, g.p_win_given_f, color=MUTED, lw=1.4, label="i.i.d. (no serve)")
    for gm, col, lab in ((1.175, BLUE, "serve, low dominance"),
                         (1.425, ORANGE, "serve, high dominance")):
        h = sc[(sc.best_of == 3) & np.isclose(sc.g, gm) & sc.f.between(0.44, 0.56)
               & (sc["size"] >= 200)]
        a.plot(h.f, h["sum"] / h["size"], color=col, lw=1.2, label=lab)
    a.axvline(0.5, color=AXIS, lw=0.8)
    a.set_xlabel("Share of points won, $f$"); a.set_ylabel("P(win | $f$), best of 3")
    a.legend(loc="lower right"); panel(a, "a")
    labs = ["All", "Best of 3", "Best of 5"]
    keys = ["excess_all", "excess_bo3", "excess_bo5"]
    x = np.arange(3)
    obs = [S[k]["observed"] / S[k]["matches"] * 100 for k in keys]
    ei = [S[k]["expected_iid"] / S[k]["matches"] * 100 for k in keys]
    es = [S[k]["expected_s"] / S[k]["matches"] * 100 for k in keys]
    b.bar(x - 0.25, obs, 0.24, color=BLUE, edgecolor="white", label="observed", zorder=3)
    b.bar(x, ei, 0.24, color=MUTED, edgecolor="white", label="expected, i.i.d.", zorder=3)
    b.bar(x + 0.25, es, 0.24, color=ORANGE, edgecolor="white", label="expected, with serve", zorder=3)
    b.set_xticks(x); b.set_xticklabels(labs); b.grid(axis="x", visible=False)
    b.set_ylabel("Matches won with fewer points (%)"); b.set_ylim(3, 5.3)
    b.legend(loc="upper left"); panel(b, "b")
    c.plot([-35, 35], [-35, 35], color=AXIS, lw=0.8)
    c.scatter(sp.net, sp.net_s, s=7, color=BLUE, alpha=0.75, lw=0.3, edgecolor="white", zorder=3)
    for n, off in (("Fabio Fognini", (-8, 8)), ("John Isner", (8, -6)),
                   ("Roger Federer", (8, -4))):
        q = sp[sp.player == n]
        if len(q):
            q = q.iloc[0]
            label(c, short(n), (q.net, q.net_s), off,
                  ha="left" if off[0] > 0 else "right", leader=True)
    rr = np.corrcoef(sp.net, sp.net_s)[0, 1]
    c.text(0.97, 0.03, f"$r$ = {rr:.3f}", transform=c.transAxes, ha="right", va="bottom",
           fontsize=7, color=INK2, path_effects=HALO)
    c.set_xlabel("Close match balance, i.i.d."); c.set_ylabel("Close match balance, with serve")
    panel(c, "c")
    fig.tight_layout(w_pad=1.8)
    save(fig, "figS8")


# ---------------------------------------------------------------- SI figures
def figS1():
    z = pd.read_csv(RES / "exact_zoom.csv")
    cases = [("tennis_bo3", "game"), ("tennis_bo3", "set"),
             ("badminton", "game"), ("volleyball", "game"),
             ("table_tennis_bo5", "game"), ("table_tennis_bo5", "match")]
    title = {"tennis_bo3": "Tennis bo3", "badminton": "Badminton",
             "volleyball": "Volleyball", "table_tennis_bo5": "Table tennis bo5"}
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 0.7 * DOUBLE))
    for k, (f, lv) in enumerate(cases):
        ax = axes.ravel()[k]
        g = z[(z.format == f) & (z.level == lv) & (z.perspective == "own")]
        im = _map(ax, g, f"{title[f]}, {lv if f.startswith('tennis') else ('set' if lv == 'game' else lv)}")
        ax.set_aspect("auto")
        ax.set_xlabel("$p_1$"); ax.set_ylabel("$p_2$")
        panel(ax, "abcdef"[k])
    cax = fig.add_axes([0.93, 0.3, 0.012, 0.4])
    cb = fig.colorbar(im, cax=cax); cb.outline.set_visible(False)
    cb.set_label("$P$", fontsize=7)
    fig.subplots_adjust(left=0.08, right=0.9, top=0.94, bottom=0.08,
                        wspace=0.35, hspace=0.45)
    save(fig, "figS1")


def figS2():
    g = pd.read_csv(RES / "crucial_grid.csv")
    sel = (g.format == "tennis_bo3") & (g.perspective == "both")
    seq = LinearSegmentedColormap.from_list(
        "blues", ["#f0efec", "#b7d3f6", "#6da7ec", "#2a78d6", "#184f95",
                  "#0d366b"])
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 0.36 * DOUBLE))
    for j, lv in enumerate(("game", "set", "match")):
        h = g[sel & (g.level == lv)]
        piv = h.pivot(index="p2", columns="p1", values="p_win_and_below")
        ax = axes[j]
        im = ax.pcolormesh(piv.columns, piv.index, piv.values, cmap=seq,
                           vmin=0, vmax=0.12, shading="nearest",
                           rasterized=True)
        ax.set_title(f"Crucial points: {lv}"); ax.set_aspect("equal")
        ax.grid(False); ax.set_xlabel("$p_1$")
        if j == 0:
            ax.set_ylabel("$p_2$")
        panel(ax, "abc"[j])
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("P(win the match with < 50% of its points)", fontsize=7)
    save(fig, "figS2")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig6_full(); fig6(); fig7()
    figS1(); figS2(); figS3(); figS4(); figS5(); figS6(); figS7(); figS8(); figS9()
