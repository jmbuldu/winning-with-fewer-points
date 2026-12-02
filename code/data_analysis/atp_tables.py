"""Build the player-match table from Sackmann's ATP match files.

Each ATP match row (winner / loser) becomes two player-match rows, one per
player, with the points he played and won on serve and on return, and the
break points he played and won on serve (faced / saved) and on return
(opponent's break points faced / converted).

Only tour-level singles with complete serve statistics are kept, for the
complete seasons 1991-2025 (point statistics start in 1991).

Output: results/data/atp_player_matches.csv
"""

from pathlib import Path
import glob

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "atp"
OUT = ROOT / "results" / "data"
FIRST, LAST = 1991, 2025

STATS = ["svpt", "1stWon", "2ndWon", "bpSaved", "bpFaced", "SvGms"]


def load_matches():
    frames = []
    for y in range(FIRST, LAST + 1):
        d = pd.read_csv(DATA / f"atp_matches_{y}.csv", low_memory=False)
        d["season"] = y
        frames.append(d)
    m = pd.concat(frames, ignore_index=True)
    need = [f"{s}_{c}" for s in "wl" for c in STATS]
    ok = m[need].notna().all(axis=1) & (m.w_svpt > 0) & (m.l_svpt > 0)
    # Retirements and walkovers do not finish the match.
    finished = ~m.score.astype(str).str.contains("RET|W/O|DEF|unfinished",
                                                 case=False, regex=True)
    m = m[ok & finished].copy()
    m["match_key"] = m.tourney_id.astype(str) + "_" + m.match_num.astype(str)
    return m


def player_rows(m):
    """Two rows per match, from the point of view of each player."""
    out = []
    for me, op, won, mep, opp in (("w", "l", 1, "winner", "loser"),
                                  ("l", "w", 0, "loser", "winner")):
        sv_won = m[f"{me}_1stWon"] + m[f"{me}_2ndWon"]
        op_sv_won = m[f"{op}_1stWon"] + m[f"{op}_2ndWon"]
        r = pd.DataFrame({
            "match_key": m.match_key.values,
            "season": m.season.values,
            "tourney_date": m.tourney_date.values,
            "tourney_level": m.tourney_level.values,
            "surface": m.surface.values,
            "best_of": m.best_of.values,
            "player_id": m[f"{mep}_id"].values,
            "player": m[f"{mep}_name"].values,
            "opponent_id": m[f"{opp}_id"].values,
            "opponent": m[f"{opp}_name"].values,
            "rank": m[f"{mep}_rank"].values,
            "opp_rank": m[f"{opp}_rank"].values,
            "won": won,
            "sv_pts": m[f"{me}_svpt"].values,
            "sv_won": sv_won.values,
            "rt_pts": m[f"{op}_svpt"].values,
            "rt_won": (m[f"{op}_svpt"] - op_sv_won).values,
            # Break points against (on serve): faced, saved.
            "bp_sv_pts": m[f"{me}_bpFaced"].values,
            "bp_sv_won": m[f"{me}_bpSaved"].values,
            # Break points for (on return): opponent faced, not saved.
            "bp_rt_pts": m[f"{op}_bpFaced"].values,
            "bp_rt_won": (m[f"{op}_bpFaced"] - m[f"{op}_bpSaved"]).values,
        })
        out.append(r)
    r = pd.concat(out, ignore_index=True)
    r["pts"] = r.sv_pts + r.rt_pts
    r["pts_won"] = r.sv_won + r.rt_won
    r["bp_pts"] = r.bp_sv_pts + r.bp_rt_pts
    r["bp_won"] = r.bp_sv_won + r.bp_rt_won
    # Consistency filters (a few rows have impossible statistics).
    good = ((r.sv_won <= r.sv_pts) & (r.rt_won >= 0) & (r.rt_won <= r.rt_pts)
            & (r.bp_sv_won <= r.bp_sv_pts) & (r.bp_rt_won >= 0)
            & (r.bp_sv_pts <= r.sv_pts) & (r.bp_rt_pts <= r.rt_pts))
    bad_keys = set(r.loc[~good, "match_key"])
    return r[~r.match_key.isin(bad_keys)].reset_index(drop=True), len(bad_keys)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = load_matches()
    r, n_bad = player_rows(m)
    r.to_csv(OUT / "atp_player_matches.csv", index=False)
    print(f"{len(m)} matches with full statistics, {n_bad} removed as "
          f"inconsistent; {len(r)} player-match rows; "
          f"{r.player_id.nunique()} players")


if __name__ == "__main__":
    main()
