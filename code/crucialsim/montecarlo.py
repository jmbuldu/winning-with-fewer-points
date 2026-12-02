"""Vectorised Monte Carlo simulation of matches.

All matches of a batch are played simultaneously: at each step every match
that is still running plays one point.  Each match carries its own p1 and
p2, so a whole (p1, p2) grid can be simulated in a single batch.

The result of `simulate` is a dict of arrays, one entry per match:
    a_wins   bool   player A won the match
    pts_a    int    points won by A
    pts_b    int    points won by B
    crucial  int    number of crucial points played
"""

import numpy as np

from .formats import LEVELS, PERSPECTIVES, RallyFormat, TennisFormat

_LEVEL_RANK = {name: i for i, name in enumerate(LEVELS)}


def _closes(pa, pb, target, cap=None):
    """True where the player with `pa` points closes the unit by winning
    the next point (first to `target`, win by two, optional sudden-death
    cap)."""
    nxt = pa + 1
    out = (nxt >= target) & (nxt - pb >= 2)
    if cap is not None:
        out |= nxt == cap
    return out


def _crucial_mask(level, perspective, close_a, close_b):
    """close_a / close_b: dict level -> bool array (A / B closes that level
    with the next point)."""
    if level == "none":
        return np.zeros_like(close_a["match"])
    a = close_a[level]
    if perspective == "own":
        return a
    return a | close_b[level]


def simulate(fmt, p1, p2=None, level="none", perspective="both",
             rng=None, max_steps=100_000):
    """Simulate len(p1) matches of format `fmt`.

    p1, p2 : float or array.  Probability that A wins a normal / crucial
             point.  If p2 is None, p2 = p1 (no crucial effect).
    level  : "none", "game", "set" or "match".
    perspective : "both" (points that either player can close) or "own"
             (points that A can close).
    """
    if level not in _LEVEL_RANK:
        raise ValueError(f"unknown level {level!r}")
    if perspective not in PERSPECTIVES:
        raise ValueError(f"unknown perspective {perspective!r}")
    rng = np.random.default_rng(rng)
    p1 = np.atleast_1d(np.asarray(p1, dtype=float))
    p2 = p1 if p2 is None else np.broadcast_to(
        np.asarray(p2, dtype=float), p1.shape)
    if isinstance(fmt, TennisFormat):
        return _simulate_tennis(fmt, p1, p2, level, perspective, rng,
                                max_steps)
    if isinstance(fmt, RallyFormat):
        return _simulate_rally(fmt, p1, p2, level, perspective, rng,
                               max_steps)
    raise TypeError(f"unknown format {fmt!r}")


def _result(a_wins, pts_a, pts_b, crucial):
    return {"a_wins": a_wins, "pts_a": pts_a, "pts_b": pts_b,
            "crucial": crucial}


def _simulate_rally(fmt, p1, p2, level, perspective, rng, max_steps):
    n = p1.size
    pa = np.zeros(n, np.int32)
    pb = np.zeros(n, np.int32)
    sa = np.zeros(n, np.int32)
    sb = np.zeros(n, np.int32)
    pts_a = np.zeros(n, np.int32)
    pts_b = np.zeros(n, np.int32)
    ncrucial = np.zeros(n, np.int32)
    a_wins = np.zeros(n, bool)
    active = np.arange(n)
    deciding = 2 * fmt.sets_to_win - 2   # sets played before the decider

    for _ in range(max_steps):
        if active.size == 0:
            break
        i = active
        target = np.where(sa[i] + sb[i] == deciding, fmt.final_set_target,
                          fmt.set_target)
        set_a = _closes(pa[i], pb[i], target, fmt.cap)
        set_b = _closes(pb[i], pa[i], target, fmt.cap)
        match_a = set_a & (sa[i] + 1 == fmt.sets_to_win)
        match_b = set_b & (sb[i] + 1 == fmt.sets_to_win)
        close_a = {"game": set_a, "set": set_a, "match": match_a}
        close_b = {"game": set_b, "set": set_b, "match": match_b}
        crucial = _crucial_mask(level, perspective, close_a, close_b)
        p = np.where(crucial, p2[i], p1[i])
        win = rng.random(i.size) < p

        ncrucial[i] += crucial
        pts_a[i] += win
        pts_b[i] += ~win
        pa[i] += win
        pb[i] += ~win
        won_a = win & set_a
        won_b = ~win & set_b
        ended = won_a | won_b
        sa[i] += won_a
        sb[i] += won_b
        pa[i[ended]] = 0
        pb[i[ended]] = 0

        finished = (won_a & match_a) | (won_b & match_b)
        a_wins[i[finished]] = (won_a & match_a)[finished]
        active = i[~finished]
    else:
        raise RuntimeError("max_steps reached")
    return _result(a_wins, pts_a, pts_b, ncrucial)


def _simulate_tennis(fmt, p1, p2, level, perspective, rng, max_steps):
    n = p1.size
    pa = np.zeros(n, np.int32)
    pb = np.zeros(n, np.int32)
    ga = np.zeros(n, np.int32)
    gb = np.zeros(n, np.int32)
    sa = np.zeros(n, np.int32)
    sb = np.zeros(n, np.int32)
    tb = np.zeros(n, bool)
    pts_a = np.zeros(n, np.int32)
    pts_b = np.zeros(n, np.int32)
    ncrucial = np.zeros(n, np.int32)
    a_wins = np.zeros(n, bool)
    active = np.arange(n)
    deciding = 2 * fmt.sets_to_win - 2

    for _ in range(max_steps):
        if active.size == 0:
            break
        i = active
        in_tb = tb[i]
        tb_target = np.where(sa[i] + sb[i] == deciding,
                             fmt.final_tiebreak_target, fmt.tiebreak_target)
        target = np.where(in_tb, tb_target, fmt.game_target)
        game_a = _closes(pa[i], pb[i], target)
        game_b = _closes(pb[i], pa[i], target)
        # Winning this game wins the set: either it is the tie-break, or
        # the games reach the set target with a two-game lead.
        set_a = game_a & (in_tb | ((ga[i] + 1 >= fmt.set_target)
                                   & (ga[i] + 1 - gb[i] >= 2)))
        set_b = game_b & (in_tb | ((gb[i] + 1 >= fmt.set_target)
                                   & (gb[i] + 1 - ga[i] >= 2)))
        match_a = set_a & (sa[i] + 1 == fmt.sets_to_win)
        match_b = set_b & (sb[i] + 1 == fmt.sets_to_win)
        close_a = {"game": game_a, "set": set_a, "match": match_a}
        close_b = {"game": game_b, "set": set_b, "match": match_b}
        crucial = _crucial_mask(level, perspective, close_a, close_b)
        p = np.where(crucial, p2[i], p1[i])
        win = rng.random(i.size) < p

        ncrucial[i] += crucial
        pts_a[i] += win
        pts_b[i] += ~win
        pa[i] += win
        pb[i] += ~win

        gwon_a = win & game_a
        gwon_b = ~win & game_b
        gend = gwon_a | gwon_b
        ga[i] += gwon_a
        gb[i] += gwon_b
        pa[i[gend]] = 0
        pb[i[gend]] = 0

        swon_a = win & set_a
        swon_b = ~win & set_b
        send = swon_a | swon_b
        sa[i] += swon_a
        sb[i] += swon_b
        ga[i[send]] = 0
        gb[i[send]] = 0
        tb[i[send]] = False
        # A game ended without ending the set: start a tie-break at 6-6.
        start_tb = gend & ~send & (ga[i] == fmt.tiebreak_at) \
            & (gb[i] == fmt.tiebreak_at)
        tb[i[start_tb]] = True

        finished = (swon_a & match_a) | (swon_b & match_b)
        a_wins[i[finished]] = (swon_a & match_a)[finished]
        active = i[~finished]
    else:
        raise RuntimeError("max_steps reached")
    return _result(a_wins, pts_a, pts_b, ncrucial)
