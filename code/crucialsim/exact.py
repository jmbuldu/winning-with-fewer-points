"""Exact match statistics by dynamic programming on the score.

The score is a Markov chain, so the probability that player A wins the
match, and the expected number of points won by each player, can be
computed exactly.  This is used to validate the Monte Carlo simulator and
to draw smooth (p1, p2) maps.

Within a scoring unit (a tennis game or tie-break, a rally-scoring set) the
higher-level score is fixed, so whether a point is crucial depends only on
the points of the unit and on which levels each player would close by
winning the unit.  The deuce loop of units without a cap is solved in
closed form.

Main functions
    win_probability(fmt, p1, p2, level, perspective) -> P(A wins)
    match_stats(fmt, p1, p2, level, perspective)
        -> dict(p_win, exp_pts_a, exp_pts_b, frac_points)
where frac_points = E[points of A] / E[all points], the share of points
that A wins over many matches (the analogue of Federer's 54%).
"""

from functools import lru_cache

import numpy as np

from .formats import LEVELS, RallyFormat, TennisFormat


def _unit(target, cap, closes_a, closes_b, p1, p2, level, perspective):
    """Race to `target` points (win by two, optional cap) from 0-0.

    Returns (u, ea, eb): probability that A wins the unit and expected
    points won by A and by B in it.

    closes_a / closes_b: set of levels that A / B closes by winning the
    unit.  A point is crucial when a player who can close the unit with it
    closes `level` (for "own", only player A counts)."""
    crucial_a = level != "none" and level in closes_a
    crucial_b = (level != "none" and level in closes_b
                 and perspective == "both")

    def closes(x, y):
        nxt = x + 1
        return (nxt >= target and nxt - y >= 2) or (cap is not None
                                                     and nxt == cap)

    def p_at(a, b):
        crucial = (crucial_a and closes(a, b)) or (crucial_b and closes(b, a))
        return p2 if crucial else p1

    def won(a, b):
        return (a >= target and a - b >= 2) or (cap is not None and a == cap)

    d = target - 1
    if cap is None:
        # Deuce loop: states D (tie), A (A one ahead), B (B one ahead).
        pd, pA, pB = p_at(d, d), p_at(d + 1, d), p_at(d, d + 1)
        # Unknowns x = (V_D, V_A, V_B) for each quantity; x = T x + c.
        T = np.array([[0.0, pd, 1 - pd],
                      [1 - pA, 0.0, 0.0],
                      [pB, 0.0, 0.0]])
        c_win = np.array([0.0, pA, 0.0])
        c_pa = np.array([pd, pA, pB])            # A wins the point
        c_pb = np.array([1 - pd, 1 - pA, 1 - pB])  # B wins the point
        M = np.eye(3) - T
        deuce = {k: np.linalg.solve(M, c) for k, c in
                 (("u", c_win), ("ea", c_pa), ("eb", c_pb))}
        deuce_state = {0: 0, 1: 1, -1: 2}

    @lru_cache(maxsize=None)
    def f(a, b):
        if won(a, b):
            return (1.0, 0.0, 0.0)
        if won(b, a):
            return (0.0, 0.0, 0.0)
        if cap is None and a >= d and b >= d:
            k = deuce_state[a - b]
            return (deuce["u"][k], deuce["ea"][k], deuce["eb"][k])
        p = p_at(a, b)
        wa, xa, ya = f(a + 1, b)
        wb, xb, yb = f(a, b + 1)
        return (p * wa + (1 - p) * wb,
                p * (1 + xa) + (1 - p) * xb,
                p * ya + (1 - p) * (1 + yb))

    return f(0, 0)


def _combine(u, ea, eb, won, lost):
    """Statistics of (unit, then the rest) given the rest after a won /
    lost unit.  Each statistic is a triple (P_win, E_a, E_b)."""
    return (u * won[0] + (1 - u) * lost[0],
            ea + u * won[1] + (1 - u) * lost[1],
            eb + u * won[2] + (1 - u) * lost[2])


_WIN = (1.0, 0.0, 0.0)
_LOSE = (0.0, 0.0, 0.0)


def match_stats(fmt, p1, p2=None, level="none", perspective="both"):
    """Exact P(A wins) and expected points of both players."""
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}")
    p2 = p1 if p2 is None else p2
    if isinstance(fmt, TennisFormat):
        pw, ea, eb = _tennis(fmt, p1, p2, level, perspective)
    elif isinstance(fmt, RallyFormat):
        pw, ea, eb = _rally(fmt, p1, p2, level, perspective)
    else:
        raise TypeError(f"unknown format {fmt!r}")
    return {"p_win": pw, "exp_pts_a": ea, "exp_pts_b": eb,
            "frac_points": ea / (ea + eb)}


def win_probability(fmt, p1, p2=None, level="none", perspective="both"):
    """Exact P(A wins the match) for scalar p1, p2."""
    return match_stats(fmt, p1, p2, level, perspective)["p_win"]


def _rally(fmt, p1, p2, level, perspective):
    need = fmt.sets_to_win
    deciding = 2 * need - 2

    @lru_cache(maxsize=None)
    def match(sa, sb):
        if sa == need:
            return _WIN
        if sb == need:
            return _LOSE
        target = fmt.final_set_target if sa + sb == deciding \
            else fmt.set_target
        ca = {"game", "set"} | ({"match"} if sa + 1 == need else set())
        cb = {"game", "set"} | ({"match"} if sb + 1 == need else set())
        u, ea, eb = _unit(target, fmt.cap, ca, cb, p1, p2, level,
                          perspective)
        return _combine(u, ea, eb, match(sa + 1, sb), match(sa, sb + 1))

    return match(0, 0)


def _tennis(fmt, p1, p2, level, perspective):
    need = fmt.sets_to_win
    deciding = 2 * need - 2
    T = fmt.set_target

    def set_won(x, y):
        return x >= T and x - y >= 2

    @lru_cache(maxsize=None)
    def match(sa, sb):
        if sa == need:
            return _WIN
        if sb == need:
            return _LOSE
        match_a = sa + 1 == need
        match_b = sb + 1 == need
        tb_target = fmt.final_tiebreak_target if sa + sb == deciding \
            else fmt.tiebreak_target
        after_win, after_loss = match(sa + 1, sb), match(sa, sb + 1)

        @lru_cache(maxsize=None)
        def games(ga, gb):
            # Statistics of the rest of the match from games (ga, gb).
            if ga == T + 1 or set_won(ga, gb):
                return after_win
            if gb == T + 1 or set_won(gb, ga):
                return after_loss
            if ga == fmt.tiebreak_at and gb == fmt.tiebreak_at:
                ca = {"game", "set"} | ({"match"} if match_a else set())
                cb = {"game", "set"} | ({"match"} if match_b else set())
                u, ea, eb = _unit(tb_target, None, ca, cb, p1, p2, level,
                                  perspective)
                return _combine(u, ea, eb, after_win, after_loss)
            ca, cb = {"game"}, {"game"}
            if set_won(ga + 1, gb):
                ca |= {"set"} | ({"match"} if match_a else set())
            if set_won(gb + 1, ga):
                cb |= {"set"} | ({"match"} if match_b else set())
            u, ea, eb = _unit(fmt.game_target, None, ca, cb, p1, p2, level,
                              perspective)
            return _combine(u, ea, eb, games(ga + 1, gb), games(ga, gb + 1))

        return games(0, 0)

    return match(0, 0)
