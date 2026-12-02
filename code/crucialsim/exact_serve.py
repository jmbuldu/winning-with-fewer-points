"""Exact match statistics with the serve, for the four sports.

Player A wins a point with probability p + sigma when he serves and
p - sigma when B serves, where p = p1 for ordinary points and p = p2 for
crucial points, and sigma is the advantage of the server (negative when
the receiver is favoured, as in volleyball).  For p1 = p2 = 1/2 the two
players are equivalent.  With sigma = 0 the model reduces to that of
`exact.py`.

Serve rules
    tennis        the server alternates every game; in a tie-break the
                  player due to serve serves the first point and the serve
                  then changes every two points; the tie-break counts as a
                  game for the alternation
    badminton     the winner of each rally serves the next one; the winner
                  of a game serves first in the next
    volleyball    the winner of each rally serves the next one; the first
                  serve alternates between sets, and the deciding set
                  starts with a toss
    table tennis  the serve changes every two points and, from 10-10, every
                  point; the first server alternates between games
Who serves first in the match is decided by a toss (average of both).

Main function
    match_stats_serve(fmt, p1, p2, sigma, level, perspective)
        -> dict(p_win, exp_pts_a, exp_pts_b, frac_points)
"""

from functools import lru_cache

import numpy as np

from .formats import LEVELS, RallyFormat, TennisFormat

_WIN = (1.0, 0.0, 0.0)
_LOSE = (0.0, 0.0, 0.0)
_PERIOD = {"fixed": 1, "tb": 4, "tt": 2, "winner": 1}


def _server(rule, k, last, s0, target):
    """True if A serves point number k (0-based) of the unit.  `last` is
    True / False if A / B won the previous point (None at the start)."""
    if rule == "fixed":
        return s0
    if rule == "tb":
        return s0 if ((k + 1) // 2) % 2 == 0 else not s0
    if rule == "tt":
        switch = 2 * (target - 1)
        if k < switch:
            return s0 if (k // 2) % 2 == 0 else not s0
        base = s0 if (switch // 2) % 2 == 0 else not s0
        return base if (k - switch) % 2 == 0 else not base
    if rule == "winner":
        return s0 if last is None else last
    raise ValueError(rule)


def _solve(M, B):
    """Gaussian elimination with partial pivoting for the small loop
    systems (much faster than LAPACK for 3x3 to 12x12 matrices)."""
    A = [list(map(float, r)) + list(map(float, b)) for r, b in zip(M, B)]
    n, m = len(A), B.shape[1]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(A[r][c]))
        A[c], A[piv] = A[piv], A[c]
        inv = 1.0 / A[c][c]
        rc = [x * inv for x in A[c]]
        A[c] = rc
        for r in range(n):
            if r != c and A[r][c] != 0.0:
                f = A[r][c]
                A[r] = [x - f * y for x, y in zip(A[r], rc)]
    return np.array([row[n:n + m] for row in A])


def _unit(target, cap, closes_a, closes_b, p1, p2, sigma, level,
          perspective, rule, s0):
    """Race to `target` points (win by two, optional cap) from 0-0 with the
    serve.  Returns (u, ea, eb) as `exact._unit`."""
    crucial_a = level != "none" and level in closes_a
    crucial_b = (level != "none" and level in closes_b
                 and perspective == "both")

    def closes(x, y):
        nxt = x + 1
        return (nxt >= target and nxt - y >= 2) or (cap is not None
                                                     and nxt == cap)

    def won(a, b):
        return (a >= target and a - b >= 2) or (cap is not None and a == cap)

    def prob(a, b, last):
        crucial = (crucial_a and closes(a, b)) or (crucial_b and closes(b, a))
        p = p2 if crucial else p1
        q = p + sigma if _server(rule, a + b, last, s0, target) else p - sigma
        return min(max(q, 0.0), 1.0)

    d = target - 1
    if cap is None:
        # Deuce loop.  A state is (a - b, phase), where the phase fixes the
        # server: k mod 4 in a tie-break, k mod 2 in table tennis, the
        # winner of the last point in the rally sports.
        if rule == "winner":
            phases = (True, False)
        else:
            phases = tuple(range(_PERIOD[rule]))
        states = [(df, ph) for df in (-1, 0, 1) for ph in phases]
        index = {s: i for i, s in enumerate(states)}
        n = len(states)
        T = np.zeros((n, n))
        c_win, c_pa, c_pb = np.zeros(n), np.zeros(n), np.zeros(n)
        reachable = np.zeros(n, bool)
        for (df, ph), i in index.items():
            if rule == "winner":
                if df != 0 and ph != (df > 0):
                    continue            # the leader won the last point
                k, last = 2 * d + abs(df), ph
            else:
                per = _PERIOD[rule]
                k = next((k for k in range(2 * d + abs(df), 2 * d + 8)
                          if k % per == ph and (k - df) % 2 == 0), None)
                if k is None:
                    continue
                last = None
            reachable[i] = True
            a, b = d + max(df, 0), d + max(-df, 0)
            a, b = a + (k - a - b) // 2, b + (k - a - b) // 2
            q = prob(a, b, last)

            def nxt(df2, a_won):
                if rule == "winner":
                    return index[(df2, a_won)]
                return index[(df2, (ph + 1) % _PERIOD[rule])]

            c_pa[i], c_pb[i] = q, 1 - q
            if df == 1:
                c_win[i] = q
            else:
                T[i, nxt(df + 1, True)] += q
            if df != -1:
                T[i, nxt(df - 1, False)] += 1 - q
        M = np.eye(n) - T
        M[~reachable] = 0
        M[~reachable, ~reachable] = 1
        rhs = np.column_stack([np.where(reachable, c, 0)
                               for c in (c_win, c_pa, c_pb)])
        sol = _solve(M, rhs)
        loop = {key: sol[:, j] for j, key in enumerate(("u", "ea", "eb"))}

        def loop_value(a, b, last):
            df = a - b
            ph = last if rule == "winner" else (a + b) % _PERIOD[rule]
            i = index[(df, ph)]
            return (loop["u"][i], loop["ea"][i], loop["eb"][i])

    @lru_cache(maxsize=None)
    def f(a, b, last):
        if won(a, b):
            return _WIN
        if won(b, a):
            return _LOSE
        if cap is None and a >= d and b >= d:
            return loop_value(a, b, last)
        q = prob(a, b, last)
        wa, xa, ya = f(a + 1, b, True)
        wb, xb, yb = f(a, b + 1, False)
        return (q * wa + (1 - q) * wb,
                q * (1 + xa) + (1 - q) * xb,
                q * ya + (1 - q) * (1 + yb))

    return f(0, 0, None)


def _combine(u, ea, eb, won, lost):
    return (u * won[0] + (1 - u) * lost[0],
            ea + u * won[1] + (1 - u) * lost[1],
            eb + u * won[2] + (1 - u) * lost[2])


def _avg(x, y):
    return tuple(0.5 * (a + b) for a, b in zip(x, y))


def match_stats_serve(fmt, p1, p2=None, sigma=0.0, level="none",
                      perspective="both"):
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}")
    p2 = p1 if p2 is None else p2
    args = (p1, p2, sigma, level, perspective)
    if isinstance(fmt, TennisFormat):
        pw, ea, eb = _tennis(fmt, *args)
    elif isinstance(fmt, RallyFormat):
        pw, ea, eb = _rally(fmt, *args)
    else:
        raise TypeError(f"unknown format {fmt!r}")
    return {"p_win": pw, "exp_pts_a": ea, "exp_pts_b": eb,
            "frac_points": ea / (ea + eb)}


def _rally(fmt, p1, p2, sigma, level, perspective):
    need = fmt.sets_to_win
    deciding = 2 * need - 2
    rule = "tt" if fmt.sport == "table_tennis" else "winner"

    @lru_cache(maxsize=None)
    def match(sa, sb, first):
        if sa == need:
            return _WIN
        if sb == need:
            return _LOSE
        if fmt.sport == "volleyball" and sa + sb == deciding and \
                first is not None:
            return _avg(match(sa, sb, None), match(sa, sb, None))
        if first is None:               # toss
            return _avg(match_set(sa, sb, True), match_set(sa, sb, False))
        return match_set(sa, sb, first)

    @lru_cache(maxsize=None)
    def match_set(sa, sb, first):
        target = fmt.final_set_target if sa + sb == deciding \
            else fmt.set_target
        ca = {"game", "set"} | ({"match"} if sa + 1 == need else set())
        cb = {"game", "set"} | ({"match"} if sb + 1 == need else set())
        u, ea, eb = _unit(target, fmt.cap, ca, cb, p1, p2, sigma, level,
                          perspective, rule, first)
        if fmt.sport == "badminton":
            nw, nl = True, False        # the winner serves first
        else:
            nw = nl = not first         # alternation between sets
        return _combine(u, ea, eb, match(sa + 1, sb, nw),
                        match(sa, sb + 1, nl))

    return _avg(match_set(0, 0, True), match_set(0, 0, False))


def _tennis(fmt, p1, p2, sigma, level, perspective):
    need = fmt.sets_to_win
    deciding = 2 * need - 2
    T = fmt.set_target

    def set_won(x, y):
        return x >= T and x - y >= 2

    @lru_cache(maxsize=None)
    def match(sa, sb, srv):
        if sa == need:
            return _WIN
        if sb == need:
            return _LOSE
        match_a = sa + 1 == need
        match_b = sb + 1 == need
        tb_target = fmt.final_tiebreak_target if sa + sb == deciding \
            else fmt.tiebreak_target

        @lru_cache(maxsize=None)
        def games(ga, gb, s):
            # s: A serves this game; the first game of the next set is
            # served by the receiver of the last game of this one.
            if ga == T + 1 or set_won(ga, gb):
                return match(sa + 1, sb, s)
            if gb == T + 1 or set_won(gb, ga):
                return match(sa, sb + 1, s)
            if ga == fmt.tiebreak_at and gb == fmt.tiebreak_at:
                ca = {"game", "set"} | ({"match"} if match_a else set())
                cb = {"game", "set"} | ({"match"} if match_b else set())
                u, ea, eb = _unit(tb_target, None, ca, cb, p1, p2, sigma,
                                  level, perspective, "tb", s)
                return _combine(u, ea, eb, match(sa + 1, sb, not s),
                                match(sa, sb + 1, not s))
            ca, cb = {"game"}, {"game"}
            if set_won(ga + 1, gb):
                ca |= {"set"} | ({"match"} if match_a else set())
            if set_won(gb + 1, ga):
                cb |= {"set"} | ({"match"} if match_b else set())
            u, ea, eb = _unit(fmt.game_target, None, ca, cb, p1, p2, sigma,
                              level, perspective, "fixed", s)
            return _combine(u, ea, eb, games(ga + 1, gb, not s),
                            games(ga, gb + 1, not s))

        return games(0, 0, srv)

    return _avg(match(0, 0, True), match(0, 0, False))
