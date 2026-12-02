"""Tennis with the serve: vectorised Monte Carlo simulation in which each
player wins the points he serves with his own probability.

Player A wins a point on his serve with probability sa and on B's serve
with probability 1 - sb.  The server alternates every game (a tie-break
counts as a game for the alternation); within a tie-break the player due
to serve serves the first point and the serve then changes every two
points.

Returned per match: a_wins, pts_a, pts_b, and the serve points played and
won by each player (sv_pts_a, sv_won_a, sv_pts_b, sv_won_b).
"""

import numpy as np

from .formats import TennisFormat


def simulate_serve(fmt, sa, sb, rng=None, max_steps=100_000):
    if not isinstance(fmt, TennisFormat):
        raise TypeError("serve model implemented for tennis only")
    rng = np.random.default_rng(rng)
    sa = np.atleast_1d(np.asarray(sa, float))
    sb = np.broadcast_to(np.asarray(sb, float), sa.shape)
    n = sa.size
    z = lambda dt=np.int32: np.zeros(n, dt)  # noqa: E731
    pa, pb, ga, gb, sA, sB = z(), z(), z(), z(), z(), z()
    tb = z(bool)
    a_serves_game = rng.random(n) < 0.5          # who serves the first game
    pts_a, pts_b = z(), z()
    sv_pts_a, sv_won_a, sv_pts_b, sv_won_b = z(), z(), z(), z()
    a_wins = z(bool)
    active = np.arange(n)
    deciding = 2 * fmt.sets_to_win - 2

    def closes(x, y, target):
        return (x + 1 >= target) & (x + 1 - y >= 2)

    for _ in range(max_steps):
        if active.size == 0:
            break
        i = active
        in_tb = tb[i]
        tb_target = np.where(sA[i] + sB[i] == deciding,
                             fmt.final_tiebreak_target, fmt.tiebreak_target)
        target = np.where(in_tb, tb_target, fmt.game_target)
        # server of this point
        k = pa[i] + pb[i]                         # points played in the unit
        first = a_serves_game[i]
        tb_server_is_first = ((k + 1) // 2) % 2 == 0
        a_serving = np.where(in_tb, np.where(tb_server_is_first, first, ~first),
                             first)
        p = np.where(a_serving, sa[i], 1 - sb[i])
        win = rng.random(i.size) < p

        sv_pts_a[i] += a_serving
        sv_won_a[i] += a_serving & win
        sv_pts_b[i] += ~a_serving
        sv_won_b[i] += (~a_serving) & (~win)
        pts_a[i] += win
        pts_b[i] += ~win

        game_a = closes(pa[i], pb[i], target) & win
        game_b = closes(pb[i], pa[i], target) & ~win
        pa[i] += win
        pb[i] += ~win
        gend = game_a | game_b
        set_a = game_a & (in_tb | ((ga[i] + 1 >= fmt.set_target)
                                   & (ga[i] + 1 - gb[i] >= 2)))
        set_b = game_b & (in_tb | ((gb[i] + 1 >= fmt.set_target)
                                   & (gb[i] + 1 - ga[i] >= 2)))
        ga[i] += game_a
        gb[i] += game_b
        pa[i[gend]] = 0
        pb[i[gend]] = 0
        a_serves_game[i[gend]] = ~a_serves_game[i[gend]]
        send = set_a | set_b
        sA[i] += set_a
        sB[i] += set_b
        ga[i[send]] = 0
        gb[i[send]] = 0
        tb[i[send]] = False
        start_tb = gend & ~send & (ga[i] == fmt.tiebreak_at) \
            & (gb[i] == fmt.tiebreak_at)
        tb[i[start_tb]] = True
        fin = (set_a & (sA[i] == fmt.sets_to_win)) | \
              (set_b & (sB[i] == fmt.sets_to_win))
        a_wins[i[fin]] = (sA[i] == fmt.sets_to_win)[fin]
        active = i[~fin]
    else:
        raise RuntimeError("max_steps reached")
    return {"a_wins": a_wins, "pts_a": pts_a, "pts_b": pts_b,
            "sv_pts_a": sv_pts_a, "sv_won_a": sv_won_a,
            "sv_pts_b": sv_pts_b, "sv_won_b": sv_won_b}
