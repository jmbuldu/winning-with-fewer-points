"""Scoring formats of the four sports.

Every sport is described by a small frozen dataclass.  Tennis has three
scoring levels (game, set, match); the rally-scoring sports have two (set,
match), where "set" is the unit that each federation calls a game
(badminton, table tennis) or a set (volleyball).

All formats assume that player A wins every point independently, with a
probability that depends only on whether the point is crucial (p2) or not
(p1).  The serve is not modelled.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class TennisFormat:
    name: str
    sets_to_win: int            # 2 for best of three, 3 for best of five
    game_target: int = 4        # points to win a game (win by two)
    set_target: int = 6         # games to win a set (win by two)
    tiebreak_at: int = 6        # tie-break played at 6-6
    tiebreak_target: int = 7    # points to win a tie-break (win by two)
    final_tiebreak_target: int = 7  # 10 for the Grand Slam final-set tie-break

    sport: str = "tennis"


@dataclass(frozen=True)
class RallyFormat:
    name: str
    sport: str
    sets_to_win: int            # sets (games) needed to win the match
    set_target: int             # points to win a set
    final_set_target: int       # points to win the deciding set
    cap: int | None = None      # sudden-death cap (badminton: 30)


TENNIS_BO3 = TennisFormat("tennis_bo3", sets_to_win=2)
TENNIS_BO5 = TennisFormat("tennis_bo5", sets_to_win=3)

# BWF: games to 21, win by two, capped at 30, best of three.
BADMINTON = RallyFormat("badminton", "badminton", sets_to_win=2,
                        set_target=21, final_set_target=21, cap=30)
# FIVB: sets to 25, win by two, best of five, fifth set to 15.
VOLLEYBALL = RallyFormat("volleyball", "volleyball", sets_to_win=3,
                         set_target=25, final_set_target=15)
# ITTF: games to 11, win by two, best of five (best of seven as a variant).
TABLE_TENNIS_BO5 = RallyFormat("table_tennis_bo5", "table_tennis",
                               sets_to_win=3, set_target=11,
                               final_set_target=11)
TABLE_TENNIS_BO7 = RallyFormat("table_tennis_bo7", "table_tennis",
                               sets_to_win=4, set_target=11,
                               final_set_target=11)

FORMATS = {f.name: f for f in (TENNIS_BO3, TENNIS_BO5, BADMINTON,
                               VOLLEYBALL, TABLE_TENNIS_BO5,
                               TABLE_TENNIS_BO7)}

# Crucial-point levels.  A point is crucial at level L when its winner
# (perspective "both": either player; "own": player A only) would close a
# scoring unit of level L or higher.  For rally sports "game" and "set" are
# the same level.
LEVELS = ("none", "game", "set", "match")
PERSPECTIVES = ("both", "own")
