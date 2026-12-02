# crucialsim — point-to-match probabilities with crucial points

Monte Carlo and exact models of how the probability of winning a point
translates into the probability of winning a match in tennis, badminton,
volleyball and table tennis, when player A wins normal points with
probability `p1` and crucial points with probability `p2`.

Requirements: Python ≥ 3.10, numpy, pandas (scipy and matplotlib are not
needed).

## Scoring formats (`crucialsim/formats.py`)

| Format | Unit | Match |
|---|---|---|
| `tennis_bo3`, `tennis_bo5` | game to 4 points (win by two); set to 6 games (win by two), 7-point tie-break at 6-6 in every set | best of 3 / best of 5 sets |
| `badminton` | game to 21 (win by two), capped at 30 | best of 3 games |
| `volleyball` | set to 25 (win by two); fifth set to 15 | best of 5 sets |
| `table_tennis_bo5`, `table_tennis_bo7` | game to 11 (win by two) | best of 5 / best of 7 games |

The serve is not modelled: every point is won by A with the same
probability (p1 or p2), independently of the other points.

## Crucial points

A point is **crucial at level L** when the player who wins it closes a
scoring unit of level L or higher:

- `game`: the point closes a game (tennis) or a set/game (rally sports);
- `set`: the point closes a set (tennis only; identical to `game` for the
  rally sports);
- `match`: the point closes the match.

The levels are nested: a match point is also a set point and a game point.

- `perspective="both"` (main definition): the point is crucial if **either**
  player closes the unit by winning it. Player A plays it with `p2`, so `p2`
  applies both to converting A's own game/set/match points and to saving
  those of the opponent (e.g. break points against).
- `perspective="own"` (variant): only the points that A can close are
  crucial.

At deuce (40-40, 10-10, 24-24…) nobody can close the unit, so the point is
normal; at advantage it is crucial.

## Modules

- `crucialsim/montecarlo.py` — `simulate(fmt, p1, p2, level, perspective)`:
  vectorised simulation of many matches at once (each match can have its own
  p1, p2). Returns, per match, the winner, the points won by each player and
  the number of crucial points.
- `crucialsim/exact.py` — `win_probability(fmt, p1, p2, level, perspective)`:
  exact P(A wins the match) by dynamic programming on the score; the deuce
  loop is solved in closed form. Used to validate the Monte Carlo and for
  smooth maps.

## Scripts and outputs (`../results/`)

- `run_single_p.py` → `single_p.csv`: P(win match) against p ∈ [0, 1]
  (step 0.005), exact and Monte Carlo (20,000 matches per p), share of
  points won and points per match.
- `run_crucial_grid.py` → `crucial_grid.csv`: scan of (p1, p2) ∈ [0.02,
  0.98]² (step 0.02) for every format, level and perspective, 2,000 matches
  per cell. Columns are documented at the top of the script. `paradox` is
  True where A wins the match with probability > 0.5 while winning fewer
  than 50% of all points.

The grid excludes p = 0 and p = 1: with p1 = 1 and p2 = 0 (or the reverse)
a deuce never ends.

## Validation

The Monte Carlo agrees with the exact calculation for every sport, level
and perspective (deviations within sampling error, e.g. |z| < 2 with
200,000 matches per case; badminton re-checked with 2,000,000 matches), and
the exact tennis-game probability equals the classical closed form
p⁴(1 + 4q + 10q²) + 20p³q³·p²/(1 − 2pq).

Seeds are fixed in each script, so the outputs are reproducible.
