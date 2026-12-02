# Winning with fewer points: code and data

Code and processed data for the paper *Winning with fewer points: crucial points, the serve and
match outcomes in men's professional tennis* (Andrés Martín, Johann H. Martínez and
Javier M. Buldú).

A player wins ordinary points with probability `p1` and crucial points (those that close a game,
set or match) with probability `p2`. The code computes the probability of winning a match exactly
and by Monte Carlo simulation for tennis, badminton, volleyball and table tennis, characterises
the region where a player wins most matches with fewer than half of the points, and compares the
model with ATP match statistics (1991–2025) and Grand Slam point by point data (2011–2024).

## Layout

| Folder | Content |
|---|---|
| `code/crucialsim/` | Model: scoring formats, Monte Carlo simulator, exact Markov chain calculation, model with the serve |
| `code/run_*.py` | Model runs → `results/*.csv` |
| `code/data_analysis/` | Analysis of the ATP and Grand Slam data → `results/data/` |
| `code/make_figures.py`, `code/make_tables.py` | Figures of the Supplementary material (`figures/`) and `results/data/tables.json` |
| `revision/code/` | Analyses of the revised version: exact benchmark, benchmark with the serve, cluster-robust inference, shrinkage, persistence, multivariable model, prediction metrics, figures of the main text |
| `revision/results/`, `revision/figures/` | Their outputs |
| `results/` | Model results and processed data (`results/data/`) |
| `data/` | Raw data (not included, see below), with `SOURCE.txt` and `SHA256SUMS` |

## Data

The raw data were compiled by Jeff Sackmann (`tennis_atp` and `tennis_slam_pointbypoint`,
CC BY-NC-SA 4.0). The original repositories were withdrawn in September 2026. We used the
archival mirror https://github.com/Aneeshers/tennis-sackmann-archive (created on 25 June 2026),
at commit `83733587353df8a41f2fd4f516147d5aa83f5a8d`. To download it and check the files:

```bash
git clone https://github.com/Aneeshers/tennis-sackmann-archive.git /tmp/sackmann
git -C /tmp/sackmann checkout 83733587353df8a41f2fd4f516147d5aa83f5a8d
cp -r /tmp/sackmann/atp /tmp/sackmann/slam_pointbypoint data/
(cd data && shasum -a 256 -c SHA256SUMS)
```

The processed data in `results/` and `revision/results/` are derived from these files and are
released under the same licence (CC BY-NC-SA 4.0). `results/data/slam_points.csv` (295 MB) is not
included and is rebuilt by `code/data_analysis/slam_pbp.py`.

## Reproducing

Python ≥ 3.10 (`pip install -r requirements.txt`). The results of the paper were obtained with
Python 3.11.14, NumPy 1.26.4, pandas 2.2.0, SciPy 1.12.0 and Matplotlib 3.8.3. Random seeds are
fixed in the scripts.

```bash
cd code
python run_single_p.py && python run_exact_grid.py && python run_crucial_grid.py
python run_fig2_zoom.py && python run_serve_model.py
python data_analysis/atp_tables.py && python data_analysis/player_analysis.py
python data_analysis/slam_pbp.py && python data_analysis/slam_analysis.py
python data_analysis/history_stats.py && python data_analysis/rankings_stats.py
python data_analysis/beyond_federer.py && python data_analysis/windows.py
python data_analysis/robustness_serve.py
python make_tables.py && python make_figures.py

cd ../revision/code
python exact_benchmark.py          # exact benchmark under independent points
python serve_benchmark_exact.py    # main benchmark: serve correction anchored on the exact one
python revision_analyses.py        # robust inference, trends, pressure, players, confounders
python v3_numbers.py               # all numbers of the main text with the main benchmark
python make_figures_v3.py          # Figures 1-4 of the main text
```

## Licence

Code: MIT (see `LICENSE`). Processed data: CC BY-NC-SA 4.0, as the source data.
