# making_the_graph

Notebooks and scripts live at the top level and are run from this folder
(all paths inside them are relative to here).

```
data/
  colorado/        MERIT rasters (.tif), WQ measurements, station tables
  chattahoochee/   MERIT rasters, basin/HUC8 geojson, hourly WQ + station metadata
  usgs/            USGS download plans/audits, combined hourly CSVs,
                   and per-station folders (raw, hourly, cleaned, final_wq_*)
  benchmark_data/  model-ready inputs for the benchmark (static/fourier dfs, laplacians)
graphs/
  colorado/        NetworkX graphs (.pkl / .graphml): full, largest component, compressed variants
  chattahoochee/   Chattahoochee graphs (full, compressed 10px/100px, structural)
results/           model result CSVs (LOO, Laplacian vs linear, ...) + benchmark_results/
figures/           plots (.png) and the interactive map HTML
docs/              slides (beamer PDF)
share/             bundles prepared for sharing with the lab
```

## Map site (`index.html`)

Built by `Interactive_River_Network_Map_Toggle.ipynb` (Colorado & Chattahoochee,
compressed ⇄ uncompressed). After rebuilding it, run the tests:

```
python -m pytest                   # all 28 tests (~25 s)
python -m pytest -m "not browser"  # static checks only (~2 s)
```

Needs `pytest` and `networkx`; the browser tests also need Playwright
(`pip install playwright && playwright install chromium`) and an internet connection,
and are skipped without them. The Anaconda Python on this machine already has everything.

## Whole-basin and upper-basin retraining

Run the full comparison on the lab server using its existing benchmark Python
environment. From `making_the_graph`:

```sh
PYTHON=../.venv/bin/python bash run_basin_comparison.sh
```

The driver starts all ten basin–target jobs together by default and divides the
128-thread budget among them. In both arms, all eight models rerun nested
leave-one-node-out validation with the main benchmark's feature and tuning grids. The upper arm uses
the report's four subbasins above Lees Ferry, including the San Juan. Lower Colorado
and Verde observations are excluded before creating the upper arm's folds.

Run individual models across both basins and all five targets with these flags:

```sh
PYTHON=../.venv/bin/python bash run_basin_comparison.sh --graph-only
PYTHON=../.venv/bin/python CPU_BUDGET=64 bash run_basin_comparison.sh --gb-only
PYTHON=../.venv/bin/python CPU_BUDGET=64 bash run_basin_comparison.sh --rf-only
```

Use separate tmux sessions for the boosting and forest runs. With `CPU_BUDGET=64`
per session, both can run together on the 128-thread server. A single session
can use the default `CPU_BUDGET=128`. `THREADS` optionally caps threads per job.
The model-only runs use the same nested validation and tuning grids and write to
`results/basin_comparison_graph_only/`, `results/basin_comparison_gb_only/`, or
`results/basin_comparison_rf_only/` by default.

Use `--without-trees` for the six remaining models (mean baseline, OLS, Ridge,
Elastic Net, Spline GAM, and Graph-Laplacian). Its default output directory is
`results/basin_comparison_without_trees/`. When starting all three groups
together, split the CPU budget across their sessions. For example, give 44
threads each to boosting and forest and 40 to the remaining models.

`results/basin_comparison/comparison.csv` gives the whole-basin score, the
whole-basin fit scored on upper-basin rows, and the upper-basin fit scored on those
same rows. `retraining_delta_r2` and `retraining_delta_rmse` compare the two fits
on those matched rows. `upper_station_comparison.csv` gives per-node RMSE changes.
Detailed benchmark outputs and per-target logs are in the same directory.

Rerun the same command after a failed job to reuse completed targets. For a fresh
run or after changing code, data or dependencies, pass a new output directory as
the final argument, after the model flag if used.

## Graph penalty experiments

From `making_the_graph` on the server, run these independent graph-only
experiments in separate tmux sessions:

```sh
tmux new -d -s graph-anchor '../.venv/bin/python run_graph_penalty_test.py anchor'
tmux new -d -s graph-confluence '../.venv/bin/python run_graph_penalty_test.py confluence'
tmux new -d -s graph-huber '../.venv/bin/python run_graph_penalty_test.py huber'
```

Each session can launch up to 42 single-threaded benchmark workers. Workers
run different arms, targets, basins and splits concurrently. By default the
three sessions queue 200 jobs across all five water-quality targets. They test
both basins under station and subbasin holdout, with nested tuning in every
fold. For a smaller run, append `--targets 'Specific conductance' pH` or
specify another subset. Use `--workers` to change a session's CPU budget.

- `anchor` compares the usual graph, two strengths of offset shrinkage, and
  the same regression with offsets set to zero.
- `confluence` compares the unweighted graph, drainage-area-weighted pairwise
  smoothing, and the same weights with half the tributary-contrast penalty.
  It uses the current network and records the shared Roaring Fork gauge
  mapping for review.
- `huber` compares the unweighted quadratic graph with two Huber thresholds
  on the physical compressed reaches. Thresholds use the standard deviation
  of training-node means, recalculated inside every fold.

Each writes `comparison.csv`, `station_comparison.csv`, and individual logs
under `results/graph_penalty_tests/<experiment>/`. The scores pair identical
held-out rows and include a sensitivity check that removes Dolores near Cisco
from scoring. Rerun the same command to reuse completed jobs. Use `--out` for
a fresh directory after code or data changes.

### Upper Basin excluding the San Juan

Pass `--upper-minus-san-juan` before the model option to train and score only
on the remaining Upper Basin nodes. The driver runs all five targets concurrently
when the CPU budget permits. For example, run these from the project directory
on the server, splitting its 128 threads across independent model groups:

```sh
tmux new -d -s minus-sj-nontrees 'CPU_BUDGET=16 PYTHON=../.venv/bin/python bash run_basin_comparison.sh --upper-minus-san-juan --without-trees'
tmux new -d -s minus-sj-gb 'CPU_BUDGET=56 PYTHON=../.venv/bin/python bash run_basin_comparison.sh --upper-minus-san-juan --gb-only'
tmux new -d -s minus-sj-rf 'CPU_BUDGET=56 PYTHON=../.venv/bin/python bash run_basin_comparison.sh --upper-minus-san-juan --rf-only'
```

Each group writes a separate results directory ending in `_upper_minus_san_juan`.
When the corresponding Upper Basin benchmark is present, the driver also compares
the two fits on identical retained observations in `comparison.csv`.

### Upper Basin specific conductance experiments

After pulling the repository, run both sessions from `making_the_graph`:

```sh
tmux new -d -s sc-flow '../.venv/bin/python run_sc_experiment.py discharge --cpus 64'
tmux new -d -s sc-rock '../.venv/bin/python run_sc_experiment.py geology --cpus 64'
```

Both runs use the Upper Basin including the San Juan, nested one-node holdouts,
and equal node weights. The CPU budgets are ceilings. Arms and inner validation
folds run concurrently, with single-threaded linear algebra. Each arm has
its own run.log, predictions, tuning choices and completion marker under
`results/sc_experiments/<experiment>/<arm>/`. A rerun skips completed arms.

* **Discharge** compares no discharge, a required shared discharge slope, and
  a shared slope with optional graph-smoothed node deviations selected in inner
  validation. All three use the same 18 flow-gauged nodes and hours with positive
  discharge. The predictor is log discharge minus the site's mean log discharge
  over its available record. This is a retrospective ungauged-chemistry test
  with measured flow available at the prediction site.
* **Geology** uses the full 21-node conductance sample. The comparison arm can
  select the original graph or a geology-adjusted version by inner validation.
  On effective monitoring-node links after basin reduction, multiply link weight
  by `0.5 + 0.5 * exp(-0.5 * d2)`, where d2 is the mean squared difference in
  rock sulfur and calcium oxide standardized across eligible graph nodes.
  Restore the original Laplacian trace before tuning. Only known static
  watershed attributes enter these weights.

Each experiment writes `metrics.csv` (pooled NSE, within-station NSE, original
KGE, RMSE and predicted-minus-observed bias) and `station_metrics.csv`. The
Dolores sensitivity excludes that site only during scoring. Compare arms within
an experiment because discharge availability changes the evaluation sample.
