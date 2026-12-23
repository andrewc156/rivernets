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

## Delaware River Basin

The [Delaware experiment](delaware/README.md) transfers the Analytics Day model
to the spatial holdout from [Smith et al. (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11500705/).
It separates the effects of additional monitoring locations and same-day sensor
variables. The [comparison](results/delaware/REPORT.md) includes the archived
model scores, all four poster targets, and the spatial stress tests.

## Hourly water-quality reconstruction

The hourly benchmark compares 19 graph models and controls on five targets using grouped leave-one-node-out validation. The [server guide](docs/hourly_smoothness_server.md) covers installation, preflight, tmux, resource limits, checkpoints and reporting. The [validation report](docs/hourly_smoothness_validation.md) gives the observed three-day smoke results and per-station comparisons.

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

### Fixed conductance correction and 24-hour discharge change

From `making_the_graph` on the server, one session runs both Upper Basin
specific conductance experiments. It reuses the three completed fits from
`results/sc_experiments` and trains the two new lag arms concurrently.

```sh
git pull --ff-only origin main
tmux new-session -d -s sc-flow24 '../.venv/bin/python -u run_sc_flow_followup.py --cpus 128 > sc_flow24_driver.log 2>&1'
```

1. Start with the full-data graph prediction. On flow-covered hours add the
   varying-slope discharge prediction minus its flow-matched, no-discharge
   control. The coefficient of this correction is fixed at one. With no flow
   prediction available, retain the full-data graph prediction.
2. Refit the varying-slope model twice on hours with positive flow at the same
   station at both t and t−24 hours (UTC). Both arms require the current
   discharge anomaly. Only the treatment includes one shared coefficient for
   log(Q at t) minus log(Q at t−24 h). For the full-coverage prediction, add
   the difference between these two matched fits to the first correction.
   Missing lag predictions give a zero second correction.

The 128 CPUs are a shared ceiling across fits, inner validation folds and graph
weightings. To monitor a fit, use
`tail -f results/sc_flow_followup/retrospective/parts/lag_change/run.log`.
Rerunning the command reuses completed fits. To reproduce just the archived
fixed-correction result without fitting, run
`../.venv/bin/python run_sc_flow_followup.py --fixed-only`.

The main outputs are in `results/sc_flow_followup/retrospective/comparison/`.
Read `metrics.csv` for equal-node-weighted R²/NSE, within-station NSE, original
KGE, RMSE and signed bias. Compare `full_graph`, `flow_corrected` and
`flow_plus_change` on the same `all` rows. The `lag_covered` subset also has
`lag_control` and `lag_change` for the direct 24-hour predictor comparison.
`station_metrics.csv` gives station errors and `predictions.pkl` contains the
held-out predictions, folds, coverage flags and corrections for each row.

For a temporal sensitivity check, run the same script with
`--cutoff 2026-01-01`. This refits all five components, trains on earlier hours
at the other nodes, and scores the held-out node on or after the cutoff.
Discharge reference levels use strictly pre-cutoff flow records. Output goes
to `results/sc_flow_followup/from_2026-01-01/comparison/`. The January 2026
period has been examined previously; independent confirmation requires a
period or set of stations untouched during development.

### Upper Basin graph experiments for temperature, pH, dissolved oxygen and turbidity

From `making_the_graph` on the server, one tmux session launches all 16 fits.
The driver shares 128 CPU workers among the fits and their inner validation folds.
Every fit uses the Graph-Laplacian model, the Upper Colorado Basin including the
San Juan, and nested leave-one-node-out validation. The inputs are already in
the repository.

```sh
git pull --ff-only origin main
tmux new-session -d -s upper-targets '../.venv/bin/python -u run_graph_target_experiments.py all --cpus 128 > upper_targets_driver.log 2>&1'
tail -f upper_targets_driver.log
```

To manage the four targets in separate sessions, use this launch command instead.

```sh
for target in temperature ph oxygen turbidity; do
    tmux new-session -d -s "upper-$target" "../.venv/bin/python -u run_graph_target_experiments.py $target --cpus 32 > upper_${target}_driver.log 2>&1"
done
```

| Target | Comparison |
| --- | --- |
| Water temperature | Compare the baseline, current and trailing air temperature (24, 72 and 168 hours), downstream dam influence and its seasonal terms, both sets of predictors together, and an additional downstream response to recent warming. The latter multiplies dam influence by the 24-hour minus 168-hour mean air temperature. |
| pH | Two paired comparisons. The first tests same-hour pH anomalies from up to three nearby reporting stations. Donor histories use strictly earlier readings, and each inner and outer validation station is excluded from its training donor pool. Hours without donors get a zero anomaly. The second tests the local water temperature minus its trailing 24-hour mean. Each pair has its own matched control. |
| Dissolved oxygen | On the same station-hours, compare direct concentration prediction, adding estimated oxygen saturation and the local temperature deviation as predictors, and predicting the departure from saturation with the temperature deviation. The departure model adds saturation back before scoring in mg/L. |
| Turbidity | Compare a graph with seasonal coefficients on the full sample, then refit it on conductance-covered hours for comparison with two runoff models. The runoff terms measure how far conductance fell relative to its trailing seven-day median and its value six hours earlier. The second runoff model allows both responses to vary by season. |

Results are written under `results/upper_graph_target_experiments/full/`. Each
target gets a `metrics.csv` with equal-station-weighted R²/NSE, change in R²
from its matched control, within-station NSE, RMSE, and predicted-minus-observed
bias. Open `station_metrics.csv` for errors by station. Each fit writes progress
to `<target>/<arm>/run.log`. This command follows the pH donor fit.

```sh
tail -f results/upper_graph_target_experiments/full/ph/live_donors/run.log
```

`turbidity/event_metrics.csv` scores ordinary and peak hours separately, using
the equal-station-weighted 90th percentile of each outer training fold as its
peak threshold. It reports both raw and zero-clipped predictions for all stations
and with the short Four Corners and Shiprock records excluded from scoring.

Rerun the launch command after an interruption to reuse completed fits. After
four separate sessions finish, run
`../.venv/bin/python run_graph_target_experiments.py all --cpus 128` to collect
the combined `metrics.csv` from those fits. Add `--smoke` for a reduced-grid
check in a separate output directory.

### Daily water-quality experiment

From `making_the_graph` on the server, start one session for all five targets and
all three training regions (whole basin, Upper Basin, and Upper Basin excluding the
San Juan). The 15 independent Graph-Laplacian fits share 128 workers across targets,
basins, and inner validation folds.

```sh
git pull --ff-only origin main
tmux new-session -d -s daily-graph '../.venv/bin/python -u run_daily_graph_experiment.py --cpus 128 > daily_graph.log 2>&1'
tail -f daily_graph.log
```

Each station-day is the arithmetic mean over the eligible hours of a UTC calendar
day. The default requires at least 18 distinct hours with observations for the
target and its benchmark inputs. Use `--min-hours 24` for complete days. Both
methods are evaluated on the same stations, dates and observed daily means.

- `hourly_averaged` averages the archived, held-out predictions from the hourly
  graph model over the same hours as the daily observations. To calculate this
  comparison immediately, run `../.venv/bin/python run_daily_graph_experiment.py --hourly-only`.
- `daily_refit` fits and tunes the graph directly on daily target and predictor
  means using nested leave-one-node-out validation. The daily model keeps
  seasonal harmonics and omits hour-of-day harmonics and their interactions.

The full run writes to `results/daily_graph/min18/full/`. Rerunning the same
command reuses completed fits. Logs are under `fits/<basin>/<target>/run.log`.
Use `--basin upper --target sc` for a single experiment. Filtered runs, coverage
thresholds, the `--hourly-only` option and the reduced-grid `--smoke` check
have separate output folders.

| File | Contents |
| --- | --- |
| `metrics.csv` | Daily NSE, original KGE (2009), R² and RMSE for each method, target and training basin, scored on that basin’s eligible stations. Each station contributes equal weight and `days` counts station-days. |
| `common_station_metrics.csv` | The same metrics for all three fits on identical retained station-days outside the San Juan. Written when all basins are selected. |
| `station_metrics.csv` | Scores for individual stations, with equal weight per eligible day. |
| `daily_predictions.csv.gz` | Station, UTC date, contributing hour count, observed daily mean and the predicted daily means. |

Here R² and NSE both equal one minus squared prediction error divided by squared
deviation from the weighted observed mean, so their values coincide. RMSE
retains the target’s units. Original KGE combines correlation (`r`), the
predicted-to-observed standard-deviation ratio (`alpha`), and the mean ratio
(`beta`). The CSV leaves mathematically undefined scores blank, for example
station NSE when the observed series is constant. Temperature uses °C and pH
uses the reported pH scale, so keep those scales fixed when comparing KGE.
[NSE and KGE definitions](https://hess.copernicus.org/articles/23/4323/2019/)
