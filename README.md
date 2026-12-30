<div align="center">

<a href="https://andrewc156.github.io/rivernets/">
  <img src="reports/figures/poster_5_zoom.png" width="640" alt="The Gunnison joins the Colorado at Grand Junction. Blue dots mark water-quality stations, and dashed lines show how the graph connects them along the river.">
</a>

# [RiverNets](https://andrewchincea.com/research/water-quality/)

Predicting water quality at unmonitored river sites with graph-Laplacian regression

[Interactive river map](https://andrewc156.github.io/rivernets/) · [Accessible poster](https://andrewchincea.com/research/water-quality/poster/) · [Poster PDF](Analytics_day/poster.pdf) · [Delaware comparison](https://andrewc156.github.io/rivernets/results/delaware/comparison.html)

<p align="center">
  <a href="https://github.com/andrewc156/rivernets/actions/workflows/test-site.yml"><img src="https://github.com/andrewc156/rivernets/actions/workflows/test-site.yml/badge.svg?branch=main" alt="Map site tests on main"></a>
  <img src="https://img.shields.io/badge/Python-3776AB.svg?style=flat-square&amp;logo=Python&amp;logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Jupyter-F37626.svg?style=flat-square&amp;logo=Jupyter&amp;logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E.svg?style=flat-square&amp;logo=scikitlearn&amp;logoColor=white" alt="scikit-learn">
</p>

</div>

## Overview

Suppose a station on the Colorado River records water temperature every hour but has never measured specific conductance, an indicator of dissolved salts. **Can we use stations upstream and downstream to reconstruct that missing record?**

We tested five water-quality measurements in the Colorado River Basin. RiverNets outperformed all six comparison models for **specific conductance and pH** when we withheld one site at a time. That advantage disappeared when we withheld an entire subbasin. For water temperature, the time of year mattered far more than the network.

Andrew Chincea and Yunus Kaya presented [RiverNets](https://andrewchincea.com/research/water-quality/) at Kennesaw State University's Fall 2026 Analytics Day. Dr. Mehmet Aktas advises the project in KSU's TDA Lab.

[How the model works](#how-the-model-works) · [Results](#results) · [Getting started](#getting-started) · [Testing](#testing) · [Project structure](#project-structure) · [More experiments](#more-experiments)

## How the model works

At Grand Junction, the Gunnison River flows into the Colorado. Two stations upstream of that junction can look close on a map yet sit on different branches. The dashed lines in the map above show which sites connect along the channels.

We traced the channels using flow directions from [MERIT Hydro](https://developers.google.com/earth-engine/datasets/catalog/MERIT_Hydro_v1_0_1). We kept a node at each monitoring site, flow gauge, junction, source, and outlet. Each stretch of river between two nodes, called a *reach*, became one edge. This reduced [67,401 river cells to 67 nodes](reports/figures/poster_4_graph.png) and 66 reaches. The 28 U.S. Geological Survey (USGS) stations occupy 26 of those nodes.

RiverNets combines a **shared regression** with a **local adjustment**. The regression uses the season, time of day, river characteristics, and any local measurements the experiment allows. The adjustment accounts for persistent differences between sites. The graph Laplacian penalizes large differences between the adjustments at connected nodes.

For example, if the regression consistently underestimates conductance at two stations on the same channel, the model can raise its estimate at a site between them.

<details>
<summary>Regression equation and Kron reduction</summary>

For node $i$ and hour $t$, the predictors $z_{it}$ share coefficients $\beta$ across sites. The original model estimates one constant adjustment $g_i$ per node.

```math
\hat y_{it} = \beta_0 + z_{it}^{\top}\beta + g_i
```

We sum the mean squared errors of the training nodes so each node counts equally. We add a ridge penalty on the slopes and a graph penalty on the adjustments. The parameter $\lambda$ controls how strongly the model favors similar adjustments across a reach.

```math
\lambda\, g^{\top} L g = \lambda \sum_{\{i,j\}\in E} w_{ij}(g_i-g_j)^2
```

The Laplacian $L$ treats each reach as an undirected link with weight $w_{ij}$. At a node with no target readings, the fitted adjustment is a weighted average of its neighbors' adjustments.

Kron reduction eliminates the nodes without monitors while preserving their effect on the remaining 26 nodes. In the [comparison with the full Laplacian](reports/kron_vs_full_laplacian_report.pdf), the largest change in R² was below $10^{-10}$.

</details>

## Results

### Predicting at an unseen Colorado site

We set aside one node's entire record for the measurement we want to predict. We tune the model by holding out other nodes within the training set. Only then do we predict the hidden readings. We repeat this **nested leave-one-node-out validation** for every eligible node.

The [poster figure](reports/figures/poster_1_models.png) compares RiverNets with six models that omit the graph. The [full benchmark](results/split_comparison.csv) also includes turbidity. Other sensors at the test site can supply the local readings listed below.

| Measurement | Local readings | Nodes | RiverNets R² | Best model without the graph (R²) |
| --- | --- | ---: | ---: | --- |
| Specific conductance | Water temperature | 24 | **0.385** | Spline GAM (0.022) |
| pH | Specific conductance | 19 | **0.117** | Elastic Net (0.023) |
| Water temperature | Specific conductance | 24 | 0.863 | Ridge (0.864) |
| Dissolved oxygen | Temperature and conductance | 17 | 0.700 | Gradient boosting (0.733) |
| Turbidity | None | 17 | 0.104 | Gradient boosting (0.391) |

We give each node equal weight in the pooled R². A score of 1 means perfect predictions. Zero means the same squared error as predicting the weighted mean of the observations. Negative scores are worse than that baseline.

**Why hold out a whole site?** When we hid random hours, the model could still learn each site's usual conductance from its other readings. That gave an R² of 0.774. The score fell to 0.385 when we withheld all conductance readings at one site and to **−0.241** when we withheld a whole subbasin.

We also [removed one input at a time](results/ablation/ablation_results.csv). The largest drops in accuracy came from removing the graph for conductance and pH, the annual cycle for temperature, and water temperature for dissolved oxygen.

### What if the site has no sensors?

In a [second Colorado study](reports/hourly_smoothness_benchmark_analysis.pdf), we withheld all sensor readings at the test node. Stations sharing a node left the training set together. We compared 19 models on hourly records from 2020 to 2026. These tests measure how well we can reconstruct past conditions at a new location. Forecasting requires a separate test.

The best conductance model used upstream connections. Its basin-wide R² was 0.335, but it beat the local average at only 9 of 25 sites. A model can capture differences between rivers and still miss hour-to-hour changes at a particular site.

### Does the pattern hold in the Delaware River Basin?

We refit RiverNets on daily Delaware data using the [spatial split from Smith et al. (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11500705/). Across 18,608 daily conductance observations at 53 held-out reaches, adding tributary sites and same-day sensor readings together [did not consistently reduce error](results/delaware/REPORT.md).

In a [separate test on the training reaches](results/delaware/connectivity.csv), the conductance advantage over Ridge shrank from 0.184 R² points with one reach held out to 0.016 with a whole subbasin held out.

## Getting started

Explore the [Colorado](https://andrewc156.github.io/rivernets/#colorado/compressed) or [Chattahoochee](https://andrewc156.github.io/rivernets/#chattahoochee/compressed) on the interactive map. Switch to **Uncompressed** and zoom in to level 11 to see individual river cells. Switch back to **Compressed** to see which points the graph keeps.

### Reproduce the Colorado conductance result

Use Python 3.14 and Git LFS on macOS or Linux. The following commands skip the large rasters and fetch only the five Git LFS inputs needed for this run.

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/andrewc156/rivernets.git
cd rivernets
git lfs pull --include="graphs/colorado/master_compressed_river_graph.pkl"
git lfs pull --include="data/benchmark_data/*_df.pkl,data/benchmark_data/effective_laplacians_clean.pkl"

python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.5.3 pandas==3.0.6 networkx==3.6.1 scikit-learn==1.9.1

BENCHMARK_TARGETS="Specific conductance" \
BENCHMARK_MODELS="Graph-Laplacian" \
BENCHMARK_RESULTS_DIR=results/colorado-check \
python water_quality_model_benchmark.py
```

Check `results/colorado-check/benchmark_metrics.csv` against the [archived metrics](results/basin_comparison_graph_only/whole/benchmark_metrics.csv). For 144,980 hourly observations at 24 nodes, expect **R² of 0.385** and a root mean squared error (RMSE) of **348.0 µS/cm**.

<details>
<summary>Run the Delaware comparison without Git LFS</summary>

The [Delaware inputs](data/delaware/) come with the repository. From the repository root with the virtual environment active, run the graph and Ridge models and score them alongside the published predictions.

```sh
python -m pip install -r delaware/requirements.txt
python -m delaware.run --workers 2 --out results/delaware-check
python -m delaware.evaluate --graph-only --out results/delaware-check
```

Compare `results/delaware-check/metrics.csv` with the matching rows in the [saved metrics](results/delaware/metrics.csv). The [Delaware guide](delaware/README.md) covers the full set of models, data sources, and spatial tests.

</details>

## Testing

The [map notebook](Interactive_River_Network_Map_Toggle.ipynb) generates [index.html](index.html). The [CI workflow](.github/workflows/test-site.yml) runs [28 map tests](tests/test_index_html.py). Each research study has its own setup guide and tests.

| Study | Setup | Command |
| --- | --- | --- |
| Hourly Colorado reconstruction | [Hourly guide](docs/hourly_smoothness_server.md) | `python -m pytest -q tests/test_hourly_smoothness*.py` |
| Delaware River Basin | [Delaware guide](delaware/README.md) | `python -m pytest -q tests/test_delaware*.py` |

<details>
<summary>Check the map against its source graphs and test the browser controls</summary>

Run the static checks in the Colorado environment above.

```sh
git lfs pull --include="graphs/colorado/largest_river_component.pkl,graphs/colorado/master_compressed_river_graph.pkl"
git lfs pull --include="graphs/chattahoochee/chattahoochee_[fs]*_2025.pkl"
python -m pip install pytest
python -m pytest -q tests/test_index_html.py -m "not browser"
```

To include the browser tests, install Playwright and Chromium. These tests need an internet connection to load the map libraries.

```sh
python -m pip install playwright
python -m playwright install chromium
python -m pytest -q -rs tests/test_index_html.py
```

</details>

## Project structure

```text
rivernets/
├── water_quality_model_benchmark.py  Original Colorado models and validation
├── hourly_smoothness/                Models for sites with no local sensors
├── configs/                          Short and full hourly runs
├── delaware/                         Daily data preparation, fitting, and scoring
├── data/                             USGS records, terrain, and model inputs
├── graphs/                           Colorado and Chattahoochee networks
├── results/                          Predictions, scores, and tuning choices
├── reports/                          Research reports and figures
├── Analytics_day/                    Fall 2026 poster and source files
├── docs/                             Hourly benchmark setup and validation
├── tests/                            Model, data, and interactive map checks
└── index.html                        Published river map
```

The notebooks at the repository root cover [USGS data collection](USGS_Continuous_Water_Quality_Download.ipynb), [cleaning](USGS_Data_Cleaning.ipynb), and [graph construction](best_compressed_graph.ipynb).

## More experiments

The [server guide](docs/hourly_smoothness_server.md) covers data, memory limits, and checkpoints for the 19-model study. See the [short validation run](docs/hourly_smoothness_validation.md) and [full results](reports/hourly_smoothness_benchmark_analysis.pdf).

The commands below use the original Colorado benchmark. Run them from the repository root after the conductance example. Adjust the worker counts to fit your machine. To resume an interrupted run, repeat its command. Choose a fresh output directory after changing the data, code, or settings.

<details>
<summary>Does training on the Upper Basin improve predictions there?</summary>

We [compared the basin fits](reports/Dec_10_meeting_notes.pdf) on the same 21 Upper Basin sites. Restricting training to the Upper Basin raised conductance R² from 0.425 to 0.452. The Upper Basin includes the San Juan and excludes the Lower Colorado and Verde. A third fit leaves out the San Juan too.

```sh
CPU_BUDGET=8 bash run_basin_comparison.sh results/basin-check
CPU_BUDGET=8 bash run_basin_comparison.sh --upper-minus-san-juan results/minus-sj-check
python compare_basin_runs.py results/basin-check/upper \
  results/minus-sj-check/upper_minus_san_juan --out-dir results/minus-sj-check
```

Both runs fit eight models across all five targets. To restrict the first run, use `--graph-only`, `--gb-only`, `--rf-only`, or `--without-trees` before the output path. For the San Juan comparison, use the same models in both runs. The driver also checks for an archived Upper Basin fit for that model group. If present, fetch its metrics and predictions with Git LFS before running the second command.

The driver defaults to 128 threads. `CPU_BUDGET` sets the total and `THREADS` caps each job. Set `PYTHON` to select a different interpreter. In `comparison.csv`, inspect `retraining_delta_r2` and `retraining_delta_rmse` for changes on identical observations. See `upper_station_comparison.csv` for each node.

</details>

<details>
<summary>How strongly should neighboring sites influence each other?</summary>

The [graph penalty experiments](run_graph_penalty_test.py) compare changes to the local adjustments under both single-node and whole-subbasin holdouts. Each comparison uses the same observations and includes a check that excludes Dolores near Cisco from scoring.

```sh
git lfs pull --include="data/colorado/master_wq_station_table.csv,data/pollution/station_comids.csv"
git lfs pull --include="graphs/colorado/master_compressed_river_graph_merit.pkl"
python run_graph_penalty_test.py anchor --workers 8 --out results/check-anchor
python run_graph_penalty_test.py confluence --workers 8 --out results/check-confluence
python run_graph_penalty_test.py huber --workers 8 --out results/check-huber
```

| Experiment | What changes |
| --- | --- |
| [Anchor](results/graph_penalty_tests/anchor/) | Shrink the adjustments toward zero or remove them entirely. |
| [Confluence](results/graph_penalty_tests/confluence/) | Weight tributaries by drainage area and test a weaker penalty on differences between incoming branches. |
| [Huber](results/graph_penalty_tests/huber/) | Allow larger jumps along a reach by switching from a quadratic to a linear cost above a fitted threshold. |

Use `--targets "Specific conductance" pH` to restrict a run. Read `comparison.csv` for the overall scores and `station_comparison.csv` for individual nodes.

</details>

<details>
<summary>Do discharge and geology help predict Upper Basin conductance?</summary>

The [discharge test](results/sc_experiments/discharge/) compares a model without flow, a shared response to flow, and a response that can vary along the network. All three fits use the same 18 nodes and hours with positive flow. The [geology test](results/sc_experiments/geology/) uses 21 nodes and allows weaker links between watersheds with different rock chemistry.

```sh
git lfs pull --include="data/usgs/usgs_all_stations_hourly.csv,data/benchmark_data/upstream_attributes.csv"
git lfs pull --include="results/sc_experiments/*/baseline/specific_conductance_predictions.pkl"
git lfs pull --include="results/sc_experiments/discharge/varying_slope/specific_conductance_predictions.pkl"
python run_sc_experiment.py discharge --cpus 8 --out results/sc-check
python run_sc_experiment.py geology --cpus 8 --out results/sc-check
python run_sc_flow_followup.py --cpus 8 --out results/flow-check
```

The [flow follow-up](results/sc_flow_followup/retrospective/comparison/) reuses three archived fits. Wherever discharge is available, it adds the difference between the flow model and its matched control. This raised conductance R² from 0.452 to 0.478 across all 21 sites. Adding a second correction for the 24-hour change in log discharge lowered R² to 0.406. Missing corrections leave the previous estimate unchanged.

Use `--fixed-only` to score the first correction without refitting. Use `--cutoff 2026-01-01` to refit on earlier observations at other nodes and score later hours at the held-out node. This date was examined during development. The cutoff run is a sensitivity check.

Compare `full_graph`, `flow_corrected`, and `flow_plus_change` on the `all` rows of `retrospective/comparison/metrics.csv`. Use `lag_covered` to compare `lag_control` with `lag_change`. The same directory contains `station_metrics.csv` and `predictions.pkl`.

</details>

<details>
<summary>Which other measurements help in the Upper Basin?</summary>

The [target experiments](run_graph_target_experiments.py) use the Upper Basin including the San Juan. Each comparison uses the same station-hours as its control.

```sh
git lfs pull --include="data/benchmark_data/airtemp_features.pkl,data/benchmark_data/tailwater_features.csv"
git lfs pull --include="data/benchmark_data/runoff_features.pkl"
python run_graph_target_experiments.py all --cpus 8 --out results/targets-check
```

| Target argument | Predictors under study |
| --- | --- |
| `temperature` | Air temperature over the past 24, 72, and 168 hours, dam influence, and recent warming downstream of dams |
| `ph` | Same-hour pH changes at nearby stations or the local water temperature relative to its previous 24 hours |
| `oxygen` | Estimated oxygen saturation and temperature deviations, including a model that predicts the difference from saturation |
| `turbidity` | Conductance drops relative to the previous seven days and six hours earlier, with or without seasonal effects |

Replace `all` with one target or add `--smoke` for a smaller tuning grid. The full run writes `full/metrics.csv` under the output directory. Each target has its own scores and `station_metrics.csv`. The turbidity report in `full/turbidity/event_metrics.csv` separates peaks using the 90th percentile of each training fold.

</details>

<details>
<summary>Should we average hourly predictions or fit daily means directly?</summary>

The [daily experiment](run_daily_graph_experiment.py) compares both methods on the same stations, dates, and hours. Each UTC day needs at least 18 observed hours by default. Across 6,020 Colorado station-days, averaging hourly conductance predictions gave R² of 0.390. Fitting daily means directly gave 0.388.

```sh
git lfs pull --include="results/basin_comparison_graph_only/*/*_predictions.pkl" --exclude="**/benchmark_predictions.pkl"
git lfs pull --include="results/basin_comparison_without_trees_upper_minus_san_juan/*/*_predictions.pkl" --exclude="**/benchmark_predictions.pkl"
python run_daily_graph_experiment.py --cpus 8 --out results/daily-check
```

Use `--min-hours 24` for complete days, `--hourly-only` to average archived predictions without refitting, or `--basin upper --target sc` for Upper Basin conductance alone. The `--smoke` option reduces the tuning grid.

The [archived daily results](results/daily_graph/min18/full/) include `metrics.csv` for each basin, `common_station_metrics.csv` for identical station-days outside the San Juan, `station_metrics.csv` for individual stations, and `daily_predictions.csv.gz` for each daily estimate.

Here R² and Nash–Sutcliffe efficiency (NSE) use the same weighted mean and squared errors, so they coincide. RMSE retains the measurement's units. The [Kling–Gupta efficiency](https://hess.copernicus.org/articles/23/4323/2019/) combines correlation with the ratios of predicted to observed means and standard deviations.

</details>
