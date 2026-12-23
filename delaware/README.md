# Delaware River Basin transfer

[Read the results](../results/delaware/REPORT.md) or open the [interactive comparison](../results/delaware/comparison.html) in a browser.

The primary question is whether the Analytics Day river model predicts daily specific conductance at unseen Delaware reaches. A second question is whether extra tributary observations or other sensors help. The original Colorado results and the Delaware results use different frequencies and holdouts.

## Reproduce the experiment

Use the repository root as your working directory. The compact inputs in [data/delaware](../data/delaware/) include everything needed for offline fitting. No server login, USGS credential, original Colorado rasters or large model archives are needed.

The pinned environment was tested with CPython 3.14.6. Create an isolated environment for a local or server run.

```bash
python3.14 -m venv .venv-drb
.venv-drb/bin/python -m pip install -r delaware/requirements.txt
.venv-drb/bin/python -m pytest tests/test_delaware*.py -q
```

For a quick run of the graph, Ridge and the archived comparisons, write to a separate directory.

```bash
.venv-drb/bin/python -m delaware.run --workers 2 --out results/delaware-check
.venv-drb/bin/python -m delaware.evaluate --graph-only --out results/delaware-check
```

For the full run on a server, use the same checkout or copy just the code and compact inputs. All inputs for this experiment, including the two Colorado reference tables, are in regular Git. A clone with `GIT_LFS_SKIP_SMUDGE=1` works. This command creates an offline experiment bundle without the raw cache or any local credentials.

```bash
tar -czf delaware-inputs.tar.gz delaware/*.py delaware/*.html delaware/*.sh \
  delaware/requirements*.txt delaware/README.md data/delaware/*.csv.gz \
  data/delaware/manifest.json results/split_comparison.csv \
  results/ablation/ablation_results.csv tests/test_delaware*.py
```

On the server, unpack the archive in a fresh directory, run the setup and start the full benchmark. Only package installation requires a network connection.

```bash
mkdir -p delaware-run
tar -xzf delaware-inputs.tar.gz -C delaware-run
cd delaware-run
python3.14 -m venv .venv-drb
.venv-drb/bin/python -m pip install -r delaware/requirements.txt
.venv-drb/bin/python -m pytest tests/test_delaware*.py -q
PYTHON=.venv-drb/bin/python WORKERS=8 OUT_DIR=results/delaware-server \
  bash delaware/run.sh > delaware-server.log 2>&1
```

Open `results/delaware-server/REPORT.md` or `results/delaware-server/comparison.html` after this run. The links at the top of this guide refer to the original local run. The bundle includes the archived Colorado scores. The original Colorado scripts and poster sources are available in the full checkout.

The script limits numerical libraries to one thread per worker. Start with two workers on a laptop. The forest and boosting fits take most of the time. The conventional models cache each completed validation fold in the chosen output directory under `.cache/`. A full run produces 1,680 fold scores, including 360 forest fits. To resume those fits and regenerate the final report after an interruption, keep the same output directory, code and inputs.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv-drb/bin/python -m delaware.controls --workers 8 --out results/delaware-server
.venv-drb/bin/python -m delaware.evaluate --out results/delaware-server
.venv-drb/bin/python -m delaware.report --out results/delaware-server
.venv-drb/bin/python -m delaware.figure --out results/delaware-server
```

The scripts also support separate runs of the inner leave-one-reach-out sensitivity (`python -m delaware.run --folds loo --out results/delaware/loo`), the nested spatial stress test (`python -m delaware.spatial --workers 2`) and the poster input removals (`python -m delaware.spatial --ablate --workers 2`). Both nested tests exclude the paper's test reaches.

## Rebuild the inputs only if needed

The raw download cache lives in `data/delaware/raw/` and is ignored by Git. A refresh overwrites the compact tables. Preserve the snapshot in a separate copy if you want to compare data revisions. Install either bsdtar or 7-Zip for the EPA archives. A USGS API key in the environment variable `USGS_API_KEY` is optional.

```bash
.venv-drb/bin/python -m pip install -r delaware/requirements-prepare.txt
.venv-drb/bin/python -m delaware.prepare
```

Large USGS and EPA releases have pinned SHA-256 checksums. WQP, EPA StreamCat and USGS daily APIs can revise historical records. The [manifest](../data/delaware/manifest.json) records the inputs used, and the run verifies each compact table before fitting. Requests are cached by batch. Restarting the preparation command uses completed downloads.

## Sources and observation rules

- [Smith et al. (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11500705/) and the [USGS salinity release](https://doi.org/10.5066/P9GPQDDW) define the response, unit, dates, geographic mask and reference predictions. Keep every observed, non-tidal segment-day with its published spatial flag. The 205 training segments and 53 testing segments have no overlap. The paper reports 1,579 sites. The archive contains 1,579 distinct contributor strings, some listing multiple stations. Splitting and deduplicating them yields 1,570 individual IDs. The experiment screens new locations against all of these IDs.
- The [USGS Delaware river network](https://doi.org/10.5066/P9GD8I7A) supplies reach lengths and downstream links. All 459 identifiers match. Removing the 94 tidal reaches leaves 365 nodes and 332 links. The [EPA NHDPlus V2 Mid-Atlantic files](https://www.epa.gov/waterdata/nhdplus-mid-atlantic-data-vector-processing-unit-02) supply stream geometry, primary flow paths, elevation, drainage area and local slope. [EPA StreamCat](https://www.epa.gov/national-aquatic-resource-surveys/streamcat-metrics-rest-api) supplies 18 watershed attributes. The list is fixed in `sources.METRICS`.
- [USGS daily values](https://api.waterdata.usgs.gov/) supply approved primary daily means from 1984-09-30 through 2021-12-31, with the daily median as a fallback for pH. [Water Quality Portal](https://www.waterqualitydata.us/webservices_documentation/) values are routine stream samples, restricted by result type, units, acceptance status and detection flags. Discard rejected, censored and implausible observations. Average repeated samples per site and calendar day, preferring approved daily values. Site IDs keep leading zeroes.
- The [supporting information, section S0](https://doi.org/10.1021/acs.est.4c05004.s001) describes additional subdaily aggregation and sample selection for the paper. Those decisions are already reflected in its released response. The supplemental records in this study use approved daily series and screened samples only. The expansion does not claim exhaustive coverage of subdaily-only stations.
- For same-day predictors, use only IDs listed as contributors to that response on that specific date. If multiple contributors reported a variable, average their available readings. The paper's conductance observations are unchanged. A pH or oxygen reading can be from a discrete sample even when conductance came from a daily gauge. These are same-day reconstruction tasks, with no guarantee that individual instruments sampled simultaneously.
- The added training sites must have conductance, an accepted coordinate datum, a unique nearest river flowline within 100 m, and a non-tidal route to the original network. Exclude known IDs and aliases, points within 100 m of a known contributor with coordinates, points within 500 m of any study reach, and sites draining first to a test or tidal segment. Collapse site-days to reach-days. Each branch attaches to just one original reach. The resulting graph has 758 vertices and 725 edges. A test eliminates every added vertex and recovers the original Laplacian.
- The independent gauge sensitivity excludes **all** response contributors, including added sites. It uses only off-site discharge and water temperature. Convert flow to mm/day over the gauge drainage area, average duplicates on each NHD reach and weight reporting reaches by inverse squared distance to the midpoint of the target outlet flowline, with a 1 km distance floor. Use log(1 + flow) after averaging. Exclude gauges draining to validation reaches inside each training split. These are same-day regional proxies.

## Fitting and validation

The [Analytics Day poster](../Analytics_day/poster.tex) fits a common linear regression plus a river-smoothed offset for each node. Each observed node receives total weight one. The slope penalty uses 0.03, 0.1, 0.3, 1, 3 or 10. The graph penalty ranges from 0.0001 to 100 over the poster grid. Search one, two or four annual sine/cosine pairs. Daily records have no hour-of-day information.

The original links use downstream PRMS reach length. Tributary edges use summed NHD flowline lengths between retained sites and junctions. The undirected edge weights are unit, inverse length, square root of drainage area divided by length, or inverse length divided by the square root of slope. The latter two use NHD attributes as regional approximations. No width weights are used. Each Laplacian is normalized by mean positive degree on the original network, so unlabeled additions do not change the penalty.

The sparse solve in `model.py` eliminates latent vertices implicitly. The intercept can be absorbed into the offsets because the Laplacian annihilates constants. On an entire component without a label, use zero local offset relative to the equal-node training mean, retaining the regression slopes. This covers 446 test days at three disconnected reaches in the main analysis. Tests compare the predictions against an explicit constrained fit.

All scaling and imputation use the current training fold alone. Missing sensor values are filled with their node-weighted training mean, with separate observation flags. The training mean is fitted on observed entries using row weights of one divided by the number of days at the node. Discharge uses log(1 + ft³/s) for the same-site experiments.

The main comparison uses five inner folds. Sort original training reaches by record length and distribute them round-robin. For each validation fold, remove its entire record and every donor draining first to that fold. Score only original training reaches, minimizing mean per-reach MSE. Repeat graph and Ridge tuning with one original reach at a time in `loo/`. The outer test set is identical in both runs. The fold assignments are new because the paper's internal folds are not required to reconstruct its released predictions.

The graph and Ridge search all combinations. The matched Ridge control reuses the graph's selected feature set and retunes the slope penalty. The remaining five controls use the poster's two-stage procedure, first choosing features at the middle hyperparameter setting, then tuning that setting on the chosen features. Gradient boosting disables random row-wise early stopping. No model uses another model's predictions as features.

The separate `days/` sensitivity uses five folds and gives each observed reach-day the same weight for scaling, fitting and model selection. Rescale those weights to keep the sum equal to the number of training reaches, preserving the scale of the penalty grids. Both the fit and the tuning criterion change. To run it alone, use `python -m delaware.run --by-day --out results/delaware/days` and `python -m delaware.evaluate --graph-only --out results/delaware/days`.

## Reading the output

The [conductance figure](../results/delaware/conductance.svg) and [four-outcome poster comparison](../results/delaware/poster_models.svg) are suitable for printing. The matching PNGs work in slides. The interactive HTML report includes the site map, per-reach score distributions, alternative scores and tuning choices.

| Cases | Inputs |
|---|---|
| `original`, `locations`, `sensors`, `both` | Main two-by-two comparison of extra training locations and same-site variables |
| `regional`, `regional_locations`, `all_sources` | Independent daily gauges with original training reaches, then additional training reaches, then same-site sensors too |
| `both_30d` | At least 30 days at each supplemental reach |
| `availability` | Extra locations and sensor observation flags, omitting the values |
| `without_*` | Remove one sensor and its flag from `both` |
| `poster_*`, `expanded_*` | Complete records with the poster's companion sensors, before and after adding tributary training records |

The separate `gauge_check.csv` experiment replaces the mixed supplemental records with the 4,264 approved daily conductance readings from the nine added gauges. It preserves the original records, folds and test mask. Run `python -m delaware.gauge_check` after creating both the main and `days/` outputs.

- `metrics.csv` gives overall scores. `subsets.csv` includes calendar quarters as defined in the article, pre-2019 and 2019 onward, the conductance tails, matched temperature days, all-sensor days and graph connectivity. The quantile cuts use strict inequalities. The archived table lacks an exact continuous-versus-discrete flag, so the audit of retrieved samples is kept separate.
- `table1.csv` scores the six archived models and the full-mask graph variants overall and within each quarter. Recompute the 10th and 90th percentiles within each period. Apply the same period-specific thresholds to every model. The evaluation checks 90 of the article's 110 Table 1 cells at the published precision. The 20 type-specific KGE cells remain unidentified.
- `by_node.csv.gz` gives the scores at each reach, its share of squared error and the pooled RMSE after deleting that reach from scoring only. `comparisons.csv` gives paired changes and 95% percentile intervals from 5,000 resamples of whole reaches. Values below zero favor the left model. Reaches can be spatially dependent, so treat these intervals as descriptive.
- `rank_checks.csv` pairs the published models' per-reach RMSE on all 53 reaches and on the 50 with at least three days. The second mask tests sensitivity to one- and two-day records. The Wilcoxon signed-rank checks use a normal approximation with continuity correction, dropping zero differences. The two alternatives are lower RMSE on the left and any difference. These exploratory p-values have no correction for multiple comparisons or spatial dependence.
- `predictions.csv.gz`, `controls.csv.gz`, `settings.csv.gz`, `control_settings.csv.gz`, `search.csv.gz`, `control_search.csv.gz` and `folds.csv.gz` preserve predictions and model selection. Join on case, node and date. The six reference series are in the separate compact input `references.csv.gz`.
- For an exact audit of conventional tuning, load `control_search.csv.gz` with `pd.read_csv(path, float_precision="round_trip")`. The pH Elastic Net's first-stage losses for the three terrain models differ at floating-point precision. The local fit chose two annual harmonics. Other numerical libraries may resolve the near-tie differently. The recorded settings give the choices used here.
- `spatial_metrics.csv` measures nested leave-one-reach-out, 20 seeded three-reach draws and leave-one-HUC8-out performance on the original **training partition only**. HUC8 is taken from NHD reach codes. The graph and Ridge are retuned by inner leave-one-reach-out for every outer split. Repeated appearances of a reach have total weight one in the aggregate score.
- `python -m delaware.connectivity` pairs the single-reach and whole-subbasin predictions. `connectivity.csv` reports scores within the same groups of reaches in both tests. `spatial_by_node.csv.gz` gives each reach's RMSE and nearest eligible training reach by undirected PRMS path length in km. Empty distances mean no training observation is reachable. Each group uses its own observed mean and variance for R², so the differences cannot be averaged across groups.
- `ablation_metrics.csv` repeats the [poster ablation](../ablation_study.py) on exactly the same records as the nested single-reach test. The full model fixes four annual harmonics, elevation, log area, local slope and the original companion readings. Drop each input in turn and retune the penalties and edge weighting. Dropping the graph term leaves all columns and retunes Ridge. The `full` row is the reference. All other changes are reduced minus full R². `ablation_settings.csv.gz` records each reach's mean squared error and chosen parameters.
- Pooled NSE equals ordinary test-set R². The poster's reach-balanced R² instead gives each reach the same total weight and centers on the equal-reach observed mean. KGE uses Pearson correlation, the standard-deviation ratio and the mean ratio. Bias is prediction minus observation. Undefined per-reach ratios are omitted. Raw predictions are preserved, including physically impossible negative values. Interpret them as model errors.
