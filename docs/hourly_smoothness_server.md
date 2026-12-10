# Hourly RiverNets smoothness benchmark

This experiment reconstructs hourly water quality at a Colorado River network node whose sensors are withheld for the entire study. It uses a grouped leave-one-node-out design. Both stations at a shared node leave together. The graph remains visible at prediction time. Each target has its own search and its own eligible node-hours.

## Run on the Linux server

Start in your existing RiverNets checkout. The commands below locate its Git root from any directory inside the checkout. Run the benchmark from the directory containing `run_hourly_smoothness.py`, which is the repository root even if your local checkout has a different name. The configuration's input and output paths are relative to that project directory.

```sh
cd "$(git rev-parse --show-toplevel)"
git pull --ff-only origin main
git lfs pull --include="data/benchmark_data/all_static_df.pkl,data/benchmark_data/static_node_df.pkl,data/benchmark_data/effective_laplacians_clean.pkl,data/benchmark_data/fourier_interaction_df.pkl,data/benchmark_data/tailwater_dams.csv,graphs/colorado/master_compressed_river_graph.pkl,results/basin_comparison_graph_only/whole/*" origin
python3.14 --version
python3.14 -m venv .venv-hourly
. .venv-hourly/bin/activate
python -m pip install -r hourly_smoothness/requirements.lock
python -m pip check
python -m pytest -q tests/test_hourly_smoothness*.py
python -m hourly_smoothness.legacy
python -u run_hourly_smoothness.py --config configs/hourly_server.json --mode preflight
python -u run_hourly_smoothness.py --config configs/hourly_smoke.json --mode smoke --resume
python -u run_hourly_smoothness.py --config configs/hourly_smoke.json --mode smoke --resume
```

The tested environment used CPython 3.14.6. The runner checks Python 3.14 and the installed package pins. The second smoke invocation checks restart behavior. In local verification it skipped all 190 completed fits, and all 760 task files retained their timestamps and SHA-256 hashes. Its successful task directories and selected trials keep their original modification times. The default output roots are `results/hourly_smoothness/smoke` and `results/hourly_smoothness/benchmark`. Use `--output-dir` for another run location and `MPLCONFIGDIR` for a separate writable plot cache.

One tmux session manages all five targets and all model families. Start it from the repository root.

```sh
tmux new-session -s rivernets_smoothness
```

Inside the session, activate the environment and launch the benchmark.

```sh
. .venv-hourly/bin/activate
python -u run_hourly_smoothness.py --config configs/hourly_server.json --mode benchmark --resume
```

To request up to all 128 logical CPUs, substitute the next command for the benchmark command above. The example allows a 192 GiB RAM budget on a server with that much memory. Adjust that value to the available memory on your server and check the effective worker count and estimated peak memory in preflight. Each worker owns model data and solver storage. One BLAS thread per worker avoids 128 concurrent copies of a multithreaded solve.

```sh
python -u run_hourly_smoothness.py --config configs/hourly_server.json --mode preflight --workers 128 --threads-per-worker 1 --memory-budget-gb 192
python -u run_hourly_smoothness.py --config configs/hourly_server.json --mode benchmark --workers 128 --threads-per-worker 1 --memory-budget-gb 192 --resume
```

Detach with **Ctrl-b**, release, then **d**. The process continues after SSH disconnects. Check the job or reattach from another shell.

```sh
tmux ls
tmux attach -t rivernets_smoothness
```

For an unknown terminal such as `xterm-ghostty`, start the session with this one-command override. [tmux getting started](https://github.com/tmux/tmux/wiki/Getting-Started)

```sh
TERM=xterm-256color tmux new-session -s rivernets_smoothness
```

To inspect or regenerate output, run these commands from the repository root with the environment active.

```sh
tail -n 30 results/hourly_smoothness/benchmark/run.log
cat results/hourly_smoothness/benchmark/progress.json
python -u run_hourly_smoothness.py --config configs/hourly_server.json --mode report
```

After a process crash, reuse the existing tmux shell or create a new session if the server rebooted. Rerun the same benchmark command with `--resume`. Successful inner trials and completed target/model/outer folds are checkpointed. A solver interrupted mid-fit reruns that fit. A scientific configuration, code, or input change requires a fresh `--output-dir` when its fingerprint differs. Use separate named directories for sensitivity studies and smaller selections with `--targets` and `--models`.

## Hourly input audit

The prepared table is `data/benchmark_data/all_static_df.pkl`. It contains 225,339 distinct node-hour rows across 42,788 recorded UTC hours between 2020-10-05 19:00 and 2026-10-02 10:00, inclusive. Availability varies by analyte. The counts below precede window and minimum-hour eligibility filters.

| Target | USGS code | Unit | Observed node-hours | Nodes |
| --- | --- | --- | ---: | ---: |
| Specific conductance | 00095 | µS/cm | 150,997 | 25 |
| pH | 00400 | pH units | 122,122 | 19 |
| Water temperature | 00010 | °C | 151,801 | 25 |
| Dissolved oxygen concentration | 00300 | mg/L | 115,356 | 17 |
| Turbidity | 63680 | FNU | 90,843 | 17 |

The USGS CSV sources confirm the listed parameter codes and units. The ingest in `USGS_Data_Cleaning.ipynb` and `build_history.py` prefers approved records when present in a series, removes invalid timestamps/values, and uses the most recent modification to resolve duplicate instants. It takes the median of available readings in each UTC hour (minimum one) and the median across co-located contributors to the same node-hour. The prepared labels carry neither subhourly coverage fractions nor qualifier flags. Raw files include provisional readings and censored qualifiers. The loader preserves the archived values and missing masks. All calendar features use UTC, including at daylight-saving transitions.

The full archived `graphs/colorado/river_graph_with_stations.pkl` has 124,374 cells in 21 weak components. Its `largest_river_component.pkl` contains 67,401 cells and 67,400 directed segments. The 66 directed physical reaches in `master_compressed_river_graph.pkl` retain endpoints, metre lengths, and original cell paths. Their ordered path segments exactly cover that largest component. The model lives at the 67 reach endpoints. Reach orientation follows flow. Node positions follow ascending physical node ID, and edges follow ascending (upstream ID, downstream ID). The graph's historical `weight` equals length in metres. The new distance-weighted prior uses reciprocal reach length in kilometres.

There are 26 monitoring nodes and 28 distinct station IDs. The two co-locations are node 82982643 (USGS-09085150 and USGS-09085160) and node 83222751 (USGS-09085000 and USGS-393259107194801). Prediction and scoring use the node-hour median already present in the archive. Native MERIT attributes for all nodes come from `data/benchmark_data/static_node_df.pkl`.

| Candidate input | Available at the unseen node? | Treatment |
| --- | --- | --- |
| UTC timestamp | Yes | One diurnal and two annual sine/cosine harmonics by default |
| Elevation, log upstream drainage area, log width | Yes | Three MERIT covariates available at every native node |
| Slope | Partially | Excluded because the static table has a missing value on the modeled graph |
| Local temperature, conductance and other chemistry | No | Only the separately reproduced original task permits local sensor data |
| Target lags, target means and local discharge | No | Excluded from the primary task |
| Contemporaneous labels at training nodes | Yes for retrospective reconstruction | Fit the time-varying fields and provide a network-distance interpolation control |

The known dam inventory in `tailwater_dams.csv` places nine snapped dams on unique compressed reaches using archived original cell paths. Five off-network entries are excluded. A dam on an ambiguous shared endpoint would also be excluded. The similarity weighting uses differences of elevation, log area and log width standardized over the known physical graph. Region boundaries for every edge and observed incoming discharge for every reach are unavailable. The directed area weighting is a drainage-area proxy.

## Historical baseline check

Run `python -m hourly_smoothness.legacy` to refit the smallest archived held-out node ID for each target against `results/basin_comparison_graph_only/whole`. This independent sparse KKT solve reconstructs the original complete-case row mask, predictors, train-node scaling, graph scheme, and sum-zero constraint. It uses the saved inner-fold parameter selection. The comparison checks every held-out row ID and truth value, then compares individual predictions in their original units.

| Target | Held-out node | Hours | Largest absolute prediction difference |
| --- | ---: | ---: | ---: |
| Specific conductance | 47787846 | 720 | 3.94 × 10⁻⁹ µS/cm |
| pH | 67739434 | 7,197 | 7.59 × 10⁻⁷ pH units |
| Water temperature | 47787846 | 720 | 1.08 × 10⁻¹¹ °C |
| Dissolved oxygen concentration | 67739434 | 8,215 | 3.96 × 10⁻⁹ mg/L |
| Turbidity | 67739434 | 8,215 | 1.80 × 10⁻¹⁰ FNU |

All five pass an absolute tolerance of 10⁻⁶ and relative tolerance of 10⁻⁷. This checks one real historical outer fold per target. The historical graph changes a **static node offset** in joint ridge regression. It uses a 26-monitor Kron reduction and includes co-located predictors when selected. For example, the verified conductance fold uses local water temperature, while the pH fold uses local conductance. The new unmonitored task admits different hours. A direct score difference between these protocols cannot isolate a penalty effect.

Across all original whole-basin outer holdouts, the archived equal-station pooled R²/RMSE were 0.385/348.0 µS/cm for conductance, 0.117/0.223 pH units, 0.863/2.62 °C for temperature, 0.700/0.972 mg/L for oxygen, and 0.104/533.4 FNU for turbidity. The old runner selects parameters on inner node MSE and scores the outer predictions against an equal-station weighted observed mean. These numbers come from the existing `benchmark_metrics.csv`. The five independent refits above validate individual predictions on the recorded subset.

On the same physical quadratic operator with the same predictors, let `m` be the training-station count, `s` the mean positive diagonal of its unscaled monitored-node Schur complement, and `c_E` the sum of physical reach weights. The historical quadratic objective uses a **sum** of station MSEs, slope penalty `rho_old ||beta||²`, and graph penalty `lambda_old gᵀ(Schur/s)g`. The matching new parameters are `rho = rho_old/m` and `lambda = c_E lambda_old/(m s)`. These identities reconcile normalization on a common operator. A nonlinear prior on the 67 physical endpoints has its own scientific meaning. Applying it to the 26-node reduced matrix would implicitly change that prior. [Kron reduction](https://motion.me.ucsb.edu/pdf/2011d-db.pdf)

## What the benchmark fits

The static model is `ŷ(i,t) = b₀ + x(i,t)ᵀb + g(i)`. Every family uses the same joint fit, input columns, and target-specific masks. Within each training fold, every node receives equal total weight when estimating predictor and target means and standard deviations. Predictions are transformed back to the target's physical units.

With `m` training nodes, the objective is half the average of the nodes' MSEs, plus `ridge ||b||²/2 + lambda P(g)` and any recorded field tie penalty. The intercept has no ridge. The no-graph control fixes every offset to zero. Spatial penalties act on the **offset**. A complete-prediction map includes the regression and can vary even on a perfectly flat offset. A second control, `network_idw`, uses available training-node observations at the same UTC hour, inverse network-distance weights, and the covariate regression as a fallback.

For each undirected energy, the oriented incidence matrix has one row per physical reach. With positive weights, `L = BᵀWB`, `c_E = Σw`, and `L* = L/(2c_E/n)`. Quadratic smoothing uses `gᵀLg/(2c_E)`; scaling all weights by the same positive constant leaves it invariant. All static comparisons use the same 67 physical endpoint unknowns. There is no inferred interior-cell map. The spectral calculation uses the complete positive spectrum of this small graph. [Spectral graph signals](https://arxiv.org/abs/1211.0053), [graph frequency and variation](https://users.ece.cmu.edu/~asandryh/papers/tsp14.pdf)

| Families | Assumption and implementation |
| --- | --- |
| Quadratic, weighted | Unit reach conductances for the reference. Alternatives use inverse length, attenuated links with mapped dams, or static attribute similarity. A short reach receives stronger inverse-length coupling. |
| Huber, TV, mixed, p-energy | Huber has curvature one below the standardized threshold and linear tails. TV encourages exactly fused neighbors. Mixed and intermediate p trade edge fusion for gradual changes. Weights multiply each edge loss outside its argument. The power-cone solve uses the unsmoothed p-energy. These are discrete reach priors. |
| Trend, squared, fractional | Trend penalizes the mean absolute value of `L_star g` at nodes. Squared uses `||L_star g||²/n`. The spectral family uses `gᵀ(L_star)ˢg/n`, where `L_star = L/(2c_E/n)`. At s=1 and 2 it aliases quadratic and squared. |
| Normalized | Smooths degree-scaled offsets. On a connected component its null vector is proportional to the square root of degree. The model handles a genuinely confounded intercept with a gauge and sets isolated inverse degree to zero. |
| Upstream | At each downstream node, compares its offset with the mean of its parents. Incoming weights are uniform or proportional to drainage area. Headwaters contribute no rows. A positive field ridge controls the additional null directions. |

Constant offsets have zero edge energy on each connected component for the ordinary graph families. A centering constraint separates the common intercept from the spatial offset. Components that have no training anchor revert to the regression. Pure TV uses a second minimum-quadratic-energy solve on the optimal TV face, fixing the primary fit at training observations up to solver tolerance. The server configuration also tests a positive ridge perturbation. Huber, upstream and trend have explicit, reported field ridges. Diagnostics compare the induced plateaus and their sensitivity. [Network lasso](https://web.stanford.edu/~boyd/papers/pdf/network_lasso.pdf), [graph trend filtering](https://www.jmlr.org/papers/volume17/15-147/15-147.pdf), [graph p-energy](https://icml.cc/2009/papers/377.pdf), [Huber convention](https://www.cvxpy.org/api_reference/cvxpy.atoms.elementwise.html#huber)

Time-varying models replace `g(i)` with `g(i,block(t))`. The full server configuration uses consecutive 720-hour (30-day) UTC blocks from the target's first eligible hour. The smoke profile uses 12-hour blocks. **Every observed hourly label is retained.** The regression can vary each hour, while the graph residual is constant within a block. All six time-varying variants share this basis. Compare those variants with `spacetime_quadratic` to isolate a penalty change. Comparing directly with a static fit also changes model capacity.

Spatial energy is averaged across all UTC hours, weighting the last partial block by its duration. Temporal energy is divided by the number of node-hour transitions on the underlying hourly grid; within-block increments are zero. Regularization links adjacent latent hours across missing observations. Intervening hours contribute no data loss. This retrospective fit can borrow from training observations at earlier and later times. A forecasting experiment would require chronological validation and an explicitly causal design. A one-hour basis can be selected in a **new** configuration and run directory for a shorter window subject to the memory preflight. [Time-vertex signal processing](https://arxiv.org/abs/1705.02307)

## Validation and results

The server profile evaluates all eligible grouped outer nodes with at least 24 observed target hours. Each outer-training node in turn serves as an inner holdout. The selected parameters minimize average inner-node MSE on identical masks across families. The staged search evaluates each declared shape or relative-weight alternative at every coarse strength. It tunes slope ridge for the best combination, then refines strength around the selected combination. The fractional spectral exponent grid includes 0.5, 1, 1.5 and 2. Mixed and p-energy grids also include their quadratic and TV endpoints. Endpoint fits use the corresponding quadratic or TV objective. It is a bounded search. Inspect convergence, boundary selections and the trial table before interpreting a close ranking. The smoke profile samples up to six nodes per target in the 72 hours beginning 2025-11-08 at 00:00 UTC and uses two outer and two inner holdouts. The local smoke run completed all 190 outer fits, scored all 95 target/model combinations with complete coverage and produced 95 diagnostic PDFs. Its scores describe that restricted check.

All 23 local tests passed. The suite includes direct held-label perturbations for a static fit, a space-time fit and the network-distance control. A separate command-line test removes one completed outer-fold marker, checks that resume refits only that fold, verifies that the inner checkpoints retain their timestamps, and rejects a changed seed.

Full-profile preflight planned **1,957 outer tasks and up to 573,521 model fits**, including inner validation and outer refitting. Pure TV can invoke the solver twice per fit. The largest field had 4,891 coefficients (67 nodes × 73 blocks). Resource admission estimated 1.13 GiB per worker, a 1 GiB parent reserve and 3.50 GiB of outputs. With a 192 GiB job budget, 128 workers require about 145 GiB of admitted memory. The runner also limits the pool to 85% of available memory and the CPUs visible to the process.

Preflight timed every family on two representative full-span masks from water temperature (151,801 observed node-hours). Every timing probe converged. This Mac estimated **6.6–9.8 worker-hours** across the configured families and targets. Those are aggregate compute hours. Checkpoint and report I/O, plotting, contention, process startup and differences among hosts can add wall time. Run preflight with the intended worker and memory settings on the server to obtain its estimate. The per-family samples and details are in `preflight.json`.

The [validation report](hourly_smoothness_validation.md) breaks down which stations improved on the smoke window. The [verified archive](../reports/hourly_smoothness_smoke.tar.gz) contains the local smoke outputs and the full-profile preflight estimate.

The run root includes the input and source fingerprints, fold definitions and solver diagnostics. Individual trial JSON files under `tasks/<target>/<model>/<held-out-node>/trials/` record parameters, convergence and validation loss. Each completed task writes compressed per-hour predictions, selected physical-node field snapshots, and fit metadata. The `report/` directory contains:

| Output | Interpretation |
| --- | --- |
| `summary.md`, `aggregate_metrics.csv`, `station_metrics.csv` | Target-level and station-level skill in physical units, including pooled equal-station weighting and mean station scores |
| `paired_summary.csv`, `paired_station_deltas.csv` | Candidate-minus-control changes over matched station-hours, with conditional station/seven-day-block bootstrap intervals when coverage supports them |
| `tuning.csv` | Inner-fold trials, selections and failures |
| `coverage_status.csv`, `runtime_memory.csv` | Coverage failures, fallbacks, elapsed time and process peak resident memory |
| `period_metrics.csv`, `field_metrics.csv`, `plateau_duration.csv`, `fields/` and figures | Seasonal, diurnal and event errors, native field ranges, reach jumps, gradients, near-zero edges and connected plateau sizes |

NSE and predictive R² are identical here: each is one minus the squared-error sum divided by the corresponding observed-mean squared-deviation sum with the same weights. KGE (2009) combines correlation, predicted/observed standard deviation and predicted/observed mean. Zero KGE has a different interpretation from zero NSE. Bias is prediction minus observation. Constant series and unavailable KGE components are marked undefined. A model with incomplete coverage cannot earn a complete-case aggregate ranking. The figures visualize estimates at unmonitored nodes. Their truth is unavailable. Sparse field snapshots give lower bounds on plateau durations, especially in the multi-year benchmark. [NSE and KGE interpretation](https://hess.copernicus.org/articles/23/4323/2019/)

The Linux server requires the tracked hourly, graph, static and dam files referenced in `configs/hourly_server.json`. Baseline reproduction additionally uses `effective_laplacians_clean.pkl`, `fourier_interaction_df.pkl`, and the archived whole-basin predictions, tuning files and feature configuration. Use the repository's Git LFS setup if any checkout contains LFS text pointers. This package was developed in the local macOS environment. A server SSH authentication failure prevented a Linux benchmark run from this checkout. Generate the scientific multi-year results by running the server configuration above.
