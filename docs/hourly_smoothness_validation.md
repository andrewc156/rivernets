# Validation of the hourly smoothness benchmark

The local smoke run reconstructed water quality for 8–10 November 2025 UTC on the 67-node Colorado River graph. All 19 models produced predictions for every held-out hour, with zero fallbacks. Each target contributed two held-out nodes with 72 hours each. Those same 144 observations per target were scored for every model. With two nodes and three days, the run establishes that the benchmark works end to end. Basin-wide performance and seasonal effects remain open. [Smoke configuration](../configs/hourly_smoke.json) · [Coverage table](../results/hourly_smoothness/smoke/report/coverage_status.csv) · [Portable smoke results](../reports/hourly_smoothness_smoke.tar.gz)

Links to individual result tables use the local run directory, `results/hourly_smoothness/smoke`. The archive contains the saved results for readers using a fresh checkout.

## Where the graph penalty helped

For each target, the table gives the graph penalty with the largest reduction in **mean station RMSE** relative to its matched quadratic control. The temperature comparison uses a field that can change every 12 hours in both models. Each other comparison uses a static node offset in both models. Signed station changes are candidate minus control. The last column separately identifies the lowest **equal-station pooled RMSE** among all 19 models, including regression and network-distance interpolation. Both RMSE columns use the target units. [Station deltas](../results/hourly_smoothness/smoke/report/paired_station_deltas.csv) · [Paired comparisons](../results/hourly_smoothness/smoke/report/paired_summary.csv) · [Aggregate metrics](../results/hourly_smoothness/smoke/report/aggregate_metrics.csv)

| Target | Graph penalty | Mean station RMSE, control → candidate (change) | RMSE change by held-out site | Lowest pooled RMSE across all models (pooled R²) |
| --- | --- | --- | --- | --- |
| Specific conductance (µS/cm) | Directed upstream | 539.29 → 431.89 (−107.40) | Greendale −218.1, Dotsero +3.26 | Regression without a graph, 344.1 (−34.94) |
| pH (pH units) | Total variation | 0.273 → 0.189 (−0.084) | South Canyon −0.121, Jensen −0.047 | Network-distance interpolation, 0.104 (0.631) |
| Water temperature (°C) | Space-time model with spatial total variation | 1.247 → 0.641 (−0.606) | Greendale −1.258, Dotsero +0.046 | Static mixed TV/quadratic, 0.617 (0.927) |
| Dissolved oxygen (mg/L) | Squared Laplacian | 0.873 → 0.574 (−0.299) | Jensen −0.586, Dotsero −0.012 | Network-distance interpolation, 0.529 (0.052) |
| Turbidity (FNU) | Fractional Laplacian | 23.77 → 19.12 (−4.66) | Jensen −9.37, Dotsero +0.056 | Network-distance interpolation, 17.35 (−7.812) |

Greendale is Green River near Greendale, Utah (USGS 09234500, node 58738608). Jensen is Green River near Jensen, Utah (09261000, node 67739434). Dotsero is Colorado River near Dotsero, Colorado (09070500, node 81497938). The South Canyon holdout groups the two Colorado River gauges above and below South Canyon Creek near Glenwood Springs, Colorado (09085150 and 09085160, node 82982643). The pair contributes one held-out node. [USGS station names](../data/pollution/station_names.csv) · [Node-to-station mapping](../results/hourly_smoothness/smoke/nodes.csv)

The interpolation control used same-hour readings from other monitored nodes. It had the lowest pooled RMSE for three targets. Even the lowest pooled RMSE corresponded to negative R² for conductance and turbidity, meaning the equal-station test mean had lower squared error on this subset. Conventional test R² and NSE are identical here. Choosing the best family after inspecting these outer scores also favors the observed winner. Two outer nodes provide too little replication for the station/block bootstrap interval.

## What changed along the river

The summaries below describe the fitted node offset. Each percentage is the median fraction of reaches whose endpoint offsets differed by at most 0.01 training-fold standard deviations, across three scheduled snapshots in each of two folds. The largest plateau is the largest connected group of nodes joined by such reaches. A constant offset can coexist with hourly variation from the regression predictors. [Spatial field summaries](../results/hourly_smoothness/smoke/report/field_metrics.csv) · [Per-station variability and bias](../results/hourly_smoothness/smoke/report/station_metrics.csv)

- **Conductance.** Upstream smoothing increased the fused fraction from 61.4% to 65.2%, while the median largest plateau shrank from 14 to 10 nodes. Both models predicted about 8.46 times the observed temporal standard deviation at the median held-out site. The gain came from Greendale.
- **pH.** Both sites improved under TV. The fused fraction changed from 80.3% to 81.8%, and the median largest plateau stayed at 43.5 nodes. Both models reproduced only about one third of observed temporal variability.
- **Water temperature.** Spatial TV improved Greendale while raising Dotsero's RMSE slightly. The fused fraction rose from 49.2% to 93.9% and the median largest plateau expanded from 11 to 43 nodes. The lower error therefore came with a much flatter spatial offset.
- **Dissolved oxygen.** Both sites improved under the squared Laplacian. The fused fraction fell from 71.2% to 9.8%, and the median largest plateau shrank from 24 to 2 nodes. The median temporal standard deviation ratio remained about 0.99.
- **Turbidity.** The fractional Laplacian lowered error mainly at Jensen. Its fused fraction declined from 76.5% to 46.2% and its median largest plateau declined from 25 to 16 nodes. Both models still predicted 3.24 times the observed temporal variability at the median site.

Unmonitored reaches have no reference measurements in these comparisons. The maps show the spatial assumptions that accompany each change in held-out error. Sparse field snapshots give lower bounds on how long a time-varying plateau persists. [Diagnostic figures](../results/hourly_smoothness/smoke/report/figures) · [Plateau durations](../results/hourly_smoothness/smoke/report/plateau_duration.csv)

## Historical baseline and test scope

An independent refit reproduced one original whole-basin holdout per target using its archived predictors and hyperparameters. All five sets of predictions matched within the specified numerical tolerances. The largest absolute discrepancy was 0.000000759 pH units. Historical models could use local sensor values, while this experiment withholds all water-quality measurements at the prediction node. A penalty's effect can be assessed on the matched observations above. [Historical baseline checks and model equations](hourly_smoothness_server.md#historical-baseline-check)

The local test suite checks graph scaling, solver objectives, space-time operators, missing hours, leakage, metrics and missing predictions. The smoke run exercised two inner and two outer holdouts per target, completed 190 outer fits, and produced 95 model/target summaries and 95 diagnostic PDFs. The configured multi-year Linux benchmark is the remaining scientific evaluation. [Server setup, full-run and report commands](hourly_smoothness_server.md) · [Generated smoke summary](../results/hourly_smoothness/smoke/report/summary.md)
