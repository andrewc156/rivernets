# Delaware River Basin replication

[Interactive comparison](comparison.html) · [Vector figure](conductance.svg) · [Methods and server commands](../../delaware/README.md)

The Colorado poster’s main finding carries over to Delaware. Removing the river graph cost the most accuracy for conductance and pH. Seasonality mattered most for temperature, and temperature mattered most for dissolved oxygen. The advantage over Ridge shrank when entire subbasins were held out.

On the paper’s full conductance test set, adding 553 site IDs and four same-site variables changed RiverNets RMSE from 151.1 to 152.2 µS/cm with the poster’s equal-reach weighting. Giving each day equal weight changed the same comparison from 126.2 to 121.1 µS/cm. Neither paired interval excludes zero. The monitoring expansion did not produce a consistent improvement.

![The graph advantage shrinks across subbasins. Changing training weights has a larger effect than adding monitoring sites.](conductance.png)

## Same 18,608 test days, 53 held-out reaches

[Smith et al. (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11500705/) published daily specific-conductance predictions for the Delaware River Basin. We scored the six spatial series from the [USGS release](https://doi.org/10.5066/P9GPQDDW) directly. The first two are the Table 1 models. The paper also evaluates by reach, so its choice can differ from the lowest pooled RMSE. We reproduced all 90 [Table 1 scores](table1.csv) identifiable from the release to the reported precision. These include seasonal extremes and the pre-2019 and later comparisons. The other 20 cells require the original discrete-versus-continuous monitoring flags, which are absent from the published prediction table.

The RiverNets fits below use calendar season, terrain and watershed attributes. Added locations contribute training records only. Same-site sensors provide temperature, pH, dissolved oxygen and discharge at test time when available. The off-site experiment uses separate daily gauges. Only the original-reaches fit uses neither extra training records nor same-day measurements. The comparisons match outcomes and dates. They do not isolate architecture because model inputs and training procedures differ.

| Model or RiverNets inputs | RMSE | KGE | NSE | Bias | Reach R² | Median reach RMSE |
|---|---:|---:|---:|---:|---:|---:|
| RF · minimum static + dynamic | 116.5 | 0.673 | 0.770 | -5.0 | 0.698 | 60.1 |
| RGCN · static + dynamic | 134.1 | 0.641 | 0.696 | -21.6 | 0.631 | 68.8 |
| RF · dynamic | 107.6 | 0.767 | 0.804 | +8.4 | 0.678 | 75.5 |
| RGCN · dynamic | 135.2 | 0.729 | 0.690 | -8.3 | 0.544 | 79.4 |
| RF · static + dynamic | 126.2 | 0.644 | 0.731 | -5.1 | 0.663 | 69.9 |
| RGCN · minimum static + dynamic | 136.7 | 0.639 | 0.684 | -23.4 | 0.597 | 70.8 |
| Original reaches | 151.1 | 0.617 | 0.614 | -10.3 | 0.568 | 76.9 |
| Added locations | 145.7 | 0.621 | 0.641 | -14.5 | 0.581 | 81.3 |
| Same-site sensors | 152.4 | 0.615 | 0.607 | -12.5 | 0.558 | 77.0 |
| Locations and same-site sensors | 152.2 | 0.592 | 0.608 | -15.5 | 0.578 | 82.7 |
| Off-site gauges | 148.7 | 0.622 | 0.626 | -5.9 | 0.578 | 74.1 |
| Locations and off-site gauges | 143.2 | 0.629 | 0.653 | -11.3 | 0.593 | 79.4 |
| All sources | 150.3 | 0.599 | 0.618 | -15.3 | 0.590 | 79.1 |
| Added reaches with ≥30 days | 155.4 | 0.602 | 0.591 | -13.8 | 0.561 | 74.1 |
| Availability flags only | 147.3 | 0.622 | 0.633 | -14.9 | 0.578 | 80.3 |

Errors and bias are in µS/cm. Lower RMSE and higher KGE, NSE and R² are better. Pooled metrics give each observed reach-day one vote. Reach R² gives each reach one vote. RiverNets and its controls were tuned using five training folds with equal weight per reach.

The linear graph model can predict physically impossible negative conductance. There were 303 such predictions on the original reaches and 372 with both additions. All scores use the raw predictions. These fits are research comparisons and would need a nonnegative response model for operational use.

### How much do more sensors help?

| Training and predictor changes | Five folds | Inner leave-one-out | Equal days, five folds |
|---|---:|---:|---:|
| Original reaches | 151.1 | 138.5 | 126.2 |
| Added locations | 145.7 | 141.0 | 122.5 |
| Same-site sensors | 152.4 | 143.7 | 127.2 |
| Locations and same-site sensors | 152.2 | 146.8 | 121.1 |
| Off-site gauges | 148.7 | 136.7 | 126.2 |
| Locations and off-site gauges | 143.2 | 139.4 | 122.2 |
| All sources | 150.3 | 145.7 | 120.9 |
| Added reaches with ≥30 days | 155.4 | 146.8 | 127.1 |
| Availability flags only | 147.3 | 141.8 | 125.2 |

All cells are pooled RMSE in µS/cm on the same outer holdout. The first two columns change only the inner validation strategy. The apparent benefit of added locations reverses between them. The last column weights reach-days equally during both fitting and tuning. The first column remains the primary comparison.

With equal weight per reach-day, adding both locations and variables changed pooled RMSE from 126.2 to 121.1 µS/cm (KGE 0.718, NSE 0.752). Only 24 of 53 reaches improved. The paired 95% interval for the change spans -16.0 to +8.8 µS/cm. Changing the training weights had a larger effect than adding sensors to the poster-weighted model.

### Daily monitoring versus occasional samples

Each row fixes the predictor set and changes the available conductance training sites. The nine-gauge column adds only 4,264 approved daily records. The final column adds the full 8,052 supplemental reach-days, including those nine gauges. Values are pooled RMSE in µS/cm. All fits use five inner folds.

| Equal weight per | Inputs at prediction | Original sites | Add nine gauges | All added sites |
|---|---|---:|---:|---:|
| Reach | No live readings | 151.1 | 150.5 | 145.7 |
| Reach | Same-site readings | 152.4 | 151.5 | 152.2 |
| Reach | Off-site gauges | 148.7 | 148.2 | 143.2 |
| Day | No live readings | 126.2 | 123.4 | 122.5 |
| Day | Same-site readings | 127.2 | 123.7 | 121.1 |
| Day | Off-site gauges | 126.2 | 123.4 | 122.2 |

Six of the nine gauges have hundreds of approved daily values. The other three have only two or three within the date range. [Paired checks](gauge_check.csv) include a reach bootstrap for the nine-gauge change relative to the original network.

### Matched local controls

Pooled RMSE in µS/cm on the full spatial holdout. Each column uses the same eligible predictors. Models select their own annual harmonics. These are local fits. The forest below is independent of the archived RF predictions.

| Model | Original | Locations | Same-site sensors | Both |
|---|---:|---:|---:|---:|
| RiverNets | 151.1 | 145.7 | 152.4 | 152.2 |
| Ridge | 136.7 | 139.4 | 137.8 | 145.1 |
| OLS | 137.2 | 138.7 | 136.3 | 144.5 |
| Elastic Net | 136.6 | 142.1 | 137.8 | 147.1 |
| Spline GAM | 148.8 | 152.2 | 155.8 | 161.3 |
| Random forest | 129.1 | 149.1 | 134.4 | 157.0 |
| Gradient boosting | 128.0 | 142.9 | 132.1 | 143.5 |

With both additions, Gradient boosting had the lowest local pooled RMSE (143.5 µS/cm). The highest equal-reach R² was 0.644 for Gradient boosting. These rankings describe the held-out data. They did not determine which models were fitted.

### Paired sensor comparisons using the primary five-fold fits

| Comparison | Change in pooled RMSE | 95% interval | Reaches improved |
|---|---:|---:|---:|
| Added locations vs Original reaches | -5.4 | -12.0 to -1.4 | 33 / 53 |
| Same-site sensors vs Original reaches | +1.3 | -3.4 to +4.3 | 25 / 53 |
| Locations and same-site sensors vs Original reaches | +1.1 | -10.2 to +8.6 | 30 / 53 |
| Off-site gauges vs Original reaches | -2.3 | -5.3 to +1.0 | 31 / 53 |
| Locations and off-site gauges vs Added locations | -2.5 | -4.9 to +0.3 | 29 / 53 |
| All sources vs Locations and same-site sensors | -1.8 | -2.9 to -0.4 | 31 / 53 |
| Locations and same-site sensors vs Added locations | +6.5 | -0.8 to +12.7 | 23 / 53 |
| Locations and same-site sensors vs Same-site sensors | -0.3 | -8.4 to +4.7 | 23 / 53 |
| Added reaches with ≥30 days vs Locations and same-site sensors | +3.3 | +0.0 to +10.1 | 32 / 53 |
| Locations and same-site sensors vs Availability flags only | +4.9 | -1.9 to +9.8 | 24 / 53 |

Differences are left minus right. The intervals resample whole reaches in pairs 5,000 times. Spatial dependence and the small number of independent subbasins limit interpretation. The 30-day screen applies only to added reaches. The availability experiment uses flags for measured variables and omits their values.

### Which observations matter most?

Reach `865_1` contributes 1,290 test days and 61.1% of the squared error with added locations and same-site sensors. Its most frequent contributor is 01473169 (Valley Creek at PA Turnpike Br near Valley Forge). Leaving it out of scoring would give 98.4 µS/cm. It remains in every headline result. [Per-reach scores](by_node.csv.gz) include the corresponding diagnostic for every reach and model.

| Calendar quarter | Paper RF | Paper RGCN | Original reaches | Added sites and same-site sensors |
|---|---:|---:|---:|---:|
| Winter | 176.8 | 206.6 | 228.3 | 229.2 |
| Spring | 94.4 | 108.8 | 124.0 | 126.4 |
| Summer | 93.1 | 104.0 | 115.1 | 116.0 |
| Fall | 102.0 | 116.2 | 137.8 | 138.1 |

The paper defines winter as January through March, followed by the next three calendar quarters. All cells above are pooled RMSE. [Additional masks](subsets.csv) include the tails, dates before and from 2019, complete sensor days and disconnected reaches.

### What changes when every reach counts equally?

The dynamic-only RF had the smallest pooled RMSE among the archived models (107.6 µS/cm). Its median reach RMSE was 75.5 µS/cm, compared with 60.1 for the Table 1 RF. Long records can drive the pooled ranking. The **By reach** view in the [interactive report](comparison.html) compares empirical distributions of RMSE and KGE as in Figure 2 of the paper.

All 53 reaches have RMSE. Two have just one day, leaving 51 with defined KGE. Among those, two RF reaches and three RGCN reaches fall below −0.41 for the Table 1 models. Excluding the two-day reach `896_1` gives one and two respectively, matching the counts in the paper. We found no explicit record-length rule in the [supporting information](https://doi.org/10.1021/acs.est.4c05004.s001). No reach is excluded from the primary test mask.

The Table 1 RF had lower RMSE than the RGCN at 33 of 53 reaches. Our paired two-sided Wilcoxon test gives p = 0.152 on all 53, versus 0.088 on the 50 with at least three days. The article reports p < 0.12. The [rank checks](rank_checks.csv) use archived values, a normal approximation and continuity correction. They are sensitivity checks with unadjusted p-values. The article’s exact test settings and exclusions remain uncertain.

## Analytics Day transfer

For the four poster tasks we require the target and its original companion sensors to be observed on the same reach-day. Conductance uses temperature. Temperature and pH each use conductance. Dissolved oxygen uses both temperature and conductance. The targets here are restricted to conductance sampling days. These are daily reconstructions with other measurements at the prediction site. They do not test a completely unmonitored river.

[![Delaware model comparison and fixed-feature input removals](poster_models.png)](poster_models.svg)

### Fixed paper holdout, equal-reach R²

| Outcome | Reaches | Days | RiverNets | Ridge | OLS | Elastic Net | Spline GAM | Random forest | Gradient boosting | RiverNets with extra sites |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Specific conductance | 49 | 15,990 | 0.586 | 0.215 | 0.220 | 0.215 | 0.228 | 0.012 | 0.260 | 0.591 |
| pH | 50 | 9,217 | 0.483 | 0.193 | 0.191 | 0.192 | 0.361 | 0.394 | 0.431 | 0.508 |
| Water temperature | 49 | 15,990 | 0.844 | 0.846 | 0.846 | 0.846 | 0.847 | 0.843 | 0.850 | 0.839 |
| DO concentration | 48 | 5,963 | 0.543 | 0.498 | 0.496 | 0.497 | 0.472 | 0.481 | 0.580 | 0.540 |

Specific conductance scored 0.586 with RiverNets and 0.260 with the strongest control (Gradient boosting). pH scored 0.483 with RiverNets and 0.431 with the strongest control (Gradient boosting).

On precisely the same 15,990 conductance days, pooled RMSE is 152.6 µS/cm for the poster-input graph, 123.3 for the paper's headline RF and 142.7 for its headline RGCN. The paper models did not use same-day water temperature at the target site.

### Repeating the spatial stress test

The following Delaware fits use only the original training partition, with nested leave-one-reach-out tuning. Single-reach and HUC8 tests cover all eligible training reaches. The middle column pools 20 draws of three reaches, giving each sampled reach equal total weight. The sample mix can differ between columns.

| Outcome | Colorado single | Delaware single | Delaware three | Delaware subbasin |
|---|---:|---:|---:|---:|
| Specific conductance | 0.385 / -0.110 | 0.385 / 0.201 | 0.277 / 0.152 | 0.195 / 0.180 |
| pH | 0.117 / 0.003 | 0.474 / 0.242 | 0.528 / 0.241 | 0.117 / 0.129 |
| Water temperature | 0.863 / 0.864 | 0.830 / 0.831 | 0.826 / 0.824 | 0.819 / 0.828 |
| DO concentration | 0.700 / 0.701 | 0.478 / 0.482 | 0.567 / 0.524 | 0.441 / 0.473 |

Each pair is **graph / Ridge**, scored by equal-reach R². The [Colorado archive](../split_comparison.csv) uses hourly records. Similar scores across basins do not imply identical prediction difficulty. The [nested Delaware results](spatial_metrics.csv) include the observation counts and other scores.

### Does the graph still have a nearby observation?

These conductance results pair exactly the same records in the single-reach and whole-subbasin tests. A connection is a path along the nontidal river graph to another eligible training reach. Each R² difference is RiverNets minus Ridge, computed within the indicated group.

| Connection to training data | Reaches | One reach out | Whole subbasin out |
|---|---:|---:|---:|
| Connected in both | 106 | +0.321 | +0.169 |
| Disconnected by subbasin holdout | 75 | +0.228 | -0.069 |
| Disconnected in both | 15 | +0.004 | +0.020 |
| All eligible reaches | 196 | +0.184 | +0.016 |

Among the 106 reaches still connected in both tests, the median distance to the nearest training reach rose from 9.3 to 56.8 km. RiverNets still reduced RMSE at 72 of them in the subbasin test. These are approximate undirected network distances. The comparison is descriptive because the training records and selected settings also change. [All outcomes](connectivity.csv) · [Nearest reaches and errors](spatial_by_node.csv.gz)

### Repeating the poster’s input removals

The first row gives equal-reach R² with all available poster features and four annual harmonics. Subsequent rows show the change after removing one input. Negative values mean accuracy fell. Every row retunes the penalties in nested leave-one-reach-out tests on the same Delaware training records. The fixed feature set differs from the one selected by cross-validation in the spatial comparison above.

| Input removed | Temperature | Dissolved oxygen | Conductance | pH |
|---|---:|---:|---:|---:|
| Full model R² | 0.830 | 0.472 | 0.386 | 0.475 |
| Graph term | +0.001 | +0.006 | -0.187 | -0.233 |
| Annual cycle | -0.806 | -0.006 | -0.003 | -0.008 |
| Water temperature | — | -0.045 | +0.001 | — |
| Specific conductance | +0.000 | +0.001 | — | -0.015 |
| Elevation | -0.005 | +0.007 | -0.023 | +0.031 |
| Log upstream area | +0.000 | -0.005 | +0.003 | +0.006 |
| Local slope | +0.001 | +0.004 | +0.002 | +0.021 |

Removing the graph changed R² by -0.187 for conductance and -0.233 for pH. Removing the annual cycle changed temperature R² by -0.806. Omitting temperature changed dissolved oxygen R² by -0.045. These were also the largest drops for the corresponding outcomes in Colorado.

A dash means the model never used that input. Daily data cannot resolve the hour-of-day cycle, and the Delaware data omit channel width. The [full results](ablation_metrics.csv) and [per-reach errors and settings](ablation_settings.csv.gz) cover every removal. The interactive report also includes the [original Colorado table](../ablation/ablation_results.csv).

### Removing sensors on the paper’s conductance holdout

The reference for this check uses all added locations and all same-site sensors. Each row removes one input and retunes on training reaches. Positive changes in R² favor removal. The graph-term check fixes the selected feature set and retunes Ridge.

| Removed input | Change in reach R² | Change in pooled RMSE |
|---|---:|---:|
| Graph term | -0.028 | -7.7 |
| Temperature | +0.005 | -1.6 |
| pH | +0.000 | -3.9 |
| Dissolved oxygen | +0.004 | -1.7 |
| Discharge | -0.003 | +1.4 |

## What was measured?

| Partition | Site IDs | Reaches | Days | Temperature | pH | Oxygen | Discharge | All four |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 1,147 | 205 | 121,594 | 112,028 | 78,330 | 81,623 | 97,359 | 52,470 |
| Test | 423 | 53 | 18,608 | 15,990 | 9,217 | 7,586 | 11,291 | 978 |
| Added | 553 | 336 | 8,052 | 7,865 | 3,726 | 3,267 | 4,355 | 190 |

The 553 added IDs represent 547 distinct reported coordinate pairs on 336 NHD reaches. 9 IDs have 4,264 approved daily conductance matches. Other records are discrete samples. The median added reach has four observed days. Identifiers, coordinates and reaches are different measures of coverage. [Site inventory](../../data/delaware/inventory.csv.gz) distinguishes retrieved daily values and samples.

The separate off-site sensitivity uses 16 additional USGS gauges on 15 flowlines. They supply regional discharge for 16,654 test days and temperature for 6,810. No conductance from this gauge set enters the analysis. Coverage means at least one external gauge reported that day. A reporting gauge may be far from the prediction site.

The article's full predictor archive was not used. The 18 fixed StreamCat watershed attributes include static land-cover snapshots. They cannot reproduce the paper's historical meteorology, land-use changes or deicing predictors. This is a spatial reconstruction, with no claim about forecasting future dates. Three test reaches have no route to a training label after tidal links are removed. Their predictions retain the global regression and have zero local offset.

The original contributor column has 1,579 distinct strings, some listing multiple sites. Splitting and deduplicating gives 1,570 individual IDs. The added sites were screened against those IDs. We use the archived responses for the entire original sample.

[Full metrics](metrics.csv) · [Paired differences](comparisons.csv) · [Selected settings](settings.csv.gz) · [Predictions](predictions.csv.gz) · [Validation sensitivity](loo/metrics.csv)
