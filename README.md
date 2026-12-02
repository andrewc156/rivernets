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
PYTHON=../.venv/bin/python THREADS=4 bash run_basin_comparison.sh
```

The driver runs five targets in parallel for each basin, including random forest
and gradient boosting. In both arms, all eight models rerun nested leave-one-node-out
validation with the main benchmark's feature and tuning grids. The upper arm uses
the report's four subbasins above Lees Ferry, including the San Juan. Lower Colorado
and Verde observations are excluded before creating the upper arm's folds.

For a Graph-Laplacian-only run across both basins and all five targets, use:

```sh
PYTHON=../.venv/bin/python THREADS=4 bash run_basin_comparison.sh --graph-only
```

The graph-only run uses the same nested validation and tuning grids and writes
to `results/basin_comparison_graph_only/` by default.

`results/basin_comparison/comparison.csv` gives the whole-basin score, the
whole-basin fit scored on upper-basin rows, and the upper-basin fit scored on those
same rows. `retraining_delta_r2` and `retraining_delta_rmse` compare the two fits
on those matched rows. `upper_station_comparison.csv` gives per-node RMSE changes.
Detailed benchmark outputs and per-target logs are in the same directory.

Rerun the same command after a failed job to reuse completed targets. For a fresh
run or after changing code, data or dependencies, pass a new output directory as
the final argument, after `--graph-only` if used.
