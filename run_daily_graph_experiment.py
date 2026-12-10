"""Fit and evaluate the river graph at daily resolution using held-out monitoring nodes."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from daily_water_quality_metrics import daily_scores, hourly_to_daily
from run_sc_experiment import ROOT, run_arm


TARGETS = {
    "sc": ("Specific conductance", "µS/cm"),
    "ph": ("pH", "pH units"),
    "oxygen": ("DO concentration", "mg/L"),
    "temperature": ("Water temperature", "°C"),
    "turbidity": ("Turbidity", "FNU"),
}
# All three archives are versioned. The San Juan exclusion is in the non-tree archive.
ARCHIVES = {
    "whole": "basin_comparison_graph_only/whole",
    "upper": "basin_comparison_graph_only/upper",
    "upper_minus_san_juan": "basin_comparison_without_trees_upper_minus_san_juan/upper_minus_san_juan",
}
GRAPH = "Graph-Laplacian"
DAY_KEY = ["node", "date"]


def prediction_name(target):
    return target.lower().replace(" ", "_") + "_predictions.pkl"


def indexed_days(frame):
    frame = frame.assign(date=pd.to_datetime(frame.date, utc=True).astype("datetime64[ns, UTC]"))
    indexed = frame.set_index(DAY_KEY).sort_index()
    if not indexed.index.is_unique:
        raise ValueError("Duplicate station-day")
    return indexed


def check_same_days(reference, candidate, description):
    if (not reference.index.equals(candidate.index)
            or not np.array_equal(reference.n_hours, candidate.n_hours)
            or not np.allclose(reference.y_true, candidate.y_true, rtol=1e-12, atol=1e-12)):
        raise ValueError(f"Different station-days, hour counts, or observations in {description}")


def run_fits(suite, cases, args):
    pending = [(b, t) for b, t in cases if not (suite / "fits" / b / t / ".complete").exists()]
    if not pending:
        return
    workers = min(len(pending), args.cpus)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for i, (basin, key) in enumerate(pending):
            parent = suite / "fits" / basin
            parent.mkdir(parents=True, exist_ok=True)
            jobs = args.cpus // workers + (i < args.cpus % workers)
            log = parent / key / "run.log"
            print(f"Daily refit | {basin} | {TARGETS[key][0]} | {jobs} workers | {log}", flush=True)
            job = pool.submit(run_arm, parent, key, {"BENCHMARK_DAILY_MIN_HOURS": str(args.min_hours)},
                              jobs, args.smoke, basin=basin, target=TARGETS[key][0])
            futures[job] = log
        failed = [futures[job] for job in as_completed(futures) if job.exception() is not None]
        if failed:
            raise RuntimeError("Failed refits. See run logs and rerun to resume:\n" + "\n".join(map(str, failed)))


def collect_hourly_days(cases, min_hours):
    observations = pd.read_pickle(ROOT / "data/benchmark_data/all_static_df.pkl")
    results = {}
    for basin, key in cases:
        target, _ = TARGETS[key]
        name = prediction_name(target)
        archive = ROOT / "results" / ARCHIVES[basin] / name
        hourly = pd.read_pickle(archive)
        graph = hourly.loc[hourly.model.eq(GRAPH)]
        daily = indexed_days(hourly_to_daily(graph, observations, target, min_hours))
        if daily.empty:
            raise ValueError(f"No days meet the {min_hours}-hour threshold for {basin} / {target}")
        results[basin, key] = daily[["n_hours", "y_true"]].assign(hourly_averaged=daily.y_pred)
    return results


def add_refit_predictions(suite, results):
    for (basin, key), days in results.items():
        target, _ = TARGETS[key]
        refit = pd.read_pickle(suite / "fits" / basin / key / prediction_name(target))
        if (set(refit.target) != {target} or set(refit.model) != {GRAPH}
                or not refit.groupby("fold").node.nunique().eq(1).all()
                or not refit.groupby("node").fold.nunique().eq(1).all()):
            raise ValueError(f"Unexpected target, model or holdout folds in {basin} / {key}")
        refit = indexed_days(refit)
        check_same_days(days, refit, f"{basin} / {target}")
        days["daily_refit"] = refit.y_pred


def summarize(suite, results, methods, all_basins):
    pooled, stations, predictions, common = [], [], [], []
    for (basin, key), days in results.items():
        target, unit = TARGETS[key]
        meta = dict(basin=basin, target=target, unit=unit)
        observations = days.reset_index()
        predictions.append(observations.assign(**meta))
        for method in methods:
            scoring = observations.assign(y_pred=observations[method])
            score, per_station = daily_scores(scoring)
            pooled.append(dict(**meta, method=method, **score))
            stations.append(per_station.assign(**meta, method=method))
        if all_basins:
            retained = results["upper_minus_san_juan", key]
            subset = days[days.index.get_level_values("node").isin(retained.index.get_level_values("node").unique())]
            check_same_days(retained, subset, f"three-basin comparison for {target}")
            for method in methods:
                score, _ = daily_scores(subset.assign(y_pred=subset[method]).reset_index())
                common.append(dict(**meta, evaluation_basin="upper_minus_san_juan", method=method, **score))

    table = pd.DataFrame(pooled)
    with TemporaryDirectory(dir=suite) as tmp_dir:
        tmp = Path(tmp_dir)
        pd.concat(stations, ignore_index=True).to_csv(tmp / "station_metrics.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_csv(tmp / "daily_predictions.csv.gz", index=False)
        if common:
            pd.DataFrame(common).to_csv(tmp / "common_station_metrics.csv", index=False)
        table.to_csv(tmp / "metrics.csv", index=False)
        for output in tmp.iterdir():
            output.replace(suite / output.name)
    print(table[["basin", "target", "method", "nodes", "days", "nse", "kge_2009", "r2", "rmse", "unit"]]
          .round(4).to_string(index=False))
    print(f"Results: {suite}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--basin", choices=["all", *ARCHIVES], default="all")
    cli.add_argument("--target", choices=["all", *TARGETS], default="all")
    cli.add_argument("--min-hours", type=int, default=18, help="Minimum paired hourly observations per UTC day (1–24)")
    cli.add_argument("--cpus", type=int, default=128, help="Total daily refit worker budget")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--hourly-only", action="store_true", help="Score daily means of archived hourly predictions without fitting")
    mode.add_argument("--smoke", action="store_true", help="Check all outer folds with a reduced daily tuning grid")
    cli.add_argument("--out", type=Path, default=ROOT / "results/daily_graph")
    args = cli.parse_args()
    if not 1 <= args.min_hours <= 24 or args.cpus < 1:
        cli.error("--min-hours must be 1–24 and --cpus must be positive")

    basins = list(ARCHIVES) if args.basin == "all" else [args.basin]
    keys = list(TARGETS) if args.target == "all" else [args.target]
    cases = [(basin, key) for basin in basins for key in keys]
    mode_name = "hourly_only" if args.hourly_only else ("smoke" if args.smoke else "full")
    suite = args.out.resolve() / f"min{args.min_hours}" / mode_name
    if args.basin != "all" or args.target != "all":
        suite = suite / f"{args.basin}_{args.target}"
    suite.mkdir(parents=True, exist_ok=True)
    with (suite / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            cli.exit(1, f"A run is already using {suite}\n")
        results = collect_hourly_days(cases, args.min_hours)
        methods = ["hourly_averaged"]
        if not args.hourly_only:
            run_fits(suite, cases, args)
            add_refit_predictions(suite, results)
            methods.append("daily_refit")
        summarize(suite, results, methods, args.basin == "all")


if __name__ == "__main__":
    main()
