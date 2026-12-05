"""Run and compare graph-only Upper Basin experiments on four water-quality targets."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd

from compare_runs import r2_equal, station_means
from run_sc_experiment import ROOT, run_arm


def temperature_options(air, dam, interaction=False):
    options = {"BENCHMARK_AIRTEMP": air, "BENCHMARK_TAILWATER": dam}
    if interaction:
        options["BENCHMARK_TAILWATER_AIR_INTERACTION"] = "on"
    return options


# Each comparison starts with its matched control. pH has two evaluation samples.
EXPERIMENTS = {
    "temperature": ("Water temperature", "°C", {"air_and_dams": {
        "baseline": temperature_options("baseline", "baseline"),
        "air": temperature_options("on", "baseline"),
        "tailwater": temperature_options("baseline", "on"),
        "combined": temperature_options("on", "on"),
        "downstream_air_response": temperature_options("on", "on", interaction=True),
    }}),
    "ph": ("pH", "pH units", {
        "live_donors": {"no_donors": {}, "live_donors": {"BENCHMARK_NEIGHBOUR": "nested"}},
        "local_temperature": {
            "diel_baseline": {"BENCHMARK_PHDIEL_TRAILING": "baseline"},
            "trailing_diel": {"BENCHMARK_PHDIEL_TRAILING": "on"},
        },
    }),
    "oxygen": ("DO concentration", "mg/L", {"saturation": {
        name: {"BENCHMARK_DOSAT_TRAILING": name} for name in ["baseline", "predictors", "departure"]
    }}),
    "turbidity": ("Turbidity", "FNU", {
        "full_sample": {"full_seasonal": {"BENCHMARK_GRAPH_VARYING": "annual", "BENCHMARK_RUNOFF": "event_full"}},
        "runoff": {
            name: {"BENCHMARK_GRAPH_VARYING": "annual", "BENCHMARK_RUNOFF": "event_" + name}
            for name in ["baseline", "additive", "seasonal"]
        },
    }),
}


def read_predictions(directory, target):
    name = target.lower().replace(" ", "_") + "_predictions.pkl"
    frame = pd.read_pickle(directory / name)
    if frame.empty or set(frame.target) != {target} or set(frame.model) != {"Graph-Laplacian"}:
        raise ValueError(f"Wrong or missing target/model in {directory / name}")
    if not (frame.groupby("node").fold.nunique().eq(1).all() and frame.groupby("fold").node.nunique().eq(1).all()):
        raise ValueError(f"Expected one held-out node per fold in {directory}")
    indexed = frame.set_index(["node", "fold", "row_index"]).sort_index()
    if not indexed.index.is_unique or not np.isfinite(indexed[["y_pred", "y_true"]]).all().all():
        raise ValueError(f"Invalid or duplicate predictions in {directory}")
    return indexed


def summarize(path, key):
    target, unit, comparisons = EXPERIMENTS[key]
    rows, details = [], []
    for sample, arms in comparisons.items():
        control = next(iter(arms))
        base = read_predictions(path / control, target)
        for arm in arms:
            fitted = read_predictions(path / arm, target)
            if not base.y_true.equals(fitted.y_true):
                raise ValueError(f"Different held-out observations or folds in {control} and {arm}")
            pairs = base.assign(base=base.y_pred, new=fitted.y_pred).reset_index()
            stats = station_means(pairs)
            bias = (pairs.new - pairs.y_true).groupby(pairs.node).mean()
            within_variance = (stats.my2 - stats.my**2).mean()
            within_error = (stats.e_new - bias**2).mean()
            score = r2_equal(stats, "e_new")
            meta = dict(target=target, sample=sample, control=control, arm=arm, unit=unit)
            rows.append(dict(**meta, nodes=len(stats), rows=len(pairs), r2=score, nse=score,
                             delta_r2=score - r2_equal(stats, "e_base"),
                             within_station_nse=1 - within_error / within_variance if within_variance > 0 else np.nan,
                             rmse=np.sqrt(stats.e_new.mean()), bias=bias.mean(),
                             nodes_improved=int((stats.e_base - stats.e_new > 1e-12 * stats.e_base).sum())))
            details.append(pd.DataFrame(dict(rmse=np.sqrt(stats.e_new), baseline_rmse=np.sqrt(stats.e_base),
                                             bias=bias)).reset_index().assign(**meta))
    if key == "turbidity":
        from turbidity_events import score_events
        score_events({name: path / name for arms in comparisons.values() for name in arms}, path)
    summary = pd.DataFrame(rows)
    pd.concat(details, ignore_index=True).to_csv(path / "station_metrics.csv", index=False)
    summary.to_csv(path / "metrics.csv", index=False)
    return summary


def run(args, keys, out):
    pending = []
    with ExitStack() as locks:
        for key in keys:
            path = out / key
            path.mkdir(parents=True, exist_ok=True)
            lock = locks.enter_context((path / ".lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"A run is already active in {path}")
            target, _, comparisons = EXPERIMENTS[key]
            for arms in comparisons.values():
                for arm, options in arms.items():
                    if not (path / arm / ".complete").exists():
                        pending.append((path, arm, options, target))

        if pending:
            workers = min(args.cpus, len(pending))
            with ThreadPoolExecutor(workers) as pool:
                futures = {}
                for i, (path, arm, options, target) in enumerate(pending):
                    # When queueing more arms than CPUs, each active fit uses one CPU.
                    jobs = args.cpus // workers + (i < args.cpus % workers)
                    log = path / arm / "run.log"
                    print(f"{target} / {arm}: up to {jobs} workers. Log: {log}", flush=True)
                    future = pool.submit(run_arm, path, arm, options, jobs, args.smoke, target=target)
                    futures[future] = log
                failures = []
                for future in as_completed(futures):
                    if future.exception() is not None:
                        failures.append(str(futures[future]))
                if failures:
                    raise SystemExit("Failed fits. Check these logs and rerun to resume:\n" + "\n".join(failures))

        table = pd.concat([summarize(out / key, key) for key in keys], ignore_index=True)
        if args.target == "all":
            table.to_csv(out / "metrics.csv", index=False)
        print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="?", default="all", choices=["all", *EXPERIMENTS])
    parser.add_argument("--cpus", type=int, default=128, help="Total worker budget for this invocation")
    parser.add_argument("--smoke", action="store_true", help="Run all outer folds with a reduced tuning grid")
    parser.add_argument("--out", type=Path, default=ROOT / "results/upper_graph_target_experiments")
    args = parser.parse_args()
    if args.cpus < 1:
        parser.error("--cpus must be positive")
    run(args, EXPERIMENTS if args.target == "all" else [args.target],
        args.out.resolve() / ("smoke" if args.smoke else "full"))
