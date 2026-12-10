"""Run paired Upper Colorado conductance experiments, with one outer node held out."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARMS = {
    "discharge": {
        "baseline": {"BENCHMARK_DISCHARGE": "baseline"},
        "shared_slope": {"BENCHMARK_DISCHARGE": "required"},
        "varying_slope": {"BENCHMARK_DISCHARGE": "required", "BENCHMARK_GRAPH_VARYING": "discharge"},
    },
    "geology": {
        "baseline": {},
        "adjusted": {"BENCHMARK_GRAPH_PENALTY_TEST": "geology"},
    },
}
DOLORES = 96751415


def run_arm(out, arm, options, jobs, smoke, *, target="Specific conductance", basin="upper"):
    directory = out / arm
    directory.mkdir(exist_ok=True)
    done = directory / ".complete"
    if done.exists():
        return
    env = {k: v for k, v in os.environ.items() if not k.startswith("BENCHMARK_")}
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        env[key] = "1"
    env.update(BENCHMARK_BASIN=basin, BENCHMARK_TARGETS=target,
               BENCHMARK_MODELS="Graph-Laplacian", BENCHMARK_SPLIT="loo",
               BENCHMARK_GRAPH_INNER_JOBS=str(jobs), BENCHMARK_RESULTS_DIR=str(directory), **options)
    if smoke:
        env.update(BENCHMARK_GRAPH_WEIGHTINGS="unweighted_compressed", BENCHMARK_GRAPH_LAMBDA_GRID="0.1",
                   BENCHMARK_FS_K="1", BENCHMARK_FS_STATIC="none")
    with (directory / "run.log").open("w") as log:
        subprocess.run([sys.executable, "-u", "water_quality_model_benchmark.py"], cwd=ROOT,
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    done.touch()


def summarize(out, arms):
    summary, station_rows = [], []
    reference = None
    for arm in arms:
        data = pd.read_pickle(out / arm / "specific_conductance_predictions.pkl")
        data = data.set_index(["node", "fold", "row_index"]).sort_index()
        if not data.index.is_unique or not np.isfinite(data[["y_pred", "y_true"]]).all().all():
            raise ValueError(f"Invalid predictions in {arm}")
        if reference is None:
            reference = data.y_true
        elif not reference.equals(data.y_true):
            raise ValueError(f"{arm} does not match the baseline observations and folds")
        error = data.y_pred - data.y_true
        def by_node(values):
            return values.groupby(level="node").mean()
        stats = pd.DataFrame(dict(obs=by_node(data.y_true), obs2=by_node(data.y_true**2),
                                  bias=by_node(error), mse=by_node(error**2),
                                  pred=by_node(data.y_pred), pred2=by_node(data.y_pred**2),
                                  cross=by_node(data.y_pred * data.y_true)))
        station_rows.append(stats.assign(arm=arm, rmse=np.sqrt(stats.mse)).reset_index())
        for subset, s in [("all", stats), ("excluding_dolores", stats.drop(DOLORES, errors="ignore"))]:
            total = s.obs2.mean() - s.obs.mean()**2
            within = (s.obs2 - s.obs**2).mean()
            pred_var = s.pred2.mean() - s.pred.mean()**2
            correlation = ((s.cross.mean() - s.obs.mean()*s.pred.mean()) /
                           np.sqrt(total * pred_var)) if pred_var > 0 else np.nan
            kge = 1 - np.linalg.norm([correlation - 1, np.sqrt(pred_var/total) - 1,
                                      s.pred.mean()/s.obs.mean() - 1])
            summary.append(dict(arm=arm, subset=subset, nodes=len(s),
                                rows=int(data.index.get_level_values("node").isin(s.index).sum()),
                                nse=1-s.mse.mean()/total, kge_2009=kge,
                                within_station_nse=1-(s.mse-s.bias**2).mean()/within,
                                rmse_uS_cm=np.sqrt(s.mse.mean()), bias_uS_cm=s.bias.mean()))
    table = pd.DataFrame(summary)
    table.to_csv(out / "metrics.csv", index=False)
    pd.concat(station_rows).to_csv(out / "station_metrics.csv", index=False)
    print(table.round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=ARMS)
    parser.add_argument("--cpus", type=int, default=64)
    parser.add_argument("--smoke", action="store_true", help="Use a reduced grid in a separate output folder")
    parser.add_argument("--out", type=Path, default=ROOT / "results/sc_experiments")
    args = parser.parse_args()
    if args.cpus < 1:
        parser.error("--cpus must be positive")
    arms = ARMS[args.experiment]
    out = args.out.resolve() / (args.experiment + ("_smoke" if args.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".running"
    lock.mkdir()
    try:
        workers = min(args.cpus, len(arms))
        with ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(run_arm, out, arm, options, args.cpus // workers, args.smoke)
                       for arm, options in arms.items()]
            for future in futures:
                future.result()
        summarize(out, arms)
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
