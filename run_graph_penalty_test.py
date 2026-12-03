"""Run one graph-only penalty experiment on the lab server."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd

from compare_runs import r2_equal, station_means


ROOT = Path(__file__).resolve().parent
TARGETS = ["Specific conductance", "pH", "DO concentration", "Water temperature", "Turbidity"]
# Each arm is (penalty override, edge-weight restriction, lambda restriction).
UNWEIGHTED = "unweighted_compressed"
ARMS = {
    "anchor": {"baseline": ("", "", ""), "anchor_weak": ("anchor-0.01", "", ""),
               "anchor_stronger": ("anchor-0.1", "", ""),
               "covariates": ("covariates", UNWEIGHTED, "1")},
    "confluence": {"baseline": ("", UNWEIGHTED, ""),
                   "area_pairwise": ("mixing-pairwise", UNWEIGHTED, ""),
                   "area_mixing": ("mixing-half", UNWEIGHTED, "")},
    "huber": {"baseline": ("", UNWEIGHTED, ""),
              "huber_strong": ("huber-0.25", UNWEIGHTED, ""),
              "huber_weak": ("huber-0.75", UNWEIGHTED, "")},
}


def run_arm(path, arm, basin, split, target):
    if (path / ".complete").is_file():
        return
    path.mkdir(parents=True, exist_ok=True)
    penalty, weights, lambdas = arm
    env = {key: value for key, value in os.environ.items() if not key.startswith("BENCHMARK_")}
    env.update({
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "BLIS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "PYTHONUNBUFFERED": "1",
        "BENCHMARK_MODELS": "Graph-Laplacian", "BENCHMARK_TARGETS": target,
        "BENCHMARK_BASIN": basin, "BENCHMARK_SPLIT": split,
        "BENCHMARK_GRAPH_PENALTY_TEST": penalty, "BENCHMARK_GRAPH_WEIGHTINGS": weights,
        "BENCHMARK_GRAPH_LAMBDA_GRID": lambdas, "BENCHMARK_RESULTS_DIR": str(path),
    })
    print(f"Starting {path}", flush=True)
    with (path / "run.log").open("w") as log:
        subprocess.run([sys.executable, "water_quality_model_benchmark.py"], cwd=ROOT, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    (path / ".complete").touch()


def mapping_audit(output):
    stations = pd.read_csv(ROOT / "data/colorado/master_wq_station_table.csv")
    crosswalk = pd.read_csv(ROOT / "data/pollution/station_comids.csv")
    pair = crosswalk[crosswalk["station"].isin(["USGS-09085000", "USGS-393259107194801"])]
    pair = pair.merge(stations[["wq_station", "latitude", "longitude"]],
                      left_on="station", right_on="wq_station", validate="one_to_one")
    if len(pair) != 2:
        raise ValueError("Missing gauges in the Roaring Fork mapping audit")
    with (ROOT / "graphs/colorado/master_compressed_river_graph.pkl").open("rb") as file:
        graph = pickle.load(file)
    pair["incoming_model_reaches"] = pair["node"].map(dict(graph.in_degree()))
    pair["shared_node_distinct_comids"] = pair["node"].nunique() == 1 and pair["comid"].nunique() == 2
    pair[["station", "node", "comid", "latitude", "longitude", "incoming_model_reaches",
          "shared_node_distinct_comids"]].to_csv(
        output / "roaring_fork_mapping.csv", index=False
    )
    return crosswalk


def graph_resistance(nodes):
    with (ROOT / "data/benchmark_data/effective_laplacians_clean.pkl").open("rb") as file:
        inverse = np.linalg.pinv(pickle.load(file)["distance_only"])
    diagonal = np.diag(inverse)
    distances = diagonal[:, None] + diagonal[None, :] - 2 * inverse
    return pd.DataFrame(distances, index=nodes, columns=nodes)


def compare_predictions(baseline, variant, metadata, dolores, resistance):
    key = ["node", "row_index", "fold"]
    matched = baseline.merge(variant, on=key, validate="one_to_one", how="outer",
                             indicator=True, suffixes=("_base", "_new"))
    if not matched["_merge"].eq("both").all() or not np.array_equal(
        matched["y_true_base"], matched["y_true_new"]
    ):
        raise ValueError(f"Rows, observed values or folds differ for {metadata}")
    matched = matched.rename(columns={"y_true_base": "y_true", "y_pred_base": "base", "y_pred_new": "new"})
    stations = station_means(matched)
    signed_errors = matched.assign(base_bias=matched.base - matched.y_true,
                                   new_bias=matched.new - matched.y_true)
    stations = stations.join(signed_errors.groupby("node")[["base_bias", "new_bias"]].mean())
    stations["fold"] = matched.groupby("node")["fold"].first()
    for fold, held_out in stations.groupby("fold"):
        train = stations.index.difference(held_out.index)
        stations.loc[held_out.index, "nearest_training_resistance"] = resistance.loc[held_out.index, train].min(axis=1)

    rows = []
    for subset, selected in (("all", stations), ("without_dolores", stations.drop(dolores, errors="ignore"))):
        if subset == "without_dolores" and len(selected) == len(stations):
            continue
        score_base, score_new = r2_equal(selected, "e_base"), r2_equal(selected, "e_new")
        samples = np.random.default_rng(0).integers(len(selected), size=(10000, len(selected)))
        mean, second, base, new = selected[["my", "my2", "e_base", "e_new"]].to_numpy()[samples].mean(axis=1).T
        variance = second - mean ** 2
        valid = variance > 0
        lo, hi = np.quantile((base[valid] - new[valid]) / variance[valid], [0.025, 0.975])
        rows.append({**metadata, "subset": subset, "nodes": len(selected),
                     "r2_base": score_base, "r2_variant": score_new, "delta_r2": score_new - score_base,
                     "delta_r2_ci_low": lo, "delta_r2_ci_high": hi,
                     "rmse_base": np.sqrt(selected.e_base.mean()),
                     "rmse_variant": np.sqrt(selected.e_new.mean()),
                     "nodes_improved": int((selected.e_new < selected.e_base).sum())})
    station_rows = stations.reset_index().assign(**metadata, rmse_base=np.sqrt(stations.e_base.to_numpy()),
                                                 rmse_variant=np.sqrt(stations.e_new.to_numpy()))
    return rows, station_rows.drop(columns=["my", "my2", "e_base", "e_new"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=ARMS)
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=TARGETS,
                        help="water-quality targets to run (default: all five)")
    parser.add_argument("--basins", nargs="+", choices=["whole", "upper"], default=["whole", "upper"])
    parser.add_argument("--splits", nargs="+", choices=["loo", "subbasin"], default=["loo", "subbasin"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=os.environ.get("CPU_BUDGET", "42"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    for values in (args.targets, args.basins, args.splits):
        if len(set(values)) != len(values):
            parser.error("targets, basins and splits must not contain duplicates")

    output = (args.out or ROOT / "results" / "graph_penalty_tests" / args.experiment).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".running"
    try:
        lock.mkdir()
    except FileExistsError:
        parser.error(f"An experiment is already using {output}")
    try:
        execute(args, output)
    finally:
        lock.rmdir()


def execute(args, output):
    arms = ARMS[args.experiment]
    manifest = output / "experiment.json"
    config = {"experiment": args.experiment, "arms": {k: list(v) for k, v in arms.items()}}
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError(f"Experiment settings changed. Use a new output directory: {output}")
    manifest.write_text(json.dumps(config, indent=2) + "\n")

    crosswalk = mapping_audit(output)
    dolores = crosswalk.loc[crosswalk.station.eq("USGS-09180000"), "node"].tolist()
    all_nodes = sorted(crosswalk["node"].unique())
    resistance = graph_resistance(all_nodes)

    combinations = [(basin, split, target) for basin in args.basins for split in args.splits
                    for target in args.targets]
    jobs = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for basin, split, target in combinations:
            target_dir = output / basin / split / target.lower().replace(" ", "_")
            for name, arm in arms.items():
                path = target_dir / name
                jobs[pool.submit(run_arm, path, arm, basin, split, target)] = path
        failures = [str(jobs[job] / "run.log") for job in as_completed(jobs) if job.exception()]
    if failures:
        raise RuntimeError("See failed run logs:\n" + "\n".join(failures))

    rows, station_rows = [], []
    for basin, split, target in combinations:
        name = target.lower().replace(" ", "_")
        target_dir = output / basin / split / name
        predictions = {arm: pd.read_pickle(target_dir / arm / f"{name}_predictions.pkl") for arm in arms}
        pairs = [("baseline", arm) for arm in arms if arm != "baseline"]
        if args.experiment == "confluence":
            pairs.append(("area_pairwise", "area_mixing"))
        for base, variant in pairs:
            metadata = {"basin": basin, "split": split, "target": target, "reference": base, "variant": variant}
            scores, stations = compare_predictions(predictions[base], predictions[variant], metadata,
                                                   dolores, resistance)
            rows.extend(scores)
            station_rows.append(stations)
    pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
    pd.concat(station_rows, ignore_index=True).to_csv(output / "station_comparison.csv", index=False)
    print(f"Wrote comparisons to {output}")


if __name__ == "__main__":
    main()
