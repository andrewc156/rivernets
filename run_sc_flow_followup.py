"""Reproduce the fixed conductance correction and test one shared 24-hour flow-change term."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import fcntl
from pathlib import Path

from run_sc_experiment import ROOT, run_arm
from sc_flow_scoring import score_experiment

VARYING_FLOW = {"BENCHMARK_DISCHARGE": "required", "BENCHMARK_GRAPH_VARYING": "discharge"}
COMPONENTS = {
    "full": {},
    "flow_control": {"BENCHMARK_DISCHARGE": "baseline"},
    "flow_varying": VARYING_FLOW,
    "lag_control": {**VARYING_FLOW, "BENCHMARK_DISCHARGE_CHANGE": "baseline"},
    "lag_change": {**VARYING_FLOW, "BENCHMARK_DISCHARGE_CHANGE": "on"},
}
ARCHIVE = ROOT / "results/sc_experiments"
FROZEN = {
    "full": ARCHIVE / "geology/baseline",
    "flow_control": ARCHIVE / "discharge/baseline",
    "flow_varying": ARCHIVE / "discharge/varying_slope",
}


def execute(args, out):
    parts = out / "parts"
    parts.mkdir(exist_ok=True)
    components = dict(COMPONENTS)
    if args.fixed_only:
        components.pop("lag_control")
        components.pop("lag_change")
    dirs = {name: parts / name for name in components}

    # Reproduce the reported retrospective result from the committed full-grid fits.
    if not args.cutoff and not args.smoke:
        dirs.update(FROZEN)
        for directory in FROZEN.values():
            prediction = directory / "specific_conductance_predictions.pkl"
            if not prediction.is_file() or prediction.stat().st_size < 200:
                raise FileNotFoundError(f"Missing archived predictions: {prediction}. "
                                        "Run git lfs pull --include='results/sc_experiments/**'")

    pending = [name for name in components
               if dirs[name].parent == parts and not (dirs[name] / ".complete").exists()]
    if pending:
        workers = min(len(pending), args.cpus)
        with ThreadPoolExecutor(workers) as pool:
            futures = []
            for index, name in enumerate(pending):
                options = components[name].copy()
                if args.cutoff:
                    options["BENCHMARK_TIME_SPLIT"] = args.cutoff.isoformat()
                    if "BENCHMARK_DISCHARGE" in options:
                        options["BENCHMARK_DISCHARGE_REFERENCE"] = "pre_cutoff"
                jobs = args.cpus // workers + (index < args.cpus % workers)
                print(f"Fitting {name} with up to {jobs} workers: {dirs[name] / 'run.log'}", flush=True)
                futures.append((name, pool.submit(run_arm, parts, name, options, jobs, args.smoke)))
            for name, future in futures:
                try:
                    future.result()
                except Exception as exc:
                    raise RuntimeError(f"{name} failed; see {dirs[name] / 'run.log'}") from exc

    destination = out / ("fixed_only" if args.fixed_only else "comparison")
    metrics = score_experiment(dirs["full"], dirs["flow_control"], dirs["flow_varying"], destination,
                               lag_control_dir=dirs.get("lag_control"), lag_change_dir=dirs.get("lag_change"))
    print(metrics.round(4).to_string(index=False))
    print(f"Saved results in {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", type=int, default=128, help="Total CPU budget across concurrent arms")
    parser.add_argument("--out", type=Path, default=ROOT / "results/sc_flow_followup")
    parser.add_argument("--fixed-only", action="store_true", help="Score just the fixed flow correction")
    parser.add_argument("--cutoff", type=date.fromisoformat, metavar="YYYY-MM-DD",
                        help="Refit with training hours strictly before this UTC date and score later hours")
    parser.add_argument("--smoke", action="store_true", help="Refit all required inputs with a reduced grid")
    args = parser.parse_args()
    if args.cpus < 1:
        parser.error("--cpus must be positive")
    scope = f"from_{args.cutoff.isoformat()}" if args.cutoff else "retrospective"
    out = args.out.resolve() / (scope + ("_smoke" if args.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"A run is already active in {out}\n")
        execute(args, out)


if __name__ == "__main__":
    main()
