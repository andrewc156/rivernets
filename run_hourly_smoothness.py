"""Benchmark smoothness priors on hourly unseen-station reconstructions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import importlib.metadata as md
import json
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs/hourly_server.json"


def settings(args):
    path = args.config.resolve()
    overrides = json.loads(path.read_text())
    cfg = json.loads((path.parent / overrides.pop("extends")).read_text()) if "extends" in overrides else {}
    cfg.update(overrides)
    if args.mode in {"smoke", "benchmark"} and args.mode != cfg["profile"]:
        raise ValueError(f"Use the {args.mode} configuration for --mode {args.mode}")
    for name in ["seed", "workers", "threads_per_worker", "memory_budget_gb"]:
        if getattr(args,name) is not None:
            cfg[name] = getattr(args,name)
    for name in ["targets", "models"]:
        if getattr(args,name):
            selected = [item for value in getattr(args,name) for item in value.split(",")]
            unknown = set(selected)-set(cfg[name])
            if unknown:
                raise ValueError(f"Unknown {name}: {unknown}. Available: {cfg[name]}")
            cfg[name] = list(dict.fromkeys(selected))
    for name in ["workers","threads_per_worker","block_hours","diagnostic_hours"]:
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not 0 < cfg["memory_budget_gb"] < float("inf"):
        raise ValueError("memory-budget-gb must be finite and positive")
    if (type(cfg["seed"]) is not int or cfg["seed"] < 0
            or type(cfg["bootstrap_reps"]) is not int or cfg["bootstrap_reps"] < 1
            or not 0 < cfg["plateau_tolerance"] < 1):
        raise ValueError("Invalid seed, bootstrap count, or plateau tolerance")
    # Set before loading numerical libraries in the parent and inherited spawned workers.
    for var in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
                "BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
        os.environ[var] = str(cfg["threads_per_worker"])
    os.environ["MPLBACKEND"] = "Agg"
    return cfg


def positive(x):
    return isinstance(x,(int,float)) and 0 < x < float("inf")


def validate(cfg, data):
    import pandas as pd
    from hourly_smoothness.data import design_matrix
    from hourly_smoothness.penalties import FAMILIES, _parameters
    from hourly_smoothness.spacetime import MODELS
    known = {*FAMILIES,*MODELS,"network_idw"}
    if not cfg["targets"] or set(cfg["targets"])-data.units.keys() or not cfg["models"] or set(cfg["models"])-known:
        raise ValueError("Unknown or empty model/target selection")
    if not cfg["features"] or len(set(cfg["features"])) != len(cfg["features"]):
        raise ValueError("Expected a nonempty set of distinct unmonitored-site predictors")
    design_matrix(data,[0],data.observations.time.iloc[:1],cfg["features"])
    sampling = cfg["sampling"]
    for key in ["min_hours","outer_limit","inner_limit","max_stations"]:
        v = sampling[key]
        if (v is not None or key=="min_hours") and (type(v) is not int or v < 1):
            raise ValueError(f"Invalid sampling.{key}")
    if sampling["start"] and sampling["end"] and pd.to_datetime(sampling["start"],utc=True)>=pd.to_datetime(sampling["end"],utc=True):
        raise ValueError("Time window must have positive duration")
    if not 0 < cfg["solver"]["tol"] < 1 or cfg["solver"]["max_iter"] < 1:
        raise ValueError("Invalid solver tolerance/iteration cap")
    if cfg["solver"].keys() != {"tol","max_iter"}:
        raise ValueError("Unknown solver option")
    for k in ["lambda","ridge","refine"]:
        grid = cfg["search"][k]
        if k != "refine" and not grid or any(not positive(x) for x in grid):
            raise ValueError(f"Invalid {k} grid")
    if len(data.nodes)>512:
        raise ValueError("This implementation is sized for the native compressed reach graph; max 512 nodes")
    if "fractional" in cfg["models"] and len(data.nodes)>256:
        raise ValueError("Exact fractional model supports at most 256 native reach nodes")
    declared = cfg["defaults"]
    cfg["defaults"] = {}
    for model in cfg["models"]:
        base = dict(cfg["base_params"])
        if model in MODELS:
            base.update(cfg["dynamic_defaults"])
        base.update(declared.get(model, {}))
        cfg["defaults"][model] = base
        patches = list(cfg["variants"].get(model,[]))
        if model in MODELS:
            patches.extend(cfg["dynamic_variants"])
        cfg["variants"][model] = patches
        for patch in [{},*patches]:
            p = {**base,**patch}
            if set(p)-{"ridge","lambda","temporal","tie","delta","a","p","s","weighting","eta","theta","incoming"}:
                raise ValueError(f"Unknown {model} parameter in {p}")
            _parameters(model if model in FAMILIES else "quadratic",p)
            if model in MODELS and (not positive(p["temporal"]) or not positive(p["tie"])):
                raise ValueError("Space-time temporal and tie strengths must be positive")
            w = p.get("weighting","uniform")
            if w not in {"uniform","barrier","distance","attribute"} or p.get("incoming","uniform") not in {"uniform","area"}:
                raise ValueError("Unknown weighting scheme")
            if not 0 < p.get("eta",1.) <= 1 or not 0 <= p.get("theta",0) < float("inf"):
                raise ValueError("Invalid barrier or attribute scale")
            if w=="barrier" and not data.audit["barriers"]["available"]:
                raise ValueError("Requested barrier weighting requires a mapped dam inventory")


def package_versions():
    if sys.version_info[:2] != (3, 14):
        raise RuntimeError("Run with CPython 3.14 and the hourly_smoothness/requirements.lock environment")
    dependencies = {}
    for line in (ROOT/"hourly_smoothness/requirements.lock").read_text().splitlines():
        if "==" in line and not line.startswith("#"):
            name, pin = line.split("==")
            # pytest is a test-time requirement; installation is part of the locked setup.
            try:
                ver = md.version(name)
            except md.PackageNotFoundError:
                ver = None
            dependencies[name] = dict(installed=ver,tested=pin)
    mismatches = [f"{name}=={v['tested']} (installed {v['installed']})" for name,v in dependencies.items()
                  if v["installed"] != v["tested"]]
    if mismatches:
        raise RuntimeError("Install hourly_smoothness/requirements.lock. Version differences: " + ", ".join(mismatches))
    return dependencies


def limits(cfg, n_nodes, max_rows, grid_hours, tasks, total_test_rows, fit_calls, run):
    import psutil
    from hourly_smoothness.spacetime import MODELS
    cpus = len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    avail = psutil.virtual_memory().available/(1024**3)
    # Respect process cgroups where the host exposes a container limit.
    cgroup = Path("/sys/fs/cgroup")
    if (cgroup/"memory.max").exists():
        cap = (cgroup/"memory.max").read_text().strip()
        if cap.isdigit():
            avail = min(avail,(int(cap)-int((cgroup/"memory.current").read_text()))/1024**3)
    blocks = (grid_hours+cfg["block_hours"]-1)//cfg["block_hours"]
    dynamic = any(m in MODELS for m in cfg["models"])
    states = n_nodes*blocks if dynamic else n_nodes
    # Budget loading source data, cached inner-fold statistics and sparse factorization fill.
    per_worker = 0.48 + (max_rows*(32*len(cfg["features"])+40*n_nodes)+states*50_000)/1024**3
    mem = min(cfg["memory_budget_gb"],avail*0.85)
    parent_gib = max(1., psutil.Process().memory_info().rss/1024**3)
    pool = min(cfg["workers"],cpus//cfg["threads_per_worker"],int((mem-parent_gib)/per_worker),tasks)
    if pool < 1:
        raise ValueError(f"Budget cannot fit one worker: estimate {per_worker:.2f} GiB plus parent; available budget {mem:.2f} GiB / {cpus} CPUs")
    disk = shutil.disk_usage(run).free/1024**3
    # Include uncompressed per-inner-fit telemetry as well as predictions, fields and plots.
    disk_needed = .08 + (total_test_rows*len(cfg["models"])*110 + fit_calls*3000)/1024**3 + tasks*.0003
    if disk < disk_needed:
        raise ValueError(f"Insufficient disk: estimated {disk_needed:.2f} GiB, available {disk:.2f} GiB")
    return dict(workers=pool,threads_per_worker=cfg["threads_per_worker"],available_cpus=cpus,
                available_memory_gib=avail,worker_estimate_gib=per_worker,parent_reserve_gib=parent_gib,used_memory_budget_gib=mem,
                available_disk_gib=disk,estimated_output_gib=disk_needed,max_temporal_blocks=blocks,
                max_field_unknowns=states)


def prepare(cfg, run):
    import numpy as np
    from hourly_smoothness.data import file_hash, load_data
    from hourly_smoothness.experiment import eligible, fold_plan, utc_hours
    from hourly_smoothness.penalties import EQUATIONS
    from hourly_smoothness.spacetime import EQUATIONS as DYNAMIC_EQUATIONS
    start = time.monotonic()
    paths = [ROOT/cfg["paths"][k] if cfg["paths"][k] else None for k in ["data","graph","static","barriers"]]
    for path in paths:
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    with tempfile.TemporaryFile(dir=run):
        pass
    versions = package_versions()
    data = load_data(*paths)
    validate(cfg,data)
    cfg["output_dir"] = str(run.relative_to(ROOT) if run.is_relative_to(ROOT) else run)
    digest = {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p):file_hash(p) for p in paths if p}
    sources = [Path(__file__), *sorted((ROOT/"hourly_smoothness").glob("*.py")),ROOT/"hourly_smoothness/requirements.lock"]
    code = {p.name:file_hash(p) for p in sources}
    folds, masks, jobs = {}, {}, []
    from hourly_smoothness.timing import _trial_counts
    trial_bounds = {model: _trial_counts(cfg, model)[1] for model in cfg["models"]}
    max_rows = max_time = total = count = 0
    for target in cfg["targets"]:
        rows,nodes = eligible(data,target,cfg)
        folds[target] = fold_plan(nodes,cfg)
        masks[target] = rows[["node","time","y"]]
        max_rows = max(max_rows,len(rows))
        total += int(rows.node.isin(list(map(int,folds[target]))).sum())
        max_time = max(max_time,int(np.ptp(utc_hours(rows.time)))+1)
        for held,inner in folds[target].items():
            for model in cfg["models"]:
                jobs.append((target,model,int(held),inner))
                count += 1 + trial_bounds[model]*len(inner)
    resources = limits(cfg,len(data.nodes),max_rows,max_time,len(jobs),total,count,run)
    fingerprint_cfg = {k:v for k,v in cfg.items() if k not in {"workers","memory_budget_gb","output_dir"}}
    stamp = hashlib.sha256(json.dumps([fingerprint_cfg,digest,code,versions,platform.python_version(),folds],
                                      sort_keys=True).encode()).hexdigest()
    equations = dict(EQUATIONS)
    equations["network_idw"] = "inverse physical river distance using same-hour training targets; ridge fallback"
    equations.update(DYNAMIC_EQUATIONS)
    try:
        rev = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        rev = None
    manifest = dict(fingerprint=stamp, config=cfg, data_sha256=digest, source_sha256=code, git_revision=rev,
                    python=platform.python_version(),platform=platform.platform(),packages=versions,graph=data.audit,
                    objectives=equations, validation="grouped nested leave-one-node-out; select min mean inner station MSE in physical units",
                    transformations="training-station-balanced predictor and target mean, population SD; inverse before scoring",
                    model_tasks=len(jobs), model_fit_calls_upper_bound=count, resources=resources,
                    preprocessing_seconds=time.monotonic()-start)
    return manifest, data, paths, masks, folds, jobs


def save_design(run, manifest, data, masks, folds):
    from hourly_smoothness.experiment import atomic_json, slug
    atomic_json(run/"folds.json",folds)
    data.nodes.rename(columns={"latitude":"lat","longitude":"lon"}).to_csv(run/"nodes.csv", index_label="position")
    edges = data.edges.copy()
    edges["source"] = edges.source.map(data.nodes.node)
    edges["target"] = edges.target.map(data.nodes.node)
    edges.to_csv(run/"edges.csv",index=False)
    (run/"eligibility").mkdir(exist_ok=True)
    for target,mask in masks.items():
        mask.to_csv(run/"eligibility"/(slug(target)+".csv.gz"),index=False)
    atomic_json(run/"manifest.json",manifest)


def run_main(args):
    cfg = settings(args)
    run = (args.output_dir or ROOT/cfg["output_dir"]).resolve()
    run.mkdir(parents=True, exist_ok=True)
    # Matplotlib's cache is disposable and must also work on headless/shared servers.
    cache = ROOT/cfg["cache_dir"] if cfg.get("cache_dir") else run/".matplotlib"
    os.environ.setdefault("MPLCONFIGDIR",str(cache))
    from hourly_smoothness.experiment import atomic_json, initialize, log_event, task, task_complete
    from hourly_smoothness.report import generate_report
    with (run/".lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another process is using {run}")
        previous = run/"manifest.json"
        if args.mode == "report":
            saved = json.loads(previous.read_text())["config"]
            generate_report(run,plateau_tolerance=saved["plateau_tolerance"],bootstrap_reps=saved["bootstrap_reps"],seed=saved["seed"])
            print(f"Regenerated {run/'report/summary.md'}")
            return
        manifest,data,paths,masks,folds,jobs = prepare(cfg,run)
        resources=manifest["resources"]
        log_event(run,f"profile={cfg['profile']} outer tasks={len(jobs)} max model fits={manifest['model_fit_calls_upper_bound']} "
                      f"workers={resources['workers']} memory/worker~{resources['worker_estimate_gib']:.2f} GiB")
        if args.mode == "preflight":
            from hourly_smoothness.legacy import reproduce_legacy
            from hourly_smoothness.timing import estimate_cost
            benchmark = reproduce_legacy(paths[0],paths[1],ROOT/cfg["paths"]["legacy_archive"],cfg["targets"])
            timing = estimate_cost(cfg,data,folds,resources["workers"])
            manifest.update(legacy_checks=benchmark,timing=timing)
            atomic_json(run/"preflight.json",manifest)
            if not all(row["reproduced"] for row in benchmark):
                raise SystemExit("Legacy reproduction differs; inspect preflight.json")
            for family,probes in timing["probes"].items():
                for phase, probe in probes.items():
                    if not any(s["converged"] for s in probe["samples"]):
                        raise SystemExit(f"No converged preflight sample for {family}/{phase}. Inspect preflight.json")
            log_event(run,f"Preflight passed. Estimated compute {timing['worker_hours_range']} worker-hours; "
                          f"ideal wall hours {timing['ideal_wall_hours_range']}. See preflight.json for assumptions.")
            return
        if previous.exists():
            saved=json.loads(previous.read_text())
            if not args.resume:
                raise SystemExit("Existing run. Use --resume or choose a new --output-dir")
            if saved["fingerprint"] != manifest["fingerprint"]:
                raise SystemExit("Incompatible checkpoint fingerprint. Use the original settings/code or a new output directory")
        else:
            if (run/"tasks").exists():
                raise SystemExit("Task outputs without a manifest. Use a new directory")
            save_design(run,manifest,data,masks,folds)
        del data,masks
        progress_file = run/"progress.json"
        previous_status = json.loads(progress_file.read_text()).get("status") if progress_file.exists() else None
        pending = [j for j in jobs if not task_complete(run,*j[:3])]
        progress=dict(total=len(jobs),ok=0,skipped=len(jobs)-len(pending),failed=0,status="running")
        atomic_json(run/"progress.json",progress)
        original_term=signal.getsignal(signal.SIGTERM)
        def interrupt(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,interrupt)
        pool = ProcessPoolExecutor(max_workers=max(1,min(resources["workers"],len(pending))),mp_context=multiprocessing.get_context("spawn"),
                                   initializer=initialize,initargs=(cfg,paths,run))
        try:
            future_jobs={pool.submit(task,*job):job[:3] for job in pending}
            for f in as_completed(future_jobs):
                try:
                    status=f.result()
                except Exception as exc:
                    status="failed"
                    log_event(run,f"UNEXPECTED task={future_jobs[f]} error={exc!r}")
                    with (run/"errors.jsonl").open("a") as errors:
                        errors.write(json.dumps(dict(task=future_jobs[f],error=repr(exc)))+"\n")
                progress[status]+=1
                atomic_json(run/"progress.json",progress)
        except KeyboardInterrupt:
            progress["status"]="interrupted"
            atomic_json(run/"progress.json",progress)
            pool.terminate_workers()
            raise SystemExit(130)
        finally:
            pool.shutdown(wait=True,cancel_futures=True)
            signal.signal(signal.SIGTERM,original_term)
        if previous_status != "complete" or progress["skipped"]!=len(jobs) or not (run/"report/summary.md").is_file():
            progress["status"]="reporting"
            atomic_json(progress_file,progress)
            try:
                generate_report(run,plateau_tolerance=cfg["plateau_tolerance"],bootstrap_reps=cfg["bootstrap_reps"],seed=cfg["seed"])
            except BaseException as exc:
                progress["status"]="report_failed"
                atomic_json(progress_file,progress)
                log_event(run,f"Reporting interrupted or failed: {exc!r}")
                raise
        progress["status"]="incomplete" if progress["failed"] else "complete"
        atomic_json(progress_file,progress)
        log_event(run,f"Status {progress}. Results in {run}")
        if progress["failed"]:
            raise SystemExit(2)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config",type=Path,default=CONFIG)
    cli.add_argument("--mode",choices=["preflight","smoke","benchmark","report"],required=True)
    cli.add_argument("--targets",nargs="+",help="Project target names, quoted individually or comma-separated")
    cli.add_argument("--models",nargs="+",help="Configured family names, space- or comma-separated")
    cli.add_argument("--output-dir",type=Path)
    cli.add_argument("--workers",type=int)
    cli.add_argument("--threads-per-worker",type=int)
    cli.add_argument("--memory-budget-gb",type=float)
    cli.add_argument("--seed",type=int)
    cli.add_argument("--resume",action="store_true")
    run_main(cli.parse_args())
