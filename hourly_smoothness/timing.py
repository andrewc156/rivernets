"""Measure full-size training folds on this host without evaluating held-out outcomes."""
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import shortest_path

from . import experiment as exp
from .data import design_matrix
from .penalties import GraphOperators
from .spacetime import MODELS as DYNAMIC


def _trial_counts(cfg, model):
    """Count distinct candidate hashes across attainable winners of each tuning stage."""
    base = cfg["defaults"][model]
    has_graph = model not in {"network_idw", "no_graph"}
    strength = "lambda" if has_graph else "ridge"
    coarse = [{**base, strength: v} for v in cfg["search"][strength]]
    coarse_keys = {exp.trial_hash(p) for p in coarse}
    counts = []
    for first in coarse:
        additions = [{**first, **patch} for patch in cfg["variants"][model]]
        if has_graph:
            additions.extend({**first, "ridge": v} for v in cfg["search"]["ridge"])
        possible = [first, *additions]
        shape_keys = coarse_keys | {exp.trial_hash(p) for p in additions}
        for selected in possible:
            refinement = [{**selected, strength: selected[strength]*factor}
                          for factor in cfg["search"]["refine"]]
            counts.append(len(shape_keys | {exp.trial_hash(p) for p in refinement}))
    return min(counts), max(counts)


def _probes(cfg, model):
    """Include strength endpoints and one changed shape, plus a repeat for a one-trial grid."""
    strength = "ridge" if model in {"network_idw", "no_graph"} else "lambda"
    values = cfg["search"][strength]
    base = {**cfg["defaults"][model], strength: values[len(values)//2]}
    candidates = [base, {**base, strength: min(values)}, {**base, strength: max(values)}]
    patches = cfg["variants"][model]
    if patches:
        candidates.append({**base, **patches[0]})
    distinct = {exp.trial_hash(p): p for p in candidates}
    probes = list(distinct.values())
    return probes if len(probes) > 1 else probes * 2


def _stats(measurements):
    values = np.asarray(measurements, dtype=float)
    if not len(values):
        return None
    return dict(n=len(values), min=float(values.min()), median=float(np.median(values)),
                max=float(values.max()), sample_sd=float(values.std(ddof=1)) if len(values) > 1 else None)


@contextmanager
def _training_state(cfg, data):
    # Production TrainingFold reads worker-local state. Preserve any previous caller
    # state and discard the pilot's target cache on exit.
    previous = exp._STATE.copy()
    graph = GraphOperators(len(data.nodes), data.edges)
    adjacency = sparse.csr_matrix((data.edges.length_km, (data.edges.source, data.edges.target)),
                                  shape=(graph.n, graph.n))
    exp.target_data.cache_clear()
    exp._STATE.update(cfg=cfg, data=data, graph=graph, distances=shortest_path(adjacency, directed=False))
    try:
        yield
    finally:
        exp.target_data.cache_clear()
        exp._STATE.clear()
        exp._STATE.update(previous)


def _representative(keys, counts):
    # Choose a typical prediction workload solely from the availability mask.
    nodes = sorted(map(int, keys))
    center = float(np.median(counts.loc[nodes]))
    return min(nodes, key=lambda n: (abs(int(counts[n])-center), n))


def _measure(cfg, data, target, model, excluded, held, outer_role):
    rows, X, hours, axis = exp.target_data(target)
    mask = rows.node.to_numpy() == held
    positions = rows.position.to_numpy()
    X_eval, pos_eval, eval_hours = X[mask], positions[mask], hours[mask]
    if outer_role:
        clocks = np.unique(eval_hours)
        selected = clocks[np.linspace(0, len(clocks)-1, cfg["diagnostic_hours"], dtype=int)]
        grid_pos = np.tile(np.arange(len(data.nodes)), len(np.unique(selected)))
        grid_h = np.repeat(np.unique(selected), len(data.nodes))
        grid_t = pd.to_datetime(grid_h, unit="h", utc=True)
    samples = []
    for params in _probes(cfg, model):
        start = perf_counter()
        fit = exp.TrainingFold(target, excluded, model)
        ready = perf_counter()
        info = fit.fit(params)
        solved = perf_counter()
        pred_seconds = None
        if info["converged"]:
            pred, _, _ = fit.predict(X_eval, pos_eval, eval_hours)
            if not np.isfinite(pred).all():
                raise RuntimeError(f"Timing probe made a nonfinite prediction for {model}")
            if outer_role:
                grid_x = design_matrix(data, grid_pos, grid_t, cfg["features"])
                fit.predict(grid_x, grid_pos, grid_h)
            pred_seconds = perf_counter()-solved
        samples.append(dict(params=params, status=info["status"], converged=info["converged"],
                            iterations=info.get("iterations"), prepare_seconds=ready-start,
                            fit_seconds=solved-ready, predict_seconds=pred_seconds))
        # Do not keep the previous candidate's training arrays live while building the next.
        del fit
    return dict(training_rows=int((~rows.node.isin(excluded)).sum()), evaluation_rows=int(mask.sum()),
                grid_hours=axis.hours, blocks=len(axis.duration), samples=samples,
                prepare_seconds=_stats([s["prepare_seconds"] for s in samples]),
                fit_seconds=_stats([s["fit_seconds"] for s in samples]),
                predict_seconds=_stats([s["predict_seconds"] for s in samples if s["predict_seconds"] is not None]),
                peak_process_rss_mib=exp.max_rss_mb())


def _project(folds, models, timings, trials, workers):
    totals = [0., 0.]
    longest = [0., 0.]
    work = []
    complete = True
    for target, outer_folds in folds.items():
        for model in models:
            inner, outer = timings[model]["inner"], timings[model]["outer"]
            n_outer = len(outer_folds)
            n_inner = sum(map(len, outer_folds.values()))
            max_inner = max(map(len, outer_folds.values()))
            row = dict(target=target, model=model, outer_tasks=n_outer,
                       unique_candidates_per_outer=list(trials[model]),
                       solver_call_range=[n_outer+n*n_inner for n in trials[model]])
            if inner["predict_seconds"] is None or outer["predict_seconds"] is None:
                row["worker_hours_range"] = None
                complete = False
            else:
                hours = []
                for i, (stat, n_trials) in enumerate(zip(("min", "max"), trials[model])):
                    per_inner = n_trials * (inner["fit_seconds"][stat]+inner["predict_seconds"][stat])
                    preps = n_trials if model in DYNAMIC else 1
                    per_inner += preps*inner["prepare_seconds"][stat]
                    refit = sum(outer[k][stat] for k in ("prepare_seconds","fit_seconds","predict_seconds"))
                    seconds = per_inner*n_inner + refit*n_outer
                    totals[i] += seconds
                    longest[i] = max(longest[i], (per_inner*max_inner+refit))
                    hours.append(float(f"{seconds/3600.:.2g}"))
                row["worker_hours_range"] = hours
            work.append(row)
    return dict(by_target_and_family=work,
                worker_hours_range=[float(f"{s/3600.:.2g}") for s in totals] if complete else None,
                ideal_wall_hours_range=[float(f"{max(s/workers, t)/3600.:.2g}") for s,t in zip(totals,longest)]
                                       if complete else None)


def estimate_cost(cfg, data, folds, workers):
    """Call after configuration validation and the CLI's CPU/memory/disk admission checks.

    All duration units are seconds unless a key states hours. Every probe uses the
    configured observation span and block basis. No validation/out-of-sample scores
    enter the estimate or tuning decisions.
    """
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("Estimate requires an admitted positive worker count")
    start = perf_counter()
    inventory, counts = {}, {}
    for target in cfg["targets"]:
        rows, _ = exp.eligible(data, target, cfg)
        counts[target] = rows.groupby("node").size()
        inventory[target] = dict(rows=len(rows), nodes=len(counts[target]),
                                 hours=int((rows.time.max()-rows.time.min())/pd.Timedelta("1h"))+1)
    del rows
    target = max(inventory, key=lambda t: inventory[t]["rows"])
    outer = _representative(folds[target], counts[target])
    inner = _representative(folds[target][str(outer)], counts[target])
    with _training_state(cfg, data):
        # Warm the same one-target feature cache used by production workers.
        warm = perf_counter()
        exp.target_data(target)
        cache_seconds = perf_counter()-warm
        timings = {}
        for model in cfg["models"]:
            timings[model] = dict(inner=_measure(cfg,data,target,model,[outer,inner],inner,False),
                                  outer=_measure(cfg,data,target,model,[outer],outer,True))
    trials = {m: _trial_counts(cfg, m) for m in cfg["models"]}
    failures = [dict(model=m, fold=role, status=s["status"], params=s["params"])
                for m, roles in timings.items() for role, stats in roles.items()
                for s in stats["samples"] if not s["converged"]]
    return dict(
        sampled_target=target, excluded_outer_node=outer, excluded_inner_node=inner,
        workers=workers, threads_per_worker=cfg["threads_per_worker"], block_hours=cfg["block_hours"],
        inventory=inventory, target_cache_build_seconds=cache_seconds, probes=timings,
        nonconverged_probes=failures,
        **_project(folds, cfg["models"], timings, trials, workers), peak_process_rss_mib=exp.max_rss_mb(),
        elapsed_pilot_seconds=perf_counter()-start,
        interpretation=(
            "Planning scenarios, not a confidence interval. Each family uses actual solver timings on the "
            "largest eligible target, with one median-size outer holdout and one median-size inner holdout. "
            "Timings include real hourly prediction (all donors for IDW), and outer diagnostic-field prediction. "
            "No held-out response values were used for fitting, scoring or timing-based model selection. "
            "Ranges combine observed stage minima/maxima across sampled strengths and one shape change with "
            "possible deduplicated candidate counts. They assume every trial finishes every inner fold and one "
            "outer refit succeeds. Other targets use that same measured cost per call; their histories, convergence, "
            "and wall times can differ. Static folds prepare once per inner node; dynamic folds prepare per trial. "
            "Ideal wall hours assume evenly utilized admitted workers and cannot be shorter than the longest task. "
            "Ranges omit checkpoint/CSV I/O, data reload/cache builds, process startup, contention and plotting. "
            "RSS is the pilot process lifetime high-water mark, not a pool measurement; only one inner fold is "
            "kept in the pilot, while production may cache several static training folds."
        ),
    )
