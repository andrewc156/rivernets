"""Nested station holdouts and restartable, training-only tuning for hourly reconstruction."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import shortest_path

from .data import design_matrix, load_data, target_rows
from .penalties import GraphOperators, fit_prepared, prepare_loss
from .spacetime import Axis, MODELS as DYNAMIC, fit_space_time


def safe_json(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (pd.Timestamp, Path)):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj).__name__)


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as f:
        try:
            json.dump(value, f, default=safe_json, allow_nan=False, indent=2)
        except ValueError:
            # A failed numerical solve can return NaN/Inf residuals. Keep its failure
            # status and write undefined diagnostics as JSON null.
            def nonfinite_to_null(x):
                if isinstance(x, dict):
                    return {k: nonfinite_to_null(v) for k,v in x.items()}
                if isinstance(x, (list, tuple, np.ndarray)):
                    return [nonfinite_to_null(v) for v in x]
                if isinstance(x, (float, np.floating)) and not np.isfinite(x):
                    return None
                return x
            f.seek(0)
            f.truncate()
            json.dump(nonfinite_to_null(value), f, default=safe_json, allow_nan=False, indent=2)
    temp.replace(path)


def log_event(run, message):
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}\n"
    with (Path(run) / "run.log").open("a") as f:
        f.write(line)
    print(line, end="", flush=True)


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def utc_hours(dates):
    return pd.DatetimeIndex(dates).tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[h]").astype(np.int64)


def slug(target):
    return target.lower().replace(" ", "_")


def eligible(data, target, cfg):
    sampling = cfg["sampling"]
    rows = target_rows(data, target, sampling["start"], sampling["end"])
    counts = rows.groupby("node").size()
    nodes = np.sort(counts[counts >= sampling["min_hours"]].index.to_numpy())
    rng = np.random.default_rng(cfg["seed"])
    limit = sampling["max_stations"]
    if limit and len(nodes) > limit:
        nodes = np.sort(rng.choice(nodes, limit, replace=False))
    if len(nodes) < 3:
        raise ValueError(f"{target}: nested validation needs at least three eligible distinct nodes")
    return rows.loc[rows.node.isin(nodes)].reset_index(drop=True), nodes


def fold_plan(nodes, cfg):
    # Sample fold IDs only for explicitly budgeted runs, using no outcome values.
    rng = np.random.default_rng(cfg["seed"])
    order = rng.permutation(nodes)
    plan = {}
    for held in order[:cfg["sampling"]["outer_limit"] or None]:
        other = order[order != held]
        plan[str(held)] = [int(i) for i in other[:cfg["sampling"]["inner_limit"] or None]]
    return plan


def station_scalers(X, y, positions):
    _, ix, counts = np.unique(positions, return_inverse=True, return_counts=True)
    w = 1.0 / (len(counts)*counts[ix])
    xm, ym = w @ X, float(w @ y)
    xs = np.sqrt(w @ ((X-xm)**2))
    ys = np.sqrt(w @ ((y-ym)**2))
    xs[xs < 1e-10] = 1.
    return xm, xs, ym, float(ys if ys > 1e-10 else 1.)


_STATE = {}


def initialize(cfg, paths, run):
    data = load_data(*paths)
    graph = GraphOperators(len(data.nodes), data.edges)
    adjacency = sparse.csr_matrix((data.edges.length_km, (data.edges.source, data.edges.target)), shape=(graph.n, graph.n))
    _STATE.update(cfg=cfg, data=data, graph=graph, distances=shortest_path(adjacency, directed=False), run=Path(run))
    target_data.cache_clear()


@lru_cache(maxsize=1)
def target_data(target):
    data, cfg = _STATE["data"], _STATE["cfg"]
    rows, _ = eligible(data, target, cfg)
    hour = utc_hours(rows.time)
    X = design_matrix(data, rows.position, rows.time, cfg["features"])
    return rows, X, hour, Axis(int(hour.min()), int(np.ptp(hour))+1, cfg["block_hours"])


class TrainingFold:
    def __init__(self, target, excluded, model):
        self.model = model
        self.graph, self.data = _STATE["graph"], _STATE["data"]
        self.cfg = _STATE["cfg"]
        rows, X, hours, self.axis = target_data(target)
        keep = ~rows.node.isin(excluded).to_numpy()
        self.y_raw = rows.y.to_numpy()[keep]
        self.position = rows.position.to_numpy()[keep]
        self.hours = hours[keep]
        raw_x = X[keep]
        self.xm, self.xs, self.ym, self.ys = station_scalers(raw_x, self.y_raw, self.position)
        Z = (raw_x-self.xm)/self.xs
        y = (self.y_raw-self.ym)/self.ys
        if model in DYNAMIC:
            self.Z, self.y = Z, y
        else:
            self.loss = prepare_loss(Z, y, self.position, self.graph.n)
        if model == "network_idw":
            shape = (self.axis.hours, self.graph.n)
            coordinates = (self.hours - self.axis.first, self.position)
            self.donor_values = sparse.csr_matrix((self.y_raw, coordinates), shape=shape)
            # Stored zero measurements are still donors. Preserve their support
            # in a separate mask and share the CSR indices for both matrices.
            self.donor_mask = sparse.csr_matrix(
                (np.ones(self.donor_values.nnz, dtype=bool),
                 self.donor_values.indices, self.donor_values.indptr), shape=shape)
        self.anchors = np.unique(self.position)

    def fit(self, params):
        solver = self.cfg["solver"]
        if self.model in DYNAMIC:
            self.beta, self.g, self.info = fit_space_time(
                self.Z,self.y,self.position,self.hours,self.graph.n,self.data.edges,self.axis,
                self.model,params,solver["tol"],solver["max_iter"])
        else:
            family = "no_graph" if self.model == "network_idw" else self.model
            self.beta, self.g, self.info = fit_prepared(self.graph,self.loss,family,params,**solver)
            if self.model == "network_idw":
                self.info.update(family=self.model, fallback_fit_family="no_graph",
                                 prediction_rule="same-hour training readings weighted by inverse undirected river distance (km), normalized over available donors; covariate ridge fallback if none")
        return self.info

    def predict(self, X, positions, hours):
        positions, hours = np.asarray(positions,int), np.asarray(hours,int)
        base = self.ym + self.ys*(self.beta[0] + ((X-self.xm)/self.xs) @ self.beta[1:])
        if self.model == "network_idw":
            field = np.zeros(len(base))
            missing = np.ones(len(base), dtype=bool)
            offset = hours - self.axis.first
            in_grid = (offset >= 0) & (offset < self.axis.hours)
            for n in np.unique(positions):
                mask = (positions == n) & in_grid
                clock = offset[mask]
                weights = 1. / np.maximum(_STATE["distances"][n], 1.e-6)
                numerator = self.donor_values[clock] @ weights
                denominator = self.donor_mask[clock] @ weights
                result = np.divide(numerator, denominator, out=base[mask].copy(), where=denominator > 0)
                field[mask] = result - base[mask]
                missing[mask] = denominator == 0
            return base + field, field, missing
        fallback_positions = self.info.get("fallback_nodes",self.info.get("fallback_positions",[]))
        field = self.g[self.axis.block(hours),positions] if self.model in DYNAMIC else self.g[positions]
        fallback = np.isin(positions, fallback_positions)
        field = np.where(fallback, 0, field)*self.ys
        return base + field, field, fallback


def trial_hash(params):
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]


def task_complete(run, target, model, outer):
    directory = run/"tasks"/slug(target)/model/str(outer)
    if not all((directory/p).is_file() for p in ("predictions.csv.gz","field.csv.gz","metadata.json")):
        return False
    try:
        return json.loads((directory/"metadata.json").read_text()).get("status") == "ok"
    except (ValueError, OSError):
        return False


def task(target, model, outer, inner):
    cfg, run, data = _STATE["cfg"], _STATE["run"], _STATE["data"]
    dest = run/"tasks"/slug(target)/model/str(outer)
    dest.mkdir(parents=True, exist_ok=True)
    trials = dest/"trials"
    trials.mkdir(exist_ok=True)
    meta_file = dest/"metadata.json"
    started = time.monotonic()
    rows,X,hours,_ = target_data(target)
    station = rows.node.to_numpy()
    positions = rows.position.to_numpy()
    unit = data.units[target]
    label = f"target={target} model={model} outer={outer}"
    base = dict(cfg["defaults"][model])
    # Cache training moments for static fits. Dynamic matrices are built one inner fold at a time.
    cache = {}
    seen = {}
    def evaluate(params, stage):
        key = trial_hash(params)
        if key in seen:
            return
        path = trials/f"{key}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["status"] == "ok":
                seen[key] = saved
                return
        since = time.monotonic()
        logs, scores = [], []
        for held in inner:
            try:
                fit = cache.get(held)
                if fit is None:
                    fit = TrainingFold(target,[outer,held],model)
                    if model not in DYNAMIC:
                        cache[held] = fit
                diag = fit.fit(params)
                logs.append(dict(validation_node=held, target_scale=fit.ys, target_center=fit.ym,
                                 predictor_center=fit.xm.tolist(), predictor_scale=fit.xs.tolist(), **diag))
                if not diag["converged"]:
                    break
                mask = station == held
                pred,_,_ = fit.predict(X[mask],positions[mask],hours[mask])
                mse = float(np.mean((pred-rows.y.to_numpy()[mask])**2))
                if not np.isfinite(mse):
                    raise ValueError("Nonfinite inner MSE")
                logs[-1]["validation_mse"] = mse
                scores.append(mse)
            except (ArithmeticError, RuntimeError, ValueError) as exc:
                logs.append(dict(validation_node=held, error=str(exc)))
                break
        ok = len(scores) == len(inner)
        record = dict(stage=stage, trial=key, params=params, folds=logs, target=target, outer=outer,
                      model=model, status="ok" if ok else "failed", score=float(np.mean(scores)) if ok else None,
                      seconds=time.monotonic()-since, peak_rss_mb=max_rss_mb())
        atomic_json(path,record)
        seen[key] = record
        log_event(run,f"{label} trial={key} stage={stage} status={record['status']} seconds={record['seconds']:.3f}")
    def best():
        return min((v for v in seen.values() if v["status"]=="ok"),key=lambda v:(v["score"],v["trial"]),default=None)
    regression_only = model in {"no_graph","network_idw"}
    strength = "ridge" if regression_only else "lambda"
    grid = cfg["search"]["ridge"] if regression_only else cfg["search"]["lambda"]
    for patch in [{}, *cfg["variants"].get(model, [])]:
        for val in grid:
            evaluate({**base, **patch, strength: val}, "coarse")
    first = best()
    if first:
        if not regression_only:
            for val in cfg["search"]["ridge"]:
                evaluate({**first["params"],"ridge":val},"ridge")
        selected = best()["params"]
        for fac in cfg["search"]["refine"]:
            evaluate({**selected,strength:selected[strength]*fac},"refine")
    selected = best()
    cache.clear()
    mask = station == outer
    observation = rows.loc[mask,["node","time","y"]].rename(columns={"y":"y_true"}).copy()
    observation = observation.assign(target=target,model=model,unit=unit,fold=outer,y_pred=np.nan,status="failed",fallback=False)
    dynamic = model in DYNAMIC
    info = dict(target=target,model=model,fold=outer,unit=unit,status="failed", fallback_count=0,
                selected_trial=selected["trial"] if selected else None,
                control_model="spacetime_quadratic" if dynamic else "quadratic",
                task="retrospective hourly reconstruction at a grouped unmonitored node",
                inner_nodes=inner, trials=len(seen), selected_params=selected["params"] if selected else None)
    if selected:
        try:
            train = TrainingFold(target,[outer],model)
            start = time.monotonic()
            diag = train.fit(selected["params"])
            info.update(outer_solver=diag,fit_seconds=time.monotonic()-start,target_scale=train.ys,target_center=train.ym,
                        predictor_center=train.xm.tolist(),predictor_scale=train.xs.tolist(),
                        event_threshold=float(np.quantile(train.y_raw, .90)),
                        inner_mse=selected["score"], selected_stage=selected["stage"],
                        coarse_boundary=first["params"][strength] in (min(grid),max(grid)))
            if not diag["converged"]:
                raise RuntimeError(f"Outer solver returned {diag['status']}")
            start = time.monotonic()
            pred,_,fallback = train.predict(X[mask],positions[mask],hours[mask])
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite outer predictions")
            # Fixed order-statistic selection uses hourly availability only.
            clocks = np.unique(hours[mask])
            diag_hours = np.unique(clocks[np.linspace(0,len(clocks)-1,cfg["diagnostic_hours"],dtype=int)])
            pos = np.tile(np.arange(len(data.nodes)),len(diag_hours))
            h = np.repeat(diag_hours,len(data.nodes))
            times = pd.to_datetime(h,unit="h",utc=True)
            field_x = design_matrix(data,pos,times,cfg["features"])
            complete,g,replaced = train.predict(field_x,pos,h)
            nodes = data.nodes.node.to_numpy()[pos]
            field = pd.DataFrame(dict(target=target,model=model,fold=outer,node=nodes,time=times,g=g,g_std=g/train.ys,
                                     y_pred=complete,fallback=replaced,role=np.where(nodes==outer,"heldout",
                                     np.where(np.isin(pos,train.anchors),"train","unobserved"))))
            field.to_csv(dest/"field.tmp",index=False,compression="gzip")
            (dest/"field.tmp").replace(dest/"field.csv.gz")
            observation["y_pred"] = pred
            observation["status"] = np.where(fallback,"fallback","ok")
            observation["fallback"] = fallback
            info.update(status="ok", predict_seconds=time.monotonic()-start, fallback_count=int(fallback.sum()))
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            info.update(error=str(exc),traceback=traceback.format_exc())
    else:
        info["error"] = "No converged candidate covering all inner folds"
    info.update(seconds=time.monotonic()-started,peak_rss_mb=max_rss_mb())
    observation.to_csv(dest/"predictions.tmp",index=False,compression="gzip")
    (dest/"predictions.tmp").replace(dest/"predictions.csv.gz")
    atomic_json(meta_file,info)
    log_event(run,f"{label} final={info['status']} seconds={info['seconds']:.3f}")
    return info["status"]
