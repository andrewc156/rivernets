"""Run the fixed-split RiverNets and Ridge experiments offline."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .model import Moments, fit_predict, grid_scores, train_data
from .regional import Regional
from .sources import OUT
from .study import CASES, Study


def tune(design, network, regional=None, *, by_day=False):
    losses = Counter()
    n = 0
    for train, valid in design.splits():
        d = regional.augment(design.rows.node[valid].unique()) if regional else design
        scaling, center, moments = train_data(d.x[train], d.y[train], d.node[train], network,
                                              by_day=by_day)
        val = Moments.build(scaling.transform(d.x[valid]), d.y[valid] - center,
                            d.node[valid], len(network.component), np.ones(valid.sum()) if by_day else None)
        losses.update(dict(grid_scores(moments, val, network, d.features)))
        n += valid.sum() if by_day else val.present.sum()
    training = design.rows.loc[design.rows.partition.eq("train"), "node"]
    if n != (len(training) if by_day else training.nunique()):
        raise ValueError("Validation must cover each original training reach once")
    grid = pd.DataFrame([dict(**s._asdict(), cv_mse=v/n) for s, v in losses.items()])
    if not np.isfinite(grid.cv_mse).all():
        raise ValueError("Non-finite cross-validation error")
    graph = min((s for s in losses if s.weighting != "none"), key=losses.get)
    ridge = min((s for s in losses if s.weighting == "none"), key=losses.get)
    matched = min((s for s in losses if s.weighting == "none" and s.features == graph.features),
                  key=losses.get)
    return grid, {"graph": graph, "ridge": ridge, "matched_ridge": matched}


def fit_case(study, case, *, by_day=False):
    d = study.design(case)
    net = study.network
    regional = Regional(d, study.nodes) if case.regional else None
    grid, settings = tune(d, net, regional, by_day=by_day)
    if regional:
        d = regional.full
    train, test = d.train, ~d.train
    fitted = train_data(d.x[train], d.y[train], d.node[train], net, by_day=by_day)
    out = d.rows.loc[test, ["node", "date"]].copy()
    out["observed"] = d.y[test]
    out["case"], out["target"] = case.name, case.target
    out["anchored"] = np.isin(net.component[d.node[test]], net.component[d.node[train]])
    selected = []
    for name, setting in settings.items():
        prediction, offset = fit_predict(fitted, net, setting, d.features[setting.features],
                                         d.x[test], d.node[test])
        if not np.isfinite(prediction).all():
            raise ValueError(f"Non-finite predictions for {case.name}/{name}")
        out[name] = prediction
        if name == "graph":
            out["offset"] = offset
        row = grid.loc[(grid[list(setting._fields)] == list(setting)).all(axis=1)].iloc[0]
        selected.append(dict(case=case.name, target=case.target, model=name,
                             training_nodes=len(np.unique(d.node[train])), training_days=train.sum(),
                             cv_rmse=np.sqrt(row.cv_mse), **setting._asdict()))
    return out, pd.DataFrame(selected), grid.assign(case=case.name)


@lru_cache(maxsize=1)
def load_study(folds):
    return Study.load(folds)


def job(args):
    case, folds, by_day = args
    start = time.monotonic()
    with threadpool_limits(limits=1):
        result = fit_case(load_study(folds), case, by_day=by_day)
    print(f"{case.name} finished in {time.monotonic()-start:.1f} s", flush=True)
    return result


def save(frame, path, *, float_format="%.12g"):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format=float_format,
                 compression={"method": "gzip", "compresslevel": 6, "mtime": 0})


def run(out, workers, folds, cases=CASES, by_day=False):
    tasks = [(case, folds, by_day) for case in cases]
    if workers == 1:
        results = list(map(job, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            results = list(pool.map(job, tasks))
    predictions, selected, search = (pd.concat(part, ignore_index=True) for part in zip(*results))
    save(predictions, out / "predictions.csv.gz")
    save(selected, out / "settings.csv.gz")
    save(search, out / "search.csv.gz")
    save(load_study(folds).folds.reset_index(), out / "folds.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1, help="Independent experiment processes")
    p.add_argument("--folds", default="5", help="Number of inner reach folds, or loo")
    p.add_argument("--by-day", action="store_true", help="Give each reach-day equal training and validation weight")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    run(args.out, args.workers, args.folds, by_day=args.by_day)
