"""Run the other five Analytics Day controls, with resumable fold scores."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from .model import Scaling, node_weights
from .run import load_study, save
from .sources import DATA, OUT
from .study import CASES

SEED = 42
# The poster's two-stage search. Select features at the middle setting,
# then tune the estimator on that feature set, always within training.
GRIDS = {
    "ols": [{}],
    "elastic": [dict(alpha=a, l1_ratio=b) for a, b in
                [(0.001, 0.25), (0.01, 0.5), (0.1, 0.5), (1, 0.75)]],
    "spline": [dict(n_knots=n, alpha=a) for n, a in [(4, 0.1), (4, 1), (6, 1), (6, 10)]],
    "boosting": [dict(learning_rate=r, max_iter=n, max_leaf_nodes=leaves, l2_regularization=w)
                 for r, n, leaves, w in [(0.05, 200, 15, 0), (0.05, 300, 15, 1),
                                     (0.05, 300, 31, 1), (0.1, 200, 15, 1)]],
    "forest": [dict(n_estimators=250, max_depth=d, min_samples_leaf=m)
               for d, m in [(8, 5), (16, 5), (None, 10), (None, 20)]],
}
TASKS = [c for c in CASES if c.name.startswith("poster_")] + [c for c in CASES if c.name in
                                         ("original", "locations", "sensors", "both")]


def predictor(model, params):
    if model == "ols":
        return LinearRegression()
    if model == "elastic":
        return ElasticNet(**params, max_iter=20_000, random_state=SEED)
    if model == "spline":
        return make_pipeline(SplineTransformer(n_knots=params["n_knots"], include_bias=False),
                             StandardScaler(), Ridge(alpha=params["alpha"]))
    if model == "forest":
        return RandomForestRegressor(**params, n_jobs=1, random_state=SEED)
    if model == "boosting":
        # Do not take a random row-wise early-stopping split.
        return HistGradientBoostingRegressor(**params, early_stopping=False, random_state=SEED)
    raise ValueError(model)


@lru_cache(maxsize=1)
def design(case):
    return load_study(5).design(case)


def predict(d, train, valid, model, features, param_index):
    weights = node_weights(d.node[train])
    cols = d.features[features]
    x = d.x[:, cols]
    scaling = Scaling.fit(x[train], weights)
    estimator = predictor(model, GRIDS[model][param_index])
    kwargs = {"ridge__sample_weight" if model == "spline" else "sample_weight": weights}
    estimator.fit(scaling.transform(x[train]), d.y[train], **kwargs)
    return estimator.predict(scaling.transform(x[valid]))


def score_fold(job):
    case, model, features, idx, fold, cache = job
    path = cache / f"{case.name}.{model}.{features}.{idx}.{fold}.json"
    if path.is_file():
        return json.loads(path.read_text())
    with threadpool_limits(limits=1):
        d = design(case)
        train, valid = list(d.splits())[fold]
        preds = predict(d, train, valid, model, features, idx)
        error = (preds - d.y[valid]) ** 2
        loss = node_weights(d.node[valid]) @ error
        if not np.isfinite(loss):
            raise ValueError(f"Invalid prediction in {path.stem}")
        result = dict(case=case.name, model=model, features=features, setting=idx,
                      fold=fold, loss=float(loss), nodes=len(np.unique(d.node[valid])))
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(path)
        return result


def best(scores):
    df = pd.DataFrame(scores).groupby(["features", "setting"])[["loss", "nodes"]].sum()
    mse = df.loss / df.nodes
    features, idx = mse.idxmin()
    return features, int(idx), float(np.sqrt(mse.min()))


def refit(job):
    case, model, features, idx = job
    with threadpool_limits(limits=1):
        d = design(case)
        return predict(d, d.train, ~d.train, model, features, idx)


def checkpoint_dir(out):
    fingerprint = hashlib.sha256(sklearn.__version__.encode())
    for path in [DATA / "manifest.json", *(Path(__file__).with_name(n + ".py")
                                          for n in ("controls", "model", "study"))]:
        fingerprint.update(path.read_bytes())
    folder = out / ".cache" / fingerprint.hexdigest()[:16]
    folder.mkdir(exist_ok=True, parents=True)
    return folder


def save_search(search, path):
    # The pH Elastic Net can zero out every seasonal term at the first
    # tuning stage. Preserve even last-bit differences in validation loss.
    save(pd.DataFrame(search), path, float_format="%.17g")


def run(out, workers):
    cache = checkpoint_dir(out)
    print(f"Controls resume from {cache}", flush=True)
    selected, predictions, search = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for case in TASKS:
            d = design(case)
            frame = d.rows.loc[~d.train, ["node", "date"]].assign(case=case.name)
            n = sum(1 for _ in d.splits())
            for model, grid in GRIDS.items():
                start = time.monotonic()
                mid = len(grid) // 2
                jobs = [(case, model, f, mid, i, cache) for f in d.features for i in range(n)]
                scores = list(pool.map(score_fold, jobs))
                features, _, _ = best(scores)
                jobs = [(case, model, features, j, i, cache) for j in range(len(grid))
                        if j != mid for i in range(n)]
                scores.extend(pool.map(score_fold, jobs))
                search.extend(scores)
                feature, idx, rmse = best([s for s in scores if s["features"] == features])
                frame[model] = pool.submit(refit, (case, model, feature, idx)).result()
                selected.append(dict(case=case.name, model=model, features=feature,
                                     cv_rmse=rmse, params=json.dumps(grid[idx])))
                print(f"{case.name} {model} {feature} validation RMSE {rmse:.4g} "
                      f"({time.monotonic()-start:.1f} s)", flush=True)
            predictions.append(frame)
    save(pd.concat(predictions), out / "controls.csv.gz")
    save(pd.DataFrame(selected), out / "control_settings.csv.gz")
    save_search(search, out / "control_search.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    run(args.out, args.workers)
