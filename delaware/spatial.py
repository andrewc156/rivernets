"""Poster-style nested transfer tests inside the original training partition.

An inner leave-one-reach-out sweep is a rank-one change to each graph solve.
The fast sweep is checked against full refits in tests/test_delaware_spatial.py.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

from .evaluate import score
from .model import LAMBDAS, RIDGES, Setting, fit_predict, train_data
from .run import load_study, save
from .sources import OUT
from .study import CASES, TERRAIN


@dataclass
class ReachStats:
    ids: np.ndarray
    means: np.ndarray
    within: np.ndarray

    @classmethod
    def build(cls, x, y, node):
        data = np.column_stack([x, y])
        if not np.isfinite(data).all():
            raise ValueError("The nested stress test requires observed co-sensors")
        ids = np.unique(node)
        means, within = [], []
        for i in ids:
            part = data[node == i]
            mean = part.mean(axis=0)
            part -= mean
            means.append(mean)
            within.append(part.T @ part / len(part))
        return cls(ids, np.asarray(means), np.asarray(within))


def smoothers(network, ids, lambdas=LAMBDAS):
    """Map observed node means to fitted values at the same nodes, using geometry only."""
    result = {("none", 0.0): np.full((len(ids), len(ids)), 1.0 / len(ids))}
    node = np.zeros(len(network.component))
    node[ids] = 1
    anchored = np.bincount(network.component, node)[network.component] > 0
    mask = sparse.diags(node + ~anchored, format="csc")
    rhs = np.zeros((len(node), len(ids)))
    rhs[ids, np.arange(len(ids))] = 1
    for name, lap in network.matrices.items():
        for lam in lambdas:
            matrix = splu(mask + lam * lap).solve(rhs)[ids]
            result[name, lam] = (matrix + matrix.T) / 2
    return result


def restrict(matrix, keep):
    """Remove the outer validation reach(es) from the geometry-only smoother."""
    hidden = ~keep
    cross = matrix[keep][:, hidden]
    # An entire hidden component has no effect on the remaining components.
    active = (cross != 0).any(axis=0)
    core = matrix[keep][:, keep]
    if not active.any():
        return core
    cross = cross[:, active]
    block = matrix[hidden][:, hidden][active][:, active]
    return core + cross @ np.linalg.solve(np.eye(len(block)) - block, cross.T)


def inner_moments(h, means, within):
    """Return training and validation quadratic forms for every inner fold.

    At reach i the omitted mean residual is e_i/(1-h_ii). Deleting i
    subtracts its within-reach covariance plus e_i e_i'/(1-h_ii) from the
    optimized loss. When i is its component's last label, use the global
    mean fitted without i as its intercept and remove only its covariance.
    """
    e = means - h @ means
    denom = 1 - np.diag(h)
    good = denom > 1e-9
    e[~good] = 0
    residual = np.empty_like(e)
    residual[good] = e[good] / denom[good, None]
    residual[~good] = means[~good] - (means.sum(axis=0) - means[~good]) / (len(means) - 1)
    gram = within.sum(axis=0) + means.T @ e
    fitting = gram - within - e[:, :, None] * residual[:, None, :]
    validation = within + residual[:, :, None] * residual[:, None, :]
    return fitting, validation


def inner_scales(means, within):
    """Ridge on standardized slopes equals ridge times each raw predictor variance."""
    n = len(means) - 1
    mu = (means.sum(axis=0) - means) / n
    ex2 = np.diagonal(within, axis1=1, axis2=2) + means**2
    var = (ex2.sum(axis=0) - ex2) / n - mu**2
    return np.where(var > 1e-12, var, 1.0)


def inner_grid(stats, keep, matrices, features, ridges=RIDGES):
    """Select K, terrain, ridge and graph penalties using outer training data only."""
    b, w = stats.means[keep], stats.within[keep]
    scale = inner_scales(b, w)
    for (name, lam), matrix in matrices.items():
        fit, val = inner_moments(restrict(matrix, keep), b, w)
        for label, cols in features.items():
            idx = np.array([*cols, -1])
            a = fit[:, idx[:, None], idx]
            v = val[:, idx[:, None], idx]
            penalties = np.eye(len(cols)) * scale[:, None, cols]
            systems = a[:, None, :-1, :-1] + np.array(ridges)[None, :, None, None] * penalties[:, None]
            rhs = np.broadcast_to(a[:, None, :-1, -1:], systems.shape[:-1] + (1,))
            slopes = np.linalg.solve(systems, rhs)[..., 0]
            coef = np.concatenate([slopes, -np.ones((*slopes.shape[:2], 1))], axis=2)
            losses = ((coef @ v) * coef).sum(axis=2).mean(axis=0)
            for rho, loss in zip(ridges, losses):
                yield Setting(label, name, lam, rho), loss


def partitions(ids, hucs):
    """Every reach once for LOO and HUC8. Match the poster's 20 random draws of three."""
    for i in range(len(ids)):
        yield "single", i, np.array([i])
    rng = np.random.default_rng(42)
    for i in range(20):
        yield "three", i, rng.choice(len(ids), size=3, replace=False)
    for huc in sorted(set(hucs)):
        yield "huc8", huc, np.flatnonzero(hucs == huc)


def ablation_features(case, features):
    """Use all terrain, four annual harmonics and the poster's companion readings.

    Derive the column groups from the existing design, before dropping anything.
    An omitted co-sensor still determines row eligibility, exactly as on the poster.
    """
    full = features["terrain_K4"]
    season = features["season_K4"]
    groups = {k: [i] for k, i in zip(TERRAIN, full[:len(TERRAIN)], strict=True)}
    groups["annual"] = season[:-len(case.sensors)]
    groups.update({k: [i] for k, i in zip(case.sensors, season[-len(case.sensors):], strict=True)})
    if [i for cols in groups.values() for i in cols] != full or len(groups["annual"]) != 8:
        raise ValueError("Unexpected poster feature layout")
    return {"full": full, **{k: [i for i in full if i not in cols] for k, cols in groups.items()}}


def select_settings(grid, ablate=False):
    """Retune penalties for each removal, keeping the remaining features fixed."""
    best = {}
    for setting, loss in grid.items():
        if not np.isfinite(loss):
            raise ValueError("Invalid inner score")
        if ablate:
            if setting.weighting == "none" and setting.features != "full":
                continue
            name = "graph" if setting.weighting == "none" else setting.features
        else:
            name = "ridge" if setting.weighting == "none" else "graph"
        if name not in best or loss < grid[best[name]]:
            best[name] = setting
    return best if ablate else {name: best[name] for name in ("graph", "ridge")}


def spatial_case(case, ablate=False):
    study = load_study(5)
    design = study.design(case)
    original = design.rows.partition.eq("train").to_numpy()
    # Only use columns in at least one poster candidate, with no missing values.
    cols = sorted(set(c for group in design.features.values() for c in group))
    features = {k: [cols.index(c) for c in f] for k, f in design.features.items()}
    if ablate:
        features = ablation_features(case, features)
    x, y, node = design.x[original][:, cols], design.y[original], design.node[original]
    rows = design.rows.loc[original, ["node", "date"]].reset_index(drop=True)
    stats = ReachStats.build(x, y, node)
    matrices = smoothers(study.network, stats.ids)
    hucs = study.nodes.huc8.to_numpy()[stats.ids]
    results, settings = [], []
    start = time.monotonic()
    for j, (split, label, hold) in enumerate(partitions(stats.ids, hucs)):
        if ablate and split != "single":
            continue
        keep = np.ones(len(stats.ids), dtype=bool)
        keep[hold] = False
        train = np.isin(node, stats.ids[keep])
        grid = dict(inner_grid(stats, keep, matrices, features))
        fitted = train_data(x[train], y[train], node[train], study.network)
        frame = rows.loc[~train].assign(observed=y[~train], target=case.target,
                                        split=split, fold=str(label))
        for name, best in select_settings(grid, ablate).items():
            frame[name], _ = fit_predict(fitted, study.network, best, features[best.features],
                                          x[~train], node[~train])
            setting = dict(target=case.target, split=split, fold=str(label), model=name,
                           cv_rmse=np.sqrt(grid[best]), **best._asdict())
            if ablate:
                setting.update(node=frame.node.iloc[0], days=len(frame),
                               mse=np.mean((frame[name] - frame.observed) ** 2))
            settings.append(setting)
        results.append(frame)
        if j % 50 == 0:
            print(f"{case.target} {j+1} outer folds in {time.monotonic()-start:.1f}s", flush=True)
    return pd.concat(results, ignore_index=True), pd.DataFrame(settings)


def job(task):
    with threadpool_limits(limits=1):
        case, ablate = task
        predictions, settings = spatial_case(case, ablate)
        if not ablate:
            return predictions, settings
        rows = [dict(target=case.target, removed=name, **score(predictions, name))
                for name in settings.model.unique()]
        results = pd.DataFrame(rows)
        results["delta_r2"] = results.reach_r2 - results.loc[results.removed.eq("full"), "reach_r2"].item()
        return results, settings.rename(columns={"model": "removed"})


def run(out, workers, ablate=False):
    cases = [c for c in CASES if c.name.startswith("poster_")]
    with ProcessPoolExecutor(max_workers=min(len(cases), workers)) as pool:
        parts = list(pool.map(job, [(case, ablate) for case in cases]))
    pred, settings = (pd.concat(block, ignore_index=True) for block in zip(*parts))
    if ablate:
        save(settings, out / "ablation_settings.csv.gz")
        pred.to_csv(out / "ablation_metrics.csv", index=False, float_format="%.9g")
        print(pred[["target", "removed", "reach_r2", "delta_r2"]].round(4).to_string(index=False))
        return
    scores = [dict(target=t, split=s, model=m, **score(d, m))
              for (t, s), d in pred.groupby(["target", "split"]) for m in ("graph", "ridge")]
    save(pred, out / "spatial_predictions.csv.gz")
    save(settings, out / "spatial_settings.csv.gz")
    df = pd.DataFrame(scores)
    df.to_csv(out / "spatial_metrics.csv", index=False, float_format="%.9g")
    print(df[["target", "split", "nodes", "model", "reach_r2"]].round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--ablate", action="store_true", help="Repeat the poster input-removal study")
    args = p.parse_args()
    run(args.out, args.workers, args.ablate)
