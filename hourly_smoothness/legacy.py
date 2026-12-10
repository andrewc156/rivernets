"""Reproduce archived whole-basin hourly Graph-Laplacian holdouts independently."""
import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .data import UNITS


def _unit_reach_kron(graph, boundary):
    order = sorted(graph)
    L = nx.laplacian_matrix(graph.to_undirected(as_view=True), nodelist=order, weight=None).tocsc()
    keep = np.array([order.index(n) for n in boundary])
    internal = np.setdiff1d(np.arange(len(order)), keep)
    cross = L[internal][:, keep].astype(float)
    kron = L[keep][:, keep].toarray() - cross.T @ spsolve(L[internal][:, internal], cross.toarray())
    return kron / np.diag(kron)[np.diag(kron) > 1e-12].mean()


def _legacy_predict(train, test, features, boundary, laplacian, params, target):
    # Direct KKT system, separate from the archived solver's elimination of g.
    w = 1. / train.groupby("node")[target].transform("size").to_numpy()
    x = train[features].to_numpy(float)
    mean = np.average(x, axis=0, weights=w)
    std = np.sqrt(np.maximum(np.average((x - mean)**2, axis=0, weights=w), 1e-12))
    z = sparse.csr_matrix((x - mean) / std)
    index = pd.Index(boundary)
    pos = index.get_indexer(train.node)
    indicators = sparse.csr_matrix((np.ones(len(pos)), (np.arange(len(pos)), pos)),
                                   shape=(len(pos), len(boundary)))
    design = sparse.hstack([np.ones((len(pos), 1)), z, indicators], format="csr")
    weighted_t = design.T.multiply(w).tocsr()
    reg = sparse.block_diag([sparse.diags([0., *([params["lambda_beta"]] * len(features))]),
                             params["lambda"] * sparse.csr_matrix(laplacian)])
    hess = weighted_t @ design + reg
    gauge = sparse.csr_matrix(np.r_[np.zeros(len(features) + 1), np.ones(len(boundary))][None, :])
    system = sparse.bmat([[hess, gauge.T], [gauge, None]], format="csc")
    coefficients = spsolve(system, np.r_[weighted_t @ train[target].to_numpy(), 0.])
    n = len(features)
    return (coefficients[0] + ((test[features].to_numpy() - mean) / std) @ coefficients[1:1+n]
            + coefficients[1+n+index.get_indexer(test.node)])


def reproduce_legacy(data_path, graph_path, archive, targets=None):
    """Refit the first sorted held-out node for each target using archived inner selections."""
    data_path, archive = Path(data_path), Path(archive)
    raw = pd.read_pickle(data_path)
    graph = pd.read_pickle(graph_path)
    boundary = sorted(n for n, x in graph.nodes(data=True) if x.get("usgs_clusters") or x.get("usgs_station_count"))
    laplacians = pd.read_pickle(data_path.parent / "effective_laplacians_clean.pkl")
    laplacians["unweighted_compressed"] = _unit_reach_kron(graph, boundary)
    feature_sets = json.loads((archive / "feature_configs.json").read_text())
    summaries = []
    for target in (UNITS if targets is None else targets):
        stem = target.lower().replace(" ", "_")
        reference = pd.read_pickle(archive / (stem + "_predictions.pkl"))
        reference = reference.loc[reference.model.eq("Graph-Laplacian")]
        selected = pd.read_pickle(archive / (stem + "_tuning.pkl"))
        first = selected.loc[selected.model.eq("Graph-Laplacian")].sort_values("outer_test_node").iloc[0]
        config = first.best_params
        if config.get("transform", "none") != "none":
            raise ValueError("Expected a raw-target legacy baseline")
        frame = raw
        if target == "Water temperature":
            interactions = pd.read_pickle(data_path.parent / "fourier_interaction_df.pkl")
            if not raw[["node","time"]].equals(interactions[["node","time"]]):
                raise ValueError("Temperature interaction row indexing differs from source observations")
            frame = raw.join(interactions[[c for c in interactions if c not in raw]])
        candidates = feature_sets[target]
        union = sorted({column for features in candidates.values() for column in features})
        frame = frame[["node", target, *union]].replace([np.inf, -np.inf], np.nan).dropna()
        held = reference[reference.node == first.outer_test_node].set_index("row_index").sort_index()
        test = frame.loc[frame.node == first.outer_test_node].sort_index()
        if not test.index.equals(held.index) or not np.array_equal(test[target], held.y_true):
            raise ValueError(f"{target}: archived observations differ in held-out node")
        train = frame.loc[frame.node != first.outer_test_node]
        selected_features = candidates[first.features]
        pred = _legacy_predict(train, test, selected_features, boundary, laplacians[config["scheme"]], config, target)
        error = float(np.max(np.abs(pred - held.y_pred)))
        reproduced = bool(np.allclose(pred, held.y_pred, rtol=1e-7, atol=1e-6))
        summaries.append(dict(target=target, unit=UNITS[target], node=int(first.outer_test_node),
                              training_nodes=train.node.nunique(), training_hours=len(train), held_out_hours=len(test),
                              selected_features=selected_features, parameters=config, max_abs_difference=error,
                              refit_rmse=float(np.sqrt(np.mean((test[target]-pred)**2))),
                              reproduced=reproduced, task="legacy hourly baseline with original sensor availability"))
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default="data/benchmark_data/all_static_df.pkl")
    parser.add_argument("--graph", type=Path, default="graphs/colorado/master_compressed_river_graph.pkl")
    parser.add_argument("--archive", type=Path, default="results/basin_comparison_graph_only/whole")
    args = parser.parse_args()
    results = reproduce_legacy(args.data, args.graph, args.archive)
    print(json.dumps(results, indent=2))
    if not all(result["reproduced"] for result in results):
        raise SystemExit("Legacy predictions differ. See recorded discrepancies.")
