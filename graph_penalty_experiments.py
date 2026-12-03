"""Quadratic confluence and Huber reach penalties for the RiverNets benchmark."""

import networkx as nx
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize


def schur_reduce(penalty, boundary):
    interior = np.setdiff1d(np.arange(len(penalty)), boundary)
    cross = penalty[np.ix_(boundary, interior)]
    reduced = penalty[np.ix_(boundary, boundary)] - cross @ np.linalg.solve(
        penalty[np.ix_(interior, interior)], cross.T
    )
    return (reduced + reduced.T) / 2


def confluence_penalties(graph, areas, station_nodes):
    """Use the upstream endpoint's area as the inflow proxy on each reach."""
    order = {node: i for i, node in enumerate(graph)}
    basis = np.eye(len(order))
    pairwise = np.zeros_like(basis)
    contrast = np.zeros_like(basis)
    for junction in graph:
        upstream = list(graph.predecessors(junction))
        if not upstream:
            continue
        shares = np.array([areas.nodes[node]["upstream_area_km2"] for node in upstream])
        if not np.isfinite(shares).all() or (shares <= 0).any():
            raise ValueError(f"Invalid drainage area at confluence {junction}")
        shares /= shares.sum()
        incoming = basis[[order[node] for node in upstream]]
        edges = incoming - basis[order[junction]]
        deviations = incoming - shares @ incoming
        pairwise += (edges.T * shares) @ edges
        contrast += (deviations.T * shares) @ deviations
    boundary = [order[node] for node in station_nodes]
    original = schur_reduce(pairwise, boundary)
    relaxed = schur_reduce(pairwise - 0.5 * contrast, boundary)
    scale = np.diag(original).mean()
    return original / scale, relaxed / scale


def huber_reach_geometry(graph, station_nodes):
    """Represent offsets as signed edge differences along paths from the outlet."""
    if not nx.is_tree(graph) or any(degree > 1 for _, degree in graph.out_degree()):
        raise ValueError("Huber reach penalty requires a directed river tree")
    order = {node: i for i, node in enumerate(graph)}
    edges = list(graph.edges())
    incidence = np.zeros((len(edges), len(order)))
    paths = np.zeros((len(order), len(edges)))
    for i, (upstream, downstream) in enumerate(edges):
        incidence[i, [order[upstream], order[downstream]]] = (1, -1)
        source_nodes = nx.ancestors(graph, upstream) | {upstream}
        paths[[order[node] for node in source_nodes], i] = 1
    boundary = [order[node] for node in station_nodes]
    scale = np.diag(schur_reduce(incidence.T @ incidence, boundary)).mean()
    return paths, order, scale


def prepare_huber_moments(tm, geometry, station_nodes):
    """Build the joint data quadratic in regression and physical reach coordinates."""
    paths, positions, penalty_scale = geometry
    q = tm["q"]
    train_nodes = list(tm["qmean"])
    train_paths = paths[[positions[node] for node in train_nodes]]
    means = np.array([tm["mean_y"][node] for node in train_nodes])
    cross = np.array([tm["qmean"][node] for node in train_nodes]).T @ train_paths
    prec = np.block([[tm["A11"], cross], [cross.T, train_paths.T @ train_paths]])
    rhs = np.concatenate((tm["rb"], train_paths.T @ means))
    retained_paths = paths[[positions[node] for node in station_nodes]]
    target_scale = max(float(means.std()), 1e-8)
    return prec, rhs, retained_paths, penalty_scale, target_scale


def solve_huber(tm, moments, lam, lambda_beta, threshold):
    """Use the matched quadratic solution as a preconditioner for exact Huber loss."""
    prec, rhs, paths, penalty_scale, target_scale = moments
    q = tm["q"]
    edge_weight = lam / penalty_scale
    quadratic = prec.copy()
    diag = quadratic.diagonal().copy()
    diag[1:q] += lambda_beta
    diag[q:] += edge_weight
    np.fill_diagonal(quadratic, diag)
    factor = cholesky(quadratic)
    inverse = solve_triangular(factor, np.eye(len(rhs)))
    start = inverse @ (inverse.T @ rhs)
    initial_edges = start[q:] / target_scale
    edge_transform = inverse[q:]
    initial_excess = np.maximum(np.abs(initial_edges) - threshold, 0)

    def objective(displacement):
        edges = initial_edges + edge_transform @ displacement
        excess = np.maximum(np.abs(edges) - threshold, 0)
        value = displacement @ displacement - edge_weight * (
            (excess - initial_excess) @ (excess + initial_excess)
        )
        gradient = 2 * (displacement - edge_weight * edge_transform.T @ (np.sign(edges) * excess))
        return value, gradient

    solution = start
    if initial_excess.any():
        result = minimize(objective, np.zeros(len(rhs)), method="L-BFGS-B", jac=True,
                          options={"maxiter": 1000, "maxls": 60, "gtol": 1e-7, "ftol": 1e-12})
        if not result.success and np.linalg.norm(result.jac, ord=np.inf) > 1e-6:
            raise RuntimeError(f"Huber optimization failed (lambda={lam}, beta={lambda_beta}): "
                               f"{result.message}; scaled gradient={np.max(np.abs(result.jac)):.3g}")
        solution = start + target_scale * (inverse @ result.x)

    return {"beta": solution[:q], "g": paths @ solution[q:],
            "mean_x": tm["mean_x"], "std_x": tm["std_x"]}
