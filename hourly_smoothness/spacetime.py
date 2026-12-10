"""Joint hourly regression on a calendar-block basis with sparse space/time differences."""
from dataclasses import dataclass
import time

import clarabel
import numpy as np
from scipy import sparse as sp
from scipy.sparse.csgraph import connected_components

MODELS = ("spacetime_quadratic", "spacetime_huber", "spacetime_tv", "spacetime_mixed",
          "spacetime_temporal_huber", "spacetime_temporal_tv")

_SHAPES = {
    "spacetime_quadratic": ("d^2/2", "d^2/2"),
    "spacetime_huber": ("Huber_delta(d)", "d^2/2"),
    "spacetime_tv": ("abs(d)", "d^2/2"),
    "spacetime_mixed": ("(1-a)*d^2/2+a*abs(d)", "d^2/2"),
    "spacetime_temporal_huber": ("d^2/2", "Huber_delta(d)"),
    "spacetime_temporal_tv": ("d^2/2", "abs(d)"),
}
EQUATIONS = {
    model: ("equal-station mean half squared error + ridge*||slopes||^2/2 "
            "+ lambda*sum_b duration_b*sum_edges phi_s(Bg_b)/(T*edge_count) "
            "+ temporal*sum_b sum_nodes phi_t(g_(b+1)-g_b)/(n*(T-1)) "
            "+ tie*sum_b duration_b*||g_b||^2/(2*T*n). "
            f"phi_s(d)={spatial}, phi_t(d)={temporal}. T counts all grid hours; "
            "a single hour contributes zero temporal penalty.")
    for model, (spatial, temporal) in _SHAPES.items()
}


@dataclass(frozen=True)
class Axis:
    first: int  # hours since UTC epoch
    hours: int
    block_hours: int

    @property
    def duration(self):
        return np.minimum(self.block_hours, self.hours - np.arange(0, self.hours, self.block_hours))

    def block(self, hour):
        offset = np.asarray(hour, dtype=np.int64) - self.first
        if np.any((offset < 0) | (offset >= self.hours)):
            raise ValueError("Time outside declared reconstruction grid")
        return offset // self.block_hours


def difference_operators(n, edges, axis):
    """Block-major ordering. Edges occur once and transitions span actual adjacent UTC hours."""
    u, v = edges.source.to_numpy(int), edges.target.to_numpy(int)
    m = len(edges)
    idx = np.arange(m)
    B = sp.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[idx, idx], np.r_[u, v])), shape=(m, n))
    k = len(axis.duration)
    C = sp.eye(k, format="csr")[1:] - sp.eye(k, format="csr")[:-1]
    return sp.kron(sp.eye(k), B, format="csr"), sp.kron(C, sp.eye(n), format="csr")


def fit_space_time(X, y, nodes, hours, n, edges, axis, model, params, tol, max_iter):
    """Sparse conic fit on all hourly labels; one shared latent vector per UTC block."""
    start = time.monotonic()
    if model not in MODELS:
        raise ValueError(model)
    n_obs, p = X.shape
    bounds = axis.duration
    k = len(bounds)
    q = p + 1
    size = q + n*k
    index = axis.block(hours)*n + nodes
    counts = np.bincount(nodes, minlength=n)
    w = 1.0 / (np.count_nonzero(counts) * counts[nodes])
    X = np.column_stack((np.ones(n_obs), X))
    S = sp.csr_matrix((np.ones(n_obs), (np.arange(n_obs), index)), shape=(n_obs, k*n))
    cross = sp.csr_matrix(S.T @ (w[:, None]*X))
    H = sp.bmat([[sp.csc_matrix(X.T @ (w[:, None]*X)), cross.T],
                 [cross, sp.diags(np.bincount(index, weights=w, minlength=n*k))]], format="csc")
    field_weights = np.repeat(bounds/(axis.hours*n), n)
    H += sp.diags(np.r_[0, np.full(p, params["ridge"]), params["tie"] * field_weights])
    linear = -np.r_[X.T @ (w*y), S.T @ (w*y)]
    space, temporal = difference_operators(n, edges, axis)
    if not len(edges):
        raise ValueError("Space-time prior requires positive reach weights")
    ws = np.repeat(bounds/axis.hours, len(edges))*params["lambda"]/len(edges)
    wt = np.full(temporal.shape[0], params["temporal"]/(n*max(1, axis.hours-1)))
    a = params.get("a", 0.5)
    pieces = []
    def add(D, weights, kind):
        nonlocal H
        if D.shape[0] == 0:
            return
        A = sp.hstack([sp.csr_matrix((D.shape[0], q)), D], format="csr")
        if kind == "quad":
            H += A.T @ sp.diags(weights) @ A
        else:
            pieces.append((A, weights, kind))
    if model == "spacetime_mixed":
        add(space, ws*(1-a), "quad")
        add(space, ws*a, "tv")
    else:
        add(space, ws, {"spacetime_huber": "huber", "spacetime_tv": "tv"}.get(model, "quad"))
    add(temporal, wt, {"spacetime_temporal_huber": "huber", "spacetime_temporal_tv": "tv"}.get(model, "quad"))
    # One component gauge for the regression intercept. Unanchored components use the baseline.
    adjacency = sp.csr_matrix((np.ones(len(edges)), (edges.source, edges.target)), shape=(n,n))
    _, labels = connected_components(adjacency, directed=False)
    unsupported = ~np.isin(labels, labels[counts > 0])
    fixed = np.flatnonzero(np.tile(unsupported, k))
    constraints = [sp.csr_matrix(np.r_[np.zeros(q), field_weights][None,:])]
    if len(fixed):
        constraints.append(sp.csr_matrix((np.ones(len(fixed)), (np.arange(len(fixed)), q+fixed)),
                                         shape=(len(fixed), size)))
    equality = sp.vstack(constraints, format="csr")
    groups = [(equality, True)]
    # Huber is the exact envelope min_u (v-u)^2/2 + delta |u|. TV uses an epigraph.
    for A, weights, kind in pieces:
        m = A.shape[0]
        old = H.shape[0]
        E = sp.eye(m, format="csr")
        A = sp.hstack([A, sp.csr_matrix((m,old-size))], format="csr")
        if kind == "huber":
            W = sp.diags(weights)
            H = sp.bmat([[H + A.T@W@A, -A.T@W], [-W@A, W]], format="csc")
            linear = np.r_[linear, np.zeros(m)]
            A = sp.hstack([sp.csr_matrix((m, old)), E], format="csr")
        H = sp.block_diag((H,sp.csc_matrix((m,m))),format="csc")
        linear = np.r_[linear, weights*(params.get("delta",1.) if kind=="huber" else 1.)]
        groups.append((sp.vstack([sp.hstack([A,-E]),sp.hstack([-A,-E])],format="csr"),False))
    rows = [sp.hstack([A, sp.csr_matrix((A.shape[0],H.shape[0]-A.shape[1]))]) for A,_ in groups]
    A = sp.vstack(rows,format="csc")
    cones = [clarabel.ZeroConeT(D.shape[0]) if eq else clarabel.NonnegativeConeT(D.shape[0]) for D,eq in groups]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = max_iter
    settings.max_threads = 1
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = tol
    solver = clarabel.DefaultSolver(sp.triu(H,format="csc"),linear,A,np.zeros(A.shape[0]),cones,settings)
    sol = solver.solve()
    coef = np.asarray(sol.x)
    info = dict(status=str(sol.status), converged=str(sol.status)=="Solved", iterations=sol.iterations,
                primal_residual=sol.r_prim, dual_residual=sol.r_dual, objective=sol.obj_val+0.5*w@(y*y),
                elapsed=time.monotonic()-start, solver="Clarabel sparse QP", block_hours=axis.block_hours,
                blocks=k, grid_hours=axis.hours, fallback_positions=np.flatnonzero(unsupported).tolist(),
                family=model, penalty_formula=EQUATIONS[model], tol=tol, max_iter=max_iter,
                approximation="exact sparse solve on the stated block basis; one latent field per block",
                gauge="duration-weighted mean across nodes and hours equals zero",
                representation="native reach graph; piecewise constant latent UTC time blocks",
                normalization="mean edge energy per physical hour; mean temporal increments over all grid transitions",
                weight_sum=len(edges), time_transition_count=axis.hours-1)
    return coef[:q], coef[q:size].reshape(k,n), info
