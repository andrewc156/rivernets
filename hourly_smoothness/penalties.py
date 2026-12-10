"""Station-balanced joint regression and convex priors on physical reach endpoints.

All spatial models live directly on the supplied native directed-reach graph.
No nonlinear energy is extended to interior river cells by quadratic reduction.
The caller supplies training-fold standardized X, y and later inverts that scaling.
"""
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import clarabel
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


FAMILIES = ("no_graph", "quadratic", "weighted", "huber", "tv", "mixed", "p_energy",
            "trend", "squared", "fractional", "normalized", "upstream")
EQUATIONS = {
    "no_graph": "g=0",
    "quadratic": "sum(w*(Bg)^2)/(2*c_E)",
    "weighted": "sum(w*(Bg)^2)/(2*c_E)",
    "huber": "sum(w*h_delta(Bg))/c_E; h_delta(x)=x^2/2 inside delta, else delta*(abs(x)-delta/2)",
    "tv": "sum(w*abs(Bg))/c_E",
    "mixed": "(1-a)*P2+a*PTV",
    "p_energy": "sum(w*abs(Bg)^p)/(p*c_E)",
    "trend": "sum(abs(Lstar*g))/n",
    "squared": "||Lstar*g||^2/n",
    "fractional": "g'*(Lstar^s)*g/n",
    "normalized": "g'*Lsym*g/trace(Lsym), isolated inverse degree set to zero",
    "upstream": "||A*g||^2/(2*number_of_nonheadwaters)",
}


class GraphOperators:
    """Input edge order and node positions are preserved throughout."""
    def __init__(self, n_nodes, edges):
        self.n = int(n_nodes)
        self.edges = edges.reset_index(drop=True).copy()
        self.source = self.edges["source"].to_numpy(dtype=int)
        self.target = self.edges["target"].to_numpy(dtype=int)
        self.length = self.edges["length_km"].to_numpy(dtype=float)
        m = len(self.edges)
        if self.n < 1 or not m:
            raise ValueError("Graph has no positive edges")
        pairs = np.sort(np.column_stack([self.source, self.target]), axis=1)
        if (pairs.min() < 0 or pairs.max() >= self.n or np.any(pairs[:, 0] == pairs[:, 1])
                or len(np.unique(pairs, axis=0)) != m):
            raise ValueError("Expected distinct loop-free physical edges with valid node positions")
        if not np.isfinite(self.length).all() or np.any(self.length <= 0):
            raise ValueError("Physical reach lengths must be finite and positive")
        self.B = sparse.coo_matrix((np.tile([1., -1.], m), (np.repeat(np.arange(m), 2),
                                   np.column_stack([self.source, self.target]).ravel())),
                                   shape=(m, self.n)).tocsc()
        self.components, self.labels = connected_components(self.B.T @ self.B, directed=False)
        # Geometry is fixed per worker, while held-out nodes and losses change.
        self.spatial = lru_cache(maxsize=48)(self._spatial)
        self.spectrum = lru_cache(maxsize=12)(self._spectrum)

    def _spatial(self, weighting="uniform", eta=1., theta=0.):
        if weighting not in {"uniform", "distance", "barrier", "attribute"}:
            raise ValueError(f"Unknown edge weighting {weighting}")
        weights = np.ones(len(self.edges)) if weighting == "uniform" else 1. / self.length
        if weighting == "barrier":
            if not 0 < eta <= 1 or "barrier" not in self.edges:
                raise ValueError("Barrier weighting requires mapped barriers and 0 < eta <= 1")
            flags = self.edges["barrier"].to_numpy()
            if not np.isin(flags, [True, False]).all():
                raise ValueError("Barrier flags must be binary")
            weights = weights * np.power(eta, flags)
        if weighting == "attribute":
            if theta < 0 or "attribute_distance2" not in self.edges:
                raise ValueError("Attribute weighting requires external attribute distances and theta >= 0")
            distances = self.edges["attribute_distance2"].to_numpy(dtype=float)
            if np.any(distances < 0):
                raise ValueError("Squared attribute distances must be nonnegative")
            weights = weights * np.exp(-theta * distances)
        if not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError("Spatial weights must remain positive and finite")
        L = (self.B.T @ sparse.diags(weights) @ self.B).tocsc()
        c_e = float(weights.sum())
        c_l = 2 * c_e / self.n
        return weights, L, L / c_l, c_e, c_l

    def _spectrum(self, weighting, eta, theta):
        if self.n > 256:
            raise ValueError("Exact spectral benchmark supports at most 256 native reach nodes")
        Lstar = self.spatial(weighting, eta, theta)[2]
        vals, U = np.linalg.eigh(Lstar.toarray())
        scale = max(1., vals[-1])
        if (np.abs(vals[:self.components]).max() > 1e-10 * scale
                or np.any(vals[self.components:] <= 0)):
            raise ValueError("Eigensystem disagrees with the graph component nullspace")
        # Evaluate in eigen-coordinates; never form a dense fractional precision.
        return vals[self.components:], U[:, self.components:]

    def upstream(self, incoming):
        if incoming not in {"uniform", "area"}:
            raise ValueError("incoming must be uniform or area")
        if incoming == "area" and "source_area" not in self.edges:
            raise ValueError("Area-proxy mixing needs positive external upstream areas")
        mass = (self.edges["source_area"].to_numpy(dtype=float) if incoming == "area"
                else np.ones(len(self.edges)))
        if not np.all(np.isfinite(mass) & (mass > 0)):
            raise ValueError("Incoming mixing masses must be finite and positive")
        targets, row = np.unique(self.target, return_inverse=True)
        shares = mass / np.bincount(row, weights=mass)[row]
        rows = np.r_[np.arange(len(targets)), row]
        cols = np.r_[targets, self.source]
        return sparse.coo_matrix((np.r_[np.ones(len(targets)), -shares], (rows, cols)),
                                 shape=(len(targets), self.n)).tocsc()


@dataclass
class Loss:
    hessian: sparse.csc_matrix
    linear: np.ndarray
    constant: float
    n_beta: int
    counts: np.ndarray


def prepare_loss(X, y, nodes, n_nodes):
    """Exact compact quadratic for sum_s mean_t squared_error /(2*S)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    nodes = np.asarray(nodes, dtype=int)
    if (X.ndim != 2 or y.ndim != 1 or nodes.shape != y.shape or len(X) != len(y)
            or not len(y) or not np.isfinite(y).all() or not np.isfinite(X).all()
            or nodes.min() < 0 or nodes.max() >= n_nodes):
        raise ValueError("Training rows or station node indices are invalid")
    X = np.column_stack([np.ones(len(X)), X])
    counts = np.bincount(nodes, minlength=n_nodes)
    weights = 1. / (np.count_nonzero(counts) * counts[nodes])
    wx = weights[:, None] * X
    cross = np.zeros((n_nodes, X.shape[1]))
    np.add.at(cross, nodes, wx)
    cross = sparse.csc_matrix(cross)
    diag = sparse.diags(np.bincount(nodes, weights, minlength=n_nodes))
    hessian = sparse.bmat([[sparse.csc_matrix(X.T @ wx), cross.T], [cross, diag]], format="csc")
    wy = weights * y
    linear = -np.r_[X.T @ wy, np.bincount(nodes, wy, minlength=n_nodes)]
    return Loss(hessian, linear, float(wy @ y / 2.), X.shape[1], counts)


def _parameters(family, params):
    if family not in FAMILIES:
        raise ValueError(f"Unknown spatial penalty {family}")
    pars = dict(params)
    lam = float(pars.get("lambda", 1.))
    ridge = float(pars.get("ridge", 0.01))
    a = float(pars.get("a", 0.5))
    p = float(pars.get("p", 1.5))
    s = float(pars.get("s", 0.5))
    delta = float(pars.get("delta", 1.))
    if (not np.isfinite([lam, ridge, a, p, s, delta]).all() or ridge <= 0
            or lam < 0 or (family != "no_graph" and lam == 0)
            or not 0 <= a <= 1 or not 1 <= p <= 2 or s <= 0 or delta <= 0):
        raise ValueError("Invalid strength or shape parameter (graph lambda and slope ridge must be positive)")
    canonical = family
    if family == "mixed" and a in (0., 1.):
        canonical = "tv" if a == 1 else "quadratic"
    if family == "p_energy" and p in (1., 2.):
        canonical = "tv" if p == 1 else "quadratic"
    if family == "fractional" and s in (1., 2.):
        canonical = "squared" if s == 2 else "quadratic"
    tie = float(pars.get("tie", 1e-4 if canonical in {"huber", "trend", "upstream"} else 0.))
    if not np.isfinite(tie) or tie < 0 or (canonical in {"huber", "trend", "upstream"} and tie == 0):
        raise ValueError("Use an explicit positive tie ridge for Huber, trend or upstream")
    return canonical, lam, ridge, a, p, s, delta, tie


def _embed(matrix, start, total):
    return sparse.hstack([sparse.csc_matrix((matrix.shape[0], start)), matrix,
                          sparse.csc_matrix((matrix.shape[0], total - start - matrix.shape[1]))],
                         format="csc")


def _solve(P, q, constraints, tol, max_iter):
    A = sparse.vstack([row[0] for row in constraints], format="csc")
    b = np.concatenate([row[1] for row in constraints])
    cones = [cone for row in constraints for cone in row[2]]
    settings = clarabel.DefaultSettings()
    settings.max_threads = 1
    settings.verbose = False
    settings.max_iter = max_iter
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = tol
    solver = clarabel.DefaultSolver(sparse.triu(P, format="csc"), q, A, b, cones, settings)
    result = solver.solve()
    stats = solver.get_info()
    return np.asarray(result.x), {
        "status": str(result.status), "converged": str(result.status) == "Solved",
        "iterations": int(result.iterations), "primal_residual": float(stats.res_primal),
        "dual_residual": float(stats.res_dual), "duality_gap": float(stats.gap_abs),
    }


def fit_prepared(graph, loss, family, params, *, tol=1e-7, max_iter=1000):
    """Return (intercept-and-slopes, physical-reach-node field, numerical diagnostics)."""
    clock = perf_counter()
    canonical, lam, ridge, a, p, s, delta, tie = _parameters(family, params)
    n, k = graph.n, loss.n_beta
    if loss.counts.size != n or not np.isfinite(tol) or tol <= 0 or int(max_iter) < 1:
        raise ValueError("Incompatible training geometry or stopping criteria")
    weighting = params.get("weighting", "distance" if canonical == "weighted" else "uniform")
    eta, theta = float(params.get("eta", 1.)), float(params.get("theta", 0.))
    w, L, Lstar, c_e, c_l = graph.spatial(weighting, eta, theta)
    anchored = np.isin(graph.labels, graph.labels[loss.counts > 0])
    fallback = np.flatnonzero(~anchored)
    n_aux = 0
    Qg = sparse.eye(n, format="csc") * (tie / n)
    B = graph.B
    T = Lstar if canonical == "trend" else B
    m = T.shape[0]
    weights = np.ones(m) / n if canonical == "trend" else w / c_e
    if canonical in {"quadratic", "weighted", "mixed"}:
        Qg += lam * (1 - a if canonical == "mixed" else 1.) * L / c_e
    elif canonical == "squared":
        # Sparse native reach products, no dense square or Schur complement.
        Qg += (2 * lam / n) * (Lstar.T @ Lstar)
    elif canonical == "normalized":
        degree = L.diagonal()
        inv_root = np.zeros(n)
        np.divide(1., np.sqrt(degree), out=inv_root, where=degree > 0)
        D = sparse.diags(inv_root)
        Qg += (2 * lam / np.count_nonzero(degree)) * (D @ L @ D)
    elif canonical == "upstream":
        A = graph.upstream(params.get("incoming", "uniform"))
        Qg += (lam / A.shape[0]) * (A.T @ A)
    if canonical in {"tv", "trend", "mixed", "p_energy"}:
        n_aux = m
    elif canonical == "huber":
        n_aux = 2 * m
    elif canonical == "fractional":
        eigenvalues, eigenvectors = graph.spectrum(weighting, eta, theta)
        n_aux = len(eigenvalues)

    ridge_diag = sparse.diags(np.r_[0., np.full(k - 1, ridge)], format="csc")
    P = loss.hessian + sparse.block_diag([ridge_diag, Qg], format="csc")
    q = loss.linear.copy()
    n_primary = k + n
    total = n_primary + n_aux
    constraints = []

    def equality(matrix, values):
        constraints.append((matrix, np.asarray(values, dtype=float), [clarabel.ZeroConeT(matrix.shape[0])]))

    if canonical == "no_graph":
        equality(_embed(sparse.eye(n), k, total), np.zeros(n))
    else:
        if len(fallback):
            fixed = sparse.eye(n, format="csr")[fallback]
            equality(_embed(fixed, k, total), np.zeros(len(fallback)))
        if canonical == "normalized":
            # Only fix a gauge when shifting the intercept along a null vector
            # preserves every observed value. Irregular anchored degrees can
            # identify both the intercept and the sqrt(degree) field.
            gauge = np.zeros(n)
            for component in np.unique(graph.labels[anchored]):
                members = graph.labels == component
                root_deg = np.sqrt(degree[members])
                if not root_deg.any():   # isolated anchored node
                    root_deg[:] = 1.
                measured = root_deg[loss.counts[members] > 0]
                if not np.allclose(measured, measured[0], rtol=1e-12, atol=0.):
                    gauge = None
                    break
                gauge[members] = root_deg / measured[0]
        else:
            gauge = anchored.astype(float)
        if gauge is not None:
            equality(_embed(sparse.csc_matrix(gauge / np.linalg.norm(gauge)), k, total), [0.])

    if n_aux:
        Tfull = _embed(T, k, total)
        U = _embed(sparse.eye(m), n_primary, total) if canonical != "fractional" else None
        aux_q = np.zeros(n_aux)
        aux_diag = np.zeros(n_aux)
        if canonical in {"tv", "trend", "mixed", "huber"}:
            if canonical == "huber":
                # h_delta(d) = min_v v^2/2 + delta*abs(d-v).
                Tfull = Tfull - U
                U = _embed(sparse.eye(m), n_primary + m, total)
                aux_diag[:m] = lam * weights
                aux_q[m:] = lam * delta * weights
            else:
                aux_q = lam * weights * (a if canonical == "mixed" else 1.)
            inequalities = sparse.vstack([Tfull - U, -Tfull - U], format="csc")
            constraints.append((inequalities, np.zeros(2 * m), [clarabel.NonnegativeConeT(2 * m)]))
        elif canonical == "p_energy":
            # Each (u, 1, d) in the 1/p power cone enforces u >= |d|^p.
            rows = sparse.vstack([-U, sparse.csc_matrix((m, total)), -Tfull], format="csr")
            order = np.arange(3 * m).reshape(3, m).T.ravel()
            constraints.append((rows[order], np.tile([0., 1., 0.], m),
                                [clarabel.PowerConeT(1 / p) for _ in range(m)]))
            aux_q = lam * weights / p
        elif canonical == "fractional":
            Vt = _embed(sparse.csc_matrix(eigenvectors.T), k, total)
            coeffs = _embed(sparse.eye(n_aux), n_primary, total)
            equality(Vt - coeffs, np.zeros(n_aux))
            aux_diag = 2 * lam * eigenvalues**s / n
        P = sparse.block_diag([P, sparse.diags(aux_diag)], format="csc")
        q = np.r_[q, aux_q]

    if not constraints:  # e.g. identified degree-normalized QP
        constraints.append((sparse.csc_matrix((0, total)), np.zeros(0), []))
    x, info = _solve(P, q, constraints, tol, int(max_iter))
    primary_objective = float(0.5 * x @ (P @ x) + q @ x + loss.constant)
    tie_policy = "explicit field ridge" if tie else "none"
    if canonical == "tv" and tie == 0 and info["converged"]:
        # Choose the smoothest reach extension among TV minimizers. At fixed
        # strictly convex fitted predictions and slopes, only station offsets
        # plus intercept can shift. Fix their training totals, preserving the
        # gauge, and cap TV at the stage-one optimum (up to solver tolerance).
        observed = np.flatnonzero(loss.counts > 0)
        fit_rows = sparse.eye(n, format="csr")[observed]
        fixed = sparse.hstack([np.ones((len(observed), 1)), sparse.csc_matrix((len(observed), k-1)),
                               fit_rows, sparse.csc_matrix((len(observed), n_aux))], format="csc")
        equality(fixed, fixed @ x)
        if k > 1:
            fix_slopes = _embed(sparse.eye(k - 1), 1, total)
            equality(fix_slopes, x[1:k])
        cap_row = _embed(sparse.csc_matrix(weights), n_primary, total)
        cap = float(weights @ np.abs(B @ x[k:n_primary]))
        constraints.append((cap_row, np.array([cap + tol * max(1., cap)]), [clarabel.NonnegativeConeT(1)]))
        P2 = sparse.block_diag([sparse.csc_matrix((k, k)), L / c_e,
                                sparse.csc_matrix((n_aux, n_aux))], format="csc")
        x, secondary = _solve(P2, np.zeros(total), constraints, tol, int(max_iter))
        info.update({"primary_iterations": info["iterations"], "primary_status": info["status"],
                     "primary_objective": primary_objective, "tv_cap": cap, **secondary})
        tie_policy = "minimum quadratic reach energy on primary TV face at fixed training predictions/slopes"
    beta, g = x[:k], x[k:n_primary]
    if len(fallback):
        g[fallback] = 0.  # remove the equality solver's roundoff at fixed-zero nodes
    primary = np.r_[beta, g]
    obj_data = float(loss.constant + 0.5 * primary @ (loss.hessian @ primary) + loss.linear @ primary)
    if canonical == "no_graph":
        value = 0.
    elif canonical in {"quadratic", "weighted"}:
        value = float(w @ (B @ g)**2 / (2 * c_e))
    elif canonical == "huber":
        d = np.abs(B @ g)
        value = float(weights @ np.where(d <= delta, d*d/2, delta*(d-delta/2)))
    elif canonical in {"tv", "trend"}:
        value = float(weights @ np.abs(T @ g))
    elif canonical == "mixed":
        d = B @ g
        value = float(weights @ ((1-a)*d*d/2+a*np.abs(d)))
    elif canonical == "p_energy":
        value = float(weights @ np.abs(B @ g)**p / p)
    elif canonical == "fractional":
        value = float((eigenvectors.T @ g)**2 @ eigenvalues**s / n)
    else:
        value = float((g @ (Qg @ g) - tie / n * (g @ g)) / (2 * lam))
    objective = obj_data + ridge * (beta[1:] @ beta[1:]) / 2 + lam*value + tie*(g @ g)/(2*n)
    info.update({
        "objective": float(objective), "data_loss": obj_data, "spatial_penalty": value,
        "family": family, "canonical_family": canonical, "penalty_formula": EQUATIONS[canonical],
        "representation": "native chain-compressed physical reaches; no interior-cell extension",
        "approximation": "exact stated native-reach objective to solver tolerance",
        "solver": "Clarabel sparse conic QP", "tol": tol, "max_iter": max_iter,
        "tie_policy": tie_policy, "tie": tie, "ridge": ridge, "lambda": lam,
        "weighting": weighting, "c_E": c_e, "c_L": c_l, "n_nodes": n,
        "n_components": graph.components, "fallback_nodes": fallback.tolist(),
        "runtime_seconds": perf_counter() - clock,
    })
    return beta, g, info


def fit_static(graph, X, y, nodes, family, params, *, tol=1e-7, max_iter=1000):
    return fit_prepared(graph, prepare_loss(X, y, nodes, graph.n), family, params,
                        tol=tol, max_iter=max_iter)
