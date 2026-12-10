"""Independent checks of the sampled hourly time-basis objective and sparse solver."""
import numpy as np
import pandas as pd
import pytest

from hourly_smoothness.spacetime import Axis, MODELS, difference_operators, fit_space_time


def test_elapsed_utc_grid_and_sparse_operator_actions():
    axis = Axis(41, 7, 3)
    # Hours 43 and 47 are four hours apart and occupy nonadjacent blocks,
    # even if the observation table stores their rows consecutively.
    np.testing.assert_array_equal(axis.duration, [3, 3, 1])
    np.testing.assert_array_equal(axis.block([41, 43, 47]), [0, 0, 2])
    with pytest.raises(ValueError, match="outside"):
        axis.block([48])
    e = pd.DataFrame(dict(source=[0, 2], target=[1, 1]))
    n = 3
    G = np.array([[1., 5., 8.], [3., 6., -2.], [-5., 3., 2.]])
    spatial, temporal = difference_operators(n, e, axis)
    B = np.array([[1., -1., 0.], [0., -1., 1.]])
    C = np.array([[-1., 1., 0.], [0., -1., 1.]])
    # Verify both gradients and precision actions in block-major order.
    np.testing.assert_allclose(spatial @ G.ravel(), (G @ B.T).ravel())
    np.testing.assert_allclose(temporal @ G.ravel(), (C @ G).ravel())
    precision = np.kron(np.eye(3), B.T @ B) + np.kron(C.T @ C, np.eye(n))
    np.testing.assert_allclose((spatial.T @ spatial + temporal.T @ temporal) @ G.ravel(),
                               precision @ G.ravel())


def tiny_problem():
    axis = Axis(first=600, hours=7, block_hours=3)
    edge = pd.DataFrame({"source": [0, 1, 3], "target": [1, 2, 4]})
    nodes = np.array([0, 2, 2, 0, 0, 2, 0, 2])
    hours = np.array([600, 600, 601, 603, 604, 604, 606, 606])
    x = np.array([[0., 1.], [1., -1.], [2., -1.], [3., 2.], [4., 1.], [5., -2.], [6., 1.], [1., -1.]])
    y = np.array([1., 3., 4., 3.5, 6., 2., -1., 5.])
    params = {"ridge": .17, "lambda": .13, "temporal": .08, "tie": .01, "delta": .3, "a": .4}
    return x, y, nodes, hours, 5, edge, axis, params


def _huber(x, d):
    return np.where(np.abs(x) <= d, x*x/2., d*np.abs(x)-d*d/2.)


@pytest.mark.parametrize("model", MODELS)
def test_joint_fit_original_objective_and_component_fallback(model):
    x, y, nodes, hours, n, edges, axis, cfg = tiny_problem()
    b, g, info = fit_space_time(x, y, nodes, hours, n, edges, axis, model, cfg, 1e-9, 1000)
    assert info["converged"] and info["fallback_positions"] == [3, 4]
    # Fully unobserved component uses the covariate predictor at every hour.
    np.testing.assert_allclose(g[:, 3:], 0., atol=2e-8)
    # Evaluate priors directly on every calendar hour, independently of block factors.
    hourly = np.repeat(g, axis.duration, axis=0)
    np.testing.assert_allclose(hourly.mean(), 0., atol=2e-8)
    d = hourly[:, edges.source] - hourly[:, edges.target]
    t = np.diff(hourly, axis=0)
    space = d**2 / 2.
    temporal = t**2 / 2.
    if model == "spacetime_mixed":
        space = (1-cfg["a"]) * space + cfg["a"] * np.abs(d)
    elif model == "spacetime_tv":
        space = np.abs(d)
    elif model == "spacetime_huber":
        space = _huber(d, cfg["delta"])
    elif model == "spacetime_temporal_huber":
        temporal = _huber(t, cfg["delta"])
    elif model == "spacetime_temporal_tv":
        temporal = np.abs(t)
    err = y - b[0] - x @ b[1:] - hourly[hours-axis.first, nodes]
    expected = (np.mean([np.mean(err[nodes == j]**2) for j in np.unique(nodes)]) / 2.
                + cfg["ridge"] * np.dot(b[1:], b[1:])/2. + cfg["tie"] * np.mean(hourly**2)/2.
                + cfg["lambda"] * np.mean(space) + cfg["temporal"] * np.mean(temporal))
    assert info["objective"] == pytest.approx(expected, abs=1e-7)


def test_quadratic_solution_matches_independent_dense_kkt():
    x, y, node, h, n, e, axis, cfg = tiny_problem()
    b, g, info = fit_space_time(x, y, node, h, n, e, axis, "spacetime_quadratic", cfg, 1e-9, 1000)
    k = len(axis.duration)
    # Full-hour expansion design for shared coefficients and native block-node fields.
    dim = 1 + x.shape[1] + n*k
    p = dim - n*k
    H, c = np.zeros((dim, dim)), np.zeros(dim)
    for j in range(len(y)):
        row = np.zeros(dim)
        row[:p] = np.r_[1., x[j]]
        row[p + node[j] + n*((h[j] - axis.first)//axis.block_hours)] = 1.
        weight = 1 / (len(np.unique(node)) * np.sum(node == node[j]))
        H += weight * np.outer(row, row)
        c += weight * row * y[j]
    H[1:p, 1:p] += cfg["ridge"] * np.eye(p-1)
    for t in range(axis.hours):
        base = p + n*(t//axis.block_hours)
        for u, v in zip(e.source, e.target):
            row = np.zeros(dim)
            row[[base+u, base+v]] = [1., -1.]
            H += cfg["lambda"] * np.outer(row, row)/(len(e)*axis.hours)
        for i in range(n):
            H[base+i, base+i] += cfg["tie"] / (n*axis.hours)
            if t:
                row = np.zeros(dim)
                row[base+i] += 1.
                row[p+n*((t-1)//axis.block_hours)+i] -= 1.
                H += cfg["temporal"] * np.outer(row, row)/(n*(axis.hours-1))
    A = np.zeros((1+2*k, dim))
    A[0, p:] = np.repeat(axis.duration/(n*axis.hours), n)
    A[1:, p:] = np.eye(k*n)[np.tile(np.arange(n)>=3, k)]
    KKT = np.block([[H,A.T], [A, np.zeros((len(A), len(A)))]])
    expected = np.linalg.solve(KKT, np.r_[c, np.zeros(len(A))])[:dim]
    assert info["converged"]
    np.testing.assert_allclose(np.r_[b, g.ravel()], expected, atol=1e-7)
