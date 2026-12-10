"""Mathematical regressions independent of the scored water-quality observations."""
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import ablation_study as legacy
from hourly_smoothness import experiment
from hourly_smoothness.data import HourlyData
from hourly_smoothness.penalties import FAMILIES, GraphOperators, fit_static
from hourly_smoothness.timing import _trial_counts, _training_state


def toy_graph(reverse=False, length_scale=1.0):
    # Two headwaters 0 and 1 meet at 2. Node 5 is an isolated unmonitored site.
    edges = pd.DataFrame({
        "source": [0, 1, 2, 3], "target": [2, 2, 3, 4],
        "length_km": np.array([1., 3., 2., 1.]) * length_scale,
        "barrier": [False, False, True, False], "source_area": [3., 1., 4., 5.],
        "attribute_distance2": [1., 9., 4., 6.],
    })
    if reverse:
        edges[["source", "target"]] = edges[["target", "source"]].to_numpy()
    return GraphOperators(6, edges)


class StaticPenaltyChecks(unittest.TestCase):
    def test_joint_strength_shape_trials_match_checkpoint_budget(self):
        cfg = dict(defaults={"fractional": {"s": .5, "ridge": .01}},
                   variants={"fractional": [{"s": 1}, {"s": 2}]},
                   search={"lambda": [.01, 1.], "ridge": [.01, .2], "refine": [.3]},
                   solver={"tol": 1e-8, "max_iter": 200}, diagnostic_hours=1, block_hours=2,
                   seed=17, features=["hour_sin_1"],
                   sampling={"start": None, "end": None, "min_hours": 1, "max_stations": None})
        sites = np.repeat([0, 1, 3, 4], 3)
        hours = pd.date_range("2025-01-01", periods=3, freq="h", tz="UTC")
        obs = pd.DataFrame(dict(node=sites, position=sites, time=list(hours)*4,
                                example=sites+np.tile([0., .5, 1.], 4)))
        data = HourlyData(obs, pd.DataFrame({"node": np.arange(6)}), toy_graph().edges,
                          {"example": "arb"}, {})
        with TemporaryDirectory() as tmp, _training_state(cfg, data), patch.object(experiment, "log_event"):
            experiment._STATE["run"] = Path(tmp)
            self.assertEqual(experiment.task("example", "fractional", 0, [1]), "ok")
            paths = list((Path(tmp)/"tasks/example/fractional/0/trials").glob("*.json"))
            records = [json.loads(p.read_text()) for p in paths]
            pairs = {(r["params"]["s"], r["params"]["lambda"]) for r in records if r["stage"] == "coarse"}
            self.assertEqual(pairs, {(s, v) for s in (.5, 1, 2) for v in (.01, 1.)})
            self.assertEqual(_trial_counts(cfg, "fractional"), (len(records), len(records)))
            self.assertEqual(len(records), 8)  # 6 coarse, 1 new ridge, 1 refinement
            previous = {p: p.stat().st_mtime_ns for p in paths}
            self.assertEqual(experiment.task("example", "fractional", 0, [1]), "ok")
            self.assertEqual(previous, {p: p.stat().st_mtime_ns for p in paths})

    def test_native_quadratic_matches_legacy_kron_holdout(self):
        # Physical confluence 2 was eliminated by the legacy fit. Station 3 stays
        # in the graph, but none of its target measurements enter either solver.
        graph = GraphOperators(5, toy_graph().edges)
        boundary = [0, 1, 3, 4]
        sites = [0, 1, 4]
        training = pd.DataFrame({"node": [0, 0, 1, 1, 1, 4], "x": [-1., 2., 0., 3., 1., -2.],
                                 "y": [15., 22., 31., 40., 33., 11.]})
        old_lambda, old_ridge = 2.75, .31
        moments = legacy.train_moments(legacy.node_stats(training, "y", ["x"]), sites)
        X = (training[["x"]].to_numpy() - moments["mean_x"]) / moments["std_x"]
        weights = 1. / training.groupby("node").node.transform("size").to_numpy()
        y_mean = np.average(training.y, weights=weights)
        y_scale = np.sqrt(np.average((training.y-y_mean)**2, weights=weights))
        for family, weighting in [("quadratic", "uniform"), ("weighted", "distance")]:
            _, L, _, c_e, _ = graph.spatial(weighting)
            L = L.toarray()
            schur = L[np.ix_(boundary, boundary)] - L[np.ix_(boundary, [2])] @ (
                L[np.ix_([2], boundary)] / L[2, 2])
            c_k = np.diag(schur).mean()
            node_index = {node: i for i, node in enumerate(boundary)}
            old = legacy.solve_graph(legacy.prepare_graph(moments, schur / c_k, old_lambda,
                                                          node_index), old_ridge)
            # Legacy normalizes the reduced precision by c_k and sums site MSE.
            # Our denominator belongs to the original edges, including node 2.
            pars = {"lambda": old_lambda*c_e/(len(sites)*c_k), "ridge": old_ridge/len(sites)}
            beta, field, info = fit_static(graph, X, (training.y-y_mean)/y_scale,
                                           training.node, family, pars, tol=1e-10)
            self.assertTrue(info["converged"], info)
            beta = beta*y_scale
            beta[0] += y_mean
            field = field*y_scale
            gauge_offset = field[boundary].mean()
            beta[0] += gauge_offset
            field -= gauge_offset
            np.testing.assert_allclose(beta, old["beta"], atol=1e-8)
            np.testing.assert_allclose(field[boundary], old["g"], atol=1e-8)
            self.assertAlmostEqual((L @ field)[2], 0., places=8)
            held_x = np.array([-1.2, 0.1, 1.4])
            expected = old["beta"][0] + old["beta"][1]*held_x + old["g"][node_index[3]]
            np.testing.assert_allclose(beta[0]+beta[1]*held_x+field[3], expected, atol=1e-8)

    def test_fractional_large_graph_refuses_dense_eigensolve(self):
        edges = pd.DataFrame({"source": np.arange(256), "target": np.arange(1, 257),
                              "length_km": np.ones(256)})
        graph = GraphOperators(257, edges)
        with self.assertRaisesRegex(ValueError, "at most 256"):
            fit_static(graph, np.empty((2, 0)), [0., 4.], [0, 256], "fractional", {"s": .5})

    def test_orientation_nullspaces_and_weight_scale(self):
        g, rev, scaled = toy_graph(), toy_graph(reverse=True), toy_graph(length_scale=8.)
        field = np.array([2., 4., 2.5, 2.5, 2.5, 0.])
        for weighting, eta, theta in [("distance", 1., 0.), ("barrier", 0.2, 0.), ("attribute", 1., 0.3)]:
            w, L, Lstar, c_e, c_l = g.spatial(weighting, eta, theta)
            wr, Lr, *_ = rev.spatial(weighting, eta, theta)
            np.testing.assert_allclose(Lr.toarray(), L.toarray())
            np.testing.assert_allclose(np.abs(g.B @ field), np.abs(rev.B @ field))
            np.testing.assert_allclose(wr, w)
            np.testing.assert_allclose(Lstar.toarray(), scaled.spatial(weighting, eta, theta)[2].toarray())
            self.assertAlmostEqual(c_l, sum(L.diagonal()) / g.n)
            self.assertAlmostEqual(field @ (Lstar @ field) / g.n, w @ (g.B @ field)**2 / (2*c_e))
        np.testing.assert_allclose(L @ np.ones(g.n), 0, atol=1e-14)
        degree = L.diagonal()
        inv = np.divide(1., np.sqrt(degree), out=np.zeros(g.n), where=degree > 0)
        Lsym = inv[:, None] * L.toarray() * inv[None, :]
        np.testing.assert_allclose(Lsym @ np.sqrt(degree), 0., atol=1e-14)
        self.assertGreater(np.linalg.norm(Lsym @ np.ones(g.n)), .01)
        # Area shares 3:1 predict 2.5 at the junction, uniform shares predict 3.
        np.testing.assert_allclose(g.upstream("area") @ field, 0, atol=1e-14)
        np.testing.assert_allclose(g.upstream("uniform") @ field, [-.5, 0, 0])
        self.assertEqual(g.upstream("area").shape, (3, g.n))
        self.assertFalse(np.allclose((g.upstream("uniform").T @ g.upstream("uniform")).toarray(),
                                    (rev.upstream("uniform").T @ rev.upstream("uniform")).toarray()))

    def test_aliases_fallback_and_native_spectral_energies(self):
        g = toy_graph()
        ids = np.array([0, 0, 1, 3, 4])
        x = np.arange(len(ids))[:, None]
        y = np.array([-2., -1.9, .3, 1.4, 4.])
        for f, options, ref in [("p_energy", {"p": 1}, "tv"), ("p_energy", {"p": 2}, "quadratic"),
                                ("mixed", {"a": 1}, "tv"), ("mixed", {"a": 0}, "quadratic"),
                                ("fractional", {"s": 1}, "quadratic"), ("fractional", {"s": 2}, "squared")]:
            b, field, info = fit_static(g, x, y, ids, f, options)
            beta, expected, ref_info = fit_static(g, x, y, ids, ref, {})
            self.assertTrue(info["converged"] and ref_info["converged"])
            np.testing.assert_allclose(b, beta)
            np.testing.assert_allclose(field, expected)
            self.assertEqual(info["fallback_nodes"], [5])
            self.assertEqual(field[5], 0)
        _, _, Lstar, _, _ = g.spatial()
        vals, U = np.linalg.eigh(Lstar.toarray())
        for s in (0.5, 1., 1.5, 2.):
            _, field, info = fit_static(g, x, y, ids, "fractional", {"s": s})
            positive = vals > 1e-11
            independent = np.sum((U[:, positive].T @ field)**2 * vals[positive]**s) / g.n
            self.assertAlmostEqual(info["spatial_penalty"], independent, places=9)
        for family in FAMILIES:
            beta, field, info = fit_static(g, x, y, ids, family, {})
            self.assertTrue(info["converged"], info)
            self.assertTrue(np.isfinite(info["objective"]))
            self.assertEqual(field[5], 0)
            if family == "no_graph":
                np.testing.assert_allclose(field, 0, atol=1e-12)

    def test_joint_convex_objective_against_independent_scipy_epigraph(self):
        # A separate solver with explicit residuals, slope/intercept and node offsets.
        g = toy_graph()
        ids = np.array([0, 1, 1, 1, 3, 4])
        X = np.array([-1., .2, 1.2, 2.2, 1.2, -.2])
        y = np.array([-4., .5, 1.3, 2.5, 3., 3.1])
        w = 1 / (np.unique(ids).size * np.bincount(ids)[ids])
        B = g.B.toarray()
        edges = g.spatial("distance")[0]
        weights = edges / edges.sum()
        lam, ridge, tie = .085, .15, .02
        for f in ("tv", "huber", "p_energy"):
            pars = dict(weighting="distance", ridge=ridge, tie=tie, delta=.3, p=1.5)
            pars["lambda"] = lam
            beta, field, info = fit_static(g, X[:, None], y, ids, f, pars, tol=1e-10)
            self.assertTrue(info["converged"], info)
            def objective(z):
                pred = z[0] + z[1] * X + z[2:8][ids]
                base = w @ (pred-y)**2 / 2 + ridge*z[1]**2/2 + tie*(z[2:8] @ z[2:8])/(2*g.n)
                if f == "tv":
                    value = weights @ z[8:]
                else:
                    d = abs(B @ z[2:8])
                    per_edge = np.where(d < .3, d**2/2, .3*(d-.15)) if f == "huber" else d**1.5/1.5
                    value = weights @ per_edge
                return base + lam*value
            constraints = [dict(type="eq", fun=lambda z: np.array([z[2:7].sum(), z[7]]))]
            if f == "tv":
                constraints.append(dict(type="ineq", fun=lambda z: np.r_[z[8:] - B @ z[2:8],
                                                                        z[8:] + B @ z[2:8]]))
            start = np.zeros(8 + (B.shape[0] if f == "tv" else 0))
            ref = minimize(objective, start, method="SLSQP", constraints=constraints,
                           options={"ftol": 1e-12, "maxiter": 1000})
            self.assertTrue(ref.success, ref.message)
            np.testing.assert_allclose(ref.x[:8], np.r_[beta, field], atol=4e-4)
            self.assertAlmostEqual(ref.fun, info["objective"], places=8)

    def test_chain_tie_and_reduction_identities(self):
        edges = pd.DataFrame({"source": [0, 1], "target": [1, 2], "length_km": [1., 1.]})
        graph = GraphOperators(3, edges)
        b, g, info = fit_static(graph, np.empty((2, 0)), np.array([0., 4.]), [0, 2],
                                 "tv", {"lambda": .1}, tol=1e-10)
        self.assertTrue(info["converged"])
        np.testing.assert_allclose(b[0] + g, [.1, 2., 3.9], atol=1e-5)
        self.assertIn("minimum quadratic", info["tie_policy"])
        # Exact variational reduction of a two-reach path across endpoints 0 and 4.
        weights = np.array([.75, 2.])
        for p in (1.25, 1.5, 2.):
            resistance = weights**(-1/(p-1))
            differences = 4. * resistance / resistance.sum()
            exact = resistance.sum()**(1-p) * 4.**p
            self.assertAlmostEqual(weights @ differences**p, exact)
        self.assertAlmostEqual(weights @ np.array([4., 0.]), 4.*weights.min())
        R, I = [0, 2], [1]
        def schur(Q):
            return Q[np.ix_(R, R)] - Q[np.ix_(R, I)] @ np.linalg.solve(Q[np.ix_(I,I)], Q[np.ix_(I, R)])
        L = graph.B.T.toarray() @ np.diag(weights) @ graph.B.toarray()
        endpoints = np.array([-1., 3.])
        for Q in [L, L.T @ L]:
            interior = -np.linalg.solve(Q[np.ix_(I, I)], Q[np.ix_(I, R)] @ endpoints)
            full = np.array([endpoints[0], interior[0], endpoints[1]])
            self.assertAlmostEqual(full @ Q @ full, endpoints @ schur(Q) @ endpoints)
        self.assertFalse(np.allclose(schur(L @ L), schur(L) @ schur(L)))


if __name__ == "__main__":
    unittest.main()
