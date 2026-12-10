import networkx as nx
import numpy as np
import pandas as pd
import pytest

from hourly_smoothness.data import design_matrix, load_data, target_rows


def test_node_groups_observed_hour_mask_and_unmonitored_site_features(tmp_path):
    graph = nx.DiGraph()
    graph.add_node(9, longitude=-108., latitude=40., usgs_clusters=[{"member_stations": ["station-a", "station-b"]}])
    graph.add_node(4, longitude=-109., latitude=39., usgs_clusters=[])
    graph.add_edge(9, 4, original_path=[9, 5, 4], original_edge_count=2, length_m=2000., weight=2000.)
    gp, sp, dp = [tmp_path / name for name in ("graph.pkl", "attributes.pkl", "obs.pkl")]
    pd.to_pickle(graph, gp)
    pd.DataFrame({"node":[4,9], "upa_km2":[12.,8.], "elevation_m":[10.,20.],
                  "log_upa":[2.,1.], "log_width":[1.,0.]}).to_pickle(sp)
    # Clock goes back in Denver. UTC node-hour identities remain distinct.
    times = pd.date_range("2025-11-02 07:00", periods=4, freq="h", tz="UTC").tz_convert("America/Denver")
    hourly = pd.DataFrame({"node": 9, "time": times, "pH":[6.,np.nan,8.,7.]})
    hourly.to_pickle(dp)
    data = load_data(dp, gp, sp)
    assert data.nodes.node.tolist() == [4,9] and data.nodes.at[1,"stations"] == ("station-a","station-b")
    test = target_rows(data, "pH", "2025-11-02T07:00Z", "2025-11-02T10:00Z")
    assert test.y.tolist() == [6.,8.] and test.position.tolist() == [1,1]
    X = design_matrix(data, [0,1], test.time)
    expected = np.sin(2*np.pi*np.array([7,9])/24.)
    np.testing.assert_allclose(X[:,0], expected)
    data.observations["pH"] += 100000
    np.testing.assert_array_equal(X, design_matrix(data, [0,1], test.time))
    with pytest.raises(ValueError, match="Unavailable unmonitored-site predictors"):
        design_matrix(data, [0,1], test.time, features=["pH"])
    pd.concat([hourly,hourly.iloc[:1]]).to_pickle(dp)
    with pytest.raises(ValueError, match="one row per recorded"):
        load_data(dp, gp, sp)


def test_changing_outer_and_inner_labels_cannot_change_the_fitted_fold(monkeypatch):
    from types import SimpleNamespace

    from hourly_smoothness import experiment
    from hourly_smoothness.penalties import GraphOperators
    from hourly_smoothness.spacetime import Axis

    # Node 12 is the outer holdout. Node 11 is the inner validation holdout.
    node_ids = np.array([10, 11, 12, 13])
    positions = np.repeat(np.arange(4), 4)
    hours = np.tile(np.arange(4), 4)
    rows = pd.DataFrame(dict(node=node_ids[positions], position=positions,
                             y=positions + .3 * hours + np.cos(positions + hours)))
    X = np.column_stack([hours, positions]).astype(float)
    edges = pd.DataFrame(dict(source=[0, 1, 2], target=[1, 2, 3], length_km=[1., 1., 1.]))
    graph = GraphOperators(4, edges)
    monkeypatch.setattr(experiment, "target_data", lambda _: (rows, X, hours, Axis(0, 4, 2)))
    monkeypatch.setattr(experiment, "_STATE", dict(
        graph=graph, data=SimpleNamespace(edges=edges),
        cfg={"solver": {"tol": 1e-7, "max_iter": 200}},
        distances=np.abs(np.arange(4)[:, None] - np.arange(4)[None, :])))
    params = {"ridge": .03, "lambda": .2, "temporal": 1., "tie": .001}
    holdout = np.isin(rows.node, [12, 11])

    def fit_and_predict(model):
        fold = experiment.TrainingFold("pH", [12, 11], model)
        assert fold.fit(params)["converged"]
        predictions = fold.predict(X[holdout], positions[holdout], hours[holdout])[0]
        return np.r_[fold.xm, fold.xs, fold.ym, fold.ys, fold.beta, fold.g.ravel(), predictions]

    models = ["quadratic", "spacetime_quadratic", "network_idw"]
    before = {model: fit_and_predict(model) for model in models}
    rows.loc[holdout, "y"] = np.linspace(-1e6, 1e6, holdout.sum())
    for model in models:
        np.testing.assert_allclose(fit_and_predict(model), before[model], atol=1e-10, rtol=0)


def test_sparse_idw_uses_zero_observations_and_actual_utc_hours(monkeypatch):
    from types import SimpleNamespace

    from scipy import sparse

    from hourly_smoothness import experiment
    from hourly_smoothness.penalties import GraphOperators
    from hourly_smoothness.spacetime import Axis

    # Donors 10 and 11 reach held-out node 12 at distances 1 and 3 km.
    # The disconnected endpoint at position 3 never has a usable donor.
    edges = pd.DataFrame(dict(source=[0, 1], target=[2, 2], length_km=[1., 3.]))
    graph = GraphOperators(4, edges)
    distances = np.array([[0, 4, 1, np.inf], [4, 0, 3, np.inf],
                          [1, 3, 0, np.inf], [np.inf, np.inf, np.inf, 0]])
    start = 480_000
    rows = pd.DataFrame(dict(node=[10, 10, 11, 11, 12, 12], position=[0, 0, 1, 1, 2, 2],
                             y=[0., 0., 12., 20., 900., 901.]))
    hours = start + np.array([0, 1, 0, 2, 0, 3])
    X = np.ones((len(rows), 1))
    monkeypatch.setattr(experiment, "target_data", lambda _: (rows, X, hours, Axis(start, 4, 1)))
    monkeypatch.setattr(experiment, "_STATE", dict(graph=graph, data=SimpleNamespace(edges=edges),
                        distances=distances, cfg={"solver": {"tol": 1e-7, "max_iter": 200}}))
    fold = experiment.TrainingFold("Turbidity", [12], "network_idw")
    assert fold.fit({"ridge": .01})["converged"]
    assert sparse.isspmatrix_csr(fold.donor_values) and sparse.isspmatrix_csr(fold.donor_mask)
    assert fold.donor_mask.nnz == 4 and fold.donor_mask[1, 0] and not fold.donor_mask[2, 0]

    positions = [2, 2, 2, 2, 3, 2, 2, 2]
    query_hours = start + np.array([2, 0, 1, 3, 0, 0, -1, 4])
    pred, field, fallback = fold.predict(np.ones((len(query_hours), 1)), positions, query_hours)
    # At hour 0, (0/1 + 12/3) / (1/1 + 1/3) = 3. The fallback
    # for an empty or unreachable hour is the fitted station-balanced mean, 8.
    np.testing.assert_allclose(pred, [20, 3, 0, 8, 8, 3, 8, 8], atol=1e-8)
    np.testing.assert_array_equal(fallback, [False, False, False, True, True, False, True, True])
    np.testing.assert_allclose(field[fallback], 0., atol=1e-12)
