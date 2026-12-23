"""Independent numeric checks for the Delaware implementation of the poster."""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_matrix

from delaware.evaluate import contrast, metrics, score
from delaware.model import (
    Moments, Network, Scaling, Setting, fit_predict, grid_scores, node_weights, train_data,
)


def toy_network():
    matrix = np.array([[2., -2., 0., 0.], [-2., 3., -1., 0.],
                       [0., -1., 1., 0.], [0., 0., 0., 0.]])
    return Network({"river": csc_matrix(matrix)}, np.array([0, 0, 0, 1]))


def test_graph_matches_full_intercept_and_sum_zero_gauge():
    net = toy_network()
    node = np.array([0, 0, 2, 2, 2, 2])
    x = np.array([[3, 1], [2, 1], [5, 2], [6, 4], [7, 3], [9, 8]], dtype=float)
    y = np.array([6, 1, 17, 20, 19, 21], dtype=float)
    fit = train_data(x, y, node, net)
    z = fit[0].transform(x)
    valid_x = np.array([[1, 0], [3, 1], [5, 2], [4, 1]], float)
    z_test = fit[0].transform(valid_x)
    for lam in (0.0001, 0.1, 10.0):
        setting = Setting("all", "river", lam, 0.3)
        pred, offsets = fit_predict(fit, net, setting, [0, 1], valid_x, np.arange(4))
        # Independently construct the poster's constrained least squares with
        # a free intercept and sum of offsets zero on the connected network.
        design = np.column_stack((np.ones(len(y)), z, np.eye(3)[node]))
        w = np.diag([0.5, 0.5, 0.25, 0.25, 0.25, 0.25])
        penalty = np.diag([0, 0.3, 0.3, 0, 0, 0])
        penalty[3:, 3:] = lam * net.matrices["river"][:3, :3].toarray()
        c = np.array([[0., 0., 0., 1., 1., 1.]])
        system = np.block([[design.T @ w @ design + penalty, c.T], [c, np.zeros((1, 1))]])
        beta = np.linalg.solve(system, np.r_[design.T @ w @ y, 0.])
        expected = np.column_stack((np.ones(3), z_test[:3], np.eye(3))) @ beta[:-1]
        np.testing.assert_allclose(pred[:3], expected, atol=1e-9)
        assert offsets[1] == pytest.approx((2 * offsets[0] + offsets[2]) / 3)
        assert offsets[3] == 0
        assert pred[3] == pytest.approx(fit[1] + z_test[3] @ beta[1:3])


def test_cv_moment_formula_equals_direct_predictions_with_missing_values():
    net = toy_network()
    x = np.array([[1., np.nan, 0.], [2., 5., 1.], [3., 4., 1.]])
    y = np.array([3., 5., 8.])
    fitted = train_data(x, y, np.array([0, 0, 2]), net)
    scaling, center, train = fitted
    xv = np.array([[4., 7., 1.], [1., 5., 1.], [3., np.nan, 0.]])
    yv, nv = np.array([8., 6., 2.]), np.array([1, 1, 3])
    val = Moments.build(scaling.transform(xv), yv - center, nv, 4)
    features = {"one": [0], "pair": [2, 0], "all": [0, 1, 2]}
    grid = dict(grid_scores(train, val, net, features, lambdas=(0.001, 1.), ridges=(0.1, 0.3)))
    assert len(grid) == 18
    for setting, loss in grid.items():
        p, _ = fit_predict(fitted, net, setting, features[setting.features], xv, nv)
        assert node_weights(nv) @ (p - yv)**2 == pytest.approx(loss)
    assert scaling.mean[1] == pytest.approx((5 / 2 + 4) / 1.5)
    np.testing.assert_allclose(Scaling.fit(np.full((3, 1), np.nan), np.ones(3)).mean, 0)


def test_scores_use_correct_weights_and_reject_nonpaired_values():
    d = pd.DataFrame(dict(node=["a", "a", "a", "b"], observed=[1., 2., 3., 5.],
                          a=[1., 2., 3., 4.], b=[1., 2., 3., 5.]))
    actual = score(d, "a")
    assert actual["rmse"] == pytest.approx(0.5)
    assert actual["reach_rmse"] == pytest.approx(np.sqrt(0.5))
    assert actual["bias"] == pytest.approx(-0.25)
    assert actual["reach_r2"] == pytest.approx(1 - 0.5 / (1/3 + 1.5**2))
    assert score(d, "b")["kge"] == pytest.approx(1)
    assert np.isnan(metrics([3], [1])["kge"])
    with pytest.raises(ValueError):
        metrics([1., 2.], [1., np.nan])
    change = contrast(d, "b", "a", draws=100)
    assert change["wins"] == 1 and change["ties"] == 1
    assert change["rmse_change"] == pytest.approx(-0.5)


def test_equal_day_fit_matches_full_system_with_unequal_record_lengths():
    x = np.array([[1.], [2.], [2.], [3.], [7.]])
    y = np.array([5., 7., 6., 8., 22.])
    nodes = np.array([0, 0, 0, 0, 2])
    net = toy_network()
    setting = Setting("all", "river", 0.3, 1.)
    fit = train_data(x, y, nodes, net, by_day=True)
    scale, center, tm = fit
    assert center == pytest.approx(y.mean())
    np.testing.assert_allclose(tm.mass, [1.6, 0, 0.4, 0])
    design = np.column_stack([scale.transform(x), np.eye(3)[nodes]])
    penalty = np.diag([1., 0., 0., 0.])
    penalty[1:, 1:] = 0.3 * net.matrices["river"][:3, :3].toarray()
    expected = np.linalg.solve(0.4 * design.T @ design + penalty, 0.4 * design.T @ y)
    test_x = np.array([[5.], [6.], [2.]])
    test_node = np.array([1, 1, 3])
    test_y = np.array([9., 10., 6.])
    p, _ = fit_predict(fit, net, setting, [0], test_x, test_node)
    np.testing.assert_allclose(p[:2], scale.transform(test_x[:2])[:, 0] * expected[0] + expected[2])
    vm = Moments.build(scale.transform(test_x), test_y - center, test_node, 4, np.ones(3))
    grid = dict(grid_scores(tm, vm, net, {"all": [0]}, lambdas=[0.3], ridges=[1.]))
    assert grid[setting] == pytest.approx(((p-test_y)**2).sum())
