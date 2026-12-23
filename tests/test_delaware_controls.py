"""Fast checks for the local controls before launching a full forest benchmark."""

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from delaware import controls
from delaware.study import Case, Design


@pytest.fixture
def design():
    rng = np.random.default_rng(2026)
    node = np.repeat(np.arange(8), [3, 5, 7, 11, 13, 17, 19, 23])
    x = rng.normal(size=(len(node), 2))
    y = 12 + x @ [1., -3.] + node
    x[::7, 1] = np.nan
    rows = pd.DataFrame({"partition": np.where(node == 7, "test", "train")})
    return Design(rows, node, node % 3, x, y, {"example": [0, 1]})


def test_fold_cache_retains_sums_of_node_errors(monkeypatch, tmp_path, design):
    monkeypatch.setattr(controls, "design", lambda _: design)
    job = (Case("example"), "ols", "example", 0, 0, tmp_path)
    result = controls.score_fold(job)
    train, valid = next(design.splits())
    pred = controls.predict(design, train, valid, "ols", "example", 0)
    error = pd.Series((pred - design.y[valid])**2).groupby(design.node[valid]).mean()
    assert result["nodes"] == len(error) == 3
    assert result["loss"] == pytest.approx(error.sum())
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert not list(tmp_path.glob("*.tmp"))
    monkeypatch.setattr(controls, "design", lambda _: pytest.fail("Refitting a cached fold"))
    assert controls.score_fold(job) == result


@pytest.mark.parametrize("model", list(controls.GRIDS))
def test_predictions_do_not_depend_on_test_labels(design, model, monkeypatch):
    if model == "forest":
        monkeypatch.setitem(controls.GRIDS, model, [{"n_estimators": 8, "max_depth": 4}])
    elif model == "boosting":
        monkeypatch.setitem(controls.GRIDS, model, [{"max_iter": 5}])
    train = design.train
    with threadpool_limits(limits=1):
        before = controls.predict(design, train, ~train, model, "example", 0)
        design.y[~train] += 1e5
        after = controls.predict(design, train, ~train, model, "example", 0)
    assert np.isfinite(before).all()
    np.testing.assert_array_equal(before, after)


def test_selection_weights_reaches_instead_of_averaging_fold_scores():
    rows = [dict(features=f, setting=0, nodes=n, loss=mse*n)
            for f, errors in [("one", [0., 5.]), ("two", [3., 3.])]
            for n, mse in zip([1, 9], errors)]
    feature, index, rmse = controls.best(rows)
    assert (feature, index) == ("two", 0)
    assert rmse == pytest.approx(np.sqrt(3))


def test_near_tie_replays_from_full_precision_fold_scores(tmp_path):
    scores = [dict(features=k, setting=2, loss=v, nodes=1)
              for k, v in [("first", 20.660369116156772), ("second", 20.660369116156765)]]
    path = tmp_path / "control_search.csv.gz"
    controls.save_search(scores, path)
    stored = pd.read_csv(path, float_precision="round_trip")
    assert controls.best(stored)[0] == controls.best(scores)[0] == "second"
