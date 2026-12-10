import numpy as np
import pandas as pd
import pytest

from daily_water_quality_metrics import daily_scores, hourly_to_daily


def test_scores_use_equal_node_weights_and_original_kge():
    daily = pd.DataFrame({
        "node": [1, 2, 2, 2], "date": pd.date_range("2026-01-01", periods=4, tz="UTC"),
        "y_true": [1., 3., 3., 3.], "y_pred": [2., 6., 6., 6.],
    })
    pooled, by_node = daily_scores(daily)
    # Effective distribution is 50% at 1 and 50% at 3. Prediction is twice observation.
    assert pooled["nse"] == pytest.approx(-4)
    assert pooled["r2"] == pooled["nse"]
    assert pooled["rmse"] == pytest.approx(np.sqrt(5))
    assert pooled["r"] == pytest.approx(1)
    assert pooled["alpha"] == pooled["beta"] == pytest.approx(2)
    assert pooled["kge_2009"] == pytest.approx(1 - np.sqrt(2))
    assert by_node.days.tolist() == [1, 3]
    assert by_node.kge_2009.isna().all() and by_node.r2.isna().all()
    assert by_node.rmse.tolist() == [1, 3]

    perfect, _ = daily_scores(daily.assign(y_pred=daily.y_true))
    assert perfect["r2"] == perfect["nse"] == perfect["kge_2009"] == pytest.approx(1)
    assert perfect["rmse"] == 0


def test_undefined_kge_with_zero_mean_and_finite_rmse():
    daily = pd.DataFrame({"node": [1, 1], "date": ["a", "b"],
                          "y_true": [-1., 1.], "y_pred": [-1., 1.]})
    pooled, _ = daily_scores(daily)
    assert pooled["r2"] == 1 and pooled["rmse"] == 0 and pooled["r"] == pytest.approx(1)
    assert np.isnan(pooled["beta"]) and np.isnan(pooled["kge_2009"])
    with pytest.raises(ValueError, match="finite prediction"):
        daily_scores(daily.assign(y_pred=[1., np.nan]))


def test_aggregation_uses_unique_paired_hours_and_utc_days():
    # A gap in the second day's record does not count as a measured hour.
    observations = pd.DataFrame({
        "node": [4, 4, 4, 4], "pH": [7., 6., 9., 8.],
        "time": pd.to_datetime(["2026-01-01 16:00", "2026-01-01 17:00",
                                "2026-01-01 19:00", "2026-01-02 17:00"]).tz_localize("America/Denver"),
    }, index=[80, 2, 1, 5])
    pred = pd.DataFrame({"target": "pH", "model": "Graph-Laplacian", "node": 4, "fold": 1,
                         "row_index": [5, 80, 1, 2], "y_true": [8., 7., 9., 6.],
                         "y_pred": [8., 7., 8., 4.]})
    result = hourly_to_daily(pred, observations, "pH", min_hours=2)
    assert result.to_dict("records") == [dict(
        node=4, date=pd.Timestamp("2026-01-02", tz="UTC"), fold=1, n_hours=2, y_true=7.5, y_pred=6.0
    )]
    with pytest.raises(ValueError, match="observed values"):
        hourly_to_daily(pred.assign(y_true=1), observations, "pH", 2)
    with pytest.raises(ValueError, match="Duplicate station-hour"):
        hourly_to_daily(pred, observations.assign(time=observations.time.iloc[0]), "pH", 2)
    with pytest.raises(ValueError, match="1 to 24"):
        hourly_to_daily(pred, observations, "pH", 25)
