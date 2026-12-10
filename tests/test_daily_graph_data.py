import numpy as np
import pandas as pd
import pytest

from daily_graph_data import daily_model_rows


def test_daily_rows_match_hours_stations_and_original_indices():
    # 17:00 in Denver in January starts the following UTC day.
    local = pd.date_range("2026-01-10 15:00", periods=6, freq="h", tz="America/Denver")
    frame = pd.DataFrame({
        "node": [1] * 6 + [2] * 6, "time": list(local) * 2,
        "y": [np.nan, 2, 12, 14, 16, np.inf, np.nan, 52, 62, 64, 66, 68],
        "x": [0, 1, 3, 5, 7, 9, 0, 1, 3, 5, 7, 9], "hour_sin_1": 0.5,
        "interaction_hsin1_ysin": 1., "doy_sin_1": 0.1,
    }, index=np.arange(30, 42))
    frame.loc[34, "hour_sin_1"] = np.nan  # hourly eligibility even for removed terms
    grid = {"configured": ["x", "hour_sin_1", "doy_sin_1", "interaction_hsin1_ysin"],
            "alternative": ["doy_sin_1", "x"]}
    result, candidates = daily_model_rows(frame.sample(frac=1., random_state=7), "y", grid, 2)
    assert candidates == {"configured": ["x", "doy_sin_1"]}
    assert result.index.tolist() == [32, 38]
    assert result["date"].eq(pd.Timestamp("2026-01-11", tz="UTC")).all()
    assert result["node"].tolist() == [1, 2]
    assert result["n_hours"].tolist() == [2, 4]
    np.testing.assert_allclose(result["y"], [13, 65])
    np.testing.assert_allclose(result["x"], [4, 6])


def test_duplicate_node_hours_fail_before_averaging():
    frame = pd.DataFrame({"node": [1, 1], "time": ["2026-01-01T01:00Z"] * 2, "y": [1., 3.]})
    with pytest.raises(ValueError, match="Duplicate node-hour"):
        daily_model_rows(frame, "y", {"intercept": []}, 2)
