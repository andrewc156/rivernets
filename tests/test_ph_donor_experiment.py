import numpy as np
import pandas as pd

from ph_donor_experiment import donor_feature, inner_donor_features, past_standardized_readings


def test_held_out_node_is_absent_from_all_donor_features_in_its_inner_fold():
    hours = pd.date_range("2025-01-01", periods=36, freq="h", tz="UTC")
    data = pd.DataFrame({
        "node": np.repeat([10, 20, 30], len(hours)),
        "time": np.tile(hours, 3),
        "pH": np.concatenate([np.sin(np.arange(36) / k) for k in [3, 4, 5]]),
    })
    order = {10: [10, 20, 30], 20: [20, 10, 30], 30: [30, 10, 20]}
    original = inner_donor_features(data, "pH", order, 1)
    changed = data.copy()
    changed.loc[(data.node == 20) & (data.time == hours[28]), "pH"] = 100.
    new = inner_donor_features(changed, "pH", order, 1)
    np.testing.assert_array_equal(original[20], new[20])
    # A fold in which node 20 is actually a donor detects the perturbation.
    affected = (data.node == 30) & (data.time == hours[28])
    assert (original[10][affected] != new[10][affected]).all()
    # Future donor readings cannot affect a previous hour's standardization.
    for node in original:
        earlier = data.time < hours[28]
        np.testing.assert_array_equal(original[node][earlier], new[node][earlier])


def test_three_nearest_available_donors_and_no_reading_fallback():
    hours = pd.date_range("2025-01-01", periods=26, freq="h", tz="UTC")
    df = pd.DataFrame({"node": 1, "time": hours, "pH": np.arange(26.)})
    anomalies = past_standardized_readings(df, "pH")
    assert anomalies.iloc[:24].isna().all().all()
    np.testing.assert_allclose(anomalies.iloc[24, 0], (24 - 11.5) / np.std(np.arange(24.), ddof=1))

    panel = pd.DataFrame({1: [99., 9.], 2: [1., np.nan], 3: [2., np.nan],
                          4: [np.nan, np.nan], 5: [3., np.nan], 6: [40., np.nan]}, index=hours[-2:])
    rows = pd.DataFrame({"node": [1, 1], "time": hours[-2:]})
    values, counts = donor_feature(panel, rows, {1: [1, 2, 3, 4, 5, 6]}, 3)
    np.testing.assert_array_equal(values, [2., 0.])
    np.testing.assert_array_equal(counts, [3, 0])
