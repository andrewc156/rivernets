import numpy as np
import pandas as pd

from turbidity_events import peak_threshold, runoff_drops


def test_runoff_hinges_ignore_rises_and_interact_with_annual_cycle():
    features = pd.DataFrame({
        "sc_anom": [0.3, -0.4], "sc_d6": [-0.2, 0.1],
        "doy_sin_1": [1.0, -1.0], "doy_cos_1": [0.0, 0.0],
    }, index=[4, 19])
    drops = runoff_drops(features, seasonal=True)
    assert drops.index.equals(features.index)
    np.testing.assert_allclose(drops.sc_drop_7d, [0.0, 0.4])
    np.testing.assert_allclose(drops.sc_drop_6h, [0.2, 0.0])
    np.testing.assert_allclose(drops.sc_drop_7d_x_doy_sin_1, [0.0, -0.4])


def test_peak_threshold_weights_short_and_long_stations_equally():
    low_site = np.arange(100)
    high_site = np.array([200, 300])
    observations = np.concatenate([low_site, high_site])
    weights = np.repeat([1/100, 1/2], [100, 2])
    assert peak_threshold(observations, weights) == 300
