import numpy as np
import pandas as pd

from build_dosat_features import do_saturation
from trailing_temperature_features import temperature_features


def test_temperature_history_is_station_local_and_uses_only_available_hours():
    t = pd.date_range("2020-01-01", periods=31, freq="h")
    frame = pd.DataFrame({
        "node": np.repeat([1, 2], len(t)),
        "time": list(t) * 2,
        "Water temperature": np.tile(np.arange(len(t), dtype=float), 2),
        "elevation_m": np.repeat([100., 2000.], len(t)),
    })
    # Alter the other station and a future hour at the station of interest.
    frame.loc[frame["node"] == 2, "Water temperature"] = 15.
    frame.loc[(frame["node"] == 1) & (frame["time"] == t[25]), "Water temperature"] = 40.
    actual = temperature_features(frame.sample(frac=1., random_state=21), include_saturation=True)
    assert np.isnan(actual.loc[(1, t[10]), "wt_diel_trailing"])
    assert actual.loc[(1, t[11]), "wt_diel_trailing"] == 5.5
    assert actual.loc[(1, t[24]), "wt_diel_trailing"] == 11.5
    assert actual.loc[(2, t[24]), "wt_diel_trailing"] == 0
    assert np.isclose(actual.loc[(2, t[24]), "do_sat"], do_saturation(15., 2000.))

    # Observation-count windows would incorrectly bridge this three-day gap.
    after_gap = frame.iloc[[0]].assign(time=t[-1] + pd.Timedelta(days=3))
    with_gap = temperature_features(pd.concat([frame, after_gap]))
    assert np.isnan(with_gap.loc[(1, after_gap["time"].iloc[0]), "wt_diel_trailing"])
