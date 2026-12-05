"""Causal temperature covariates for dissolved oxygen and pH."""

from build_dosat_features import do_saturation


def temperature_features(observations, include_saturation=False):
    """One row per node-hour. Temperature departures use only (t−24 h, t]."""
    columns = ["node", "time", "Water temperature"]
    if include_saturation:
        columns.append("elevation_m")
    frame = observations[columns].dropna(subset=["Water temperature"]).sort_values(["node", "time"])
    if frame.duplicated(["node", "time"]).any():
        raise ValueError("Temperature observations must be unique within node and hour")
    history = frame.set_index("time").groupby("node")["Water temperature"]
    trailing = history.rolling("24h", min_periods=12, closed="right").mean()
    frame = frame.set_index(["node", "time"])
    result = (frame["Water temperature"] - trailing).to_frame("wt_diel_trailing")
    if include_saturation:
        result["do_sat"] = do_saturation(frame["Water temperature"], frame["elevation_m"])
    return result
