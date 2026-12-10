"""Construct daily graph-benchmark observations from the project's hourly rows."""
import numpy as np
import pandas as pd


def daily_model_rows(hourly, target, candidates, min_hours, node_col="node"):
    """Average the target and predictors over the same complete hours per node and UTC day.

    The hourly complete-case filter covers every original feature candidate. Daily
    predictors omit hour-of-day harmonics and their seasonal interactions. The
    (node, date) pair identifies a day across fits. The row index points to its first
    contributing hourly row in the source table.
    """
    if not 1 <= min_hours <= 24:
        raise ValueError("Daily minimum hours must be between 1 and 24")
    if not hourly.index.is_unique:
        raise ValueError("Expected distinct source row indices")
    hourly_features = sorted({col for cols in candidates.values() for col in cols})
    columns = [node_col, "time", target, *hourly_features]
    hourly = hourly[columns].replace([np.inf, -np.inf], np.nan).dropna()
    timestamps = pd.to_datetime(hourly["time"], utc=True, errors="raise")
    if timestamps.isna().any() or not timestamps.eq(timestamps.dt.floor("h")).all():
        raise ValueError("Expected complete UTC-hour timestamps")
    frame = hourly.assign(time=timestamps, date=timestamps.dt.normalize(), row_index=hourly.index)
    if frame.duplicated([node_col, "time"]).any():
        raise ValueError("Duplicate node-hour in the hourly model inputs")
    groups = frame.sort_values([node_col, "time"]).groupby([node_col, "date"], sort=False)
    daily_candidates = {}
    seen = set()
    for name, cols in candidates.items():
        retained = [c for c in cols if not c.startswith(("hour_", "interaction_hsin", "interaction_hcos"))]
        key = frozenset(retained)
        if key not in seen:
            daily_candidates[name] = retained
            seen.add(key)
    daily_features = sorted(set().union(*seen))
    daily = groups[[target, *daily_features]].mean()
    daily["n_hours"] = groups.size()
    daily["row_index"] = groups["row_index"].first()
    daily = daily.loc[daily["n_hours"] >= min_hours].reset_index().set_index("row_index")
    return daily, daily_candidates
