"""Daily aggregation of held-out hourly predictions and station-weighted hydrologic scores."""
import numpy as np
import pandas as pd


def hourly_to_daily(predictions, observations, target, min_hours):
    """Average paired values at each node on UTC days with sufficient observed hours.

    The archived predictions identify source times by the original benchmark row index.
    Check station and observed target before assigning a date from that index.
    """
    if not 1 <= min_hours <= 24 or int(min_hours) != min_hours:
        raise ValueError("min_hours must be an integer from 1 to 24")
    if set(predictions["target"]) != {target} or set(predictions["model"]) != {"Graph-Laplacian"}:
        raise ValueError(f"Expected one set of Graph-Laplacian holdouts for {target}")
    rows = predictions[["node", "fold", "row_index", "y_true", "y_pred"]].reset_index(drop=True).copy()
    if rows.isna().any().any() or not np.isfinite(rows[["y_true", "y_pred"]]).all().all():
        raise ValueError("Held-out hourly rows must have valid identifiers and finite pairs")
    if (rows.groupby("node").fold.nunique().ne(1).any()
            or rows.groupby("fold").node.nunique().ne(1).any()):
        raise ValueError("Expected one held-out station per fold")
    if (not observations.index.is_unique or rows.row_index.duplicated().any()
            or not rows.row_index.isin(observations.index).all()):
        raise ValueError("Missing or duplicate hourly observation indices")
    source = observations.loc[rows.row_index, ["node", "time", target]].reset_index(drop=True)
    if (not np.array_equal(rows.node, source.node)
            or not np.array_equal(rows.y_true, source[target])):
        raise ValueError("Hourly holdouts differ from source stations or observed values")
    times = pd.to_datetime(source["time"], utc=True)
    if times.isna().any() or not times.eq(times.dt.floor("h")).all():
        raise ValueError("Hourly records must lie on the UTC hour")
    rows["time"] = times
    if rows.duplicated(["node", "time"]).any():
        raise ValueError("Duplicate station-hour in held-out predictions")

    grouped = rows.groupby(["node", rows.time.dt.normalize().rename("date")])
    daily = grouped.agg(fold=("fold", "first"), n_hours=("time", "size"),
                        y_true=("y_true", "mean"), y_pred=("y_pred", "mean"))
    return daily.loc[daily.n_hours >= min_hours].reset_index()


def _metrics(rows, weights):
    observed = rows["y_true"].to_numpy(dtype=float)
    predicted = rows["y_pred"].to_numpy(dtype=float)
    mean_obs = np.average(observed, weights=weights)
    mean_pred = np.average(predicted, weights=weights)
    obs_dev, pred_dev = observed - mean_obs, predicted - mean_pred
    # Explicit constant detection avoids roundoff manufacturing a tiny variance.
    obs_var = np.average(obs_dev**2, weights=weights) if np.ptp(observed) else 0.0
    pred_var = np.average(pred_dev**2, weights=weights) if np.ptp(predicted) else 0.0
    mse = np.average((predicted - observed)**2, weights=weights)
    nse = 1 - mse / obs_var if obs_var > 0 else np.nan
    r = np.nan
    if obs_var > 0 and pred_var > 0:
        covariance = np.average(obs_dev * pred_dev, weights=weights)
        r = np.clip(covariance / np.sqrt(obs_var * pred_var), -1.0, 1.0)
    alpha = np.sqrt(pred_var / obs_var) if obs_var > 0 else np.nan
    beta = mean_pred / mean_obs if mean_obs != 0 else np.nan
    kge = 1 - np.linalg.norm([r - 1, alpha - 1, beta - 1])
    return dict(days=len(rows), r2=nse, nse=nse, kge_2009=kge, rmse=np.sqrt(mse),
                r=r, alpha=alpha, beta=beta)


def daily_scores(daily):
    """Return pooled and station-level scores for one target, basin, and fitted model.

    Every station has equal total weight in the pool; days within a station have
    equal weight. R² and NSE both use the weighted observed mean. Original KGE
    uses correlation, the standard-deviation ratio, and the mean ratio.
    """
    if daily.empty:
        raise ValueError("No station-days meet the coverage requirement")
    if (daily[["node", "date"]].isna().any().any() or daily.duplicated(["node", "date"]).any()
            or not np.isfinite(daily[["y_true", "y_pred"]]).all().all()):
        raise ValueError("Expected one finite prediction/observation pair per station-day")
    stations = daily.groupby("node")
    weights = 1.0 / stations["y_true"].transform("size").to_numpy()
    pooled = dict(nodes=stations.ngroups, **_metrics(daily, weights))
    by_node = pd.DataFrame([dict(node=node, **_metrics(group, None)) for node, group in stations])
    return pooled, by_node
