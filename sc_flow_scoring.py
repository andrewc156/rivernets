"""Score fixed conductance corrections using saved leave-one-node-out predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_sc_experiment import DOLORES


def check_configs(arms):
    """Require compatible Upper Basin holdouts and the intended role for each fit."""
    reference = None
    flow_reference = None
    for directory, discharge, varying, change in arms:
        with (Path(directory) / "benchmark_config.json").open() as file:
            config = json.load(file)
        graph = config["graph_laplacian"]
        role = (graph.pop("discharge"), graph.pop("varying"), graph.pop("discharge_change_24h", "off"))
        if (config["basin"] != "upper" or config["models"] != ["Graph-Laplacian"] or graph["split"] != "loo"
                or role != (discharge, varying, change)):
            raise ValueError(f"Unexpected basin, split or model role in {directory}: {role}")
        centering = graph.pop("discharge_reference", "full_record")
        if discharge != "off":
            if graph["time_split"] != "off" and centering != "pre_cutoff":
                raise ValueError(f"Time-split discharge reference must be pre_cutoff in {directory}")
            if flow_reference is not None and centering != flow_reference:
                raise ValueError(f"Discharge centering differs in {directory}")
            flow_reference = centering
        if reference is not None and config != reference:
            raise ValueError(f"Baseline settings, time split or tuning grid differ in {directory}")
        reference = config


def load_predictions(directory):
    """Return graph predictions keyed by the original node and observation row."""
    path = Path(directory) / "specific_conductance_predictions.pkl"
    frame = pd.read_pickle(path)
    frame = frame.loc[
        frame["target"].eq("Specific conductance") & frame["model"].eq("Graph-Laplacian"),
        ["node", "row_index", "fold", "y_true", "y_pred"],
    ]
    if frame.empty or frame.isna().any().any() or not np.isfinite(frame[["y_true", "y_pred"]]).all().all():
        raise ValueError(f"Missing or invalid graph predictions in {path}")
    if not (frame.groupby("fold").node.nunique().eq(1).all()
            and frame.groupby("node").fold.nunique().eq(1).all()):
        raise ValueError(f"Expected one held-out node per fold in {path}")
    frame = frame.set_index(["node", "row_index"]).sort_index()
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate node/row_index predictions in {path}")
    return frame


def matched_pair(reference, control_dir, treatment_dir):
    """Verify matched arms and membership in the enclosing experiment's rows."""
    control, treatment = map(load_predictions, (control_dir, treatment_dir))
    if not control[["fold", "y_true"]].equals(treatment[["fold", "y_true"]]):
        raise ValueError(f"Holdouts or observations differ between {control_dir} and {treatment_dir}")
    # Covers a subset of nodes, so fold numbers can differ from the enclosing run.
    if (not control.index.isin(reference.index).all()
            or not control.y_true.equals(reference.loc[control.index, "y_true"])):
        raise ValueError(f"{control_dir} does not match the enclosing run's observations")
    return control, treatment


def score_prediction(rows, name):
    """Pool node moments with equal node weights for every reported metric."""
    y, pred = rows.y_true, rows[name]
    error = pred - y
    by_node = pd.DataFrame({
        "obs": y, "pred": pred, "mse": error**2, "bias": error,
    }).groupby(level="node")
    station = by_node.mean()
    station["rows"] = by_node.size()
    station["rmse_uS_cm"] = np.sqrt(station.mse)
    # Center explicitly to handle constant station observations and predictions.
    obs_within = y - y.groupby(level="node").transform("mean")
    err_within = error - error.groupby(level="node").transform("mean")
    obs_dev, pred_dev = y - station.obs.mean(), pred - station.pred.mean()

    def equal_node_mean(values):
        return values.groupby(level="node").mean().mean()

    within_var = equal_node_mean(obs_within**2)
    obs_var, pred_var = map(equal_node_mean, (obs_dev**2, pred_dev**2))
    nse = 1 - station.mse.mean() / obs_var if obs_var > 0 else np.nan
    kge = np.nan
    if obs_var > 0 and pred_var > 0 and station.obs.mean() != 0:
        r = equal_node_mean(obs_dev * pred_dev) / np.sqrt(obs_var * pred_var)
        alpha = np.sqrt(pred_var / obs_var)
        beta = station.pred.mean() / station.obs.mean()
        kge = 1 - np.linalg.norm([r - 1, alpha - 1, beta - 1])
    result = dict(nodes=len(station), rows=len(rows), r2=nse, nse=nse, kge_2009=kge,
                  within_station_nse=1 - equal_node_mean(err_within**2) / within_var if within_var > 0 else np.nan,
                  rmse_uS_cm=np.sqrt(station.mse.mean()), bias_uS_cm=station.bias.mean())
    return result, station.rename(columns={"bias": "bias_uS_cm"}).reset_index()


def score_experiment(full_dir, flow_baseline_dir, flow_varying_dir, out_dir, *,
                     lag_control_dir=None, lag_change_dir=None):
    """Build the two fixed, unit-weight adjustments. No fitting uses held-out targets."""
    if (lag_control_dir is None) != (lag_change_dir is None):
        raise ValueError("Supply both lag comparison arms together")
    arms = [(full_dir, "off", [], "off"), (flow_baseline_dir, "baseline", [], "off"),
            (flow_varying_dir, "required", ["q_anom"], "off")]
    if lag_control_dir is not None:
        arms.extend([(lag_control_dir, "required", ["q_anom"], "baseline"),
                     (lag_change_dir, "required", ["q_anom"], "on")])
    check_configs(arms)
    full = load_predictions(full_dir)
    control, flow = matched_pair(full, flow_baseline_dir, flow_varying_dir)
    audit = full.rename(columns={"y_pred": "full_graph", "fold": "full_fold"}).copy()
    audit["flow_fold"] = flow.fold.astype("Int64")
    audit["flow_control"] = control.y_pred
    audit["flow_varying"] = flow.y_pred
    audit["flow_available"] = audit.index.isin(flow.index)
    audit["flow_delta"] = (flow.y_pred - control.y_pred).reindex(audit.index, fill_value=0.0)
    audit["flow_corrected"] = audit.full_graph + audit.flow_delta

    models = ["full_graph", "flow_corrected"]
    subsets = {"all": audit.index, "excluding_dolores": audit.index[audit.index.get_level_values("node") != DOLORES],
               "flow_covered": flow.index}
    if lag_control_dir is not None:
        lag_control, lag_change = matched_pair(flow, lag_control_dir, lag_change_dir)
        audit["lag_fold"] = lag_change.fold.astype("Int64")
        audit["lag_control"], audit["lag_change"] = lag_control.y_pred, lag_change.y_pred
        audit["lag_available"] = audit.index.isin(lag_change.index)
        audit["lag_delta"] = (lag_change.y_pred - lag_control.y_pred).reindex(audit.index, fill_value=0.0)
        audit["flow_plus_change"] = audit.flow_corrected + audit.lag_delta
        models.append("flow_plus_change")
        subsets["lag_covered"] = lag_change.index

    results, stations = [], []
    for subset, index in subsets.items():
        if len(index) == 0:
            continue
        rows = audit.loc[index]
        subset_models = models + (["lag_control", "lag_change"] if subset == "lag_covered" else [])
        for name in subset_models:
            score, station = score_prediction(rows, name)
            results.append(dict(arm=name, subset=subset, **score))
            stations.append(station.assign(arm=name, subset=subset))
    summary = pd.DataFrame(results)
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    audit.reset_index().to_pickle(directory / "predictions.pkl")
    pd.concat(stations, ignore_index=True).to_csv(directory / "station_metrics.csv", index=False)
    summary.to_csv(directory / "metrics.csv", index=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("full_dir", "flow_baseline_dir", "flow_varying_dir", "out_dir"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--lag-control-dir", type=Path)
    parser.add_argument("--lag-change-dir", type=Path)
    args = parser.parse_args()
    print(score_experiment(**vars(args)).round(4).to_string(index=False))
