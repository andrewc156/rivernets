"""Season-dependent responses to conductance drops and held-out peak-hour scores."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SHORT_SAN_JUAN = (129078768, 133114453)  # Four Corners and Shiprock, same six-day event
EVENT_MODES = ("event_full", "event_baseline", "event_additive", "event_seasonal")


def runoff_drops(frame, seasonal):
    """Build causal hinges from existing SC anomalies; positive values mean falling SC."""
    values = pd.DataFrame({
        "sc_drop_7d": (-frame["sc_anom"]).clip(lower=0),
        "sc_drop_6h": (-frame["sc_d6"]).clip(lower=0),
    }, index=frame.index)
    if seasonal:
        for name in ("sc_drop_7d", "sc_drop_6h"):
            for harmonic in ("doy_sin_1", "doy_cos_1"):
                values[f"{name}_x_{harmonic}"] = values[name] * frame[harmonic]
    return values


def peak_threshold(observed, weights):
    """90th percentile of the training empirical distribution, with equal node weights."""
    order = np.argsort(np.asarray(observed))
    cumulative = np.cumsum(np.asarray(weights)[order])
    return float(np.asarray(observed)[order[np.searchsorted(cumulative, 0.90 * cumulative[-1])]])


def _scores(rows, pred):
    error = pred - rows.y_true
    mse = (error**2).groupby(level="node").mean().mean()
    mean = rows.y_true.groupby(level="node").mean().mean()
    variance = ((rows.y_true - mean)**2).groupby(level="node").mean().mean()
    return dict(nodes=rows.index.get_level_values("node").nunique(), rows=len(rows),
                r2=1 - mse / variance if variance > 0 else np.nan, rmse_fnu=np.sqrt(mse),
                bias_fnu=error.groupby(level="node").mean().mean())


def score_events(arm_dirs, out_dir):
    """Score raw and nonnegative predictions, verifying matched event arms and fold thresholds."""
    reference = None
    summaries, thresholds = [], []
    for arm, directory in arm_dirs.items():
        directory = Path(directory)
        config = json.loads((directory / "benchmark_config.json").read_text())
        mode = config["graph_laplacian"]["runoff"]
        if mode not in EVENT_MODES:
            raise ValueError(f"{arm}: unexpected runoff configuration {mode}")
        df = pd.read_pickle(directory / "turbidity_predictions.pkl")
        tuning = pd.read_pickle(directory / "turbidity_tuning.pkl")
        if set(df.model) != {"Graph-Laplacian"} or set(tuning.model) != {"Graph-Laplacian"}:
            raise ValueError(f"{arm}: expected Graph-Laplacian predictions")
        folds = tuning.set_index("outer_test_node")["peak_threshold_fnu"]
        if (not folds.index.is_unique or not np.isfinite(folds).all()
                or set(folds.index) != set(df.node)):
            raise ValueError(f"{arm}: missing, duplicate or nonfinite station thresholds")
        thresholds.extend(dict(arm=arm, node=int(n), peak_threshold_fnu=t) for n, t in folds.items())
        df["threshold"] = df.node.map(folds)
        df = df.set_index(["node", "fold", "row_index"]).sort_index()
        if not df.index.is_unique or not np.isfinite(df[["y_true", "y_pred"]]).all().all():
            raise ValueError(f"{arm}: invalid held-out predictions")
        if mode != "event_full":
            matched = df[["y_true", "threshold"]]
            if reference is not None and not reference.equals(matched):
                raise ValueError(f"{arm}: event arms differ in folds, observations or peak thresholds")
            reference = matched
        for group, sites in [("all", df), ("without_short_san_juan",
                                           df[~df.index.isin(SHORT_SAN_JUAN, level="node")])]:
            peaks = sites.y_true > sites.threshold
            for period, hours in [("all", sites), ("peak", sites[peaks]), ("ordinary", sites[~peaks])]:
                for rule, pred in [("raw", hours.y_pred), ("clip_zero", hours.y_pred.clip(lower=0))]:
                    summaries.append(dict(arm=arm, stations=group, hours=period, prediction_rule=rule,
                                          **_scores(hours, pred)))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(summaries)
    scores.to_csv(out / "event_metrics.csv", index=False)
    pd.DataFrame(thresholds).to_csv(out / "peak_thresholds.csv", index=False)
    return scores
