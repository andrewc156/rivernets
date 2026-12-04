"""Compare two fresh basin benchmarks, pairing predictions on upper-basin rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_runs import r2_equal, station_means


def compare_basins(whole_dir, upper_dir):
    whole_config = json.loads((whole_dir / "benchmark_config.json").read_text())
    upper_config = json.loads((upper_dir / "benchmark_config.json").read_text())
    scopes = (whole_config["basin"], upper_config["basin"])
    if scopes not in (("whole", "upper"), ("upper", "upper_minus_san_juan")):
        raise ValueError(f"Unsupported basin comparison: {scopes}")
    split = whole_config["graph_laplacian"]
    if split["split"] != "loo" or split["time_split"] != "off":
        raise ValueError("This comparison expects leave-one-node-out folds")
    ignored = {"basin", "basin_nodes"}
    if any(whole_config[key] != upper_config[key] for key in whole_config if key not in ignored):
        raise ValueError("The runs have different benchmark settings")

    upper_nodes = set(upper_config["basin_nodes"])
    if not upper_nodes < set(whole_config["basin_nodes"]):
        raise ValueError("Upper-basin nodes must be a strict subset of the whole basin")

    whole_metrics = pd.read_csv(whole_dir / "benchmark_metrics.csv")
    upper_metrics = pd.read_csv(upper_dir / "benchmark_metrics.csv")
    by = ["Target", "Model"]
    if set(whole_metrics[by].itertuples(index=False, name=None)) != set(
        upper_metrics[by].itertuples(index=False, name=None)
    ):
        raise ValueError("The runs must contain the same targets and models")
    whole_metrics = whole_metrics.set_index(by)

    rows = []
    station_rows = []
    key = ["model", "node", "row_index"]
    for target in upper_metrics["Target"].unique():
        name = target.lower().replace(" ", "_") + "_predictions.pkl"
        whole = pd.read_pickle(whole_dir / name)
        upper = pd.read_pickle(upper_dir / name)
        matched = whole.loc[whole["node"].isin(upper_nodes), [*key, "y_true", "y_pred"]].merge(
            upper[[*key, "y_true", "y_pred"]],
            on=key, how="outer", validate="one_to_one", indicator=True,
            suffixes=("_whole", "_upper"),
        )
        if not matched["_merge"].eq("both").all() or not np.array_equal(
            matched["y_true_whole"], matched["y_true_upper"]
        ):
            raise ValueError(f"{target}: upper-basin observations differ between runs")
        matched = matched.rename(columns={
            "y_true_whole": "y_true", "y_pred_whole": "base", "y_pred_upper": "new",
        })

        for model, predictions in matched.groupby("model", sort=True):
            stations = station_means(predictions)
            r2_whole_fit = r2_equal(stations, "e_base")
            r2_upper_fit = r2_equal(stations, "e_new")
            rmse_whole_fit = np.sqrt(stations["e_base"].mean())
            rmse_upper_fit = np.sqrt(stations["e_new"].mean())
            whole_score = whole_metrics.loc[(target, model)]
            rows.append({
                "target": target, "model": model,
                "whole_nodes": int(whole_score["Nodes"]), "upper_nodes": len(stations),
                "upper_rows": len(predictions),
                "whole_fit_whole_r2": whole_score["R2"],
                "whole_fit_upper_r2": r2_whole_fit, "upper_fit_upper_r2": r2_upper_fit,
                "retraining_delta_r2": r2_upper_fit - r2_whole_fit,
                "whole_fit_whole_rmse": whole_score["RMSE"],
                "whole_fit_upper_rmse": rmse_whole_fit, "upper_fit_upper_rmse": rmse_upper_fit,
                "retraining_delta_rmse": rmse_upper_fit - rmse_whole_fit,
            })
            for node, errors in stations.iterrows():
                before = np.sqrt(errors["e_base"])
                after = np.sqrt(errors["e_new"])
                station_rows.append({
                    "target": target, "model": model, "node": node,
                    "whole_fit_rmse": before, "upper_fit_rmse": after,
                    "retraining_delta_rmse": after - before,
                })

    summary, details = pd.DataFrame(rows), pd.DataFrame(station_rows)
    if scopes[0] == "upper":
        def scope_label(column):
            return column.replace("upper", "retained").replace("whole", "upper")
        summary = summary.rename(columns=scope_label)
        details = details.rename(columns=scope_label)
    return summary, details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("whole", type=Path)
    parser.add_argument("upper", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    summary, stations = compare_basins(args.whole, args.upper)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_dir / "comparison.csv", index=False)
    stations.to_csv(args.out_dir / "upper_station_comparison.csv", index=False)
    print(summary.round(4).to_string(index=False))
