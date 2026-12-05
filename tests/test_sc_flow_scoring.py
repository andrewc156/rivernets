import json

import pandas as pd
import pytest

from sc_flow_scoring import score_experiment


def write_arm(directory, rows, discharge, varying=False, change="off"):
    directory.mkdir()
    config = {"basin": "upper", "models": ["Graph-Laplacian"],
              "graph_laplacian": {"split": "loo", "time_split": "off", "discharge": discharge,
                                  "varying": ["q_anom"] if varying else [],
                                  "discharge_change_24h": change}}
    (directory / "benchmark_config.json").write_text(json.dumps(config))
    pd.DataFrame(rows, columns=["node", "fold", "row_index", "y_true", "y_pred"]).assign(
        target="Specific conductance", model="Graph-Laplacian"
    ).to_pickle(directory / "specific_conductance_predictions.pkl")
    return directory


def test_flow_and_change_apply_only_on_matching_held_out_rows(tmp_path):
    full = write_arm(tmp_path / "full", [(11, 1, 101, 1., 5.), (22, 2, 102, 2., 6.),
                                      (22, 2, 103, 3., 7.), (33, 3, 104, 4., 8.)], "off")
    control = write_arm(tmp_path / "control", [(22, 1, 102, 2., 10.), (22, 1, 103, 3., 11.),
                                            (33, 2, 104, 4., 12.)], "baseline")
    flow = write_arm(tmp_path / "flow", [(22, 1, 102, 2., 11.), (22, 1, 103, 3., 9.),
                                      (33, 2, 104, 4., 13.)], "required", varying=True)
    lag_control = write_arm(tmp_path / "lag_control", [(22, 1, 103, 3., 15.)], "required", True, "baseline")
    lag_change = write_arm(tmp_path / "lag_change", [(22, 1, 103, 3., 18.)], "required", True, "on")
    out = tmp_path / "scores"
    args = dict(lag_control_dir=lag_control, lag_change_dir=lag_change)
    metrics = score_experiment(full, control, flow, out, **args)
    audit = pd.read_pickle(out / "predictions.pkl")
    assert audit.flow_corrected.tolist() == [5., 7., 5., 9.]
    assert audit.flow_plus_change.tolist() == [5., 7., 8., 9.]
    assert len(metrics.query("subset == 'lag_covered' and rows == 1")) == 5

    file = lag_change / "specific_conductance_predictions.pkl"
    mismatched = pd.read_pickle(file).assign(row_index=102)
    mismatched.to_pickle(file)
    with pytest.raises(ValueError, match="Holdouts or observations differ"):
        score_experiment(full, control, flow, out, **args)
