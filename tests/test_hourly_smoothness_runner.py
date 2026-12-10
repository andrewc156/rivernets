"""Exercise the real CLI and verify checkpoint recovery across fresh processes."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_cli_real_hourly_outputs_resume_and_single_fold_recovery(tmp_path):
    cfg = json.loads((ROOT / "configs/hourly_smoke.json").read_text())
    cfg["extends"] = str(ROOT / "configs/hourly_server.json")
    cfg["sampling"].update(end="2025-11-09T00:00:00Z", max_stations=4, outer_limit=1, inner_limit=1)
    cfg["diagnostic_hours"] = 2
    config_file = tmp_path / "smoke.json"
    config_file.write_text(json.dumps(cfg))
    run = tmp_path / "run"

    def cli(mode, *extra, success=True):
        cmd = [sys.executable, "-u", str(ROOT / "run_hourly_smoothness.py"), "--mode", mode,
               "--config", str(config_file), "--output-dir", str(run), "--targets", "pH",
               "--models", "quadratic", "tv", "--workers", "1", *extra]
        result = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=120)
        if success:
            assert result.returncode == 0, result.stdout + result.stderr
        else:
            assert result.returncode != 0
        return result

    def progress():
        return json.loads((run / "progress.json").read_text())

    def checkpoint_mtimes():
        return {p: p.stat().st_mtime_ns for p in (run / "tasks").rglob("*") if p.is_file()}

    cli("smoke", "--resume")
    assert progress() == dict(status="complete", total=2, ok=2, failed=0, skipped=0)
    checkpoints = checkpoint_mtimes()
    eligible = pd.read_csv(run / "eligibility/ph.csv.gz")
    graph_nodes = set(pd.read_csv(run / "nodes.csv").node)
    assert len(graph_nodes) == 67
    folders = {}
    for model in ("quadratic", "tv"):
        markers = list((run / "tasks/ph" / model).glob("*/metadata.json"))
        assert len(markers) == 1
        folder = folders[model] = markers[0].parent
        node = int(folder.name)
        meta = json.loads(markers[0].read_text())
        assert meta["status"] == "ok" and node not in meta["inner_nodes"]
        trials = list((folder / "trials").glob("*.json"))
        assert trials and all(json.loads(p.read_text())["status"] == "ok" for p in trials)
        predictions = pd.read_csv(folder / "predictions.csv.gz")
        expected = eligible.loc[eligible.node == node].sort_values("time")
        assert len(expected) == 24
        assert predictions.status.eq("ok").all() and np.isfinite(predictions.y_pred).all()
        assert predictions.node.eq(node).all() and predictions.unit.eq("pH units").all()
        pd.testing.assert_series_equal(predictions.time, expected.time.reset_index(drop=True))
        np.testing.assert_array_equal(predictions.y_true, expected.y)
        field = pd.read_csv(folder / "field.csv.gz")
        assert set(field.role) == {"train", "heldout", "unobserved"}
        assert field.time.nunique() == cfg["diagnostic_hours"]
        assert all(set(frame.node) == graph_nodes for _, frame in field.groupby("time"))
        assert np.isfinite(field[["g", "y_pred"]]).all().all()
        figure = run / "report/figures/pH" / (model + ".pdf")
        assert figure.read_bytes().startswith(b"%PDF-")
    assert folders["tv"].name == folders["quadratic"].name
    scores = pd.read_csv(run / "report/aggregate_metrics.csv")
    assert set(scores.model) == set(folders) and scores.complete.all()
    assert np.isfinite(scores.pooled_rmse).all()
    log = (run / "run.log").read_text()
    assert "trial=" in log and "final=ok" in log

    cli("smoke", "--resume")
    assert progress()["skipped"] == 2 and progress()["ok"] == 0
    assert checkpoint_mtimes() == checkpoints

    incompatible = cli("smoke", "--resume", "--seed", "12", success=False)
    assert "Incompatible checkpoint fingerprint" in incompatible.stdout + incompatible.stderr
    assert checkpoint_mtimes() == checkpoints

    # The last atomic metadata write commits the outer fold. Simulate interruption
    # immediately before that write while leaving its successful inner trials.
    marker = folders["tv"] / "metadata.json"
    before_prediction = pd.read_csv(folders["tv"] / "predictions.csv.gz")
    marker.unlink()
    cli("smoke", "--resume")
    assert progress() == dict(status="complete", total=2, ok=1, failed=0, skipped=1)
    assert json.loads(marker.read_text())["status"] == "ok"
    after = checkpoint_mtimes()
    assert after.keys() == checkpoints.keys()
    assert after[marker] > checkpoints[marker]
    for path, old in checkpoints.items():
        if path.is_relative_to(folders["quadratic"]) or path.parent.name == "trials":
            assert after[path] == old
    pd.testing.assert_frame_equal(pd.read_csv(folders["tv"] / "predictions.csv.gz"), before_prediction)

    summary = run / "report/summary.md"
    summary.unlink()
    cli("report")
    assert "pH" in summary.read_text()
    assert checkpoint_mtimes() == after
