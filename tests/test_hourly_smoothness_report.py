import json

import numpy as np
import pandas as pd
import pytest

from hourly_smoothness.report import bootstrap_rmse, generate_report, metrics, paired_observations


def test_original_unit_scores_and_finite_masks():
    score = metrics([1., 1., 3.], [2., 2., 6.], [.25, .25, .5])
    assert score["nse"] == score["r2"] == pytest.approx(-4)
    assert score["rmse"] == pytest.approx(np.sqrt(5))
    assert score["kge_2009"] == pytest.approx(1 - np.sqrt(2))
    assert score["bias"] == score["mae"] == pytest.approx(2)
    assert score["alpha"] == score["beta"] == pytest.approx(2)
    assert score["r"] == pytest.approx(1)
    assert np.isnan(metrics([1.], [3.])["nse"])
    assert np.isnan(metrics([-1, 1], [-1, 1+1e-14])["kge_2009"])
    assert np.isnan(metrics([1., 1. + 1e-14], [3., 7.])["nse"])
    assert np.isnan(metrics([1., 2.], [5., 5.])["r"])
    with pytest.raises(ValueError, match="finite"):
        metrics([1, 2], [2, np.nan])


def test_station_hour_masks_and_paired_block_intervals():
    times = pd.date_range("2023-01-01", periods=16, freq="D", tz="UTC")
    pairs = pd.concat([pd.DataFrame(dict(time=times, fold=node, node=node, y_true=1.,
                                         y_pred=2., valid=True)) for node in [12, 24, 26]])
    a = paired_observations(pairs, pairs.assign(y_pred=1.))
    np.testing.assert_allclose(bootstrap_rmse(a, 100, 123), [1., 1.])
    with pytest.raises(ValueError, match="different"):
        paired_observations(pairs.iloc[1:], pairs)
    assert np.isnan(bootstrap_rmse(a.assign(valid=False), 100, 123)[0])


def test_report_from_saved_artifacts_and_failure_coverage(tmp_path):
    pd.DataFrame(dict(node=[10, 20, 30], lon=[-109., -108., -107.], lat=[39., 38., 37.])).to_csv(
        tmp_path/"nodes.csv", index=False)
    pd.DataFrame(dict(source=[10, 20], target=[20, 30], length_km=[3., 4.], barrier=[False, True])).to_csv(
        tmp_path/"edges.csv", index=False)
    for model in ["quadratic", "tv"]:
        folder = tmp_path/model
        folder.mkdir()
        t = pd.date_range("2020-02-01", periods=4, freq="h", tz="UTC")
        meta = dict(event_threshold=2, target_scale=1.5, control_model="quadratic")
        (folder/"metadata.json").write_text(json.dumps(meta))
        df = pd.DataFrame(dict(model=model, target="pH", unit="pH units", node=20, fold=1, time=t,
                               y_true=[1., 2., 2., 3.], y_pred=[1., 2., 2.5, 3.], status="ok", fallback=False))
        if model == "tv":
            df.loc[2, ["y_pred", "status"]] = [np.nan, "solver_failed"]
        df.to_csv(folder/"predictions.csv.gz", index=False)
        field = pd.concat([pd.DataFrame(dict(node=[10, 20, 30], time=ts, g=[1., 1., 2.],
                                y_pred=[1.,2.,3.], role=["train", "heldout", "train"])) for ts in [t[0],t[1],t[3]]])
        field.to_csv(folder/"field.csv.gz", index=False)
    info = generate_report(tmp_path, bootstrap_reps=10)
    assert info["fully_scored"] == 1
    s = pd.read_csv(tmp_path/"report/aggregate_metrics.csv").set_index("model")
    assert s.loc["tv", "coverage"] == .75 and np.isnan(s.loc["tv", "pooled_rmse"])
    assert s.loc["quadratic", "pooled_rmse"] == pytest.approx(.25)
    assert (pd.read_csv(tmp_path/"report/station_metrics.csv").nearest_training_km == 3).all()
    assert pd.read_csv(tmp_path/"report/paired_summary.csv").status.item() == "incomplete_predictions"
    p = pd.read_csv(tmp_path/"report/plateau_duration.csv")
    assert set(p.longest_observed_fused_hours) == {0, 2}
    assert (tmp_path/"report/figures/pH/quadratic.pdf").stat().st_size > 1000


def test_absent_folds_and_families_count_toward_planned_denominator(tmp_path):
    pd.DataFrame(dict(node=[10, 20], lon=[0, 1], lat=[1, 2])).to_csv(tmp_path/"nodes.csv", index=False)
    pd.DataFrame(dict(source=[10], target=[20], length_km=[2])).to_csv(tmp_path/"edges.csv", index=False)
    (tmp_path/"manifest.json").write_text(json.dumps(dict(config=dict(
        targets=["pH"], models=["quadratic", "tv"], profile="smoke"))))
    (tmp_path/"folds.json").write_text(json.dumps({"pH": {"10": [], "20": []}}))
    t = pd.date_range("2020-01-01", periods=2, freq="h", tz="UTC")
    (tmp_path/"eligibility").mkdir()
    source = pd.DataFrame(dict(node=[10,10,20,20], time=list(t)*2, y=[1.,2.,7.,8.]))
    source.to_csv(tmp_path/"eligibility/ph.csv.gz", index=False)
    # Only one hour from one fold is present. The second family has no output whatsoever.
    run = tmp_path/"fit"
    run.mkdir()
    source.iloc[:1].rename(columns={"y": "y_true"}).assign(
        model="quadratic",target="pH",unit="pH units",y_pred=1.,status="ok",fallback=False,fold=10
    ).to_csv(run/"predictions.csv.gz",index=False)
    generate_report(tmp_path, bootstrap_reps=0)
    s = pd.read_csv(tmp_path/"report/aggregate_metrics.csv").set_index("model")
    assert list(s.n_obs) == [4,4]
    assert s.loc["quadratic","coverage"] == .25 and s.loc["tv","coverage"] == 0
    assert s.pooled_rmse.isna().all() and not s.complete.any()
