"""Regression checks against the compact, public Delaware snapshot (no network)."""
import numpy as np
import pandas as pd
import pytest
from scipy.sparse.linalg import splu

from delaware.evaluate import REF, SEASONS, masks, rank_checks, reference_checks, table_one
from delaware.run import fit_case
from delaware.sensors import KEY, SENSORS, add_sensors, alias, clean_samples
from delaware.study import CASES, Study, table


@pytest.fixture(scope="module")
def study():
    return Study.load()


def test_public_archive_and_monitors_are_disjoint(study):
    records = study.obs
    original = records[records.partition != "added"]
    assert original.shape[0] == 140202
    assert original.node.nunique() == 258
    assert not records.duplicated(["node", "date"]).any()
    assert original.groupby("node").partition.nunique().max() == 1
    source = original.sites.str.split(",").explode()
    donors = table("tributaries")
    assert not set(alias(source)) & set(alias(donors.site))
    assert donors.site.nunique() == len(donors) == 553
    assert donors.node.nunique() == 336
    assert donors.snap_m.max() <= 100
    assert set(donors.site) == set(records.loc[records.partition.eq("added"), "sites"].str.split(",").explode())
    test = records[records.partition.eq("test")]
    assert not set(donors.group) & set(test.node)
    assert test[SENSORS].notna().sum().to_list() == [15990, 9217, 7586, 11291]
    assert test[SENSORS].notna().all(axis=1).sum() == 978


def test_exact_spatial_mask_and_table_one(study):
    test = study.obs[study.obs.partition.eq("test")].merge(table("references"), on=["node", "date"],
                                                         validate="one_to_one")
    assert (len(test), test.node.nunique()) == (18608, 53)
    test["observed"] = test.sc
    component = study.network.component
    seen = set(study.obs.loc[study.obs.partition.eq("train"), "node"])
    is_anchored = np.isin(component, component[study.nodes.node.isin(seen)])
    test["anchored"] = test.node.isin(study.nodes.node[is_anchored])
    assert (~test.anchored).sum() == 446
    assert (test.RGCNdynS < 0).sum() == 23
    assert sum(masks(test)[s].sum() for s in SEASONS) == len(test)
    periods = table_one(test[["node", "date", "observed", *REF]])
    reference_checks(periods)
    # Catch use of the full-year lower decile in the summer comparison.
    periods.loc[periods.model.eq(REF[0]) & periods.period.eq("summer"), "kge_bottom_10"] = -8.08
    with pytest.raises(ValueError, match="summer/kge_bottom_10"):
        reference_checks(periods)


def test_tributaries_leave_original_laplacian_intact(study):
    edges = table("edges")
    nodes = study.nodes
    core = nodes.kind.eq("paper").to_numpy()
    core_edges = edges[edges.up.isin(nodes.node[core])]
    assert (core.sum(), len(core_edges)) == (365, 332)
    bare = type(study.network).build(nodes.loc[core], core_edges)
    for k, matrix in study.network.matrices.items():
        boundary = matrix[core][:, core].toarray()
        cross = matrix[~core][:, core].toarray()
        interior = matrix[~core][:, ~core].tocsc()
        reduced = boundary - cross.T @ splu(interior).solve(cross)
        np.testing.assert_allclose(reduced, bare.matrices[k].toarray(), atol=1e-10)
        np.testing.assert_allclose(matrix.sum(axis=1), 0, atol=1e-10)


def test_fixed_training_folds_protect_donors_and_held_out_labels(study):
    both = next(c for c in CASES if c.name == "both")
    d = study.design(both)
    valid_count = np.zeros(len(d.y))
    for train, val in d.splits():
        assert not np.any((train | val) & ~d.train)
        assert not set(d.rows.group[train]) & set(d.rows.node[val])
        valid_count += val
    np.testing.assert_array_equal(valid_count, d.rows.partition.eq("train"))
    # Perturb every hidden label. Neither model selection nor predictions
    # can change, including missing-value scaling and donor weights.
    before, settings, _ = fit_case(study, both)
    from dataclasses import replace
    obs = study.obs.copy()
    obs.loc[obs.partition.eq("test"), "sc"] += 100000
    after, altered, _ = fit_case(replace(study, obs=obs), both)
    pd.testing.assert_frame_equal(settings, altered)
    pd.testing.assert_frame_equal(before.drop(columns="observed"), after.drop(columns="observed"))


def test_pairing_uses_only_contributing_sites_on_the_same_day():
    obs = pd.DataFrame(dict(sites=["012345,ABC", "ABC", "x"], date=["day1", "day2", "day2"]))
    readings = pd.DataFrame(dict(site=["012345", "ABC", "OTHER"], date=["day1", "day1", "day2"],
                                 temperature=[1., 3., 99.], ph=[np.nan, 7., 8.],
                                 oxygen=[10., 8., 0.], discharge=[1., 2., 9.])).set_index(KEY)
    paired = add_sensors(obs, readings)
    np.testing.assert_allclose(paired.loc[0, SENSORS].to_numpy(float), [2, 7, 9, 1.5])
    assert paired.loc[1:, SENSORS].isna().all().all()


def test_wqp_units_and_quality_screen():
    rows = pd.DataFrame({
        "MonitoringLocationIdentifier": ["USGS-01412345"] * 5,
        "ActivityStartDate": "2002-01-01", "ActivityTypeCode": "Sample-Routine",
        "ActivityMediaName": "Water", "ResultStatusIdentifier": "Final",
        "ResultValueTypeName": "Actual", "ResultDetectionConditionText": None,
        "MeasureQualifierCode": ["", "R", "", "", ""],
        "ResultMeasure/MeasureUnitCode": ["deg F", "deg C", "deg C", "deg C", "percent"],
        "ResultMeasureValue": ["50", "21", "-50", "19", "20"],
    })
    rows.loc[3, "ResultDetectionConditionText"] = "Not Detected"
    clean = clean_samples(rows, "temperature")
    assert clean.value.tolist() == [10.]
    assert clean.site.tolist() == ["01412345"]


def test_offsite_readings_are_disjoint_and_fold_exclusions_are_enforced(study):
    from delaware.regional import Regional
    sites = table("inventory")
    new = sites[sites.partition == "added"]
    assert new.sc_daily.gt(0).sum() == 9
    assert new.sc_daily.sum() == 4264
    assert (new.sc_daily + new.sc_sample).gt(0).all()
    g = table("gauges")
    daily = table("offsite")
    assert set(g.site) == set(daily.site)
    assert not set(alias(g.site)) & set(alias(sites.site))
    assert not set(g.group) & set(sites.loc[sites.partition.eq("test"), "node"])
    assert "sc" not in daily
    assert daily[["discharge", "temperature"]].count().to_list() == [26065, 2912]
    case = next(c for c in CASES if c.name == "regional")
    design = study.design(case)
    regional = Regional(design, study.nodes)
    cols = regional.full.x[~design.train, -4:]
    np.testing.assert_array_equal(cols[:, [1, 3]].sum(axis=0), [16654, 6810])
    exclude_all = regional.augment(g.group.unique())
    assert np.isnan(exclude_all.x[:, [-4, -2]]).all()
    assert not exclude_all.x[:, [-3, -1]].any()


def test_added_tributaries_do_not_change_an_outcome_mask(study):
    for target in ("sc", "oxygen", "ph", "temperature"):
        a, b = (study.design(next(c for c in CASES if c.name == prefix + target))
                for prefix in ("poster_", "expanded_"))
        pd.testing.assert_frame_equal(a.rows.loc[~a.train].reset_index(drop=True),
                                      b.rows.loc[~b.train].reset_index(drop=True))
        assert a.train.sum() < b.train.sum()


def test_continuous_gauge_comparison_has_only_approved_contributors(study):
    daily = table("gauge_days")
    inventory = table("inventory")
    gauges = inventory.loc[inventory.partition.eq("added") & inventory.sc_daily.gt(0)]
    assert daily.partition.eq("added").all()
    assert len(daily) == 4264 and daily.node.nunique() == 9
    assert set(daily.sites) == set(gauges.site)
    assert not set(daily.group) & set(study.obs.loc[study.obs.partition.eq("test"), "node"])
    assert not daily.duplicated(["node", "date"]).any()
    assert daily.temperature.notna().all()
    original = study.obs.loc[study.obs.partition.ne("added"), "sites"]
    assert (original.nunique(), original.str.split(",").explode().nunique()) == (1579, 1570)


def test_reported_short_record_sensitivity(study):
    from delaware.evaluate import metrics
    original = study.obs.loc[study.obs.partition.eq("test")].merge(table("references"), on=["node", "date"])
    for name, expected in (("RFminstatdynS", 2), ("RGCNstatdynS", 3)):
        kg = pd.Series({node: metrics(g.sc, g[name])["kge"] for node, g in original.groupby("node")})
        assert kg.isna().sum() == 2
        assert kg.lt(-0.41).sum() == expected
        assert kg.drop("896_1").lt(-0.41).sum() == expected - 1


def test_paired_rmse_ranks_align_by_reach_and_keep_short_records(study):
    original = study.obs.loc[study.obs.partition.eq("test")].merge(table("references"), on=["node", "date"])
    errors = original[list(REF)].sub(original.sc, axis=0).pow(2)
    rmse = errors.groupby(original.node).mean().pow(0.5)
    rmse["days"] = original.groupby("node").size()
    long = rmse.reset_index().melt(["node", "days"], var_name="model", value_name="rmse")
    paired = rank_checks(long.sample(frac=1, random_state=1).assign(case="paper"))
    result = paired.loc[paired.left.eq(REF[0]) & paired.right.eq(REF[1])].set_index("min_days")
    assert (result.loc[1, "nodes"], result.loc[1, "wins"]) == (53, 33)
    assert (result.loc[3, "nodes"], result.loc[3, "wins"]) == (50, 32)
    assert result.loc[1, "p_two_sided"] == pytest.approx(0.151530, abs=1e-6)
