"""Matched scores for the released spatial predictions and the Delaware fits."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .run import save
from .sensors import SENSORS
from .sources import OUT, REF
from .study import POSTER, check_tables, table

KEY = ["node", "date"]
MODELS = ("graph", "ridge", "matched_ridge", "ols", "elastic", "spline", "forest", "boosting")
PRIMARY = ("original", "locations", "sensors", "both")
SEASONS = ("winter", "spring", "summer", "fall")


def metrics(y, pred):
    """Original KGE, NSE, signed bias and RMSE. Undefined ratios stay missing."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    if len(y) == 0 or len(y) != len(pred) or not np.isfinite([y, pred]).all():
        raise ValueError("The scoring masks must contain complete paired observations")
    errors = pred - y
    mse = np.mean(errors**2)
    std = np.std(y)
    kge = np.nan
    if std > 0 and np.std(pred) > 0 and y.mean() != 0:
        kge = 1 - np.linalg.norm([np.corrcoef(y, pred)[0, 1] - 1,
                                  pred.std() / std - 1, pred.mean() / y.mean() - 1])
    return dict(rmse=np.sqrt(mse), kge=kge, nse=1 - mse / std**2 if std > 0 else np.nan,
                bias=errors.mean(), mae=np.mean(np.abs(errors)))


def score(frame, model):
    """Report day-weighted scores alongside the poster's equal-reach R squared."""
    y = frame.observed.to_numpy()
    pred = frame[model].to_numpy()
    w = 1 / frame.groupby("node").node.transform("size").to_numpy()
    variance = np.average((y - np.average(y, weights=w))**2, weights=w)
    mse = np.average((pred - y)**2, weights=w)
    return dict(days=len(frame), nodes=frame.node.nunique(), **metrics(y, pred),
                reach_r2=1 - mse / variance if variance > 0 else np.nan, reach_rmse=np.sqrt(mse),
                negative=int((pred < 0).sum()))


def period_masks(d):
    """Compute observation quantiles inside the period being evaluated."""
    dates = pd.to_datetime(d.date)
    low, high = d.observed.quantile([.1, .9])
    return {"top_10": d.observed.gt(high), "bottom_10": d.observed.lt(low),
            "bottom_90": d.observed.lt(high), "before_2019": dates.dt.year.lt(2019),
            "from_2019": dates.dt.year.ge(2019)}


def masks(d):
    dates = pd.to_datetime(d.date)
    result = {"all": np.ones(len(d), dtype=bool)}
    for q, name in enumerate(SEASONS, 1):
        result[name] = dates.dt.quarter.eq(q)
    result.update(period_masks(d))
    result["temperature_days"] = d.temperature.notna()
    result["complete_sensors"] = d[SENSORS].notna().all(axis=1)
    result["no_sensors"] = d[SENSORS].isna().all(axis=1)
    result["anchored"] = d.anchored
    result["unanchored"] = ~d.anchored
    return result


def table_one(frame):
    """Paper Table 1 except monitoring type, which the release does not flag."""
    quarters = pd.to_datetime(frame.date).dt.quarter
    results = []
    for q, period in enumerate(("all", *SEASONS)):
        rows = frame if q == 0 else frame.loc[quarters.eq(q)]
        cuts = period_masks(rows)
        for name in frame.columns.drop([*KEY, "observed"]):
            detail = {f"kge_{k}": metrics(rows.loc[mask, "observed"], rows.loc[mask, name])["kge"]
                      for k, mask in cuts.items()}
            results.append(dict(model=name, period=period, days=len(rows),
                                **metrics(rows.observed, rows[name]), **detail,
                                **{f"n_{k}": mask.sum() for k, mask in cuts.items()}))
    return pd.DataFrame(results)


def reference_checks(periods):
    """Check all 90 identifiable cells for the two Table 1 models at published precision."""
    # Overall, winter, spring, summer and fall. KGE columns follow the order
    # in period_masks(), then NSE, signed bias and RMSE. Smith et al. (2024).
    expected = {
        "RFminstatdynS": [
            (.67, .18, -3.60, .85, .75, .61, .77, -5.0, 117),
            (.60, .03, -.36, .82, .72, .51, .69, -11, 177),
            (.71, .21, -.33, .83, .80, .62, .81, .8, 94),
            (.70, .26, -5.55, .87, .76, .64, .80, -6.1, 93),
            (.71, .25, -.05, .85, .72, .70, .82, -4.6, 102)],
        "RGCNstatdynS": [
            (.64, -.11, -6.53, .89, .76, .54, .70, -22, 134),
            (.50, -.27, -.32, .91, .67, .40, .57, -45, 207),
            (.69, -.11, .04, .85, .84, .58, .74, -9.9, 109),
            (.72, .06, -9.59, .88, .82, .61, .75, -14, 104),
            (.70, -.08, -.80, .93, .73, .66, .76, -24, 116)],
    }
    columns = ["kge", "kge_top_10", "kge_bottom_10", "kge_bottom_90", "kge_before_2019",
               "kge_from_2019", "nse", "bias", "rmse"]
    scores = periods.set_index(["model", "period"])
    if not scores.index.is_unique:
        raise ValueError("Duplicate model and time period")
    for model, values in expected.items():
        for period, published in zip(("all", *SEASONS), values, strict=True):
            row = scores.loc[(model, period), columns]
            digits = [2]*7 + [1 if abs(published[-2]) < 10 else 0, 0]
            for name, decimals, target in zip(columns, digits, published, strict=True):
                if round(row[name], decimals) != target:
                    raise ValueError(f"Table 1 mismatch for {model}/{period}/{name}: {row[name]}")


def contrast(frame, left, right, draws=5000):
    """Paired bootstrap by whole reaches, retaining all days within a draw."""
    errors = pd.DataFrame({"node": frame.node, "n": 1,
                           "a": (frame[left] - frame.observed)**2,
                           "b": (frame[right] - frame.observed)**2}).groupby("node").sum()
    a, b, n = (errors[k].to_numpy() for k in ("a", "b", "n"))
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, len(errors), (draws, len(errors)))
    delta = (np.sqrt(a[idx].sum(axis=1)) - np.sqrt(b[idx].sum(axis=1))) / np.sqrt(n[idx].sum(axis=1))
    lo, hi = np.quantile(delta, [0.025, 0.975])
    return dict(left=left, right=right, nodes=len(n), days=n.sum(), wins=(a < b).sum(),
                ties=(a == b).sum(), rmse_change=np.sqrt(a.sum()/n.sum()) - np.sqrt(b.sum()/n.sum()),
                lower=lo, upper=hi, median_node_change=np.median(np.sqrt(a/n) - np.sqrt(b/n)))


def matched(d, heldout):
    """Pair by key, check the target as well as the complete outer mask."""
    expected = heldout.copy()
    target = d.target.iloc[0]
    if d["case"].iloc[0].startswith(("poster_", "expanded_")):
        expected = expected.dropna(subset=[target, *POSTER[target]])
    result = d.merge(expected, on=KEY, validate="one_to_one")
    if (len(result) != len(d) or len(d) != len(expected)
            or not np.allclose(result.observed, result[target], rtol=1e-10, atol=1e-10)):
        raise ValueError("Predictions and expected held-out targets do not match")
    return result


def influence(reach):
    """Delete one reach at a time from scoring only. Do not retune or refit."""
    reach = reach.copy()
    reach["sse"] = reach.rmse**2 * reach.days
    total = reach.groupby(["case", "model"])[["days", "sse"]].transform("sum")
    reach["day_share"] = reach.days / total.days
    reach["error_share"] = reach.sse / total.sse
    reach["rmse_without"] = np.sqrt((total.sse - reach.sse) / (total.days - reach.days))
    return reach.drop(columns="sse")


def rank_checks(reach):
    """Audit the paper's model contrasts. Only the 53-reach mask is primary."""
    archived = reach.loc[reach["case"].eq("paper")]
    rmse = archived.pivot(index=["node", "days"], columns="model", values="rmse")
    if len(rmse) != 53 or rmse[list(REF)].isna().any().any():
        raise ValueError("Expected all six published models at each test reach")
    pairs = [("RFminstatdynS", "RGCNstatdynS")]
    for model in ("RF", "RGCN"):
        compact, full, dynamic = (model + s for s in ("minstatdynS", "statdynS", "dynS"))
        pairs.extend([(compact, dynamic), (full, dynamic), (compact, full)])
    results = []
    for left, right in pairs:
        for minimum in (1, 3):
            kept = rmse.loc[rmse.index.get_level_values("days") >= minimum]
            difference = kept[left] - kept[right]
            kwargs = dict(method="asymptotic", correction=True, zero_method="wilcox")
            lower = wilcoxon(difference, alternative="less", **kwargs)
            either = wilcoxon(difference, alternative="two-sided", **kwargs)
            results.append(dict(left=left, right=right, min_days=minimum, nodes=len(kept),
                                wins=difference.lt(0).sum(), ties=difference.eq(0).sum(),
                                median_change=difference.median(), positive_rank_sum=lower.statistic,
                                p_left_lower=lower.pvalue, p_two_sided=either.pvalue))
    return pd.DataFrame(results)


def evaluate(out, use_controls=True):
    check_tables()
    obs = table("observations")
    test = obs.loc[obs.partition.eq("test")].merge(table("references"), on=KEY,
                                                   validate="one_to_one", how="left")
    if len(test) != 18608 or test.node.nunique() != 53 or test[list(REF)].isna().any().any():
        raise ValueError("Expected 18,608 complete reference predictions on 53 held-out segments")
    scores, by_node, pairs = [], [], []
    predictions = pd.read_csv(out / "predictions.csv.gz")
    if use_controls:
        controls = pd.read_csv(out / "controls.csv.gz")
        predictions = predictions.merge(controls, on=["case", *KEY], how="left", validate="one_to_one")
        required = predictions["case"].isin(PRIMARY) | predictions["case"].str.startswith("poster_")
        if predictions.loc[required, list(MODELS)].isna().any().any():
            raise ValueError("The control benchmark is incomplete")
    pooled = test[[*KEY, "sc", *REF]].rename(columns={"sc": "observed"})
    for case, results in predictions.groupby("case", sort=False):
        target = results.target.iloc[0]
        frame = matched(results, test)
        models = [m for m in MODELS if m in frame and frame[m].notna().all()]
        if case == "original":
            models += list(REF)
        full = case in PRIMARY
        subsets = masks(frame) if full else {"all": np.ones(len(frame), dtype=bool)}
        if not case.startswith(("poster_", "expanded_")):
            pooled = pooled.merge(frame[[*KEY, "graph"]].rename(columns={"graph": case}),
                                  on=KEY, validate="one_to_one")
        for m in models:
            label = "paper" if m in REF else case
            for subset, mask in subsets.items():
                if mask.any():
                    scores.append(dict(case=label, target=target, model=m, subset=subset,
                                       **score(frame.loc[mask], m)))
            for node, rows in frame.groupby("node"):
                by_node.append(dict(case=label, target=target, model=m, node=node, days=len(rows),
                                    anchored=rows.anchored.iloc[0], **metrics(rows.observed, rows[m])))
        for m in models:
            if m != "graph":
                pairs.append(dict(case=case, **contrast(frame, "graph", m)))
    if len(pooled) != len(test):
        raise ValueError("A comparison dropped test days")
    comparisons = [("locations", "original"), ("sensors", "original"), ("both", "original"),
                   ("regional", "original"), ("regional_locations", "locations"),
                   ("all_sources", "both"),
                   ("both", "locations"), ("both", "sensors"), ("both_30d", "both"),
                   ("both", "availability"), *(("both", "without_" + k) for k in SENSORS),
                   *((case, m) for case in PRIMARY[1:] for m in REF)]
    for a, b in comparisons:
        pairs.append(dict(case="all_days", **contrast(pooled, a, b)))
    for target in POSTER:
        original = predictions.loc[predictions["case"].eq("poster_" + target)]
        expanded = predictions.loc[predictions["case"].eq("expanded_" + target)]
        data = original.merge(expanded[[*KEY, "graph"]].rename(columns={"graph": "expanded"}),
                              on=KEY, validate="one_to_one")
        if len(data) != len(original):
            raise ValueError("Poster cases must score identical observations")
        pairs.append(dict(case="poster_" + target, **contrast(data, "expanded", "graph")))
    scores = pd.DataFrame(scores)
    periods = table_one(pooled)
    reference_checks(periods)
    periods.to_csv(out / "table1.csv", index=False, float_format="%.9g")
    reach = influence(pd.DataFrame(by_node))
    rank_checks(reach).to_csv(out / "rank_checks.csv", index=False, float_format="%.9g")
    medians = reach.groupby(["case", "model"], as_index=False).agg(
        median_node_rmse=("rmse", "median"), median_node_kge=("kge", "median"),
        nodes_with_kge=("kge", "count"))
    main = scores.loc[scores.subset.eq("all")].drop(columns="subset").merge(
        medians, on=["case", "model"], validate="one_to_one")
    for name, frame in [("metrics", main), ("subsets", scores), ("comparisons", pd.DataFrame(pairs))]:
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.9g")
    save(reach, out / "by_node.csv.gz")
    print(main.loc[main.model.isin(["graph", *REF]),
                   ["case", "model", "nodes", "days", "rmse", "kge", "nse", "reach_r2"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--graph-only", action="store_true")
    args = parser.parse_args()
    evaluate(args.out, not args.graph_only)
