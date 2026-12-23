"""Generate a portable, network-free comparison and its Markdown companion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import PRIMARY, REF
from .sensors import SENSORS
from .sources import DATA, OUT, ROOT
from .study import check_tables, table

TARGETS = {"sc": "Specific conductance", "ph": "pH", "temperature": "Water temperature",
           "oxygen": "DO concentration"}
NAMES = {"original": "Original reaches", "locations": "Added locations", "sensors": "Same-site sensors",
         "both": "Locations and same-site sensors", "regional": "Off-site gauges",
         "regional_locations": "Locations and off-site gauges", "all_sources": "All sources",
         "both_30d": "Added reaches with ≥30 days", "availability": "Availability flags only"}
REF_NAMES = {"RFminstatdynS": "RF · minimum static + dynamic",
             "RGCNstatdynS": "RGCN · static + dynamic",
             "RFdynS": "RF · dynamic", "RGCNdynS": "RGCN · dynamic",
             "RFstatdynS": "RF · static + dynamic",
             "RGCNminstatdynS": "RGCN · minimum static + dynamic"}
MODELS = {"graph": "RiverNets", "ridge": "Ridge", "ols": "OLS", "elastic": "Elastic Net",
          "spline": "Spline GAM", "forest": "Random forest", "boosting": "Gradient boosting"}
REMOVALS = {"full": "Full model R²", "graph": "Graph term", "annual": "Annual cycle",
            "daily": "Daily cycle", "temperature": "Water temperature", "sc": "Specific conductance",
            "elevation_m": "Elevation", "log_area": "Log upstream area", "log_width": "Log width",
            "slope": "Local slope"}
FIELDS = ["rmse", "kge", "nse", "bias", "reach_r2", "median_node_rmse", "median_node_kge",
          "nodes", "days", "negative"]


def compact(series, fields=FIELDS):
    return {k: round(float(series[k]), 6) if pd.notna(series[k]) else None for k in fields}


def outcomes(path):
    df = pd.read_csv(path / "metrics.csv").set_index(["case", "model"])
    models = {case: compact(df.loc[case, "graph"]) for case in NAMES}
    models.update({model: compact(df.loc["paper", model]) for model in REF})
    poster = {}
    for target in TARGETS:
        case = "poster_" + target
        poster[target] = {m: compact(df.loc[case, m]) for m in MODELS if (case, m) in df.index}
        poster[target]["expanded"] = compact(df.loc["expanded_" + target, "graph"])
    return models, poster


def colorado():
    """Read only the small, archived Analytics Day comparison table."""
    ref = pd.read_csv(ROOT / "results/split_comparison.csv")
    df = ref[ref.split.eq("loo")].set_index(["target", "model"])
    return {t: {"graph": float(df.loc[name, "Graph-Laplacian"].R2),
                "ridge": float(df.loc[name, "Ridge"].R2),
                "nodes": int(df.loc[name, "Graph-Laplacian"].stations)}
            for t, name in TARGETS.items()}


def ablations(out):
    """Compare the two nested fixed-feature experiments on their own eligible rows."""
    archived = pd.read_csv(ROOT / "results/ablation/ablation_results.csv")
    archived = archived.loc[archived.study.isin(["full", "ablation"])]
    terms = {"(all variables)": "full", "graph term": "graph", "annual cycle": "annual",
             "daily cycle": "daily", "Water temperature": "temperature", "Specific conductance": "sc",
             "elevation_m": "elevation_m", "log_upa": "log_area", "log_width": "log_width",
             "local_slope": "slope"}
    new = pd.read_csv(out / "ablation_metrics.csv")
    nested = pd.read_csv(out / "spatial_metrics.csv")
    nested = nested.loc[nested.split.eq("single") & nested.model.eq("graph")].set_index("target")
    results = {"colorado": {}, "delaware": {}}
    for key, label in TARGETS.items():
        old = archived.loc[archived.target.eq(label)]
        rows = new.loc[new.target.eq(key)]
        if (rows.empty or rows.removed.duplicated().any()
                or not rows.nodes.eq(nested.loc[key, "nodes"]).all()
                or not rows.days.eq(nested.loc[key, "days"]).all()):
            raise ValueError(f"Unexpected ablation coverage for {label}")
        results["colorado"][key] = {
            terms[r.variable]: r.R2 if r.study == "full" else r.delta_R2 for r in old.itertuples()}
        results["delaware"][key] = {
            r.removed: r.reach_r2 if r.removed == "full" else r.delta_r2 for r in rows.itertuples()}
    return results


def map_data(out, obs):
    # Equidistant approximation for display only. Analytical snapping uses UTM 18N.
    lines = table("rivers").coordinates.map(json.loads)
    xy = np.vstack(lines)
    origin = np.array([xy[:, 0].min(), xy[:, 1].max()])
    scale = np.array([np.cos(np.deg2rad(xy[:, 1].mean())), -1])
    scale *= 425 / np.ptp(xy[:, 1])

    def project(a):
        return ((np.array(a) - origin) * scale + [21, 14]).round(1).tolist()

    paths = ["M" + " ".join(f"{x},{y}" for x, y in project(line)) for line in lines]
    nodes = table("nodes").set_index("node")
    daily = obs[obs.partition.eq("test")].copy()
    daily["site"] = daily.sites.str.split(",")
    dominant = daily.explode("site").groupby("node").site.agg(lambda x: x.value_counts().index[0])
    names = table("inventory").drop_duplicates("site").set_index("site").name
    by = pd.read_csv(out / "by_node.csv.gz").set_index(["case", "model", "node"])
    tests = []
    for node, site in dominant.items():
        x, y = project(nodes.loc[node, ["lon", "lat"]].to_numpy(float))
        both = by.loc["both", "graph", node]
        tests.append(dict(id=node, site=site, name=names.get(site) if pd.notna(names.get(site)) else site,
                          x=x, y=y, days=int(both.days), anchored=bool(both.anchored),
                          share=round(100*both.error_share, 2), without=round(both.rmse_without, 2),
                          graph=round(both.rmse, 2), ridge=round(by.loc["both", "ridge", node].rmse, 2),
                          forest=round(by.loc["paper", REF[0], node].rmse, 2)))
    original = nodes.loc[obs.loc[obs.partition.eq("train"), "node"].unique()]
    return dict(lines="".join(paths), test=tests, train=project(original[["lon", "lat"]]),
                tributaries=project(table("tributaries")[["lon", "lat"]]),
                gauges=project(table("gauges")[["lon", "lat"]]),
                width=round(project(xy)[np.argmax(xy[:, 0])][0] + 32))


def distributions(out):
    """One paired point per reach for the Figure 2 comparison, including short records."""
    frame = pd.read_csv(out / "by_node.csv.gz").set_index(["case", "model", "node"]).sort_index()
    nodes = frame.loc[("paper", REF[0]), :].index
    result = {}
    for key in [*REF, *NAMES]:
        pair = ("paper", key) if key in REF else (key, "graph")
        rows = frame.loc[pair, :]
        if not rows.index.equals(nodes) or len(rows) != 53 or rows.rmse.isna().any():
            raise ValueError(f"Incomplete paired reach scores for {key}")
        result[key] = {k: [float(v) if pd.notna(v) else None for v in rows[k]]
                       for k in ("rmse", "kge")}
    return result


def period_scores(path):
    scores = pd.read_csv(path / "table1.csv").set_index(["period", "model"])
    fields = ["days", "rmse", "bias", "nse", "kge", "kge_top_10", "kge_bottom_10",
              "kge_bottom_90", "kge_before_2019", "kge_from_2019"]
    return {period: {k: compact(scores.loc[(period, k), :], fields) for k in [*REF[:2], "original", "both"]}
            for period in ("all", "winter", "spring", "summer", "fall")}


def assemble(out):
    check_tables()
    obs = table("observations")
    inv = table("inventory")
    five, poster = outcomes(out)
    loo, poster_loo = outcomes(out / "loo")
    days, _ = outcomes(out / "days")
    split = pd.read_csv(out / "spatial_metrics.csv").set_index(["target", "split", "model"])
    spatial = {t: {s: {m: float(split.loc[(t, s, m), "reach_r2"]) for m in ("graph", "ridge")}
                   for s in ["single", "three", "huc8"]} for t in TARGETS}
    paths = pd.read_csv(out / "connectivity.csv").set_index(["target", "group", "split"])
    connectivity = {t: {g: {s: compact(paths.loc[(t, g, s), :],
                                        ["nodes", "connected", "median_km", "difference", "wins"])
                             for s in ("single", "huc8")}
                        for g in ("all", "connected", "lost", "isolated")} for t in TARGETS}
    groups = {}
    for part, rows in obs.groupby("partition"):
        sites = inv.loc[inv.partition.eq(part)]
        groups[part] = dict(nodes=rows.node.nunique(), days=len(rows), ids=sites.site.nunique(),
                            daily_ids=int(sites.sc_daily.gt(0).sum()), daily_matches=int(sites.sc_daily.sum()),
                            **{k: int(rows[k].notna().sum()) for k in SENSORS},
                            complete=int(rows[SENSORS].notna().all(axis=1).sum()))
    subset = pd.read_csv(out / "subsets.csv").set_index(["case", "model", "subset"])
    controls = {k: {m: compact(subset.loc[(k, m, "all"), :], ["rmse", "reach_r2"])
                    for m in MODELS if (k, m, "all") in subset.index} for k in PRIMARY}
    seasonal = {s: {m: round(float(subset.loc[key + (s,), "rmse"]), 3)
                    for m, key in [("RF", ("paper", REF[0])), ("RGCN", ("paper", REF[1])),
                                   ("original", ("original", "graph")), ("both", ("both", "graph"))]}
                for s in ("winter", "spring", "summer", "fall", "temperature_days")}
    contrasts = pd.read_csv(out / "comparisons.csv")
    pairs = contrasts.loc[contrasts["case"].eq("all_days") & contrasts.right.isin(NAMES)]
    intervals = {}
    for k, path in [("five", out), ("loo", out / "loo"), ("days", out / "days")]:
        results = pd.read_csv(path / "comparisons.csv").set_index(["case", "left", "right"])
        row = results.loc[("all_days", "both", "original"), :]
        intervals[k] = compact(row, ["rmse_change", "lower", "upper", "wins"])
    gauges = pd.read_csv(out / "gauge_check.csv")
    return dict(five=five, loo=loo, days=days, poster=poster, posterLoo=poster_loo, archive=colorado(),
                spatial=spatial, connectivity=connectivity, map=map_data(out, obs), groups=groups, names=NAMES,
                reference=REF_NAMES, targets=TARGETS, models=MODELS, seasonal=seasonal,
                controls=controls, intervals=intervals, changes=pairs.round(4).to_dict(orient="records"),
                gaugeResults=gauges.round(5).to_dict(orient="records"),
                ablation=ablations(out), removals=REMOVALS, distributions=distributions(out),
                periods={"five": period_scores(out), "loo": period_scores(out / "loo"),
                         "days": period_scores(out / "days")})


def build(out, dest=None):
    data = assemble(out)
    dest = dest or out
    dest.mkdir(exist_ok=True, parents=True)
    template = Path(__file__).with_name("comparison.html").read_text()
    encoded = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    # The only external strings are public station IDs and names. Embed them as
    # JSON and render them with textContent, never as active markup.
    page = template.replace("__DATA__", encoded.replace("<", r"\u003c"))
    (dest / "comparison.html").write_text(page)
    (dest / "REPORT.md").write_text(markdown(out, data))


def markdown(out, data):
    return "\n".join(report_lines(out, data)) + "\n"


def report_lines(out, data):
    yield "# Delaware River Basin replication"
    yield ""
    yield ("[Interactive comparison](comparison.html) · [Vector figure](conductance.svg) · "
           "[Methods and server commands](../../delaware/README.md)")
    yield ""
    yield ("The Colorado poster’s main finding carries over to Delaware. Removing the river graph "
           "cost the most accuracy for conductance and pH. Seasonality mattered most for temperature, "
           "and temperature mattered most for dissolved oxygen. The advantage over Ridge shrank "
           "when entire subbasins were held out.")
    yield ""
    primary = data["five"]
    yield (f"On the paper’s full conductance test set, adding 553 site IDs and four same-site variables "
           f"changed RiverNets RMSE from {primary['original']['rmse']:.1f} to "
           f"{primary['both']['rmse']:.1f} µS/cm with the poster’s equal-reach weighting. "
           f"Giving each day equal weight changed the same comparison from "
           f"{data['days']['original']['rmse']:.1f} to {data['days']['both']['rmse']:.1f} µS/cm. "
           "Neither paired interval excludes zero. The monitoring expansion did not produce a "
           "consistent improvement.")
    yield ""
    yield ("![The graph advantage shrinks across subbasins. Changing training weights "
           "has a larger effect than adding monitoring sites.](conductance.png)")
    yield ""
    yield "## Same 18,608 test days, 53 held-out reaches"
    yield ""
    yield ("[Smith et al. (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11500705/) published daily "
           "specific-conductance predictions for the Delaware River Basin. We scored the six spatial series "
           "from the [USGS release](https://doi.org/10.5066/P9GPQDDW) directly. The first two are the "
           "Table 1 models. The paper also evaluates by reach, so its choice can differ from the lowest "
           "pooled RMSE. We reproduced all 90 [Table 1 scores](table1.csv) identifiable from the release "
           "to the reported precision. These include seasonal extremes and the pre-2019 and later "
           "comparisons. The other 20 cells require the original discrete-versus-continuous monitoring "
           "flags, which are absent from the published prediction table.")
    yield ""
    yield ("The RiverNets fits below use calendar season, terrain and watershed attributes. Added locations "
           "contribute training records only. Same-site sensors provide temperature, pH, dissolved oxygen "
           "and discharge at test time when available. The off-site experiment uses separate daily gauges. "
           "Only the original-reaches fit uses neither extra training records nor same-day measurements. "
           "The comparisons match outcomes and dates. They do not isolate architecture because model "
           "inputs and training procedures differ.")
    yield ""
    yield "| Model or RiverNets inputs | RMSE | KGE | NSE | Bias | Reach R² | Median reach RMSE |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for key, name in (REF_NAMES | NAMES).items():
        r = data["five"][key]
        yield (f"| {name} | {r['rmse']:.1f} | {r['kge']:.3f} | {r['nse']:.3f} | "
               f"{r['bias']:+.1f} | {r['reach_r2']:.3f} | {r['median_node_rmse']:.1f} |")
    yield ""
    yield ("Errors and bias are in µS/cm. Lower RMSE and higher KGE, NSE and R² are better. Pooled metrics "
           "give each observed reach-day one vote. Reach R² gives each reach one vote. RiverNets and its "
           "controls were tuned using five training folds with equal weight per reach.")
    yield ""
    yield (f"The linear graph model can predict physically impossible negative conductance. There were "
           f"{int(primary['original']['negative']):,} such predictions on the original reaches and "
           f"{int(primary['both']['negative']):,} with both additions. All scores use the raw predictions. "
           "These fits are research comparisons and would need a nonnegative response model for operational use.")
    yield ""
    yield "### How much do more sensors help?"
    yield ""
    yield "| Training and predictor changes | Five folds | Inner leave-one-out | Equal days, five folds |"
    yield "|---|---:|---:|---:|"
    for k, name in NAMES.items():
        yield (f"| {name} | {data['five'][k]['rmse']:.1f} | {data['loo'][k]['rmse']:.1f} | "
               f"{data['days'][k]['rmse']:.1f} |")
    yield ""
    yield ("All cells are pooled RMSE in µS/cm on the same outer holdout. The first two columns "
           "change only the inner validation strategy. The apparent benefit of added locations "
           "reverses between them. The last column weights reach-days equally during both fitting "
           "and tuning. The first column remains the primary comparison.")
    yield ""
    both = data["days"]["both"]
    effect = data["intervals"]["days"]
    yield (f"With equal weight per reach-day, adding both locations and variables changed pooled RMSE "
           f"from {data['days']['original']['rmse']:.1f} to {both['rmse']:.1f} µS/cm "
           f"(KGE {both['kge']:.3f}, NSE {both['nse']:.3f}). Only {int(effect['wins'])} of 53 "
           f"reaches improved. The paired 95% interval for the change spans {effect['lower']:+.1f} "
           f"to {effect['upper']:+.1f} µS/cm. Changing the training weights had a larger effect "
           "than adding sensors to the poster-weighted model.")
    yield ""
    yield "### Daily monitoring versus occasional samples"
    yield ""
    yield ("Each row fixes the predictor set and changes the available conductance training sites. "
           "The nine-gauge column adds only 4,264 approved daily records. The final column adds "
           "the full 8,052 supplemental reach-days, including those nine gauges. Values are pooled "
           "RMSE in µS/cm. All fits use five inner folds.")
    yield ""
    yield "| Equal weight per | Inputs at prediction | Original sites | Add nine gauges | All added sites |"
    yield "|---|---|---:|---:|---:|"
    inputs = {"original": "No live readings", "sensors": "Same-site readings", "regional": "Off-site gauges"}
    for r in data["gaugeResults"]:
        yield (f"| {r['weight'].title()} | {inputs[r['predictors']]} | {r['original']:.1f} | "
               f"{r['gauges']:.1f} | {r['mixed']:.1f} |")
    yield ""
    yield ("Six of the nine gauges have hundreds of approved daily values. The other three have only "
           "two or three within the date range. [Paired checks](gauge_check.csv) include a reach bootstrap "
           "for the nine-gauge change relative to the original network.")
    yield ""
    yield "### Matched local controls"
    yield ""
    yield ("Pooled RMSE in µS/cm on the full spatial holdout. Each column uses the same eligible "
           "predictors. Models select their own annual harmonics. These are local fits. The forest "
           "below is independent of the archived RF predictions.")
    yield ""
    yield "| Model | Original | Locations | Same-site sensors | Both |"
    yield "|---|---:|---:|---:|---:|"
    for m, label in MODELS.items():
        if m in data["controls"]["original"]:
            values = [f"{data['controls'][k][m]['rmse']:.1f}" for k in PRIMARY]
            yield f"| {label} | " + " | ".join(values) + " |"
    yield ""
    controls = data["controls"]["both"]
    if set(controls) == set(MODELS):
        lowest = min(controls, key=lambda m: controls[m]["rmse"])
        highest = max(controls, key=lambda m: controls[m]["reach_r2"])
        yield (f"With both additions, {MODELS[lowest]} had the lowest local pooled RMSE "
               f"({controls[lowest]['rmse']:.1f} µS/cm). The highest equal-reach R² was "
               f"{controls[highest]['reach_r2']:.3f} for {MODELS[highest]}. These rankings describe "
               "the held-out data. They did not determine which models were fitted.")
        yield ""
    yield "### Paired sensor comparisons using the primary five-fold fits"
    yield ""
    yield "| Comparison | Change in pooled RMSE | 95% interval | Reaches improved |"
    yield "|---|---:|---:|---:|"
    for r in data["changes"]:
        yield (f"| {NAMES[r['left']]} vs {NAMES[r['right']]} | {r['rmse_change']:+.1f} | "
               f"{r['lower']:+.1f} to {r['upper']:+.1f} | {r['wins']} / {r['nodes']} |")
    yield ""
    yield ("Differences are left minus right. The intervals resample whole reaches in pairs 5,000 times. "
           "Spatial dependence and the small number of independent subbasins limit interpretation. "
           "The 30-day screen applies only to added reaches. The availability experiment uses flags "
           "for measured variables and omits their values.")
    yield ""
    yield "### Which observations matter most?"
    yield ""
    main = max(data["map"]["test"], key=lambda r: r["share"])
    yield (f"Reach `{main['id']}` contributes {main['days']:,} test days and "
           f"{main['share']:.1f}% of the squared error with added locations and same-site sensors. "
           f"Its most frequent contributor is {main['site']} ({main['name']}). "
           f"Leaving it out of scoring would give {main['without']:.1f} µS/cm. "
           "It remains in every headline result. [Per-reach scores](by_node.csv.gz) include the "
           "corresponding diagnostic for every reach and model.")
    yield ""
    yield "| Calendar quarter | Paper RF | Paper RGCN | Original reaches | Added sites and same-site sensors |"
    yield "|---|---:|---:|---:|---:|"
    for s in ("winter", "spring", "summer", "fall"):
        r = data["seasonal"][s]
        yield f"| {s.title()} | {r['RF']:.1f} | {r['RGCN']:.1f} | {r['original']:.1f} | {r['both']:.1f} |"
    yield ""
    yield ("The paper defines winter as January through March, followed by the next three calendar quarters. "
           "All cells above are pooled RMSE. [Additional masks](subsets.csv) include the tails, dates before "
           "and from 2019, complete sensor days and disconnected reaches.")
    yield ""
    yield "### What changes when every reach counts equally?"
    yield ""
    a, b = data["five"][REF[0]], data["five"]["RFdynS"]
    yield (f"The dynamic-only RF had the smallest pooled RMSE among the archived models "
           f"({b['rmse']:.1f} µS/cm). Its median reach RMSE was {b['median_node_rmse']:.1f} µS/cm, "
           f"compared with {a['median_node_rmse']:.1f} for the Table 1 RF. Long records can drive "
           "the pooled ranking. The **By reach** view in the [interactive report](comparison.html) "
           "compares empirical distributions of RMSE and KGE as in Figure 2 of the paper.")
    yield ""
    yield ("All 53 reaches have RMSE. Two have just one day, leaving 51 with defined KGE. Among those, "
           "two RF reaches and three RGCN reaches fall below −0.41 for the Table 1 models. Excluding "
           "the two-day reach `896_1` gives one and two respectively, matching the counts in the paper. "
           "We found no explicit record-length rule in the [supporting information]"
           "(https://doi.org/10.1021/acs.est.4c05004.s001). No reach is excluded from the primary "
           "test mask.")
    yield ""
    checks = pd.read_csv(out / "rank_checks.csv")
    paired = checks.loc[checks.left.eq(REF[0]) & checks.right.eq(REF[1])].set_index("min_days")
    yield (f"The Table 1 RF had lower RMSE than the RGCN at {paired.loc[1, 'wins']:.0f} of 53 reaches. "
           f"Our paired two-sided Wilcoxon test gives p = {paired.loc[1, 'p_two_sided']:.3f} "
           f"on all 53, versus {paired.loc[3, 'p_two_sided']:.3f} on the 50 with at least three days. "
           "The article reports p < 0.12. The [rank checks](rank_checks.csv) use archived values, "
           "a normal approximation and continuity correction. They are sensitivity checks with "
           "unadjusted p-values. The article’s exact test settings and exclusions remain uncertain.")
    yield ""
    yield from poster_lines(out, data)
    yield from coverage_lines(out, data)


def poster_lines(out, data):
    yield "## Analytics Day transfer"
    yield ""
    yield ("For the four poster tasks we require the target and its original companion sensors to be "
           "observed on the same reach-day. Conductance uses temperature. Temperature and pH each use "
           "conductance. Dissolved oxygen uses both temperature and conductance. The targets here are "
           "restricted to conductance sampling days. These are daily reconstructions with other measurements "
           "at the prediction site. They do not test a completely unmonitored river.")
    yield ""
    yield ("[![Delaware model comparison and fixed-feature input removals]"
           "(poster_models.png)](poster_models.svg)")
    yield ""
    yield "### Fixed paper holdout, equal-reach R²"
    yield ""
    yield "| Outcome | Reaches | Days | " + " | ".join(MODELS.values()) + " | RiverNets with extra sites |"
    yield "|---|" + "---:|" * (len(MODELS) + 3)
    for t, name in TARGETS.items():
        p = data["poster"][t]
        values = [f"{p[m]['reach_r2']:.3f}" if m in p else "—" for m in [*MODELS, "expanded"]]
        yield f"| {name} | {int(p['graph']['nodes'])} | {int(p['graph']['days']):,} | " + " | ".join(values) + " |"
    yield ""
    if all(m in data["poster"]["sc"] for m in MODELS):
        comparisons = []
        for t in ("sc", "ph"):
            p = data["poster"][t]
            best = max((m for m in MODELS if m != "graph"), key=lambda m: p[m]["reach_r2"])
            comparisons.append(f"{TARGETS[t]} scored {p['graph']['reach_r2']:.3f} with RiverNets "
                               f"and {p[best]['reach_r2']:.3f} with the strongest control ({MODELS[best]}).")
        yield " ".join(comparisons)
        yield ""
    base = data["poster"]["sc"]["graph"]
    paired = data["seasonal"]["temperature_days"]
    yield (f"On precisely the same {int(base['days']):,} conductance days, pooled RMSE is "
           f"{base['rmse']:.1f} µS/cm for the poster-input graph, {paired['RF']:.1f} for the "
           f"paper's headline RF and {paired['RGCN']:.1f} for its headline RGCN. The paper models "
           "did not use same-day water temperature at the target site.")
    yield ""
    yield "### Repeating the spatial stress test"
    yield ""
    yield ("The following Delaware fits use only the original training partition, with nested "
           "leave-one-reach-out tuning. Single-reach and HUC8 tests cover all eligible training "
           "reaches. The middle column pools 20 draws of three reaches, giving each sampled reach "
           "equal total weight. The sample mix can differ between columns.")
    yield ""
    yield "| Outcome | Colorado single | Delaware single | Delaware three | Delaware subbasin |"
    yield "|---|---:|---:|---:|---:|"
    for t, name in TARGETS.items():
        groups = [data["archive"][t], *(data["spatial"][t][s] for s in ("single", "three", "huc8"))]
        yield f"| {name} | " + " | ".join(f"{g['graph']:.3f} / {g['ridge']:.3f}" for g in groups) + " |"
    yield ""
    yield ("Each pair is **graph / Ridge**, scored by equal-reach R². The [Colorado archive]"
           "(../split_comparison.csv) uses hourly records. Similar scores across basins do not "
           "imply identical prediction difficulty. The [nested Delaware results](spatial_metrics.csv) "
           "include the observation counts and other scores.")
    yield ""
    yield "### Does the graph still have a nearby observation?"
    yield ""
    yield ("These conductance results pair exactly the same records in the single-reach and whole-subbasin "
           "tests. A connection is a path along the nontidal river graph to another eligible training "
           "reach. Each R² difference is RiverNets minus Ridge, computed within the indicated group.")
    yield ""
    yield "| Connection to training data | Reaches | One reach out | Whole subbasin out |"
    yield "|---|---:|---:|---:|"
    paths = data["connectivity"]["sc"]
    for k, label in [("connected", "Connected in both"), ("lost", "Disconnected by subbasin holdout"),
                     ("isolated", "Disconnected in both"), ("all", "All eligible reaches")]:
        a, b = paths[k]["single"], paths[k]["huc8"]
        yield f"| {label} | {int(a['nodes'])} | {a['difference']:+.3f} | {b['difference']:+.3f} |"
    yield ""
    a, b = paths["connected"]["single"], paths["connected"]["huc8"]
    yield (f"Among the {int(a['nodes'])} reaches still connected in both tests, the median distance "
           f"to the nearest training reach rose from {a['median_km']:.1f} to {b['median_km']:.1f} km. "
           f"RiverNets still reduced RMSE at {int(b['wins'])} of them in the subbasin test. These are "
           "approximate undirected network distances. The comparison is descriptive because the "
           "training records and selected settings also change. [All outcomes](connectivity.csv) · "
           "[Nearest reaches and errors](spatial_by_node.csv.gz)")
    yield ""
    yield "### Repeating the poster’s input removals"
    yield ""
    yield ("The first row gives equal-reach R² with all available poster features and four annual "
           "harmonics. Subsequent rows show the change after removing one input. Negative values "
           "mean accuracy fell. Every row retunes the penalties in nested leave-one-reach-out tests "
           "on the same Delaware training records. The fixed feature set differs from the one "
           "selected by cross-validation in the spatial comparison above.")
    yield ""
    order = ["temperature", "oxygen", "sc", "ph"]
    yield "| Input removed | Temperature | Dissolved oxygen | Conductance | pH |"
    yield "|---|---:|---:|---:|---:|"
    for k, label in REMOVALS.items():
        row = [data["ablation"]["delaware"][t].get(k) for t in order]
        if any(v is not None for v in row):
            values = ["—" if v is None else f"{v:.3f}" if k == "full" else f"{v:+.3f}" for v in row]
            yield f"| {label} | " + " | ".join(values) + " |"
    yield ""
    delta = data["ablation"]["delaware"]
    yield (f"Removing the graph changed R² by {delta['sc']['graph']:+.3f} for conductance and "
           f"{delta['ph']['graph']:+.3f} for pH. Removing the annual cycle changed temperature R² by "
           f"{delta['temperature']['annual']:+.3f}. Omitting temperature changed dissolved oxygen R² "
           f"by {delta['oxygen']['temperature']:+.3f}. These were also the largest drops for the "
           "corresponding outcomes in Colorado.")
    yield ""
    yield ("A dash means the model never used that input. Daily data cannot resolve the hour-of-day "
           "cycle, and the Delaware data omit channel width. The [full results](ablation_metrics.csv) "
           "and [per-reach errors and settings](ablation_settings.csv.gz) cover every removal. "
           "The interactive report also includes the [original Colorado table]"
           "(../ablation/ablation_results.csv).")
    yield ""
    yield "### Removing sensors on the paper’s conductance holdout"
    yield ""
    s = pd.read_csv(out / "metrics.csv").set_index(["case", "model"])
    original = s.loc[("both", "graph"), :]
    yield ("The reference for this check uses all added locations and all same-site sensors. "
           "Each row removes one input and retunes on training reaches. Positive changes in R² "
           "favor removal. The graph-term check fixes the selected feature set and retunes Ridge.")
    yield ""
    yield "| Removed input | Change in reach R² | Change in pooled RMSE |"
    yield "|---|---:|---:|"
    for k, label in zip(["graph", *SENSORS],
                        ["Graph term", "Temperature", "pH", "Dissolved oxygen", "Discharge"]):
        idx = ("both", "matched_ridge") if k == "graph" else ("without_" + k, "graph")
        row = s.loc[idx, :]
        yield f"| {label} | {row.reach_r2-original.reach_r2:+.3f} | {row.rmse-original.rmse:+.1f} |"
    yield ""


def coverage_lines(out, data):
    groups = data["groups"]
    added = groups["added"]
    manifest = json.loads((DATA / "manifest.json").read_text())
    yield "## What was measured?"
    yield ""
    yield "| Partition | Site IDs | Reaches | Days | Temperature | pH | Oxygen | Discharge | All four |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for k in ("train", "test", "added"):
        row = groups[k]
        yield f"| {k.title()} | " + " | ".join(f"{row[f]:,}" for f in
                                               ("ids", "nodes", "days", *SENSORS, "complete")) + " |"
    yield ""
    yield (f"The {added['ids']} added IDs represent {manifest['new_unique_coordinates']} distinct reported "
           f"coordinate pairs on {added['nodes']} NHD reaches. {added['daily_ids']} IDs have "
           f"{added['daily_matches']:,} approved daily conductance matches. Other records are discrete "
           "samples. The median added reach has four observed days. Identifiers, coordinates and reaches "
           "are different measures of coverage. [Site inventory](../../data/delaware/inventory.csv.gz) "
           "distinguishes retrieved daily values and samples.")
    yield ""
    gauges = table("gauges")
    external = table("offsite")
    test = table("observations")
    test = test.loc[test.partition.eq("test")]
    counts = {k: test.date.isin(external.loc[external[k].notna(), "date"]).sum()
              for k in ("discharge", "temperature")}
    yield (f"The separate off-site sensitivity uses {len(gauges)} additional USGS gauges on "
           f"{gauges.comid.nunique()} flowlines. They supply regional discharge for {counts['discharge']:,} "
           f"test days and temperature for {counts['temperature']:,}. No conductance from this gauge "
           "set enters the analysis. Coverage means at least one external gauge reported that day. "
           "A reporting gauge may be far from the prediction site.")
    yield ""
    yield ("The article's full predictor archive was not used. The 18 fixed StreamCat watershed attributes "
           "include static land-cover snapshots. They cannot reproduce the paper's historical meteorology, "
           "land-use changes or deicing predictors. This is a spatial reconstruction, with no claim about "
           "forecasting future dates. Three test reaches have no route to a training label after tidal "
           "links are removed. Their predictions retain the global regression and have zero local offset.")
    yield ""
    yield ("The original contributor column has 1,579 distinct strings, some listing multiple sites. "
           "Splitting and deduplicating gives 1,570 individual IDs. The added sites were screened "
           "against those IDs. We use the archived responses for the entire original sample.")
    yield ""
    yield ("[Full metrics](metrics.csv) · [Paired differences](comparisons.csv) · [Selected settings]"
           "(settings.csv.gz) · [Predictions](predictions.csv.gz) · [Validation sensitivity](loo/metrics.csv)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--dest", type=Path, help="Optional separate report destination")
    args = parser.parse_args()
    build(args.out, args.dest)
