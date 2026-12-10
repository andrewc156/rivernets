"""Score saved outer holdouts and render graph-field diagnostics without fitting models."""
import json
import time
from pathlib import Path
from urllib.parse import quote

import networkx as nx
import numpy as np
import pandas as pd

from .data import UNITS

METRICS = ("nse", "r2", "kge_2009", "r", "alpha", "beta", "rmse", "mae", "bias")
KEY = ["fold", "node", "time"]
OK = {"ok", "success", "converged", "fallback"}


def metrics(observed, predicted, weights=None):
    """Weighted population moments in the original units; undefined scores are NaN."""
    y, p = np.asarray(observed, float), np.asarray(predicted, float)
    out = dict.fromkeys(METRICS, np.nan)
    if not len(y):
        return out
    if y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Scoring requires identical finite observation/prediction masks")
    w = np.full(len(y), 1 / len(y)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    ym, pm = w @ y, w @ p
    sy = np.sqrt(w @ ((y - ym) ** 2))
    sp = np.sqrt(w @ ((p - pm) ** 2))
    err = p - y
    mse = w @ (err**2)
    out.update(rmse=np.sqrt(mse), mae=w @ np.abs(err), bias=w @ err)
    tol_y = 1e-12 * max(1., np.max(np.abs(y)))
    tol_p = 1e-12 * max(1., np.max(np.abs(p)))
    if abs(ym) > tol_y:
        out["beta"] = pm / ym
    if len(y) >= 2 and sy > tol_y:
        out.update(nse=1 - mse / sy**2, r2=1 - mse / sy**2, alpha=sp / sy)
        if sp > tol_p:
            r = np.clip((w * (y - ym)) @ (p - pm) / (sy * sp), -1., 1.)
            out.update(r=r, kge_2009=1 - np.linalg.norm(
                [r - 1, out["alpha"] - 1, out["beta"] - 1]))
    return out


def paired_observations(a, b):
    """Fail closed on a row mismatch; a dropped observation changes all efficiencies."""
    x = a.set_index(KEY).sort_index()
    z = b.set_index(KEY).sort_index()
    if (not x.index.is_unique or not z.index.is_unique or not x.index.equals(z.index)
            or not np.array_equal(x.y_true, z.y_true)):
        raise ValueError("Models have different held-out station/hour observations")
    return pd.DataFrame({"y_true": x.y_true, "candidate": x.y_pred, "control": z.y_pred,
                         "valid": x.valid & z.valid}).reset_index()


def bootstrap_rmse(pairs, reps, seed):
    """Paired two-stage resampling of nodes and their observed UTC seven-day blocks."""
    if not pairs.valid.all() or pairs.node.nunique() < 3 or reps < 2:
        return np.nan, np.nan
    blocks = pairs.assign(week=pairs.time.dt.floor("7D"),
                          sq1=(pairs.candidate - pairs.y_true)**2,
                          sq0=(pairs.control - pairs.y_true)**2)
    sums = blocks.groupby(["node", "week"]).agg(
        n=("time", "size"), ss1=("sq1", "sum"), ss0=("sq0", "sum"))
    groups = [g.to_numpy() for _, g in sums.groupby(level=0)]
    if max(map(len, groups)) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(reps):
        delta = []
        for j in rng.integers(len(groups), size=len(groups)):
            a = groups[j]
            n, ss1, ss0 = a[rng.integers(len(a), size=len(a))].sum(axis=0)
            delta.append(np.sqrt(ss1 / n) - np.sqrt(ss0 / n))
        boot.append(np.mean(delta))
    return tuple(np.quantile(boot, [.025, .975]))


def _read_pred(file):
    df = pd.read_csv(file)
    if df.empty or df[KEY + ["target", "unit", "model", "status"]].isna().any().any():
        raise ValueError(f"Missing/empty task identifiers in {file}")
    df["time"] = pd.to_datetime(df.time, utc=True, format="mixed", errors="raise")
    if (df.duplicated(KEY).any() or not np.isfinite(df.y_true).all()
            or not df.time.eq(df.time.dt.floor("h")).all()):
        raise ValueError(f"Invalid held-out hours in {file}")
    df["valid"] = df.status.astype(str).str.lower().isin(OK) & np.isfinite(df.y_pred)
    df["fallback"] = df.fallback.astype(str).str.lower().isin(["1", "true", "1.0"]) | df.status.eq("fallback")
    return df.sort_values(KEY)


def _coverage(df):
    return dict(n_obs=len(df), n_pred=int(df.valid.sum()), n_fallback=int((df.valid & df.fallback).sum()),
                coverage=float(df.valid.mean()))


def _strict_scores(df, weights=None):
    if not df.valid.all():
        return dict.fromkeys(METRICS, np.nan)
    return metrics(df.y_true, df.y_pred, weights)


def _time_diagnostics(g, threshold):
    if not g.valid.all():
        return {}
    q = g.set_index("time").sort_index()
    use = q.y_true >= threshold
    gap = q.index.to_series().diff().eq(pd.Timedelta(hours=1))
    obs_diff, pred_diff = q.y_true.diff().where(gap), q.y_pred.diff().where(gap)
    vals = dict(high_threshold=threshold, high_hours=int(use.sum()),
                high_bias=(q.y_pred[use] - q.y_true[use]).mean(),
                observed_hourly_change=obs_diff.abs().mean(), predicted_hourly_change=pred_diff.abs().mean(),
                observed_abs_second_difference=obs_diff.diff().abs().mean(),
                predicted_abs_second_difference=pred_diff.diff().abs().mean())
    # Positive lag means the prediction follows the observation by that many hours.
    correlation = {}
    for lag in (0, -1, 1, -3, 3, -6, 6):
        p = q.y_pred.reindex(q.index + pd.Timedelta(hours=lag)).to_numpy()
        mask = np.isfinite(p)
        if mask.sum() >= 12:
            r = metrics(q.y_true.to_numpy()[mask], p[mask])["r"]
            if np.isfinite(r):
                correlation[lag] = r
    if correlation:
        vals["peak_corr_lag_hours"] = max(correlation, key=correlation.get)
        vals["lag_peak_corr"] = max(correlation.values())
    return vals


def _calendar_groups(g, threshold):
    seasons = np.array(["DJF", "MAM", "JJA", "SON"])
    periods = {"utc_season": seasons[(g.time.dt.month.to_numpy() % 12) // 3],
               "utc_hour": g.time.dt.hour.to_numpy()}
    if np.isfinite(threshold):
        periods["training_q90"] = np.where(g.y_true >= threshold, "high", "ordinary")
    for kind, labels in periods.items():
        for label, subset in g.groupby(labels):
            yield dict(period_type=kind, period=label, **_coverage(subset), **_strict_scores(subset))


def _field_rows(field_file, nodes, edges, scale, tol):
    f = pd.read_csv(field_file)
    f["time"] = pd.to_datetime(f.time, utc=True, format="mixed")
    if "g_std" not in f:
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{field_file} lacks a positive training target scale")
        f["g_std"] = f.g / scale
    if f.duplicated(["time", "node"]).any():
        raise ValueError(f"Duplicate node/time in {field_file}")
    e = edges[["source", "target", "length_km", "barrier"]].reset_index(drop=True)
    summaries, edge_rows, runs = [], [], []
    previous, streak = None, np.zeros(len(e), int)
    longest = np.zeros(len(e), int)
    for instant, sample in f.groupby("time", sort=True):
        sample = sample.set_index("node")
        if set(sample.index) != set(nodes.node):
            raise ValueError(f"Incomplete diagnostic graph at {instant} in {field_file}")
        physical = sample.g.loc[e.target].to_numpy() - sample.g.loc[e.source].to_numpy()
        difference = sample.g_std.loc[e.target].to_numpy() - sample.g_std.loc[e.source].to_numpy()
        if not np.isfinite(difference).all():
            raise ValueError(f"Nonfinite spatial field in {field_file}")
        fused = np.abs(difference) <= tol
        continuous = previous is not None and instant - previous == pd.Timedelta(hours=1)
        streak = np.where(fused, streak + 1 if continuous else 1, 0)
        longest = np.maximum(longest, streak)
        previous = instant
        plateaus = nx.Graph()
        plateaus.add_nodes_from(sample.index)
        plateaus.add_edges_from(zip(e.source[fused], e.target[fused]))
        sizes = sorted((len(c) for c in nx.connected_components(plateaus)), reverse=True)
        summaries.append(dict(time=instant, fused_edge_fraction=fused.mean(), largest_plateau_nodes=sizes[0],
                              n_plateaus=len(sizes), plateau_sizes=",".join(map(str, sizes)),
                              median_abs_jump=np.median(np.abs(physical)), max_abs_jump=np.max(np.abs(physical))))
        gradients = physical / e.length_km.where(e.length_km > 0).to_numpy()
        edge_rows.append(e.assign(time=instant, difference=physical, standardized_difference=difference,
                                  gradient_per_km=gradients, fused=fused))
    if not f.empty:
        runs = e.assign(longest_observed_fused_hours=longest)
    return f, pd.DataFrame(summaries), pd.concat(edge_rows, ignore_index=True), runs


def _graph_tables(root):
    nodes = pd.read_csv(root / "nodes.csv")
    if "lon" not in nodes:
        nodes = nodes.rename(columns={"longitude": "lon", "latitude": "lat"})
    edges = pd.read_csv(root / "edges.csv")
    if not (edges.source.isin(nodes.node).all() and edges.target.isin(nodes.node).all()):
        raise ValueError("Diagnostic edge endpoints must be physical node IDs")
    if "barrier" not in edges:
        edges["barrier"] = False
    edges["barrier"] = edges.barrier.astype(str).str.lower().isin(["1", "true", "1.0"])
    graph = nx.from_pandas_edgelist(edges, "source", "target", "length_km", create_using=nx.DiGraph)
    graph.add_nodes_from(nodes.node)
    return nodes, edges, graph


def _field_distances(graph, info, nodes):
    train = set(info.loc[info.role.isin(["train", "training", "monitored"]), "node"])
    if not train:
        return {}
    distances = nx.multi_source_dijkstra_path_length(graph.to_undirected(), train, weight="length_km")
    return {int(n): distances.get(n, np.inf) for n in nodes}


def _plot_target(folder, target, nodes, edges, graph, examples):
    """Fixed station and snapshot chosen by ID and UTC time; shared axes within target."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    if not examples:
        return
    folder.mkdir(parents=True, exist_ok=True)
    coords = nodes.set_index("node")[["lon", "lat"]]
    seg = np.stack([coords.loc[edges.source], coords.loc[edges.target]], axis=1)
    route = nx.dag_longest_path(graph, weight="length_km")
    path_km = np.r_[0., np.cumsum([graph[a][b]["length_km"] for a, b in zip(route, route[1:])])]
    edge_by_pair = edges.set_index(["source", "target"])
    present = [d for d in examples.values() if d.get("sample") is not None]
    # Map and trace axes are shared across models for this target.
    def extent(arrays):
        a = np.concatenate([np.asarray(x).ravel() for x in arrays])
        a = a[np.isfinite(a)]
        if not len(a):
            return (0., 1.)
        lo, hi = float(a.min()), float(a.max())
        return (lo, hi) if hi > lo else (lo - 0.5, hi + 0.5)
    if present:
        ybounds = extent([d["sample"].y_pred for d in present])
        gbounds = extent([d["sample"].g for d in present])
        diffbounds = extent([d["edge"].difference for d in present])
        gradbounds = extent([d["edge"].gradient_per_km for d in present])
    traces = [d["trace"] for d in examples.values() if d.get("trace") is not None]
    trace_bounds = extent([t[["y_true", "y_pred"]].to_numpy() for t in traces]) if traces else (0., 1.)
    for model, diag in examples.items():
        unit, trace, sample = diag["unit"], diag.get("trace"), diag.get("sample")
        fig, axs = plt.subplots(2, 4, figsize=(16, 7.5), layout="constrained")
        figures = axs.ravel()
        if sample is not None:
            instant = sample.time.iloc[0]
            observations = sample.set_index("node").reindex(coords.index)
            erows = diag["edge"]
            for ax, column, bounds, title in zip(figures[:2], ["y_pred", "g"], [ybounds, gbounds],
                                                   ["Predicted value", "Regularized field"]):
                ax.add_collection(LineCollection(seg, colors=".72", linewidths=.8))
                norm = Normalize(*bounds)
                roles = observations.role.replace({"training": "train", "test": "heldout",
                                                    "held_out": "heldout", "held-out": "heldout"})
                for role, marker, size in [("unobserved", "o", 17), ("train", "s", 25), ("heldout", "*", 110)]:
                    pick = roles.eq(role) if role != "unobserved" else ~roles.isin(["train", "heldout"])
                    ax.scatter(coords.lon[pick], coords.lat[pick], c=observations[column][pick], s=size,
                               cmap="viridis", norm=norm, marker=marker, linewidths=.4, edgecolors="black", zorder=3)
                fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), ax=ax, shrink=.65, label=unit)
                ax.set_title(title)
            for ax, col, bounds, label in zip(figures[2:4], ["difference", "gradient_per_km"],
                                                [diffbounds, gradbounds], [unit, f"{unit}/km"]):
                lim = max(abs(bounds[0]), abs(bounds[1]), 1e-12)
                lc = LineCollection(seg, cmap="coolwarm", norm=Normalize(-lim, lim), linewidths=2)
                lc.set_array(erows[col].to_numpy())
                ax.add_collection(lc)
                ax.autoscale()
                fig.colorbar(lc, ax=ax, shrink=.65, label=label)
                ax.set_title("Downstream field change" if col == "difference" else "Field gradient")
            for ax in figures[:4]:
                ax.set_aspect(1 / np.cos(np.radians(coords.lat.mean())))
                ax.set(xlabel="Longitude", ylabel="Latitude")
            figures[0].legend(handles=[Line2D([], [], marker=m, ls="", color=".25", label=l)
                                      for m, l in [("s", "Training"), ("*", "Held out"), ("o", "Unobserved")]],
                              fontsize=7)
            ax = figures[4]
            ax.plot(path_km, observations.loc[route, "g"], color="#286477", marker=".", lw=1.3)
            ax.set(ylim=gbounds, xlabel="Downstream distance (km)", ylabel=f"Field ({unit})",
                   title="Longest directed path")
            for i, n in enumerate(route):
                if graph.in_degree(n) > 1:
                    ax.axvline(path_km[i], color=".75", ls=":", linewidth=.7)
                if i and edge_by_pair.loc[(route[i-1], n), "barrier"]:
                    ax.axvline((path_km[i-1] + path_km[i])/2, color="#af542b", ls="--", linewidth=.8)
            grid = figures[5].get_subplotspec().subgridspec(2, 1)
            figures[5].remove()
            for pos, col, bounds, label in [(0, "difference", diffbounds, f"Change ({unit})"),
                                            (1, "gradient_per_km", gradbounds, f"Gradient ({unit}/km)")]:
                ax = fig.add_subplot(grid[pos])
                ax.hist(erows[col].dropna(), bins=np.linspace(*bounds, 17), color="#286477")
                ax.set(xlabel=label, ylabel="Reaches")
            fig.suptitle(f"{target} | {model} | {instant:%Y-%m-%d %H:%M} UTC", fontsize=13)
        else:
            for ax in figures[:6]:
                ax.set_visible(False)
            fig.suptitle(f"{target} | {model} | no successful field at the selected fold")
        if trace is not None:
            a = trace.set_index("time").sort_index()
            grid = pd.date_range(a.index[0], a.index[0] + pd.Timedelta(hours=167), freq="h")
            first = a.reindex(grid)
            ax = figures[6]
            ax.plot(grid, first.y_true, label="Observed", color="#292929", lw=1)
            ax.plot(grid, first.y_pred, label="Predicted", color="#277182", lw=1)
            ax.legend(fontsize=7)
            ax.tick_params(axis="x", labelrotation=35)
            ax.set(ylabel=unit, xlabel="UTC date", title=f"First week at node {int(a.node.iloc[0])}",
                   ylim=trace_bounds)
            ax = figures[7]
            ax.scatter(a.y_true, a.y_pred, s=5, alpha=.25, rasterized=True)
            ax.plot(trace_bounds, trace_bounds, "--", lw=1, color=".45")
            ax.set(xlim=trace_bounds, ylim=trace_bounds, xlabel=f"Observed ({unit})",
                   ylabel=f"Predicted ({unit})", title="Held-out hourly pairs")
        else:
            for ax in figures[6:]:
                ax.set_visible(False)
        fig.savefig(folder / (quote(str(model), safe="") + ".pdf"))
        plt.close(fig)


def _discover(root):
    tasks = {}
    for directory in sorted({p.parent for p in root.rglob("predictions.csv.gz")}):
        meta_file = directory / "metadata.json"
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        row = pd.read_csv(directory / "predictions.csv.gz", nrows=1)
        if len(row) != 1:
            raise ValueError(f"Missing expected holdout rows in {directory}")
        target, model, fold = row.loc[0, ["target", "model", "fold"]]
        if meta.get("model", model) != model or meta.get("target", target) != target:
            raise ValueError(f"Conflicting task labels in {directory}")
        group = tasks.setdefault((target, model), {})
        if fold in group:
            raise ValueError(f"Duplicate output for {target} {model} fold {fold}")
        group[fold] = (directory, meta)
    return tasks


def _frames(group):
    return pd.concat([_read_pred(directory / "predictions.csv.gz") for directory, _ in group.values()],
                     ignore_index=True)


def _planned_rows(root, target, fold_plan):
    """Use the pre-fit eligibility archive even when an entire outer fold is missing."""
    file = root / "eligibility" / (target.lower().replace(" ", "_") + ".csv.gz")
    source = pd.read_csv(file, usecols=["node", "time", "y"]).rename(columns={"y": "y_true"})
    source["time"] = pd.to_datetime(source.time, utc=True, format="mixed", errors="raise")
    outer = {int(node) for node in fold_plan[target]}
    source = source.loc[source.node.isin(outer)].copy()
    source["fold"] = source.node
    if set(source.node) != outer or source.duplicated(KEY).any() or not np.isfinite(source.y_true).all():
        raise ValueError(f"Invalid expected outer evaluation rows in {file}")
    return {fold: g[KEY + ["y_true"]] for fold, g in source.groupby("fold")}


def _check_and_pad(rows, reference, base):
    """Count omitted hours against the predeclared denominator. Corrupt truth is fatal."""
    truth = reference.set_index(KEY).sort_index()
    if rows.empty:
        return truth.reset_index().assign(valid=False, y_pred=np.nan, fallback=False, status="missing_task", **base)
    obs = rows.set_index(KEY).sort_index()
    if (not obs.index.is_unique or len(obs.index.difference(truth.index))
            or not np.array_equal(obs.y_true, truth.loc[obs.index].y_true)):
        raise ValueError(f"Unexpected station/hour or observed value in {base['target']} / {base['model']}")
    missing = truth.loc[truth.index.difference(obs.index)].reset_index()
    if len(missing):
        missing["status"] = np.where(missing.fold.isin(rows.fold), "missing_observation", "missing_task")
        missing = missing.assign(valid=False, y_pred=np.nan, fallback=False, **base)
        rows = pd.concat([rows, missing], ignore_index=True)
    return rows.sort_values(KEY)


def generate_report(run_dir, *, plateau_tolerance=.01, bootstrap_reps=500, seed=1729):
    """Build analysis from saved predictions. Spatial diagnostics are native-graph fields."""
    root = Path(run_dir)
    report = root / "report"
    report.mkdir(exist_ok=True)
    nodes, edges, graph = _graph_tables(root)
    tasks = _discover(root)
    station, summary, periods, pairs, paired_node, field_stats, plateau_runs = [], [], [], [], [], [], []
    failures, costs, trials = [], [], []
    manifest = json.loads((root / "manifest.json").read_text()) if (root / "manifest.json").exists() else {}
    cfg = manifest.get("config", {})
    plan = json.loads((root / "folds.json").read_text()) if (root / "folds.json").exists() else {}
    targets = sorted(cfg.get("targets", {t for t, _ in tasks}))
    if not targets:
        raise ValueError(f"No declared tasks or saved holdouts in {root}")
    plot_seconds = 0.
    for target in targets:
        models = sorted(cfg.get("models", [m for t, m in tasks if t == target]))
        expected = _planned_rows(root, target, plan) if plan else {}
        if not expected:
            for model in models:
                for fold, (folder, _) in tasks.get((target, model), {}).items():
                    if fold not in expected:
                        expected[fold] = _read_pred(folder / "predictions.csv.gz")[KEY + ["y_true"]]
        if not expected:
            raise ValueError(f"No predeclared evaluation mask or completed output for {target}")
        reference = pd.concat(expected.values(), ignore_index=True)
        # Select examples from fold IDs, without using scores or success.
        example_fold = min(expected)
        examples = {}
        scheduled_times = {}
        for model in models:
            group = tasks.get((target, model), {})
            delta = []
            parts = []
            near, threshold_by_fold = {}, {}
            dst = report / "fields" / quote(target, safe="") / quote(model, safe="")
            for fold, (folder, meta) in group.items():
                part = _read_pred(folder / "predictions.csv.gz")
                if (part.fold.nunique() != 1 or part.node.nunique() != 1
                        or not part[["target", "model", "unit"]].nunique().eq(1).all()):
                    raise ValueError(f"Expected one held-out node, target and model in {folder}")
                parts.append(part)
                cost = {k: v for k, v in meta.items() if k in (
                    "status", "fit_seconds", "predict_seconds", "peak_rss_mb", "seconds", "error")}
                cost.update({k: v for k, v in meta.get("outer_solver", {}).items() if k in (
                    "objective", "iterations", "primal_residual", "dual_residual", "duality_gap")})
                costs.append(dict(**cost, target=target, model=model, fold=fold))
                for file in sorted((folder / "trials").glob("*.json")):
                    trial = json.loads(file.read_text())
                    trials.append(dict(target=target, model=model, fold=fold, trial=trial["trial"],
                                       stage=trial["stage"], status=trial["status"], inner_mse=trial["score"],
                                       elapsed_seconds=trial["seconds"], peak_rss_mb=trial["peak_rss_mb"],
                                       selected=trial["params"] == meta.get("selected_params"),
                                       coarse_boundary=meta.get("coarse_boundary"),
                                       params=json.dumps(trial["params"], sort_keys=True)))
                threshold = meta.get("event_threshold")
                threshold_by_fold[fold] = float(threshold) if threshold is not None else np.nan
                field_file = folder / "field.csv.gz"
                if fold == example_fold:
                    ex = examples[model] = dict(unit=part.unit.iloc[0], trace=part.assign(
                        y_pred=part.y_pred.where(part.valid)), sample=None)
                if field_file.exists() and part.valid.any():
                    f, stats, ed, runs = _field_rows(field_file, nodes, edges,
                                                     meta.get("target_scale", np.nan), plateau_tolerance)
                    times = tuple(stats.time)
                    if scheduled_times.setdefault(fold, times) != times:
                        raise ValueError(f"Different diagnostic hours for {target} fold {fold}")
                    field_stats.append(stats.assign(target=target, model=model, fold=fold))
                    plateau_runs.append(runs.rename(columns={"target": "downstream"}).assign(
                        target=target, model=model, fold=fold))
                    dst.mkdir(exist_ok=True, parents=True)
                    ed.to_csv(dst / f"fold_{quote(str(fold), safe='')}_edges.csv.gz", index=False)
                    snapshot = f[f.time == f.time.min()]
                    near.update(_field_distances(graph, snapshot, part.node.unique()))
                    if fold == example_fold:
                        ex.update(sample=snapshot, edge=ed.loc[ed.time == snapshot.time.iloc[0]])
            rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
            unit = rows.unit.unique() if len(rows) else [UNITS[target]]
            if len(unit) != 1 or (target in UNITS and unit[0] != UNITS[target]):
                raise ValueError(f"Inconsistent units for {target}: {unit}")
            base = dict(target=target, model=model, unit=unit[0])
            missing = sorted(set(expected) - set(group))
            rows = _check_and_pad(rows, reference, base)
            for status, sub in rows.groupby("status"):
                failures.append(dict(**base, status=status, **_coverage(sub)))
            station_frame = []
            for (fold, node), g in rows.groupby(["fold", "node"]):
                prefix = dict(**base, fold=fold, node=node)
                threshold = threshold_by_fold.get(fold, np.nan)
                result = dict(**prefix, nearest_training_km=near.get(node, np.nan), **_coverage(g),
                              **_strict_scores(g), **_time_diagnostics(g, threshold))
                station_frame.append(result)
                periods.extend(dict(**prefix, **x) for x in _calendar_groups(g, threshold))
            station.extend(station_frame)
            s = pd.DataFrame(station_frame)
            weights = 1 / rows.groupby("node").y_true.transform("size").to_numpy()
            complete = rows.valid.all()
            line = dict(**base, nodes=len(s), **_coverage(rows), complete=bool(complete))
            line.update({"pooled_" + k: v for k, v in _strict_scores(rows, weights).items()})
            for name in METRICS:
                valid = s[name].dropna()
                line["defined_nodes_" + name] = len(valid)
                for stat, v in [("macro", valid.mean()), ("median", valid.median()),
                                ("p25", valid.quantile(.25)), ("p75", valid.quantile(.75))]:
                    line[stat + "_" + name] = v if complete else np.nan
            summary.append(line)
            default_control = "spacetime_quadratic" if model.startswith("spacetime_") else "quadratic"
            control_names = {meta.get("control_model", default_control) for _, meta in group.values()} or {default_control}
            if len(control_names) != 1:
                raise ValueError(f"Inconsistent quadratic control for {model}")
            control = control_names.pop()
            if control == model:
                continue
            if (target, control) not in tasks:
                pairs.append(dict(**base, control=control, status="control_not_run"))
                continue
            ctrl = _frames(tasks[target, control])
            if set(ctrl.fold) != set(group) or missing:
                pairs.append(dict(**base, control=control, status="missing_fold"))
                continue
            ctrl = _check_and_pad(ctrl, reference, {**base, "model": control})
            paired = paired_observations(rows, ctrl)
            for node, g in paired.groupby("node"):
                new = _strict_scores(g.rename(columns={"candidate": "y_pred"}))
                old = _strict_scores(g.rename(columns={"control": "y_pred"}))
                diff = {"delta_" + k: new[k] - old[k] for k in METRICS}
                delta.append(dict(**base, control=control, node=node, n_obs=len(g),
                                  complete=bool(g.valid.all()), **diff))
            paired_node.extend(delta)
            if not paired.valid.all():
                pairs.append(dict(**base, control=control, status="incomplete_predictions"))
                continue
            ds = pd.DataFrame(delta)
            better = ds.delta_rmse < -1e-10
            worse = ds.delta_rmse > 1e-10
            w = 1 / paired.groupby("node").y_true.transform("size").to_numpy()
            lo, hi = bootstrap_rmse(paired, bootstrap_reps, seed)
            mb = metrics(paired.y_true, paired.candidate, w)
            mc = metrics(paired.y_true, paired.control, w)
            pairs.append(dict(**base, control=control, status="ok", nodes=len(ds), hours=len(paired),
                              stations_lower_rmse=int(better.sum()), stations_higher_rmse=int(worse.sum()),
                              delta_macro_rmse=ds.delta_rmse.mean(), delta_macro_nse=ds.delta_nse.mean(),
                              delta_pooled_nse=mb["nse"]-mc["nse"],
                              delta_pooled_kge=mb["kge_2009"]-mc["kge_2009"],
                              ci025_delta_macro_rmse=lo, ci975_delta_macro_rmse=hi))
        start = time.perf_counter()
        _plot_target(report / "figures" / quote(target, safe=""), target, nodes, edges, graph, examples)
        plot_seconds += time.perf_counter() - start
    def save(items, name):
        table = pd.DataFrame(items) if not items or not isinstance(items[0], pd.DataFrame) else pd.concat(items)
        table.to_csv(report / name, index=False)
        return table
    stations = save(station, "station_metrics.csv")
    sm = save(summary, "aggregate_metrics.csv")
    ps = save(pairs, "paired_summary.csv")
    diffs = save(paired_node, "paired_station_deltas.csv")
    save(periods, "period_metrics.csv")
    save(failures, "coverage_status.csv")
    fs = save(field_stats, "field_metrics.csv")
    save(plateau_runs, "plateau_duration.csv")
    save(costs, "runtime_memory.csv")
    save(trials, "tuning.csv")
    _write_summary(report, sm, ps, diffs, fs, stations, plateau_tolerance, bootstrap_reps, cfg)
    info = dict(targets=targets, models_and_targets=len(sm), fully_scored=int(sm.complete.sum()),
                plotting_seconds=plot_seconds, bootstrap_reps=bootstrap_reps,
                plateau_tolerance_standardized=plateau_tolerance, seed=seed)
    (report / "report.json").write_text(json.dumps(info, indent=2))
    return info


def _write_summary(report, agg, pairs, paired_nodes, fields, stations, tol, reps, cfg):
    profile = cfg.get("profile", "saved run")
    description = ("This smoke run checks the software on a small hourly subset. Scores and examples "
                   "describe this subset only." if profile == "smoke" else
                   "Scores describe the configured observation window and outer station folds.")
    paragraphs = [f"# Hourly water-quality reconstruction ({profile})", "", description, "",
        "Scores use held-out node-hours in original target units. Each station contributes equal total weight "
        "to the pooled metrics. The macro columns average independently computed station scores. Undefined "
        "station metrics are counted separately. Scores for a family with incomplete coverage are blank.",
        "",
        "NSE and test R² both use squared error relative to the evaluated observed mean. KGE (2009) uses "
        "Pearson correlation, the population standard deviation ratio (predicted / observed), and the mean "
        "ratio, with ddof=0. Near-zero denominators (≤ 1e−12 times the larger of one and the largest "
        "absolute observation or prediction in the corresponding series) are undefined. Bias is predicted "
        "minus observed. Positive lag denotes a delayed prediction. Correlations at the predeclared lags "
        "use exact UTC hour matches. Training-fold 90th percentile thresholds define high events.", "",
        f"The paired interval resamples stations with replacement and then the stations’ observed seven-day "
        f"UTC blocks with replacement ({reps} replicates, fixed predictions). Intervals require three stations "
        "and multiple blocks. Spatially related stations and repeated tuning limit inference.", "",
        "Exploratory rankings use mean station squared error (equivalently, equal-station pooled RMSE). "
        "These outer-fold rankings do not estimate the performance of selecting the winner.", ""]
    for target, s in agg.groupby("target"):
        paragraphs.append(f"## {target}")
        incomplete = s.loc[~s.complete]
        if len(incomplete):
            coverage = ", ".join(f"{r.model} ({r.coverage:.1%})" for r in incomplete.itertuples())
            paragraphs += ["", f"Families with incomplete prediction coverage include {coverage}."]
        s = s.loc[s.complete].sort_values("pooled_rmse")
        if s.empty:
            paragraphs += ["", "No model covered every expected observation.", ""]
            continue
        best = s.iloc[0]
        fmt = lambda x: f"{x:.4g}" if np.isfinite(x) else "undefined"
        paragraphs += ["", f"{best.model} had the lowest pooled RMSE ({best.pooled_rmse:.4g} {best.unit}) "
                       f"over {int(best.nodes)} nodes and {int(best.n_obs)} held-out node-hours. Its pooled "
                       f"NSE was {fmt(best.pooled_nse)} and its KGE was {fmt(best.pooled_kge_2009)}."]
        if len(pairs):
            valid = pairs[(pairs.target == target) & pairs.status.eq("ok")]
            if len(valid):
                penalties = valid.loc[~valid.model.isin(["network_idw", "no_graph"])]
                candidates = penalties if len(penalties) else valid
                p = candidates.sort_values("delta_macro_rmse").iloc[0]
                group = "graph penalties" if len(penalties) else "available comparisons"
                paragraphs += [f"Among {group}, {p.model} had the lowest paired macro RMSE change "
                               f"({p.delta_macro_rmse:+.4g} {best.unit} against {p.control}), with lower "
                               f"RMSE at {int(p.stations_lower_rmse)}/{int(p.nodes)} nodes."]
                changes = paired_nodes[(paired_nodes.target == target) & (paired_nodes.model == p.model)]
                if len(changes):
                    gain, loss = changes.loc[changes.delta_rmse.idxmin()], changes.loc[changes.delta_rmse.idxmax()]
                    paragraphs.append(f"Station RMSE changes ranged from {gain.delta_rmse:+.4g} at node "
                                      f"{gain.node} to {loss.delta_rmse:+.4g} at node {loss.node}.")
                if len(fields):
                    for m in [p.control, p.model]:
                        subset = fields[(fields.target == target) & (fields.model == m)]
                        if len(subset):
                            paragraphs.append(f"For {m}, the median snapshot had a fused-edge fraction of "
                                              f"{subset.fused_edge_fraction.median():.1%}. The median largest "
                                              f"plateau covered {subset.largest_plateau_nodes.median():g} nodes "
                                              f"and the median maximum reach jump was "
                                              f"{subset.max_abs_jump.median():.4g} {best.unit}.")
                ctrl = stations[(stations.target == target) & (stations.model == p.control)]
                cand = stations[(stations.target == target) & (stations.model == p.model)]
                paragraphs.append(f"Across stations, the median ratio of predicted to observed temporal "
                                  f"standard deviation was {fmt(ctrl.alpha.median())} for {p.control} and "
                                  f"{fmt(cand.alpha.median())} for {p.model}. A ratio below one indicates "
                                  "less hourly variability than observed.")
        paragraphs.append("")
    paragraphs += ["## Reading the fields", "",
        f"Each target's figures use the lowest saved fold ID and the first scheduled field snapshot in that fold, "
        f"with shared map, trace, and histogram ranges. Dotted profile lines mark junctions and dashed lines "
        f"mark documented barrier reaches. A fused edge has |difference| ≤ {tol:g} standardized target units. "
        "The plateau duration table counts only consecutive saved, hourly-spaced snapshots and gives a lower "
        "bound when intermediate hours were not saved. For static offsets, plateaus persist throughout the fold. "
        "Unmonitored-node maps are predictions on the modeled reach graph. Check jumps, attenuation, bias, "
        "lags and near-zero edge fractions alongside the paired scores before attributing a gain to plausible "
        "spatial behavior."]
    (report / "summary.md").write_text("\n".join(paragraphs) + "\n")
