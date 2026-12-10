"""Hourly node observations and exogenous predictors on the native MERIT reach graph."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


UNITS = {"Specific conductance": "µS/cm", "pH": "pH units", "Water temperature": "°C",
         "DO concentration": "mg/L", "Turbidity": "FNU"}
PARAMETERS = {"Specific conductance": "00095", "pH": "00400", "Water temperature": "00010",
              "DO concentration": "00300", "Turbidity": "63680"}
STATIC = ("elevation_m", "log_upa", "log_width")
CALENDAR = tuple(f"{period}_{func}_{k}" for period in ("hour", "doy")
                 for k in range(1, 6) for func in ("sin", "cos"))
FEATURES = ("hour_sin_1", "hour_cos_1", "doy_sin_1", "doy_cos_1",
            "doy_sin_2", "doy_cos_2", *STATIC)


@dataclass
class HourlyData:
    observations: pd.DataFrame
    nodes: pd.DataFrame
    edges: pd.DataFrame
    units: dict
    audit: dict


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stations(attributes):
    ids = []
    for cluster in attributes.get("usgs_clusters", []):
        members = cluster.get("member_stations") or [cluster.get("anchor_station")]
        ids.extend(str(s) for s in members if s)
    return tuple(sorted(set(ids)))


def _barrier_map(graph, edge_keys, path):
    """Attach only dams documented as on-network in the cached reach audit.

    Reconstruct original cell coordinates from the verified MERIT lattice. A
    cell shared by several reach paths is an ambiguous junction location and
    is retained in the audit only.
    """
    by_edge = [[] for _ in edge_keys]
    if path is None:
        return by_edge, {"available": False, "reason": "no dam inventory supplied"}
    dams = pd.read_csv(path)
    base = next(iter(graph.nodes.values()))
    lat0 = base["latitude"] + base["row"] / 1200.
    lon0 = base["longitude"] - base["col"] / 1200.
    for node, attrs in graph.nodes(data=True):
        row, col = divmod(int(node), 15001)
        if ((row, col) != (attrs["row"], attrs["col"])
                or abs(lat0 - row / 1200. - attrs["latitude"]) > 1e-7
                or abs(lon0 + col / 1200. - attrs["longitude"]) > 1e-7):
            raise ValueError("Dam-site alignment requires the benchmark MERIT lattice")
    owner = {}
    for i, (u, v) in enumerate(edge_keys):
        path_ids = graph.edges[u, v]["original_path"]
        for cell in path_ids:
            owner.setdefault(int(cell), []).append(i)
    ids = np.array(sorted(owner), dtype=np.int64)
    rows, cols = np.divmod(ids, 15001)
    locations = np.stack((lat0 - rows / 1200., lon0 + cols / 1200.), axis=1)
    tree = cKDTree(locations)
    skipped = {}
    for dam in dams.itertuples(index=False):
        if not dam.kept or dam.attach != "snapped":
            skipped[dam.dam] = "off-network dam or discarded match"
            continue
        distance, cell = tree.query([dam.join_lat, dam.join_lon])
        # Cached join locations are rounded to four decimal degrees.
        candidates = owner[int(ids[cell])]
        if distance > 0.0001 or len(candidates) != 1:
            skipped[dam.dam] = "ambiguous junction or stored join outside cell-rounding tolerance"
        else:
            by_edge[candidates[0]].append(dam.dam)
    return by_edge, {"available": True, "assigned": sum(map(len, by_edge)), "skipped": skipped,
                     "source": str(path), "rule": "kept snapped dam on a unique stored reach path"}


def load_data(data_path, graph_path, static_path, barrier_path=None):
    raw = pd.read_pickle(data_path)
    units = {target: unit for target, unit in UNITS.items() if target in raw}
    if not units:
        raise ValueError("No canonical hourly water-quality targets in the input")
    graph = pd.read_pickle(graph_path)
    if not isinstance(graph, nx.DiGraph) or graph.is_multigraph() or not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Expected a directed acyclic graph of physical downstream reaches")
    ids = sorted(map(int, graph))
    position = {node: i for i, node in enumerate(ids)}
    statics = pd.read_pickle(static_path).set_index("node")
    if not statics.index.is_unique or not set(ids) <= set(statics.index):
        raise ValueError("Static attributes must cover all physical nodes exactly once")
    nodes = statics.loc[ids].reset_index()
    nodes.index.name = "position"
    for column in ("latitude", "longitude"):
        nodes[column] = [graph.nodes[n][column] for n in ids]
    nodes["stations"] = [_stations(graph.nodes[n]) for n in ids]
    nodes["monitored"] = nodes.stations.map(bool)
    station_ids = [s for members in nodes.stations for s in members]
    if len(set(station_ids)) != len(station_ids):
        raise ValueError("A station is assigned to more than one holdout group")
    static_values = nodes[list(STATIC)].to_numpy(dtype=float)
    if not np.isfinite(static_values).all() or not np.isfinite(nodes.upa_km2).all():
        raise ValueError("Known physical attributes are missing at a graph node")
    static_values = static_values / np.where(static_values.std(axis=0) > 0, static_values.std(axis=0), 1.)
    edge_keys = sorted(graph.edges)
    barriers, barrier_audit = _barrier_map(graph, edge_keys, barrier_path)
    records = []
    cells = set()
    segments = 0
    for k, (u, v) in enumerate(edge_keys):
        attrs = graph.edges[u, v]
        path = attrs["original_path"]
        if (path[0], path[-1]) != (u, v) or len(path) - 1 != attrs["original_edge_count"]:
            raise ValueError("Stored MERIT reach orientation/path differs from compressed edge")
        length = float(attrs["length_m"])
        if not np.isfinite(length) or length <= 0:
            raise ValueError(f"Invalid physical length for {u} to {v}")
        cells.update(path)
        segments += len(path) - 1
        i, j = position[u], position[v]
        records.append(dict(source=i, target=j, length_km=length / 1000., barrier=bool(barriers[k]),
                            barrier_names="|".join(barriers[k]), source_area=float(nodes.at[i, "upa_km2"]),
                            attribute_distance2=float(np.sum((static_values[i] - static_values[j]) ** 2))))
    edges = pd.DataFrame(records)
    observations = raw[["node", "time", *units]].copy()
    # The canonical archive has timezone-aware instants; do not guess a timezone for naive data.
    if not isinstance(observations.time.dtype, pd.DatetimeTZDtype):
        raise ValueError("Hourly observations require timezone-aware timestamps")
    observations["time"] = observations.time.dt.tz_convert("UTC")
    if (observations.time.isna().any() or not observations.time.eq(observations.time.dt.floor("h")).all()
            or observations.duplicated(["node", "time"]).any()):
        raise ValueError("Expected exactly one row per recorded UTC node-hour")
    if not set(observations.node) <= set(nodes.loc[nodes.monitored, "node"]):
        raise ValueError("Observations without matching monitoring-node metadata")
    if np.isinf(observations[list(units)].to_numpy(dtype=float)).any():
        raise ValueError("Canonical observations contain infinite values")
    observations["position"] = observations.node.map(position).astype(int)
    inventory = {}
    for target, unit in units.items():
        group = observations.loc[observations[target].notna()]
        inventory[target] = dict(unit=unit, usgs_parameter=PARAMETERS[target], rows=len(group),
                                 missing_rows=len(observations)-len(group), nodes=group.node.nunique(),
                                 first=str(group.time.min()), last=str(group.time.max()))
    audit = dict(representation="model defined directly on chain-compressed physical reaches",
                 node_order="ascending MERIT node identifier; edge list ordered by upstream, downstream ID",
                 physical_cells=len(cells), physical_segments=segments, nodes=len(nodes), edges=len(edges),
                 components=nx.number_weakly_connected_components(graph), coordinate_crs="geographic latitude/longitude",
                 directed="upstream to downstream", length_unit="km; archived length_m is metres",
                 source_graph_weight="archived edge weight agrees with reach length_m" if all(
                     np.isclose(graph.edges[e]["weight"], graph.edges[e]["length_m"]) for e in edge_keys
                 ) else "archive weight differs from length_m; physical length_m used",
                 physical_reference="distinct original_path cell IDs and summed original edge counts",
                 monitored_nodes=int(nodes.monitored.sum()), station_ids=len(station_ids),
                 colocations={str(r.node): list(r.stations) for r in nodes.itertuples() if len(r.stations)>1},
                 rows=len(observations), first_hour=str(observations.time.min()), last_hour=str(observations.time.max()),
                 distinct_hours=int(observations.time.nunique()), timezone="UTC; no local DST folds or jumps",
                 targets=inventory, barriers=barrier_audit,
                 cleaning="USGS_Data_Cleaning.ipynb and build_history.clean_current: numeric timestamp/value; "
                          "prefer approved series rows where available; latest last_modified for duplicate instants; "
                          "UTC hourly median of >=1 available sample, median of contributing sensors at same node-hour. "
                          "Quality flags, sample counts and subhourly records are absent from the benchmark table.",
                 inputs="No target lags, local chemistry, station means, discharge, or other in-situ sensor measurements. "
                        "Fit fold-specific scalers after splitting. Static values and calendar are exogenous.",
                 attribute_distance2="squared Euclidean difference of elevation_m, log_upa, log_width divided by "
                                     "their population standard deviations on known physical graph nodes",
                 unavailable_weightings={"measured incoming discharge": "Hourly flow is absent for most physical reaches",
                                         "regional edge boundaries": "Station subbasin labels do not assign every reach"},
                 feature_availability={
                     "UTC hour/day-of-year harmonics": "available from prediction timestamp",
                     "elevation_m, log_upa, log_width": "available from MERIT for all reach nodes",
                     "local_slope": "excluded: database has missing physical-node values",
                     "other local water-quality sensors": "unavailable at an unmonitored site; legacy partially monitored task",
                     "held-out target levels, lags, means": "unavailable and excluded",
                     "contemporaneous training-station labels": "fitting labels; no target-site labels in any fold"})
    return HourlyData(observations, nodes, edges, units, audit)


def target_rows(data, target, start=None, end=None):
    """Return observed labels only, restricted to the half-open UTC interval [start,end)."""
    if target not in data.units:
        raise ValueError(f"Unavailable target {target!r}. Available: {list(data.units)}")
    rows = data.observations.loc[data.observations[target].notna(), ["node", "position", "time", target]]
    if start is not None:
        rows = rows.loc[rows.time >= pd.to_datetime(start, utc=True)]
    if end is not None:
        rows = rows.loc[rows.time < pd.to_datetime(end, utc=True)]
    return rows.rename(columns={target: "y"}).sort_values(["position", "time"]).reset_index(drop=True)


def design_matrix(data, positions, times, features=None):
    """Evaluate calendar and physical predictors at paired node positions and UTC hours."""
    features = FEATURES if features is None else tuple(features)
    unsupported = set(features) - set(STATIC) - set(CALENDAR)
    if unsupported:
        raise ValueError(f"Unavailable unmonitored-site predictors: {sorted(unsupported)}")
    positions = np.atleast_1d(np.asarray(positions))
    converted = pd.to_datetime(times, utc=True)
    dates = (pd.DatetimeIndex([converted] * len(positions)) if isinstance(converted, pd.Timestamp)
             else pd.DatetimeIndex(converted))
    if len(positions) != len(dates) or dates.hasnans:
        raise ValueError("Expected one UTC timestamp per node position")
    if not np.issubdtype(positions.dtype, np.integer) or np.any((positions < 0) | (positions >= len(data.nodes))):
        raise ValueError("Unknown graph node positions")
    hour = dates.hour.to_numpy(dtype=float)
    doy = dates.dayofyear.to_numpy(dtype=float) + hour / 24.
    result = np.empty((len(positions), len(features)))
    for j, feature in enumerate(features):
        if feature in STATIC:
            result[:, j] = data.nodes[feature].to_numpy()[positions]
        else:
            period, function, harmonic = feature.split("_")
            phase = hour / 24. if period == "hour" else doy / 365.25
            angle = 2 * np.pi * int(harmonic) * phase
            result[:, j] = np.sin(angle) if function == "sin" else np.cos(angle)
    return result
