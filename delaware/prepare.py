"""Build the offline Delaware inputs from public releases and monitoring records."""
from __future__ import annotations

import json
import platform

import pandas as pd

from . import network, sensors, sources
from .sources import DATA, FIRST, LAST, PREDICTIONS, RAW, REF, sha256


def paper_data(path):
    """Keep the exact spatial mask. Never reconstruct it by randomly splitting rows."""
    keys = {"PRMS_segid": "node", "COMID": "comid", "Tidal": "tidal"}
    names = {"Date": "date", "Observed": "sc", "Observed_site_ids": "sites"}
    parts, mapping = [], []
    for frame in pd.read_csv(path, chunksize=200_000, dtype={"Observed_site_ids": str},
                             usecols=[*keys, *names, "TrainingSetS", *REF], low_memory=False):
        mapping.append(frame[list(keys)].drop_duplicates())
        parts.append(frame.loc[frame.Observed.notna() | frame.TrainingSetS.notna()])
    segments = pd.concat(mapping).drop_duplicates().rename(columns=keys)
    rows = pd.concat(parts, ignore_index=True).rename(columns=keys | names)
    rows["partition"] = rows.TrainingSetS.map({0: "test", 1: "train"})
    rows["group"] = rows.node
    if (len(segments) != 459 or segments.comid.nunique() != 459 or segments.tidal.sum() != 94
            or rows.tidal.ne(0).any() or rows[["partition", "sites", "sc"]].isna().any().any()
            or rows.groupby("node").partition.nunique().max() != 1
            or rows.duplicated(["node", "date"]).any() or not rows.date.between(FIRST, LAST).all()):
        raise ValueError("Unexpected segment mapping, observations or split")
    for part, n, k in [("train", 121594, 205), ("test", 18608, 53)]:
        subset = rows.loc[rows.partition.eq(part)]
        if len(subset) != n or subset.node.nunique() != k:
            raise ValueError(f"Unexpected {part} mask")
    ref = rows.loc[rows.partition.eq("test"), ["node", "date", *REF]]
    if ref.isna().any().any():
        raise ValueError("Incomplete predictions for the spatial holdout")
    return segments, rows[["node", "group", "date", "sc", "sites", "partition"]], ref


def write_table(table, name, by):
    dest = DATA / f"{name}.csv.gz"
    table.sort_values(by).to_csv(dest, index=False, float_format="%.12g",
                                 compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
    return dest


def separate_gauges(inventory, test, rivers, vaa, flow):
    """Find daily gauges spatially distinct from every original and added SC site."""
    sites = sensors.locations(all_gauges=True)
    usgs_ids = sites.loc[sites.site.str.startswith("014"), "site"]
    gauges, _ = network.tributaries(sites, usgs_ids, inventory.site, test, rivers, vaa, flow)
    paths = sources.fetch_daily([], external_sites=gauges.site)
    values = sensors.daily_values(paths, set(gauges.site))
    gauges = gauges.loc[gauges.site.isin(values.index.get_level_values("site"))].copy()
    gauges["area_km2"] = gauges.comid.map(vaa.area_km2)
    if set(gauges.site) & set(inventory.site) or "sc" in values:
        raise ValueError("An off-site predictor contains a response or contributor")
    return gauges, values.reset_index(), paths


def prepare():
    sources.fetch_releases()
    segments, obs, ref = paper_data(RAW / PREDICTIONS)
    original = obs.sites.str.split(",").explode().drop_duplicates()
    test = set(obs.loc[obs.partition.eq("test"), "node"])
    sources.fetch_wqp()
    paths = sources.fetch_daily(original)
    sites = sensors.locations()
    daily = sensors.daily_values(paths, set(sites.site) | set(sensors.site_key(original)))
    discrete = sensors.samples()
    readings = daily.combine_first(discrete)
    paired = sensors.add_sensors(obs, readings)
    rivers, vaa, flow = network.read_rivers(segments)
    sc_sites = readings.dropna(subset=["sc"]).index.get_level_values("site").unique()
    selected, branches = network.tributaries(sites, sc_sites, original, test, rivers, vaa, flow)
    nodes, edges = network.graph_tables(rivers, vaa, flow, branches)
    streamcat_inputs = []
    nodes = nodes.join(sources.streamcat(nodes.comid, streamcat_inputs), on="comid",
                       validate="one_to_one")
    added = sensors.new_observations(readings, selected)
    gauge_days = sensors.new_observations(daily, selected)
    records = pd.concat([paired, added], ignore_index=True)
    if (not selected.site.is_unique or set(sensors.alias(selected.site)) & set(sensors.alias(original))
            or test.intersection(added.group) or records.duplicated(["node", "date"]).any()
            or set(added.node) != set(selected.node) or not records.date.between(FIRST, LAST).all()
            or not records.group.eq(records.node.map(nodes.set_index("node").group)).all()):
        raise ValueError("Check station linkage or spatial leakage")
    inventory = sensors.inventory(records, daily, discrete).join(
        sites.set_index("site")[["name"]], on="site", validate="many_to_one")
    gauges, external, more_paths = separate_gauges(inventory, test, rivers, vaa, flow)
    files = [
        write_table(records, "observations", ["node", "date"]),
        write_table(gauge_days, "gauge_days", ["node", "date"]),
        write_table(ref, "references", ["node", "date"]),
        write_table(nodes, "nodes", ["node"]),
        write_table(edges, "edges", ["up", "down"]),
        write_table(selected, "tributaries", ["site"]),
        write_table(inventory, "inventory", ["partition", "node", "site"]),
        write_table(gauges, "gauges", ["site"]),
        write_table(external, "offsite", ["site", "date"]),
        write_table(network.map_lines(rivers), "rivers", ["node", "coordinates"]),
    ]
    inputs = [*(RAW / f for f in [*sources.FIXED, *sources.ARCHIVES, "series.json", "stream_sites.json"]),
              *paths, *more_paths, RAW / "gauge_roster.json", *(RAW / "wqp").glob("*.zip"),
              *streamcat_inputs]
    manifest = {
        "python": platform.python_version(), "start": FIRST, "end": LAST,
        "release": "https://doi.org/10.5066/P9GPQDDW",
        "network": "https://doi.org/10.5066/P9GD8I7A",
        "paper_site_ids": len(original), "new_site_ids": len(selected),
        "new_unique_coordinates": len(selected.drop_duplicates(["lat", "lon"])),
        "tables_sha256": {p.name: sha256(p) for p in files},
        "inputs_sha256": {str(p.relative_to(RAW)): sha256(p) for p in sorted(inputs)},
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Paper IDs {len(original)}. Added {len(selected)} IDs on {len(added.node.unique())} reaches.")
    print(records.groupby("partition").agg(nodes=("node", "nunique"), days=("sc", "size"),
                                            **{k: (k, "count") for k in sensors.SENSORS}))
    print(f"Graph: {len(nodes)} nodes and {len(edges)} edges.")
    print(f"Separate daily gauges: {len(gauges)}")


if __name__ == "__main__":
    prepare()
