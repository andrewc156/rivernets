"""Delaware PRMS segments, tributary sites, and a common river graph for all fits."""
from __future__ import annotations

import json
import warnings

import geopandas as gpd
import networkx as nx
import pandas as pd
import shapely

from .sources import NHD_DIR, RAW
from .sensors import alias

UTM = 32618
BBOX = (-76.45, 38.7, -74.33, 42.53)


def read_rivers(segments):
    reaches = gpd.read_file(RAW / "study_stream_reaches.shp").rename(columns={
        "subsegid": "node", "tosubseg": "downstream", "subseglen": "length_m"})
    if set(reaches.node) != set(segments.node):
        raise ValueError("USGS stream shapefile and Smith reach IDs differ")
    reaches = reaches.merge(segments, on="node", validate="one_to_one").to_crs(UTM)
    vaa = gpd.read_file(NHD_DIR / "NHDPlusAttributes/PlusFlowlineVAA.dbf",
                        columns=["ComID", "Hydroseq", "DnHydroseq", "LengthKM", "Tidal",
                                 "TotDASqKM", "ReachCode"], ignore_geometry=True)
    vaa = vaa.rename(columns={"ComID": "comid", "LengthKM": "km", "TotDASqKM": "area_km2"})
    vaa["next"] = vaa.DnHydroseq.map(vaa.set_index("Hydroseq").comid).fillna(0).astype(int)
    vaa["huc8"] = vaa.ReachCode.str[:8]
    vaa["comid"] = vaa.comid.astype(int)
    elevation = gpd.read_file(NHD_DIR / "NHDPlusAttributes/elevslope.dbf",
                              columns=["COMID", "MINELEVSMO", "SLOPE"], ignore_geometry=True)
    elevation = elevation.rename(columns={"COMID": "comid", "SLOPE": "slope"})
    elevation["elevation_m"] = elevation.MINELEVSMO.where(elevation.MINELEVSMO > -9990) / 100
    vaa = vaa.merge(elevation, on="comid", how="left", validate="one_to_one").set_index("comid")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Measured .*geometry types are not supported.*")
        flow = gpd.read_file(NHD_DIR / "NHDSnapshot/Hydrography/NHDFlowline.shp",
                             columns=["COMID", "FTYPE", "REACHCODE"], bbox=BBOX)
    flow = flow.loc[flow.REACHCODE.str.startswith("0204", na=False)].copy()
    flow.geometry = shapely.force_2d(flow.geometry)
    return reaches, vaa, flow.rename(columns={"COMID": "comid"}).to_crs(UTM)


def route(start, downstream, outlets):
    """All flowlines to the first downstream PRMS outlet, without crossing it."""
    path = [start]
    while True:
        nxt = downstream.get(path[-1])
        if not nxt:
            return []
        if nxt in path:
            raise ValueError(f"Cycle in NHDPlus at {nxt}")
        path.append(nxt)
        if nxt in outlets:
            return path


def map_lines(rivers):
    """Simplify the original nontidal stream courses only for the display map."""
    keep = rivers.loc[rivers.tidal.eq(0)]
    lines = keep.geometry.simplify(120).to_crs(4326)
    paths = []
    for node, shape in zip(keep.node, lines):
        for part in shapely.get_parts(shape):
            coords = shapely.get_coordinates(part).round(5).tolist()
            paths.append((node, json.dumps(coords, separators=(",", ":"))))
    return pd.DataFrame(paths, columns=["node", "coordinates"])


def project_sites(sites):
    parts = []
    for datum, epsg in [("NAD83", 4269), ("WGS84", 4326), ("NAD27", 4267)]:
        part = sites.loc[sites.datum.eq(datum) & sites.lon.notna() & sites.lat.notna()]
        if not part.empty:
            points = gpd.points_from_xy(part.lon, part.lat, crs=epsg)
            parts.append(gpd.GeoDataFrame(part, geometry=points).to_crs(UTM))
    return pd.concat(parts, ignore_index=True)


def mainstems(rivers, downstream):
    """Assign each cell along a PRMS link to its downstream segment.

    Several links can enter the same confluence. Keep that confluence in the
    original segment instead of introducing a shortcut between its inflows.
    """
    outlet = rivers.set_index("comid").node.to_dict()
    cells = dict(outlet)
    for row in rivers.itertuples():
        if row.downstream not in outlet.values():
            continue
        path = route(row.comid, downstream, outlet)
        if not path or outlet[path[-1]] != row.downstream:
            if not row.tidal and row.downstream in set(rivers.loc[rivers.tidal.eq(0), "node"]):
                raise ValueError(f"Unexpected NHDPlus routing at {row.node}")
            continue
        for c in path[1:]:
            cells[c] = row.downstream
    return cells


def tributaries(sites, sc_sites, original, test_nodes, rivers, vaa, flow):
    """Admit only off-network stream sites draining to a non-test, nontidal reach."""
    points = project_sites(sites)
    old = alias(points.site).isin(set(alias(original)))
    known = points.loc[old, ["geometry"]]
    points = points.loc[~old & points.site.isin(sc_sites)]
    # Exclude possible re-registrations as well as sites in the study buffer.
    for geometry, distance in [(known, 100), (rivers[["geometry"]], 500)]:
        nearby = gpd.sjoin_nearest(points, geometry, how="inner", max_distance=distance)
        points = points.loc[~points.site.isin(nearby.site)]
    match = gpd.sjoin_nearest(points, flow[["geometry", "comid", "FTYPE"]], how="inner",
                              max_distance=100, distance_col="snap_m")
    match = match.loc[~match.site.duplicated(keep=False) & match.FTYPE.eq("StreamRiver")]
    excluded = set(test_nodes) | set(rivers.loc[rivers.tidal.eq(1), "node"])
    downstream = vaa.next.to_dict()
    core = mainstems(rivers, downstream)
    tidal = set(vaa.index[vaa.Tidal.ne(0)])
    routes = {}
    for c in sorted(set(match.comid) - set(core)):
        branch = route(c, downstream, core)
        if not branch or core[branch[-1]] in excluded or tidal.intersection(branch):
            continue
        routes[c] = branch
    fields = ["site", "name", "comid", "snap_m", "geometry"]
    selected = match.loc[match.comid.isin(routes), fields].copy()
    selected["node"] = "N" + selected.comid.astype(str)
    selected["group"] = selected.comid.map({c: core[path[-1]] for c, path in routes.items()})
    coords = selected.to_crs(4326).geometry
    selected["lon"], selected["lat"] = coords.x, coords.y
    return pd.DataFrame(selected.drop(columns="geometry")).sort_values("site"), routes


def graph_tables(rivers, vaa, flow, branches):
    """Keep PRMS links intact and compress each new tributary to sites and junctions.

    Each additional tree attaches at exactly one original node. Consequently,
    eliminating all added nodes gives back the original PRMS Laplacian exactly.
    """
    keep = rivers.loc[rivers.tidal.eq(0)]
    outlet = keep.set_index("comid").node.to_dict()
    ids = keep.set_index("node").comid.to_dict()
    core = mainstems(rivers, vaa.next.to_dict())
    lengths = keep.set_index("node").length_m.to_dict()
    edges = [(r.node, r.downstream, lengths[r.downstream] / 1000, r.downstream)
             for r in keep.itertuples() if r.downstream in ids]
    group = dict(outlet)
    graph = nx.DiGraph()
    for path in branches.values():
        target = core[path[-1]]
        nx.add_path(graph, [*path[:-1], ids[target]])
        for c in path[:-1]:
            group[c] = target
    if not nx.is_directed_acyclic_graph(graph) or any(v > 1 for _, v in graph.out_degree):
        raise ValueError("Expected a primary-flow forest")
    retained = set(outlet) | set(branches) | {n for n, deg in graph.in_degree if deg > 1}
    labels = {c: outlet.get(c, f"N{c}") for c in retained}
    for src in sorted(retained - set(outlet)):
        end = src
        distance = 0.0
        while True:
            distance += vaa.at[end, "km"]
            end = next(graph.successors(end))
            if end in retained:
                break
        edges.append((labels[src], labels[end], distance, labels[src]))
    edges = pd.DataFrame(edges, columns=["up", "down", "km", "weight_node"])
    nodes = pd.DataFrame([dict(node=labels[c], comid=c, group=group[c],
                               kind="paper" if c in outlet else "tributary" if c in branches else "junction")
                          for c in sorted(retained)])
    nodes = nodes.join(vaa[["area_km2", "slope", "elevation_m", "huc8"]], on="comid")
    if not ((edges.km > 0).all() and (nodes.area_km2 > 0).all() and (nodes.slope > 0).all()):
        raise ValueError("Invalid drainage area, slope or reach length")
    points = flow.set_index("comid").geometry.loc[nodes.comid].interpolate(0.5, normalized=True)
    points = points.to_crs(4326)
    nodes["lon"], nodes["lat"] = points.x.to_numpy(), points.y.to_numpy()
    return nodes, edges
