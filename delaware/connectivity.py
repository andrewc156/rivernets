"""Pair single and subbasin predictions and locate the nearest training reach."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from .evaluate import KEY, score
from .run import save
from .sources import OUT
from .study import check_tables, table


def river_distances(nodes, edges):
    """Undirected PRMS link lengths, excluding tidal routes and tributary additions."""
    ids = pd.Index(nodes.loc[nodes.kind.eq("paper"), "node"])
    links = edges.loc[edges.up.isin(ids) & edges.down.isin(ids)]
    i, j = ids.get_indexer(links.up), ids.get_indexer(links.down)
    graph = csr_matrix((links.km.to_numpy(), (i, j)), shape=(len(ids), len(ids)))
    return pd.DataFrame(shortest_path(graph, directed=False), index=ids, columns=ids)


def closest(distances, huc):
    """Only other eligible training reaches may supply a graph offset."""
    ids = huc.index.to_numpy()
    km = distances.loc[ids, ids].to_numpy(copy=True)
    np.fill_diagonal(km, np.inf)
    result = pd.DataFrame({"huc8": huc})
    for split in ("single", "huc8"):
        if split == "huc8":
            codes = huc.to_numpy()
            km[codes[:, None] == codes[None, :]] = np.inf
        length = km.min(axis=1)
        valid = np.isfinite(length)
        result["km_" + split] = np.where(valid, length, np.nan)
        result["nearest_" + split] = np.where(valid, ids[km.argmin(axis=1)], None)
    result["group"] = np.select([result.km_huc8.notna(), result.km_single.notna()],
                                ["connected", "lost"], default="isolated")
    return result


def run(out):
    check_tables()
    pred = pd.read_csv(out / "spatial_predictions.csv.gz", dtype={"fold": str})
    nodes = table("nodes")
    huc = nodes.set_index("node").huc8
    distances = river_distances(nodes, table("edges"))
    eligible = set(table("observations").query("partition == 'train'").node)
    summaries, details = [], []
    for target, data in pred.groupby("target"):
        single, basin = [data.loc[data.split.eq(s)].sort_values(KEY) for s in ("single", "huc8")]
        if (single.duplicated(KEY).any() or not set(single.node) <= eligible
                or not basin.node.map(huc).eq(basin.fold).all()
                or not single[[*KEY, "observed"]].reset_index(drop=True).equals(
                    basin[[*KEY, "observed"]].reset_index(drop=True))):
            raise ValueError("Single-reach and HUC8 tests must hold out the same training records")
        per_node = closest(distances, huc.loc[single.node.unique()])
        per_node["days"] = single.groupby("node").size()
        for split, d in [("single", single), ("huc8", basin)]:
            for model in ("graph", "ridge"):
                mse = (d[model] - d.observed).pow(2).groupby(d.node).mean()
                per_node[model + "_" + split] = np.sqrt(mse)
            for group in ("all", "connected", "lost", "isolated"):
                subset = per_node if group == "all" else per_node.loc[per_node.group.eq(group)]
                if subset.empty:
                    continue
                rows = d.loc[d.node.isin(subset.index)]
                a = score(rows, "graph")["reach_r2"]
                b = score(rows, "ridge")["reach_r2"]
                km = subset["km_" + split].dropna()
                summaries.append(dict(target=target, group=group, split=split, nodes=len(subset),
                                      days=len(rows), connected=len(km),
                                      median_km=km.median() if len(km) else np.nan,
                                      graph_r2=a, ridge_r2=b, difference=a-b,
                                      wins=(subset["graph_" + split] < subset["ridge_" + split]).sum()))
        details.append(per_node.reset_index().assign(target=target))
    save(pd.concat(details), out / "spatial_by_node.csv.gz")
    results = pd.DataFrame(summaries)
    results.to_csv(out / "connectivity.csv", index=False, float_format="%.9g")
    print(results.loc[results.target.eq("sc")].round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    run(p.parse_args().out)
