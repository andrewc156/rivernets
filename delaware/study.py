"""Fixed Delaware spatial holdout, sensor experiments and Analytics Day tasks."""
from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd

from .model import Network
from .sensors import SENSORS
from .sources import DATA, METRICS, sha256

# Daily versions of the poster targets. Each uses the original co-sensors.
POSTER = {"sc": ("temperature",), "temperature": ("sc",),
          "oxygen": ("temperature", "sc"), "ph": ("sc",)}
TERRAIN = ["elevation_m", "log_area", "slope"]
WATERSHED = [*TERRAIN, *(s + "ws" for s in METRICS)]


@dataclass(frozen=True)
class Case:
    name: str
    target: str = "sc"
    min_extra_days: int | None = None
    sensors: tuple = ()
    poster: bool = False
    availability: bool = False
    regional: bool = False


CASES = [
    Case("original"), Case("locations", min_extra_days=1),
    Case("sensors", sensors=tuple(SENSORS)),
    Case("both", min_extra_days=1, sensors=tuple(SENSORS)),
    Case("both_30d", min_extra_days=30, sensors=tuple(SENSORS)),
    Case("availability", min_extra_days=1, sensors=tuple(SENSORS), availability=True),
    Case("regional", regional=True),
    Case("regional_locations", min_extra_days=1, regional=True),
    Case("all_sources", min_extra_days=1, sensors=tuple(SENSORS), regional=True),
    *(Case("without_" + k, min_extra_days=1, sensors=tuple(s for s in SENSORS if s != k))
      for k in SENSORS),
    *(Case("poster_" + target, target=target, sensors=cols, poster=True)
      for target, cols in POSTER.items()),
    *(Case("expanded_" + target, target=target, sensors=cols, poster=True, min_extra_days=1)
      for target, cols in POSTER.items()),
]


def check_tables():
    manifest = json.loads((DATA / "manifest.json").read_text())
    for name, expected in manifest["tables_sha256"].items():
        if sha256(DATA / name) != expected:
            raise ValueError(f"Unexpected data in {name}. Rebuild the Delaware inputs.")


def table(name):
    return pd.read_csv(DATA / f"{name}.csv.gz", dtype={"sites": str, "site": str, "huc8": str})


def fold_map(obs, folds):
    """Distribute long and short original training records across the same folds in every arm."""
    counts = obs.loc[obs.partition.eq("train")].groupby("node").size()
    counts = counts.sort_values(ascending=False, kind="stable")
    if folds == "loo":
        folds = len(counts)
    if not 2 <= int(folds) <= len(counts):
        raise ValueError("Use between two and the number of training reaches, or loo.")
    return pd.Series(np.arange(len(counts)) % int(folds), index=counts.index, name="fold")


@dataclass
class Study:
    obs: pd.DataFrame
    nodes: pd.DataFrame
    network: Network
    folds: pd.Series

    @classmethod
    def load(cls, folds=5):
        check_tables()
        obs = table("observations")
        nodes = table("nodes")
        network = Network.build(nodes, table("edges"))
        split = obs.groupby("partition").node.unique()
        if (set(split.train) & set(split.test)
                or set(obs.loc[obs.partition.eq("added"), "group"]) & set(split.test)
                or not obs.group.eq(obs.node.map(nodes.set_index("node").group)).all()):
            raise ValueError("Overlapping training and testing reaches")
        return cls(obs, nodes, network, fold_map(obs, folds))

    def design(self, case):
        if case.target in case.sensors:
            raise ValueError("The target cannot be a feature")
        include = self.obs.partition.ne("added")
        if case.min_extra_days:
            include |= self.obs.groupby("node").node.transform("size") >= case.min_extra_days
        rows = self.obs.loc[include].dropna(subset=[case.target])
        if case.poster:
            rows = rows.dropna(subset=list(case.sensors))
        rows = rows.reset_index(drop=True)
        node = pd.Index(self.nodes.node).get_indexer(rows.node)
        if node.min() < 0:
            raise ValueError("Unmapped observation")
        attrs = self.nodes.iloc[node].reset_index(drop=True)
        attrs["log_area"] = np.log(attrs.area_km2)
        x = attrs[WATERSHED].copy()
        angle = (pd.to_datetime(rows.date).dt.dayofyear - 1) * (2 * np.pi / 365.25)
        seasonal = []
        for k in range(1, 5):
            x[f"sin{k}"], x[f"cos{k}"] = np.sin(angle * k), np.cos(angle * k)
            seasonal.extend([f"sin{k}", f"cos{k}"])
        local = []
        for v in case.sensors:
            if not case.availability:
                x[v] = np.log1p(rows[v]) if v == "discharge" else rows[v]
                local.append(v)
            if not case.poster:
                x[v + "_observed"] = rows[v].notna().astype(float)
                local.append(v + "_observed")
        settings = {"terrain": TERRAIN, "slope": ["slope"], "season": []} if case.poster else {
            "watershed": WATERSHED}
        features = {f"{label}_K{k}": x.columns.get_indexer([*fields, *seasonal[:2*k], *local]).tolist()
                    for label, fields in settings.items() for k in (1, 2, 4)}
        if min(min(cols) for cols in features.values()) < 0:
            raise ValueError("Missing feature")
        fold = rows.group.map(self.folds).fillna(-1).to_numpy(int)
        return Design(rows, node, fold, x.to_numpy(float), rows[case.target].to_numpy(float), features)


@dataclass
class Design:
    rows: pd.DataFrame
    node: np.ndarray
    fold: np.ndarray
    x: np.ndarray
    y: np.ndarray
    features: dict

    @property
    def train(self):
        return self.rows.partition.ne("test").to_numpy()

    def splits(self):
        # Never validate on donors. Hold out every tributary draining to a
        # validation segment, even when that segment has only a single sample.
        original = self.rows.partition.eq("train").to_numpy()
        train = self.train
        for fold in np.unique(self.fold[original]):
            yield train & (self.fold != fold), original & (self.fold == fold)
