"""Same-day, off-site weather and flow proxies from independent daily gauges."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .study import table


class Regional:
    """Predictors use no target chemistry and no history from the prediction site.

    For each day and variable, weight available gauge reaches by inverse
    squared geographic distance. The 1 km floor bounds the nearest weight.
    """
    def __init__(self, design, nodes):
        gauges = table("gauges")
        values = table("offsite").merge(gauges[["site", "comid", "area_km2"]],
                                         on="site", validate="many_to_one")
        # ft^3/s to mm/day over the contributing area. Take a daily mean for
        # gauges on the same NHD reach before spatial averaging.
        values["discharge"] *= 0.3048**3 * 86.4 / values.area_km2
        fields = ["discharge", "temperature"]
        by_day = values.groupby(["date", "comid"])[fields].mean().unstack()
        reaches = gauges.groupby("comid").agg(lon=("lon", "mean"), lat=("lat", "mean"),
                                               group=("group", "first"))
        coords = nodes[["lon", "lat"]].to_numpy()
        dx = coords[:, None, 0] - reaches.lon.to_numpy()
        dy = coords[:, None, 1] - reaches.lat.to_numpy()
        lat = (coords[:, None, 1] + reaches.lat.to_numpy()) / 2
        km2 = 111.2**2 * ((dx * np.cos(np.deg2rad(lat)))**2 + dy**2)
        self.weights = 1 / np.maximum(1, km2)
        self.groups = reaches.group.to_numpy()
        self.design = design
        dates, self.day = np.unique(design.rows.date.to_numpy(), return_inverse=True)
        self.series = [by_day[k].reindex(index=dates, columns=reaches.index).to_numpy()
                       for k in fields]
        self.full = self.augment()

    def augment(self, exclude=()):
        active = ~np.isin(self.groups, list(exclude))
        if len(exclude) and active.all():
            return self.full
        d = self.design
        columns = []
        for i, src in enumerate(self.series):
            total = np.zeros(len(d.y))
            weight = np.zeros(len(d.y))
            for j in np.flatnonzero(active):
                reading = src[self.day, j]
                idx = np.isfinite(reading)
                w = self.weights[d.node[idx], j]
                total[idx] += reading[idx] * w
                weight[idx] += w
            value = np.divide(total, weight, out=np.full(len(total), np.nan), where=weight > 0)
            columns.extend([np.log1p(value) if i == 0 else value, weight > 0])
        x = np.column_stack([d.x, *columns])
        features = {name: [*cols, *range(d.x.shape[1], x.shape[1])]
                    for name, cols in d.features.items()}
        return replace(d, x=x, features=features)
