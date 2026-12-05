"""Same-hour pH donors for live prediction at a held-out river node."""
import numpy as np
import pandas as pd


def past_standardized_readings(donors, target, min_history=24):
    """Compute anomalies using each donor's own readings strictly before that hour."""
    levels = donors.pivot_table(index="time", columns="node", values=target, aggfunc="mean").sort_index()
    past = levels.shift(1).expanding(min_periods=min_history)
    sd = past.std()
    return ((levels - past.mean()) / sd.where(sd > 0)).replace([np.inf, -np.inf], np.nan)


def donor_feature(anomalies, rows, neighbour_order, k):
    """Select up to k nearest reporting donors, excluding the receiving node."""
    feature = np.zeros(len(rows), dtype=float)
    counts = np.zeros(len(rows), dtype=int)
    for node, pos in rows.groupby("node").indices.items():
        donors = [n for n in neighbour_order[node] if n != node and n in anomalies.columns]
        if not donors:
            continue
        values = anomalies.reindex(index=rows["time"].iloc[pos], columns=donors).to_numpy(dtype=float)
        available = np.isfinite(values)
        keep = available & (np.cumsum(available, axis=1) <= k)
        counts[pos] = keep.sum(axis=1)
        feature[pos] = np.where(keep, values, 0.0).sum(axis=1) / np.maximum(counts[pos], 1)
    return feature, counts


def inner_donor_features(outer_train, target, neighbour_order, k):
    """One array per inner validation station, aligned to all outer training rows."""
    anomalies = past_standardized_readings(outer_train, target)
    # The standardization is column-local. Removing a station here is equivalent
    # to never loading any of its target values for this inner fold's features.
    return {
        node: donor_feature(anomalies.drop(columns=node), outer_train, neighbour_order, k)[0]
        for node in outer_train["node"].unique()
    }
