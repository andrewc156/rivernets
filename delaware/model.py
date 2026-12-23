"""Node-balanced regression with the Analytics Day river-Laplacian penalty.

Solve on the sparse graph. Eliminating the unlabeled nodes in the block
solve below is implicit Kron reduction. No test response enters the solve.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.sparse.linalg import splu

RIDGES = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
LAMBDAS = (0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


@dataclass
class Network:
    matrices: dict
    component: np.ndarray

    @classmethod
    def build(cls, nodes, edges):
        """Scale every graph on the same original, non-isolated PRMS vertices."""
        index = nodes.set_index("node")
        i = index.index.get_indexer(edges.up)
        j = index.index.get_indexer(edges.down)
        if min(i.min(), j.min()) < 0 or not index.index.is_unique or (i == j).any():
            raise ValueError("Invalid river endpoints")
        attrs = index.loc[edges.weight_node]
        distance = edges.km.to_numpy()
        weights = {
            "unit": np.ones(len(edges)),
            "distance": 1 / distance,
            "area": np.sqrt(attrs.area_km2.to_numpy()) / distance,
            "slope": 1 / (distance * np.sqrt(attrs.slope.to_numpy())),
        }
        paper = index.kind.eq("paper").to_numpy()
        core = paper[i] & paper[j]
        active = np.unique(np.r_[i[core], j[core]])
        matrices = {}
        for name, w in weights.items():
            if not np.all(np.isfinite(w) & (w > 0)):
                raise ValueError(f"Invalid {name} weights")
            adj = sparse.csr_matrix((w, (i, j)), shape=(len(index), len(index)))
            scale = 2 * w[core].sum() / len(active)
            matrices[name] = laplacian(adj + adj.T).tocsc() / scale
        return cls(matrices, connected_components(adj, directed=False)[1])


def node_weights(node):
    """Each observed node has total weight 1 regardless of record length."""
    return 1 / np.bincount(node)[node]


@dataclass
class Scaling:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x, weights):
        observed = np.isfinite(x)
        count = weights @ observed
        sums = weights @ np.where(observed, x, 0)
        mean = np.divide(sums, count, out=np.zeros_like(sums), where=count > 0)
        variance = np.average(np.where(observed, x - mean, 0) ** 2, weights=weights, axis=0)
        return cls(mean, np.where(variance > 1e-12, np.sqrt(variance), 1))

    def transform(self, x):
        return np.where(np.isfinite(x), (x - self.mean) / self.std, 0)


@dataclass
class Moments:
    gram: np.ndarray
    sums: np.ndarray
    mass: np.ndarray

    @property
    def present(self):
        return self.mass > 0

    @classmethod
    def build(cls, z, y, node, size, weights=None):
        """Weighted cross products and one weighted sum of [z, y] per node."""
        d = np.column_stack([z, y])
        if weights is None:
            weights = node_weights(node)
            mass = (np.bincount(node, minlength=size) > 0).astype(float)
        else:
            mass = np.bincount(node, weights=weights, minlength=size)
        weighted = d * weights[:, None]
        sums = np.column_stack([np.bincount(node, weights=col, minlength=size) for col in weighted.T])
        return cls(d.T @ weighted, sums, mass)


class Setting(NamedTuple):
    features: str
    weighting: str
    smoothing: float
    ridge: float


def extension(train, network, weighting, smoothing):
    """Compute (D + lambda L)^-1 [node sums of weighted standardized X, centered y].

    D contains node weight totals. Entirely unanchored components have no identified
    intercept. Set their offset to zero relative to the global training mean.
    """
    if weighting == "none":
        return np.zeros_like(train.sums)
    comp = network.component
    anchored = np.bincount(comp, train.present)[comp] > 0
    diagonal = train.mass + ~anchored
    system = smoothing * network.matrices[weighting] + sparse.diags(diagonal, format="csc")
    return splu(system).solve(train.sums)


def coefficients(gram, columns, penalties):
    """Augment each slope vector with -1 so that [X,y] @ coef is the residual."""
    idx = np.asarray(columns)
    a = gram[np.ix_(idx, idx)]
    b = gram[idx, -1]
    systems = a + np.asarray(penalties)[:, None, None] * np.eye(len(idx))
    rhs = np.broadcast_to(b, (len(penalties), len(idx)))
    slopes = np.linalg.solve(systems, rhs[..., None])[..., 0]
    return np.column_stack((slopes, -np.ones(len(penalties))))


def grid_scores(train, valid, network, features, lambdas=LAMBDAS, ridges=RIDGES):
    """Exact sum of validation node MSEs, without predicting every row per fit."""
    grid = [("none", 0.0)] + [(k, v) for k in network.matrices for v in lambdas]
    for weighting, smoothing in grid:
        response = extension(train, network, weighting, smoothing)
        # Schur complement after optimizing the node intercepts. Evaluation
        # uses only the validation rows, with the training extension frozen.
        gram = train.gram - train.sums.T @ response
        present = valid.present
        r = response[present]
        cross = valid.sums[present].T @ r
        evaluation = valid.gram - cross - cross.T + r.T @ (valid.mass[present, None] * r)
        for name, columns in features.items():
            coef = coefficients(gram, columns, ridges)
            idx = [*columns, -1]
            losses = ((coef @ evaluation[np.ix_(idx, idx)]) * coef).sum(axis=1)
            for ridge, loss in zip(ridges, losses):
                yield Setting(name, weighting, smoothing, ridge), loss


def train_data(x, y, node, network, *, by_day=False):
    # Preserve total weight across objectives so lambda and ridge scales match.
    weights = np.full(len(y), len(np.unique(node))/len(y)) if by_day else node_weights(node)
    scaling = Scaling.fit(x, weights)
    center = np.average(y, weights=weights)
    moments = Moments.build(scaling.transform(x), y - center, node, len(network.component),
                            weights if by_day else None)
    return scaling, center, moments


def fit_predict(train, network, setting, columns, x, node):
    """Use only the selected columns, returning predictions and local offsets."""
    scaling, center, moments = train
    response = extension(moments, network, setting.weighting, setting.smoothing)
    gram = moments.gram - moments.sums.T @ response
    beta = coefficients(gram, columns, [setting.ridge])[0]
    offsets = -response[:, [*columns, -1]] @ beta
    pred = center + scaling.transform(x)[:, columns] @ beta[:-1] + offsets[node]
    return pred, offsets[node]
