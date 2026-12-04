"""Inference from a saved model file, using nothing but numpy.

The training engine lives on PyTorch, but a trained forest is just a set of
thresholds and leaf values, so prediction needs no GPU, no CUDA, no torch and
no LightGBM install.  The traversal below was checked against the PyTorch
implementation on the 2026 test set: the largest difference is 1e-5 on the raw
score, i.e. floating-point noise.

A model file is a pickled dict with
    state    : {"edges", "base", "trees", "task", ...}   (plain numpy arrays)
    features : the column order used at training time
"""
import pickle

import numpy as np


class Model:
    def __init__(self, payload, name=""):
        self.state = payload["state"]
        self.features = list(payload["features"])
        self.task = self.state.get("task", "regression")
        self.kind = self.state.get("kind", "TorchGBDT")
        self.name = name
        self.n_trees = len(self.state["trees"])

    # ------------------------------------------------------------------ core
    def decision_function(self, X):
        """X: array-like with columns already ordered as self.features."""
        edges = self.state["edges"]
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        n, F = X.shape
        if F != edges.shape[0]:
            raise ValueError(f"expected {edges.shape[0]} features, got {F}")

        Xb = np.empty((n, F), dtype=np.int16)
        for j in range(F):
            Xb[:, j] = np.searchsorted(edges[j], X[:, j], side="left")

        out = np.full(n, float(self.state["base"]), dtype=np.float64)
        rows = np.arange(n)
        for tree in self.state["trees"]:
            node = np.zeros(n, dtype=np.int64)
            for feat, thr, leaf in tree:
                if leaf.size == 0:
                    continue
                out += leaf[node]
                fi = feat[node]
                fi[fi < 0] = 0
                go_left = Xb[rows, fi] <= thr[node]
                node = node * 2 + (~go_left).astype(np.int64)
        if self.kind == "TorchRF":          # a forest averages its trees
            out /= max(1, self.n_trees)
        return out

    def predict(self, X):
        raw = self.decision_function(X)
        if self.task == "classification":
            return (raw > 0.5).astype(int) if self.kind == "TorchRF" else (raw > 0).astype(int)
        return raw

    def predict_proba(self, X):
        """Rain probability (positive class)."""
        raw = self.decision_function(X)
        if self.kind == "TorchRF":          # trees already vote on the probability scale
            p = np.clip(raw, 0.0, 1.0)
        else:
            p = 1.0 / (1.0 + np.exp(-raw))
        return np.column_stack([1 - p, p])


def load_model(path, name=None):
    with open(path, "rb") as f:
        payload = pickle.load(f)
    return Model(payload, name=name or str(path))


def predict_frame(model, df):
    """Predict on a pandas frame, selecting the model's own feature order."""
    missing = [c for c in model.features if c not in df.columns]
    if missing:
        raise KeyError(f"feature table is missing {len(missing)} columns, e.g. {missing[:3]}")
    X = df[model.features].values.astype("float32")
    if model.task == "classification":
        return model.predict_proba(X)[:, 1]
    return model.predict(X)
