"""Export and evaluate numeric regression trees."""

import numpy as np


def tree_data(model):
    """Translate the two fitted sklearn regressors into plain numeric nodes."""
    trees = []
    for (predictor,) in model._predictors:
        nodes = predictor.nodes
        tree = []
        for n in nodes:
            if n["is_categorical"]:
                raise ValueError("Expected numeric tree")
            if n["is_leaf"]:
                tree.append([float(n["value"])])
            else:
                tree.append(
                    [
                        int(n["feature_idx"]),
                        float(n["num_threshold"]),
                        int(n["left"]),
                        int(n["right"]),
                    ]
                )
        trees.append(tree)
    return {
        "offset": float(model._baseline_prediction.item()),
        "n": int(model.n_features_in_),
        "trees": trees,
    }


class Frozen:
    """Purely numeric, forward-only traversal. No pickle or training examples."""

    def __init__(self, data):
        self.offset = data["offset"]
        self.n = data["n"]
        self.trees = data["trees"]
        for tree in self.trees:
            if not tree:
                raise ValueError("Empty decision tree")
            for i, node in enumerate(tree):
                if len(node) == 1:
                    continue
                if len(node) != 4 or not (
                    0 <= node[0] < self.n
                    and i < node[2] < len(tree)
                    and i < node[3] < len(tree)
                ):
                    raise ValueError("Invalid decision tree")

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n or not np.isfinite(x).all():
            raise ValueError("Unexpected selector features")
        result = np.full(len(x), self.offset, dtype=np.float64)
        for j, row in enumerate(x.tolist()):
            for tree in self.trees:
                node = tree[0]
                while len(node) != 1:
                    node = tree[node[2] if row[node[0]] <= node[1] else node[3]]
                result[j] += node[0]
        return result
