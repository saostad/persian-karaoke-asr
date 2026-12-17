"""Reproduce the compact Persian word selectors from private numeric examples.

Each NPZ has one row per candidate, with x (numeric features), y (single-edit
word error reduction divided by edit width), recording (audio SHA-256), and
fold (artist group index). Supply only development recordings in this file.
The exclusion JSONL contains a sha256 field for every independent check.
Pass --hold-out to reproduce one development fold. Without it, fit all the
development recordings. The JSON export contains neither text nor identifiers.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from scripts.givia_local import Frozen, tree_data
from scripts.givia_wer import index, read

WIDTHS = {
    "alternate": 51,
    "network": 126,
    "spacing": 91,
    "word_context": 153,
    "segmentation": 64,
    "confidence": 314,
    "gaps": 314,
    "neighbors": 338,
    "pair_audio": 335,
    "pair_matched": 335,
    "letter_audio": 339,
    "letter_matched": 339,
}

# Iterations, maximum leaves, learning rate, L2 regularization, seed.
TREE_SPECS = {
    "alternate": (100, 10, 0.085, 4, 71235),
    "spacing": (80, 6, 0.08, 5, 191),
    "word_context": (95, 9, 0.08, 5, 191),
    "segmentation": (100, 8, 0.08, 4, 191),
    "gaps": (100, 8, 0.08, 6, 695),
    "pair_audio": (110, 7, 0.08, 4, 54),
    "letter_audio": (110, 7, 0.08, 4, 54),
}


def training_rows(path, kind, excluded, hold_out=None):
    with np.load(path, allow_pickle=False) as data:
        x, y, audio, fold = (data[k] for k in ("x", "y", "recording", "fold"))
    if x.ndim != 2 or x.shape[1] != WIDTHS[kind] or not len(x):
        raise ValueError("Unexpected feature dimensions")
    if any(a.shape != (len(x),) for a in (y, audio, fold)):
        raise ValueError("Expected one target, recording and fold per candidate")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(abs(y) > 1):
        raise ValueError("Invalid edit data")
    if fold.dtype.kind not in "iu" or np.any(fold < 0):
        raise ValueError("Invalid fold index")
    if audio.dtype.kind != "U":
        raise ValueError("Recording digests must be strings")
    assignments = {}
    for key, group in zip(audio.tolist(), fold.tolist(), strict=True):
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid recording digest")
        if key in excluded:
            raise ValueError("Independent recording included in development data")
        if assignments.setdefault(key, group) != group:
            raise ValueError("A recording appears in more than one fold")
    if hold_out is not None:
        mask = fold != hold_out
        if mask.all() or not mask.any():
            raise ValueError("Empty training or validation split")
        x, y = x[mask], y[mask]
    return x.astype(np.float64), y.astype(np.float64)


def fit(kind, x, y):
    """Check that inference on the serialized parameters reproduces the fitted model."""
    if kind in {"neighbors", "pair_matched", "letter_matched"}:
        from inspect import signature

        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from threadpoolctl import threadpool_limits

        # Equal-cost spelling changes give no information about the better choice.
        mask = y != 0
        labels = np.sign(y[mask])
        valid = (0.5, 1) if kind == "pair_matched" else (1,)
        if set(labels) != {-1, 1} or not np.isin(abs(y[mask]), valid).all():
            raise ValueError("Expected both helpful and harmful one-word edits")
        # A single corrected word in a split or merge is worth half the pair.
        weight = abs(y[mask]) if kind == "pair_matched" else None
        train = x[mask]
        penalty = (
            {"alpha": 100.0}
            if "alpha" in signature(LogisticRegression).parameters
            else {"C": 0.01}
        )
        with threadpool_limits(limits=2):
            scaler = StandardScaler().fit(train)
            model = LogisticRegression(max_iter=250, **penalty).fit(
                scaler.transform(train), labels, sample_weight=weight
            )
            weights = model.coef_[0] / scaler.scale_
            offset = float(model.intercept_[0] - scaler.mean_ @ weights)
            np.testing.assert_allclose(
                x @ weights + offset,
                model.decision_function(scaler.transform(x)),
                atol=1e-9,
                rtol=1e-9,
            )
        return {"weights": weights.tolist(), "offset": offset}
    if kind in TREE_SPECS:
        from sklearn.ensemble import HistGradientBoostingRegressor

        iterations, leaves, rate, penalty, seed = TREE_SPECS[kind]
        model = HistGradientBoostingRegressor(
            max_iter=iterations,
            max_leaf_nodes=leaves,
            learning_rate=rate,
            l2_regularization=penalty,
            early_stopping=False,
            random_state=seed,
        ).fit(x, y)
        params = tree_data(model)
        numeric = Frozen(params).predict(x)
    elif kind in {"network", "confidence"}:
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler().fit(x)
        z = scaler.transform(x)
        model = Ridge(alpha=3500.0).fit(z, y)
        weights = model.coef_ / scaler.scale_
        offset = float(model.intercept_ - scaler.mean_ @ weights)
        params = {"weights": weights.tolist(), "offset": offset}
        numeric = x @ weights + offset
        x = z
    else:
        raise ValueError("Unknown selector")
    np.testing.assert_allclose(numeric, model.predict(x), atol=1e-10, rtol=1e-10)
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=WIDTHS)
    parser.add_argument("examples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exclude", required=True, type=Path)
    parser.add_argument("--hold-out", type=int)
    args = parser.parse_args()
    exclusions = index(read(args.exclude))
    if not exclusions:
        parser.error("Supply the independent recording digests")
    x, y = training_rows(args.examples, args.kind, exclusions, args.hold_out)
    payload = json.dumps(fit(args.kind, x, y), allow_nan=False, separators=(",", ":"))
    with args.output.open("x", encoding="utf-8") as out:
        out.write(payload + "\n")
    print(f"Fitted {args.kind} on {len(x)} decisions with {x.shape[1]} inputs")


if __name__ == "__main__":
    main()
