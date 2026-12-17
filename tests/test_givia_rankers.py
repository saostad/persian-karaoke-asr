import json

import numpy as np
import pytest

from scripts import givia_rankers as rankers


def sample(path, width=51):
    x = np.random.default_rng(71).normal(size=(80, width))
    recording = np.repeat([f"{i:064x}" for i in range(4)], 20)
    data = {
        "x": x,
        "y": np.sign(x[:, 0]),
        "recording": recording,
        "fold": np.arange(80) // 40,
    }
    np.savez(path, **data)
    return data


@pytest.mark.parametrize("kind", list(rankers.WIDTHS))
def test_fit_and_export_numeric_only(tmp_path, kind):
    path = tmp_path / "rows.npz"
    src = sample(path, rankers.WIDTHS[kind])
    x, y = rankers.training_rows(path, kind, set())
    encoded = json.dumps(rankers.fit(kind, x, y), allow_nan=False)
    assert all(key not in encoded for key in src["recording"])
    params = json.loads(encoded)
    if kind in {"network", "confidence", "neighbors", "pair_matched", "letter_matched"}:
        pred = x @ params["weights"] + params["offset"]
    else:
        pred = rankers.Frozen(params).predict(x)
    assert pred[y > 0].mean() > pred[y < 0].mean()


@pytest.mark.parametrize("kind", ["neighbors", "letter_matched"])
def test_one_word_edits_ignore_ties_and_require_both_classes(tmp_path, kind):
    path = tmp_path / "substitutions.npz"
    sample(path, rankers.WIDTHS[kind])
    x, y = rankers.training_rows(path, kind, set())
    y[::3] = 0
    keep = y != 0
    assert rankers.fit(kind, x, y) == rankers.fit(kind, x[keep], y[keep])
    with pytest.raises(ValueError, match="helpful and harmful"):
        rankers.fit(kind, x, np.abs(y))
    with pytest.raises(ValueError, match="one-word"):
        rankers.fit(kind, x, y / 2)


def test_split_and_merge_gains_are_scaled_by_edit_width(tmp_path):
    path = tmp_path / "pairs.npz"
    sample(path, rankers.WIDTHS["pair_matched"])
    x, y = rankers.training_rows(path, "pair_matched", set())
    before = rankers.fit("pair_matched", x, y)
    y[::2] /= 2
    assert rankers.fit("pair_matched", x, y) != before
    y[0] = 0.25
    with pytest.raises(ValueError):
        rankers.fit("pair_matched", x, y)


def test_splits_and_independent_recordings(tmp_path):
    path = tmp_path / "rows.npz"
    data = sample(path)
    x, y = rankers.training_rows(path, "alternate", set(), 0)
    np.testing.assert_array_equal(x, data["x"][40:])
    np.testing.assert_array_equal(y, data["y"][40:])
    with pytest.raises(ValueError, match="Independent"):
        rankers.training_rows(path, "alternate", {data["recording"][0]}, 0)
    with pytest.raises(ValueError, match="Empty"):
        rankers.training_rows(path, "alternate", set(), 3)
    data["fold"][0] = 1
    np.savez(path, **data)
    with pytest.raises(ValueError, match="more than one fold"):
        rankers.training_rows(path, "alternate", set())


def test_reject_wrong_shape_and_unsafe_data(tmp_path):
    path = tmp_path / "rows.npz"
    data = sample(path)
    with pytest.raises(ValueError, match="dimensions"):
        rankers.training_rows(path, "network", set())
    data["x"][0, 1] = np.nan
    np.savez(path, **data)
    with pytest.raises(ValueError, match="Invalid edit"):
        rankers.training_rows(path, "alternate", set())
    np.savez(path, x=np.array([object()]))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        rankers.training_rows(path, "alternate", set())
