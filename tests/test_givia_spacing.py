import numpy as np
import pytest
import torch

from scripts import givia_spacing as spacing


def test_four_head_model_and_spacing_only_input():
    plain, _ = spacing.sequence("کتابخانه")
    split, boundaries = spacing.sequence("کتاب خانه")
    assert split == plain
    assert np.flatnonzero(boundaries).tolist() == [3, 7]
    network = spacing.Breaks().eval()
    assert network(torch.tensor([split])).shape == (1, len(split), 4)
    assert sum(t.numel() for t in network.parameters()) == 159444


def test_mask_counts_context_once():
    for n in (12, 175, 176, 177, 800):
        x = [2] * n
        y = [float(i % 3 == 0) for i in range(n)]
        rng = np.random.default_rng(0)
        rows = list(spacing.chunks([(2, x, y)], rng))
        assert sum(mask.sum() for _, _, mask in rows) == n
        assert all(mask.sum() == mask[:, 2].sum() for _, _, mask in rows)
        actual = np.concatenate([q[mask > 0] for _, q, mask in rows])
        np.testing.assert_array_equal(actual, y)


def test_exclude_audio_before_compilation():
    a, b = "a" * 64, "b" * 64
    item = {"sha256": a, "sources": ["یک متن کوتاه برای آزمایش"] * 4}
    assert len(spacing.prepare([item], {b})) == 4
    with pytest.raises(ValueError, match="Independent"):
        spacing.prepare([item], {a})
    with pytest.raises(ValueError, match="Duplicate"):
        spacing.prepare([item, item], {b})
    with pytest.raises(ValueError, match="four"):
        spacing.prepare([dict(item, sources=[""])], {b})
    with pytest.raises(ValueError, match="Insufficient"):
        spacing.prepare([dict(item, sources=[""] * 4)], {b})
