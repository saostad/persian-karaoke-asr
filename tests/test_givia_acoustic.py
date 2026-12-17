"""Checks for the local singer adaptation workflow. No songs or downloads needed."""

import numpy as np
import pytest
import torch

from scripts import givia_acoustic as head
from scripts import givia_singing_pilot as pilot


def example():
    clips = [pilot.Clip("train", "artist", 1, 3, "آب آبی", 1, 3)]
    info = {
        "train": pilot.manifest(clips),
        "train_count": 1,
        "model": pilot.REPO,
        "revision": pilot.REVISION,
        "tap_layers": [21, 29],
        "vocabulary": ["", "ا", "ب", "ی"],
        "evaluation": [["test", 0, 0, 5]],
    }
    return clips, info


def test_letter_targets_keep_repeats_and_normalize_variants():
    clips, info = example()
    assert head.supervision(clips, info, [1.0]) == [[1, 2, 1, 2, 3]]


def test_no_training_on_evaluation_recordings():
    clips, info = example()
    info["evaluation"][0][0] = "train"
    with pytest.raises(ValueError, match="overlap"):
        head.supervision(clips, info, [1.0])


def test_snapshot_and_confidence_guard():
    clips, info = example()
    for weights in [[], [0.0], [np.nan], [1.1]]:
        with pytest.raises(ValueError, match="confidence"):
            head.supervision(clips, info, weights)
    info["tap_layers"] = [20, 28]
    with pytest.raises(ValueError, match="Incompatible"):
        head.supervision(clips, info, [1.0])


def test_shard_boundaries_and_finiteness(tmp_path):
    data = tmp_path / "block.npz"
    x = np.zeros((6, head.WIDTH), np.float16)
    p = np.zeros((6, 3), np.float16)
    x[:, 0] = np.arange(6)
    np.savez(data, x=x, p=p, n=[2, 4])
    batch = head.read_shard(data, 2, 3)
    assert [len(h) for h, z in batch] == [2, 4]
    assert batch[1][0][0, 0] == 2
    with pytest.raises(ValueError, match="frame data"):
        head.read_shard(data, 2, 4)
    x[0, 0] = np.inf
    np.savez(data, x=x, p=p, n=[2, 4])
    with pytest.raises(ValueError, match="frame data"):
        head.read_shard(data, 2, 3)


@pytest.mark.parametrize("extended", [False, True])
def test_finite_local_gradient_and_unusable_ctc_target(monkeypatch, extended):
    monkeypatch.setattr(head, "FRAMES", 32)
    model = head.AcousticHead(36, extended)
    if not extended:
        assert sum(v.numel() for v in model.parameters()) == 574692
    batch = [(np.zeros((24, head.WIDTH), np.float16), np.zeros((24, 36), np.float16))]
    loss = head.loss(model, batch, [[1, 2, 2, 3]], [0.8], "cpu")
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    with pytest.raises(ValueError, match="Insufficient"):
        head.loss(model, batch, [[1] * 13], [1.0], "cpu")


def test_ctc_folding_keeps_all_probability_mass():
    from scripts import givia_acoustic_cache as cache

    vocab = {"<pad>": 0, "|": 1, "آ": 2, "ا": 3, "ی": 4, "ي": 5, "?": 6}
    alphabet, columns = cache.groups(vocab)
    assert alphabet == ["", "ا", "ی"]
    probs = np.array([[0.1, 0.1, 0.3, 0.2, 0.1, 0.15, 0.05]])
    result = np.exp(cache.collapse(np.log(probs), columns))
    np.testing.assert_allclose(result, [[0.25, 0.5, 0.25]], atol=1e-6)
    with pytest.raises(ValueError, match="blank"):
        cache.groups({"<pad>": 1, "|": 0})


def test_training_confidence_uses_only_clip_times():
    from scripts import givia_acoustic_cache as cache

    clip = pilot.Clip("train", "artist", 1, 2, "آب", 0.9, 2.1)
    vocab = {"<pad>": 0, "ا": 1, "ب": 2}
    matrix = np.eye(3)[[0, 0, 0, 0, 1, 1, 2, 2, 0, 0, 0, 0]]
    assert cache.confidence(clip, matrix, 4, vocab) == 1.0
    clip.text = "داده"
    assert cache.confidence(clip, matrix, 4, vocab) == 0.35


def test_encoder_callbacks_are_removed_on_failure():
    from scripts import givia_acoustic_cache as cache

    class Encoder:
        def __init__(self):
            self.layers = [torch.nn.Identity() for _ in range(29)]

    encoder = Encoder()
    with (
        pytest.raises(ValueError, match="synthetic"),
        cache.normalized_states(encoder) as states,
    ):
        encoder.layers[20](torch.tensor([[[1.0, 2.0]]]))
        assert states[21].shape == (1, 1, 2)
        assert states[21].dtype == torch.float16
        raise ValueError("synthetic")
    assert not states
    assert all(not layer._forward_hooks for layer in encoder.layers)
