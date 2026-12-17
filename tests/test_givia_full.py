"""Synthetic tests for singer splits, pooled CER, and safe checkpoint selection."""

import pytest
import torch

from scripts import givia_singing_full as full
from scripts.givia_singing_pilot import Clip


def clip(song, artist, text):
    return Clip(song, artist, 1, 10, text, 0.5, 10.5)


def test_distinct_sets_allow_song_clip_overlap_only_on_test_side():
    dev = [clip("a", "one", "سلام")]
    test = [clip("b", "two", "مردم")]
    songs = {"b": ("two", "مردم")}
    meta = full.benchmark_manifest(dev, test, songs)
    assert meta["overlap_between_test_sets"] == 1
    with pytest.raises(ValueError, match="overlap"):
        full.benchmark_manifest(dev, [clip("a", "three", "نور")], songs)
    with pytest.raises(ValueError, match="overlap"):
        full.benchmark_manifest(dev, test, {"q": ("one", "نور")})
    with pytest.raises(ValueError, match="lyrics"):
        full.benchmark_manifest(dev, test, {"q": ("two", "روزیسلامکردم")})


def test_covers_and_lyric_reuse():
    assert full.overlaps("ab123456789", ["ab123456788"], [])
    assert full.overlaps("helloworld", [], ["lowor"])
    assert not full.overlaps("alpha", ["bravo"], ["charlie"])


def test_cer_sign_and_paired_bootstrap():
    refs = ["تنها", "مردم", "نور"]
    base = [full.score(r, p) for r, p in zip(refs, ["تن ها", "مر", "نور"], strict=True)]
    adapted = [
        full.score(r, p) for r, p in zip(refs, ["تنها", "مردم", "نو"], strict=True)
    ]
    result = full.contrast(base, adapted, ["a", "a", "b"])
    assert full.summarize(adapted)["deletions"] == 1
    assert result["relative_error_reduction_pct"] == 50.0
    assert result["delta_pp"] == pytest.approx(-9.0909)
    assert result["artists"] == 2
    assert result["better"] == result["worse"] == result["tied"] == 1
    a, b = result["artist_bootstrap_95_pp"]
    assert a < 0 < b
    with pytest.raises(ValueError, match="Mismatched"):
        full.contrast(base, [adapted[-1]] * 3, ["a", "a", "b"])


def test_encoder_cache_replay_uses_only_last_two_layers():
    class Layer:
        def __init__(self, delta):
            self.delta = delta

        def __call__(self, x, mask):
            assert mask is None
            return x + self.delta

    class Encoder:
        layers = (Layer(100), Layer(2), Layer(3))

        @staticmethod
        def layer_norm(x):
            return x * 4

    x = torch.tensor(1.0, requires_grad=True)
    y = full.finish_encoder(Encoder(), x)
    y.backward()
    assert y.item() == 24
    assert x.grad.item() == 4


def test_non_finite_checkpoint_rejected(tmp_path):
    dest = tmp_path / "bad.safetensors"
    with pytest.raises(ValueError, match="Nonfinite"):
        full.save({"test": torch.tensor([float("nan")])}, dest)
    assert not dest.exists()
