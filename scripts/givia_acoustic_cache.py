"""Rebuild frozen training features using the pre-edit catalog and cached CTC emissions.

The inputs stay local. Each frame-index JSON records the WAV digest and the
filename of its NumPy log probabilities. Set --frames to the directory of
these JSON files. The feature cache uses approximately 14 GiB for 15 hours.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from rapidfuzz.distance import Levenshtein
from torch.nn import functional as F

from scripts import givia_acoustic as acoustic
from scripts import givia_singing_full as full
from scripts import givia_singing_pilot as pilot

TAPS = (21, 29)


def groups(vocab):
    if set(vocab.values()) != set(range(len(vocab))) or vocab.get("<pad>") != 0:
        raise ValueError("Non-contiguous frame vocabulary or wrong blank")
    letters = {
        c: pilot.key(c)
        for c in vocab
        if len(c) == 1 and pilot.key(c) and ord(pilot.key(c)) > 0x600
    }
    alphabet = ["", *sorted(set(letters.values()))]
    labels = [[] for _ in alphabet]
    for symbol, i in vocab.items():
        labels[alphabet.index(letters.get(symbol, ""))].append(i)
    return alphabet, [sorted(group) for group in labels]


def confidence(clip, matrix, rate, vocab):
    span = matrix[max(0, round(clip.start * rate)) : round(clip.end * rate)]
    if not len(span):
        raise ValueError("Empty confidence window")
    ids = span.argmax(1)
    change = np.r_[True, ids[:-1] != ids[1:]]
    lookup = {v: k for k, v in vocab.items() if len(k) == 1 and k != "|"}
    recognized = pilot.key("".join(lookup.get(c, "") for c in ids[change]))
    sim = Levenshtein.normalized_similarity(recognized, pilot.key(clip.text))
    return min(1.0, max(0.35, (sim - 0.4) / 0.43))


def collapse(matrix, columns):
    """Aggregate equivalent Persian letters. Fold unsupported tokens into blank."""
    x = matrix.astype(np.float32, copy=False)
    return np.stack(
        [
            np.logaddexp.reduce(x[:, idx], axis=1) if len(idx) > 1 else x[:, idx[0]]
            for idx in columns
        ],
        axis=-1,
    )


def prepared(clips, frames, root, vocab, columns):
    for song, items in itertools.groupby(clips, key=lambda c: c.song):
        file = root / "songs" / song / "vocals16k.wav"
        info = json.loads((frames / (song + ".json")).read_text())
        if song != info["id"] or acoustic.checksum(file) != info["audio"]:
            raise ValueError("Cached emissions do not match the vocal recording")
        matrix = np.load(
            frames / Path(info["frames"]).name, mmap_mode="r", allow_pickle=False
        )
        if matrix.ndim != 2 or matrix.shape[1] != len(vocab):
            raise ValueError("Unexpected CTC vocabulary size")
        rate = len(matrix) / sf.info(file).duration
        for clip in items:
            wave = clip.audio(root)
            n = (len(wave) + 319) // 320
            if not 0 < n <= acoustic.FRAMES:
                raise ValueError("Unexpected vocal duration")
            positions = (clip.left + 0.02 * (np.arange(n) + 0.5)) * rate
            window = matrix[np.clip(positions.astype(int), 0, len(matrix) - 1)]
            yield (
                wave,
                collapse(window, columns).astype(np.float16),
                confidence(clip, matrix, rate, vocab),
            )


@contextmanager
def normalized_states(encoder):
    states = {}
    handles = []

    def capture(index):
        def record(_module, _args, value):
            y = value if torch.is_tensor(value) else value[0]
            states[index] = F.layer_norm(y.float(), (y.shape[-1],)).half()

        return record

    try:
        for layer in TAPS:
            handles.append(
                encoder.layers[layer - 1].register_forward_hook(capture(layer))
            )
        yield states
    finally:
        for h in handles:
            h.remove()
        states.clear()


@torch.inference_mode()
def encode(proc, encoder, states, batch):
    waves = [w for w, _, _ in batch]
    args = proc(waves, sampling_rate=pilot.RATE, return_tensors="pt").input_features
    states.clear()
    encoder(args.to("mps", torch.float16))
    joined = torch.cat([states[i] for i in TAPS], dim=-1)
    states.clear()
    return (
        torch.cat([joined[j, : len(p)] for j, (_, p, _) in enumerate(batch)])
        .cpu()
        .numpy()
    )


def shards(items: Iterator):
    while block := list(itertools.islice(items, acoustic.SHARD)):
        yield block


def build(snapshot, root, frames, vocabulary, dest):
    clips, _, _ = full.training_pool(snapshot)
    vocab = json.loads(vocabulary.read_text())
    alphabet, columns = groups(vocab)
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True, mode=0o700)
    estimated = (
        sum((c.right - c.left) * 50 for c in clips)
        * (acoustic.WIDTH + len(columns))
        * 2
    )
    if shutil.disk_usage(dest).free < estimated + 2 * 2**30:
        raise OSError("Insufficient space for frozen training features")
    directory = dest / "train"
    directory.mkdir()
    proc, model = pilot.load_base()
    encoder = model.model.encoder
    items = prepared(clips, frames, root, vocab, columns)
    weights = []
    with normalized_states(encoder) as states:
        for block in shards(items):
            start = len(weights)
            hidden = [
                encode(proc, encoder, states, block[i : i + 8])
                for i in range(0, len(block), 8)
            ]
            probs = np.concatenate([p for _, p, _ in block])
            weights.extend(w for _, _, w in block)
            f = directory / f"{start}.npz"
            np.savez(
                f, x=np.concatenate(hidden), p=probs, n=[len(p) for _, p, _ in block]
            )
            acoustic.read_shard(f, len(block), len(columns))
            if start % 128 == 0:
                print("Encoded", len(weights))
    if len(weights) != len(clips):
        raise ValueError("Missing training features")
    confidence_file = dest / "weights.json"
    confidence_file.write_text(json.dumps(weights))
    # The training-only export deliberately contains no evaluation audio or text.
    meta = {
        "train": pilot.manifest(clips),
        "model": pilot.REPO,
        "revision": pilot.REVISION,
        "train_count": len(clips),
        "evaluation": [],
        "weights": acoustic.checksum(confidence_file),
        "vocabulary": alphabet,
        "tap_layers": list(TAPS),
    }
    acoustic.supervision(clips, meta, weights)
    full.write_json(dest / "manifest.json", meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("snapshot", "root", "frames", "vocabulary", "dest"):
        parser.add_argument("--" + arg, type=Path, required=True)
    build(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
