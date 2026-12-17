"""Local Givia singing experiment. Read-only karaoke catalog, offline weights, separate LoRA.

Use the uv environment with Python 3.12 on Apple Silicon. Run the actions
prepare, train, evaluate, songs in order, passing the same new --dest to each.
Only songs needs the karaoke source checkout on PYTHONPATH. The model loader
uses the cached v6 revision. The local adapter needs load_base + load_adapter.
The temporary encoded.npy can be removed once training is complete.
Scores ignore punctuation and spacing. Online lyrics are proxy references.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from rapidfuzz.distance import Levenshtein
from torch import nn
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput

REPO = "givia/whisper-large-v3-turbo-persian"
REVISION = "e817c3218df7ef652590f3e53b9035ab8f2c5fb2"
SEED = 161226
RATE = 16000


def key(s):
    s = s.lower().translate(str.maketrans("يكأإآؤى", "یکاااوی"))
    return "".join(c for c in s if c.isalnum())


@dataclass
class Clip:
    song: str
    artist: str
    start: float
    end: float
    text: str
    left: float
    right: float

    def audio(self, root):
        with sf.SoundFile(root / "songs" / self.song / "vocals16k.wav") as f:
            assert f.samplerate == RATE and f.channels == 1
            f.seek(round(self.left * RATE))
            return f.read(round((self.right - self.left) * RATE), dtype="float32")


def passages(song, artist, duration, lines, reference):
    # Require consecutive complete source lines, even when the display split them differently.
    words = [" ".join(w["text"] for w in line["words"]).strip() for line in lines]
    i = 0
    while i < len(lines):
        start = lines[i]["start"]
        best = None
        for j in range(i, min(i + 6, len(lines))):
            end = lines[j]["end"]
            if end - start > 19 or (
                j > i and lines[j]["start"] - lines[j - 1]["end"] > 1.6
            ):
                break
            t = " ".join(words[i : j + 1])
            k = key(t)
            if not (
                6 <= end - start
                and 22 <= len(k) <= 150
                and 2 <= len(k) / (end - start) <= 17
            ):
                continue
            if k not in reference or not re.fullmatch(r"[\u0600-\u06ff\u200c ]+", t):
                continue
            # Reject uncertain boundaries instead of cropping a neighbouring word.
            before = lines[i - 1]["end"] if i else 0
            after = lines[j + 1]["start"] if j + 1 < len(lines) else duration
            if start - before < 0.12 or after - end < 0.12 or end > duration:
                continue
            best = (
                j,
                Clip(
                    song,
                    artist,
                    start,
                    end,
                    t,
                    max(start - 0.4, (before + start) / 2),
                    min(end + 0.4, (after + end) / 2),
                ),
            )
        if best:
            j, clip = best
            yield clip
            i = j + 1
        else:
            i += 1


def catalog(root):
    sql = """
    SELECT s.id,s.artist,s.duration,l.data,r.text,r.provider,r.score,a.detail,l.version,l.note
    FROM songs s JOIN lyrics l ON l.song_id=s.id AND l.version=s.lyrics_version
    LEFT JOIN reference_lyrics r ON r.song_id=s.id AND r.used=1
    LEFT JOIN steps a ON a.song_id=s.id AND a.name='align' AND a.status='done'
    WHERE s.language='fa' AND s.status='ready' AND l.source='aligner' ORDER BY s.id"""
    db = sqlite3.connect(
        (root / "karaoke.db").resolve().as_uri() + "?mode=ro", uri=True
    )
    try:
        rows = db.execute(sql).fetchall()
    finally:
        db.close()
    counts = Counter()
    pool, refs = {}, {}
    for (
        song,
        artist,
        duration,
        data,
        text,
        provider,
        score,
        detail,
        version,
        note,
    ) in rows:
        if not text or provider not in ("lrclib", "web", "video"):
            counts["no_source"] += 1
            continue
        if (score or 0) < 0.90:
            counts["weak_match"] += 1
            continue
        a = json.loads(detail or "{}")
        artist = key(artist or "")
        if (
            not artist
            or "words checked with" not in (note or "")
            or a.get("version") != version
            or a.get("kept_lines") != []
            or a.get("dropped_unheard") != []
        ):
            counts["uncertain_alignment_or_artist"] += 1
            continue
        source = [key(t) for t in text.splitlines() if key(t)]
        allowed = {
            "".join(source[i : i + n]) for i in range(len(source)) for n in range(1, 9)
        }
        clips = list(
            passages(song, artist, duration, json.loads(data)["lines"], allowed)
        )
        if not clips:
            counts["no_passage"] += 1
            continue
        pool[song] = clips
        refs[song] = (key(text), provider)
        counts["eligible"] += 1
    return pool, refs, counts


def partition(pool, refs):
    rng = random.Random(SEED)
    artists = sorted({clips[0].artist for clips in pool.values()})
    rng.shuffle(artists)
    reserved = set(artists[: round(len(artists) * 0.25)])
    test_songs = [song for song in pool if pool[song][0].artist in reserved]
    # Screen for covers via lyric similarity. Reject exact held-out passages.
    forbidden = [refs[s][0] for s in test_songs]
    train_songs = [
        s
        for s in pool
        if s not in test_songs
        and not any(
            Levenshtein.normalized_similarity(refs[s][0], t, score_cutoff=0.65)
            for t in forbidden
        )
    ]

    def take(songs, n, avoid):
        taken, seen = [], set()
        groups = [pool[s][:] for s in songs]
        for g in groups:
            rng.shuffle(g)
        while groups and len(taken) < n:
            rng.shuffle(groups)
            for g in groups:
                c = g.pop()
                k = key(c.text)
                if k not in seen and not any(k in r for r in avoid):
                    seen.add(k)
                    taken.append(c)
                    if len(taken) == n:
                        break
            groups = [g for g in groups if g]
        return taken

    test = take(test_songs, 128, [])
    train = take(train_songs, 768, forbidden)
    assert train and test
    assert not {c.artist for c in train} & {c.artist for c in test}
    assert not {key(c.text) for c in train} & {key(c.text) for c in test}
    return train, test, test_songs


def describe(clips):
    return {
        "clips": len(clips),
        "artists": len({c.artist for c in clips}),
        "songs": len({c.song for c in clips}),
        "hours": round(sum(c.end - c.start for c in clips) / 3600, 3),
    }


def load_base():
    kw = {"revision": REVISION, "local_files_only": True}
    proc = WhisperProcessor.from_pretrained(REPO, **kw)
    model = WhisperForConditionalGeneration.from_pretrained(
        REPO, dtype=torch.float16, **kw
    )
    return proc, model.requires_grad_(False).to("mps").eval()


@torch.no_grad()
def encode(root, clips, proc, model, dest):
    start = time.monotonic()
    cache = np.lib.format.open_memmap(
        dest, mode="w+", shape=(len(clips), 1500, 1280), dtype="float16"
    )
    for i in range(0, len(clips), 8):
        audio = [c.audio(root) for c in clips[i : i + 8]]
        x = proc(audio, sampling_rate=RATE, return_tensors="pt").input_features
        hidden = (
            model.model.encoder(x.to("mps", torch.float16))
            .last_hidden_state.cpu()
            .numpy()
        )
        if not np.isfinite(hidden).all():
            raise ValueError("invalid encoder output")
        cache[i : i + len(audio)] = hidden
        if i % 128 == 0:
            print("encoded", i + len(audio), round(time.monotonic() - start, 1))
    cache.flush()


def manifest(clips):
    import hashlib

    return hashlib.sha256(
        json.dumps([vars(c) for c in clips], sort_keys=True).encode()
    ).hexdigest()


def prepare(root, dest):
    pool, refs, counts = catalog(root)
    train, test, _ = partition(pool, refs)
    clips = test + train
    info = {
        "base": REPO,
        "revision": REVISION,
        "seed": SEED,
        "counts": counts,
        "candidates": describe([c for g in pool.values() for c in g]),
        "train": describe(train),
        "test": describe(test),
        "digest": manifest(clips),
    }
    print(info)
    dest.mkdir(parents=True, exist_ok=False)
    proc, model = load_base()
    encode(root, train, proc, model, dest / "encoded.npy")
    (dest / "manifest.json").write_text(json.dumps(info, indent=2))


class LoRA(nn.Module):
    """Rank-8 residual in FP32. The original projection stays frozen."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, 8, bias=False)
        self.up = nn.Linear(8, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + (2 * self.up(self.down(x.float()))).to(x.dtype)


def attach(model):
    for layer in model.model.decoder.layers:
        for attn in (layer.self_attn, layer.encoder_attn):
            for k in ("q_proj", "v_proj"):
                setattr(attn, k, LoRA(getattr(attn, k)).to("mps"))
    return {k: v for k, v in model.named_parameters() if v.requires_grad}


def targets(proc, c):
    # Timestamp tokens have 20 ms resolution. Whisper shifts the targets right by one.
    tok = proc.tokenizer
    ts = tok.convert_tokens_to_ids("<|0.00|>")
    prefix = [tok.convert_tokens_to_ids(k) for k in ("<|fa|>", "<|transcribe|>")]
    tokens = tok.encode(" " + c.text, add_special_tokens=False)
    return torch.tensor(
        [
            *prefix,
            ts + round((c.start - c.left) * 50),
            *tokens,
            ts + round((c.end - c.left) * 50),
            tok.eos_token_id,
        ]
    )


def fit(model, proc, train, features, dest):
    from safetensors.torch import save_file

    torch.manual_seed(SEED)
    params = attach(model)
    print("trainable", sum(p.numel() for p in params.values()))
    opt = torch.optim.AdamW(params.values(), lr=2e-4)
    labels = [targets(proc, c) for c in train]
    order = list(range(len(train)))
    rng = random.Random(SEED)
    losses = []
    start = time.monotonic()
    for epoch in range(3):
        rng.shuffle(order)
        epoch_loss = []
        for i in range(0, len(order), 8):
            ids = order[i : i + 8]
            h = torch.from_numpy(features[ids]).to("mps")
            y = nn.utils.rnn.pad_sequence(
                [labels[k] for k in ids], batch_first=True, padding_value=-100
            ).to("mps")
            opt.zero_grad(set_to_none=True)
            loss = model(
                encoder_outputs=BaseModelOutput(last_hidden_state=h),
                labels=y,
                use_cache=False,
            ).loss
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(params.values()), 1.0, error_if_nonfinite=True
            )
            opt.step()
            epoch_loss.append(loss.item())
            if i % 256 == 0:
                print(
                    epoch + 1,
                    i,
                    round(float(np.mean(epoch_loss)), 4),
                    round(time.monotonic() - start, 1),
                )
        losses.append(float(np.mean(epoch_loss)))
    info = {
        "epochs": 3,
        "train_loss": losses,
        "seconds": round(time.monotonic() - start, 2),
        "parameters": sum(p.numel() for p in params.values()),
        "lr": 2e-4,
        "batch": 8,
        "rank": 8,
        "alpha": 16,
    }
    save_file(
        {k: v.detach().cpu() for k, v in params.items()},
        str(dest / "adapter.safetensors"),
        metadata={"revision": REVISION, "base": REPO},
    )
    (dest / "fit.json").write_text(json.dumps(info, indent=2))
    print(info)


def inputs(root, dest):
    pool, refs, _ = catalog(root)
    train, test, songs = partition(pool, refs)
    info = json.loads((dest / "manifest.json").read_text())
    if info["digest"] != manifest(test + train) or info["revision"] != REVISION:
        raise ValueError("Catalog or model changed. Prepare a fresh output directory.")
    return train, test, songs, refs


def train_adapter(root, dest):
    if (dest / "adapter.safetensors").exists():
        raise FileExistsError(
            "Choose a new output directory to preserve the previous adapter."
        )
    train, _, _, _ = inputs(root, dest)
    proc, model = load_base()
    features = np.load(dest / "encoded.npy", mmap_mode="r")
    if len(features) != len(train):
        raise ValueError("Unexpected cache size. Prepare a fresh output directory.")
    fit(model, proc, train, features, dest)


def load_adapter(model, dest):
    from safetensors.torch import load_file

    params = attach(model)
    stored = load_file(str(dest / "adapter.safetensors"))
    assert params.keys() == stored.keys()
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(stored[k])
    model.eval()


@torch.no_grad()
def decode(model, proc, audio):
    hyps = []
    for i, wave in enumerate(audio):
        x = proc(wave, sampling_rate=RATE, return_tensors="pt").input_features
        y = model.generate(
            x.to("mps", torch.float16),
            language="fa",
            task="transcribe",
            return_timestamps=True,
            num_beams=1,
            do_sample=False,
        )
        hyps.append(proc.batch_decode(y, skip_special_tokens=True)[0])
        if i % 32 == 0:
            print("decoded", i + 1)
    return hyps


def paired(refs, pred, adapted, artists):
    rows = []
    for ref, p, a in zip(refs, pred, adapted, strict=True):
        r = key(ref)
        rows.append(
            [len(r), Levenshtein.distance(r, key(p)), Levenshtein.distance(r, key(a))]
        )
    data = np.array(rows)
    n, before, after = map(int, data.sum(axis=0))
    groups = np.array(
        [
            data[np.array(artists) == artist].sum(axis=0)
            for artist in sorted(set(artists))
        ]
    )
    boot = groups[
        np.random.default_rng(SEED).integers(len(groups), size=(5000, len(groups)))
    ].sum(axis=1)
    changes = 100 * (boot[:, 2] - boot[:, 1]) / boot[:, 0]
    return {
        "items": len(rows),
        "artists": len(groups),
        "characters": n,
        "errors": [before, after],
        "cer_pct": [round(100 * e / n, 3) for e in (before, after)],
        "delta_pp": round(100 * (after - before) / n, 3),
        "artist_bootstrap_95_pp": np.percentile(changes, [2.5, 97.5]).round(3).tolist(),
        "better": int((data[:, 2] < data[:, 1]).sum()),
        "worse": int((data[:, 2] > data[:, 1]).sum()),
        "tied": int((data[:, 2] == data[:, 1]).sum()),
    }


def compare(proc, model, dest, audio):
    print("baseline")
    baseline = decode(model, proc, audio)
    load_adapter(model, dest)
    print("adapter")
    return baseline, decode(model, proc, audio)


def evaluate(root, dest):
    _, test, _, _ = inputs(root, dest)
    proc, model = load_base()
    audio = [c.audio(root) for c in test]
    before, after = compare(proc, model, dest, audio)
    results = paired([c.text for c in test], before, after, [c.artist for c in test])
    print(results)
    (dest / "passages.json").write_text(json.dumps(results, indent=2))


def evaluate_songs(root, dest):
    # Run the karaoke recognizer in-process only. No server, lyric lookup or database writes.
    from unittest.mock import patch

    from karaoke import transcribe as app

    pool, refs, _ = catalog(root)
    train, test, songs = partition(pool, refs)
    if (
        manifest(test + train)
        != json.loads((dest / "manifest.json").read_text())["digest"]
    ):
        raise ValueError("Catalog changed")
    random.Random(SEED).shuffle(songs)
    selected = {}
    for s in songs:
        if refs[s][1] == "lrclib":
            selected.setdefault(pool[s][0].artist, s)
        if len(selected) == 12:
            break
    proc, model = load_base()
    cfg = json.loads((root / "settings.json").read_text())
    opts = app.AsrOptions(
        backend="transformers",
        model_hf=REPO,
        model_mlx="",
        model_faster="",
        compute_type=cfg["asr_compute_type"],
        language="fa",
        beam_size=cfg["asr_beam_size"],
        condition_on_previous=cfg["asr_condition_on_previous"],
        initial_prompt=cfg["asr_initial_prompt"],
        suppress_words=cfg["asr_suppress_words"],
        max_words_per_line=cfg["max_words_per_line"],
        vad_threshold=cfg["vad_threshold"],
        vad_min_gap=cfg["vad_min_gap"],
        chunk_seconds=cfg["asr_chunk_seconds"],
        device="mps",
        hf_force_language=True,
        hf_timestamps=True,
    )

    def run():
        outputs = []
        with patch.object(app, "_hf_model", return_value=(proc, model)):
            for i, s in enumerate(selected.values()):
                wave, sr = sf.read(
                    root / "songs" / s / "vocals16k.wav", dtype="float32"
                )
                assert sr == RATE
                draft, _, stats = app.transcribe(wave, opts)
                outputs.append(
                    " ".join(w.text for line in draft.lines for w in line.words)
                )
                print("song", i + 1, "passages", stats.chunks)
        return outputs

    print("baseline songs")
    before = run()
    load_adapter(model, dest)
    print("adapter songs")
    after = run()
    results = paired(
        [refs[s][0] for s in selected.values()], before, after, list(selected)
    )
    print(results)
    (dest / "songs.json").write_text(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train", "evaluate", "songs"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dest", type=Path, default=Path("outputs/givia-v6-pilot"))
    args = parser.parse_args()
    actions = {
        "prepare": prepare,
        "train": train_adapter,
        "evaluate": evaluate,
        "songs": evaluate_songs,
    }
    actions[args.action](args.root, args.dest)


if __name__ == "__main__":
    main()
