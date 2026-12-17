"""Train Givia v6 on the entire original filtered karaoke pool, without editing the app.

Run from the repository root with python -m scripts.givia_singing_full.
Only the full-song comparison imports the local karaoke checkout.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from scripts import givia_singing_pilot as pilot

EXPECTED = os.environ.get("KARAOKE_TRAINING_DIGEST")
DEST = Path("outputs/givia-v6-full")
LAYERS = 2


def training_pool(root):
    pool, refs, counts = pilot.catalog(root)
    clips = [c for group in pool.values() for c in group]
    if not clips or not EXPECTED or pilot.manifest(clips) != EXPECTED:
        raise ValueError("Missing or mismatched KARAOKE_TRAINING_DIGEST. Check the training manifest.")
    return clips, refs, counts


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def finish_encoder(encoder, hidden):
    for layer in encoder.layers[-LAYERS:]:
        hidden = layer(hidden, None)
    return encoder.layer_norm(hidden)


@torch.no_grad()
def prepare(root, dest):
    """Cache the frozen first 30 layers. Verify the split against normal inference."""
    clips, refs, counts = training_pool(root)
    proc, model = pilot.load_base()
    enc = model.model.encoder
    shape = (len(clips), model.config.max_source_positions, model.config.d_model)
    if (
        shutil.disk_usage(dest.parent.resolve() if dest.parent.exists() else ".").free
        < np.prod(shape) * 2 + 5 * 2**30
    ):
        raise OSError("Insufficient temporary space for the encoder cache")
    dest.mkdir(parents=True, exist_ok=False)
    info = {
        "base": pilot.REPO,
        "revision": pilot.REVISION,
        "seed": pilot.SEED,
        "digest": EXPECTED,
        "train": pilot.describe(clips),
        "counts": counts,
        "encoder_layers": LAYERS,
        "providers": dict(pilot.Counter(v[1] for v in refs.values())),
    }
    print(info)
    cache = np.lib.format.open_memmap(
        dest / "features.npy", mode="w+", shape=shape, dtype="float16"
    )
    start = time.monotonic()
    saved = []

    def remember(module, args):
        saved.append(args[0])

    hook = enc.layers[-LAYERS].register_forward_pre_hook(remember)
    try:
        for i in range(0, len(clips), 8):
            batch = [c.audio(root) for c in clips[i : i + 8]]
            x = proc(
                batch, sampling_rate=pilot.RATE, return_tensors="pt"
            ).input_features
            final = enc(x.to("mps", torch.float16)).last_hidden_state
            h = saved.pop()
            if i == 0:
                hook.remove()
                torch.testing.assert_close(
                    finish_encoder(enc, h), final, rtol=0, atol=0
                )
                hook = enc.layers[-LAYERS].register_forward_pre_hook(remember)
            raw = h.cpu().numpy()
            if not np.isfinite(raw).all():
                raise ValueError(f"Invalid features at {i}")
            cache[i : i + len(batch)] = raw
            if i % 256 == 0:
                print("encoded", i + len(batch), round(time.monotonic() - start, 1))
    finally:
        hook.remove()
    cache.flush()
    info["encoding_seconds"] = round(time.monotonic() - start, 2)
    write_json(dest / "manifest.json", info)
    print("Prepared", len(clips), info["encoding_seconds"])


def attach_full(model):
    # Same rank and scaling as the pilot. Train the upper acoustic layers more slowly.
    pilot.attach(model)
    for layer in model.model.encoder.layers[-LAYERS:]:
        for name in ("q_proj", "v_proj"):
            base = getattr(layer.self_attn, name)
            setattr(layer.self_attn, name, pilot.LoRA(base).to("mps"))
    return {
        name: param for name, param in model.named_parameters() if param.requires_grad
    }


def save(params, path):
    from safetensors.torch import save_file

    weights = {k: v.detach().cpu() for k, v in params.items()}
    if not all(torch.isfinite(w).all() for w in weights.values()):
        raise ValueError("Nonfinite adapter weights")
    save_file(
        weights,
        str(path),
        metadata={
            "base": pilot.REPO,
            "revision": pilot.REVISION,
            "encoder_layers": str(LAYERS),
            "rank": "8",
            "alpha": "16",
            "training_digest": EXPECTED,
        },
    )


def load_adapter(model, path):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
        if (
            meta.get("revision") != pilot.REVISION
            or meta.get("training_digest") != EXPECTED
        ):
            raise ValueError("Adapter revision mismatch")
        params = attach_full(model)
        if set(params) != set(f.keys()):
            raise ValueError("Adapter tensors do not match this model")
        with torch.no_grad():
            for name, p in params.items():
                p.copy_(f.get_tensor(name))
    model.eval()


def train(root, dest):
    import random

    from torch.nn.utils.rnn import pad_sequence
    from transformers.modeling_outputs import BaseModelOutput

    info = json.loads((dest / "manifest.json").read_text())
    if (info["revision"], info["digest"], info["encoder_layers"]) != (
        pilot.REVISION,
        EXPECTED,
        LAYERS,
    ):
        raise ValueError("Incorrect cache or model revision")
    if any(dest.glob("*.safetensors")):
        raise FileExistsError("Start a new experiment to preserve existing weights")
    clips, _, _ = training_pool(root)
    features = np.load(dest / "features.npy", mmap_mode="r")
    if len(features) != len(clips):
        raise ValueError("Training audio and cache are mismatched")
    proc, model = pilot.load_base()
    torch.manual_seed(pilot.SEED)
    params = attach_full(model)
    enc = [v for k, v in params.items() if ".encoder." in k]
    dec = [v for k, v in params.items() if ".decoder." in k]
    assert len(enc) == 8 and len(dec) == 32
    batch = 8
    epochs = 3
    max_lr = [8e-5, 2e-4]
    optimizer = torch.optim.AdamW(
        [{"params": enc, "lr": max_lr[0]}, {"params": dec, "lr": max_lr[1]}]
    )
    steps = epochs * ((len(clips) + batch - 1) // batch)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr,
        total_steps=steps,
        pct_start=0.07,
        cycle_momentum=False,
        div_factor=10,
        final_div_factor=2,
    )
    labels = [pilot.targets(proc, c) for c in clips]
    order = list(range(len(clips)))
    rng = random.Random(pilot.SEED)
    log = {
        "trainable": sum(p.numel() for p in params.values()),
        "encoder_layers": LAYERS,
        "rank": 8,
        "alpha": 16,
        "batch": batch,
        "epochs": epochs,
        "peak_lr": max_lr,
        "steps": steps,
        "epoch_results": [],
    }
    print(log)
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        rng.shuffle(order)
        loss_sum = 0.0
        tokens = 0
        for i in range(0, len(order), batch):
            ids = order[i : i + batch]
            x = torch.from_numpy(features[ids]).to("mps")
            y = pad_sequence(
                [labels[k] for k in ids], batch_first=True, padding_value=-100
            ).to("mps")
            optimizer.zero_grad(set_to_none=True)
            hidden = finish_encoder(model.model.encoder, x)
            loss = model(
                encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
                labels=y,
                use_cache=False,
            ).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(params.values()), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            n = sum(len(labels[k]) for k in ids)
            loss_sum += loss.item() * n
            tokens += n
            if i % 256 == 0:
                print(
                    "epoch",
                    epoch,
                    "clips",
                    i + len(ids),
                    "loss",
                    round(loss_sum / tokens, 4),
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    "driver GiB",
                    round(torch.mps.driver_allocated_memory() / 2**30, 1),
                )
        path = dest / f"epoch-{epoch}.safetensors"
        save(params, path)
        log["epoch_results"].append(
            {
                "epoch": epoch,
                "clips": len(clips),
                "loss": loss_sum / tokens,
                "seconds": round(time.monotonic() - start, 2),
                "checkpoint": path.name,
            }
        )
        write_json(dest / "fit.json", log)
        print(log["epoch_results"][-1])


def overlaps(text, known_refs, known_passages):
    """Catch likely covers, alternate versions, and exact reused sections."""
    from rapidfuzz.distance import Levenshtein

    if any(t in text for t in known_passages):
        return True
    return any(
        Levenshtein.normalized_similarity(text, t, score_cutoff=0.50)
        for t in known_refs
    )


def benchmarks(root):
    """Use different songs from the rest of the library. Labels are online proxies."""
    import sqlite3
    from contextlib import closing

    train, refs, _ = training_pool(root)
    sql = """SELECT s.id,s.artist,r.artist,s.duration,r.provider,r.score,r.text,
    l.data,a.detail,l.version FROM songs s JOIN reference_lyrics r ON s.id=r.song_id AND r.used=1
    JOIN lyrics l ON l.song_id=s.id AND l.version=s.lyrics_version
    JOIN steps a ON a.song_id=s.id AND a.name='align' AND a.status='done'
    WHERE s.language='fa' AND s.status='ready' AND l.source='aligner'
    ORDER BY r.score DESC, s.id"""
    with closing(
        sqlite3.connect((root / "karaoke.db").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        rows = db.execute(sql).fetchall()
    credits = {c.artist for c in train}
    credits.update(pilot.key(r[2] or "") for r in rows if r[0] in refs)
    texts = [r[0] for r in refs.values()]
    phrases = {pilot.key(c.text) for c in train}
    validation = []
    test = []
    songs = {}
    distinct = set()
    full_artists = set()
    for (
        sid,
        artist,
        ref_artist,
        dur,
        provider,
        score,
        ref,
        data,
        detail,
        version,
    ) in rows:
        if sid in refs or provider != "lrclib" or (score or 0) < 0.80:
            continue
        artist = pilot.key(artist or "")
        credit = pilot.key(ref_artist or "")
        text = pilot.key(ref)
        if not (artist and credit and text) or overlaps(text, texts, phrases):
            continue
        # Reject ambiguous artist labels, aliases tagged with websites, and collaborations.
        if artist != credit or (artist.endswith(("com", "ir")) and "music" in artist):
            continue
        seen = artist in credits
        if not seen and (len(artist) < 4 or any(artist in t for t in credits)):
            continue
        if not seen and score >= 0.85 and credit not in full_artists:
            songs[sid] = (credit, text)
            full_artists.add(credit)
        a = json.loads(detail or "{}")
        if a.get("version") != version or a.get("kept_lines") != []:
            continue
        source = [pilot.key(t) for t in ref.splitlines() if pilot.key(t)]
        allowed = {
            "".join(source[i : i + n]) for i in range(len(source)) for n in range(1, 9)
        }
        group = validation if seen else test
        for c in pilot.passages(sid, artist, dur, json.loads(data)["lines"], allowed):
            k = pilot.key(c.text)
            if k in distinct or any(k in t for t in texts):
                continue
            distinct.add(k)
            group.append(c)
    # Sample the development clips across as many different songs as possible.
    grouped = {}
    for c in validation:
        grouped.setdefault(c.song, []).append(c)
    validation = [g[i] for i in range(4) for g in grouped.values() if i < len(g)][:64]
    return validation, test, songs


def benchmark_manifest(dev, test, songs):
    import hashlib

    if not dev or not test or not songs:
        raise ValueError("Empty benchmark")
    if {c.song for c in dev} & ({c.song for c in test} | set(songs)) or {
        c.artist for c in dev
    } & ({c.artist for c in test} | {a for a, _ in songs.values()}):
        raise ValueError("Development and test overlap")
    if any(pilot.key(c.text) in ref for c in dev for _, ref in songs.values()):
        raise ValueError("Development lyrics also present in a test song")
    return {
        "dev": pilot.describe(dev),
        "passages": pilot.describe(test),
        "song_count": len(songs),
        "overlap_between_test_sets": len({c.song for c in test} & set(songs)),
        "clip_digest": pilot.manifest(dev + test),
        "song_digest": hashlib.sha256(json.dumps(songs).encode()).hexdigest(),
    }


def score(ref, pred):
    from rapidfuzz.distance import Levenshtein

    a, b = pilot.key(ref), pilot.key(pred)
    ops = Levenshtein.editops(a, b)
    types = pilot.Counter(op.tag for op in ops)
    return [len(a), len(ops), types["replace"], types["delete"], types["insert"]]


def summarize(rows):
    letters, errors, sub, deletion, ins = map(int, np.sum(rows, axis=0))
    return {
        "characters": letters,
        "errors": errors,
        "cer": round(100 * errors / letters, 4),
        "substitutions": sub,
        "deletions": deletion,
        "insertions": ins,
    }


def clip_scores(proc, model, root, clips):
    hyps = pilot.decode(model, proc, [c.audio(root) for c in clips])
    return [score(c.text, h) for c, h in zip(clips, hyps, strict=True)]


def song_scores(proc, model, root, songs):
    from unittest.mock import patch

    import soundfile as sf
    from karaoke import transcribe as app

    cfg = json.loads((root / "settings.json").read_text())
    opts = app.AsrOptions(
        backend="transformers",
        model_hf=pilot.REPO,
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
    scores = []
    stats = pilot.Counter()
    # Reuse the app's chunking, generation and retry logic without starting the service.
    with patch.object(app, "_hf_model", return_value=(proc, model)):
        for i, (sid, (_, ref)) in enumerate(songs.items()):
            wave, sr = sf.read(root / "songs" / sid / "vocals16k.wav", dtype="float32")
            if sr != pilot.RATE or wave.ndim != 1:
                raise ValueError("Expected a 16 kHz mono vocal stem")
            draft, _, details = app.transcribe(wave, opts)
            hyp = " ".join(w.text for line in draft.lines for w in line.words)
            scores.append(score(ref, hyp))
            stats.update(
                chunks=details.chunks,
                retried=details.retried_chunks,
                loop_retries=details.loop_retries,
                empty=len(details.empty_chunks),
                implausible=len(details.implausible_chunks),
            )
            print("song", i + 1, "of", len(songs), "chunks", details.chunks)
    return scores, dict(stats)


def splits(root, dest):
    dev, test, songs = benchmarks(root)
    info = benchmark_manifest(dev, test, songs)
    path = dest / "benchmark.json"
    if path.exists():
        if json.loads(path.read_text()) != info:
            raise ValueError("Benchmark changed")
    else:
        write_json(path, info)
    return dev, test, songs


def validate(root, dest):
    dev, _, _ = splits(root, dest)
    log = json.loads((dest / "fit.json").read_text())
    if len(log["epoch_results"]) != log["epochs"]:
        raise ValueError("Training is not complete")
    results = []
    for epoch in log["epoch_results"]:
        path = dest / epoch["checkpoint"]
        proc, model = pilot.load_base()
        load_adapter(model, path)
        counts = clip_scores(proc, model, root, dev)
        results.append({"checkpoint": path.name, **summarize(counts)})
        print("development", results[-1])
        del proc, model
    best = min(results, key=lambda r: r["errors"])["checkpoint"]
    write_json(dest / "selection.json", {"development": results, "selected": best})
    shutil.copyfile(dest / best, dest / "adapter.safetensors")
    print("Selected by lowest development CER:", best)


def measure(root, dest, label, pilot_dir):
    _, test, songs = splits(root, dest)
    proc, model = pilot.load_base()
    if label == "full":
        load_adapter(model, dest / "adapter.safetensors")
    elif label == "pilot":
        pilot.load_adapter(model, pilot_dir)
    elif label != "base":
        raise ValueError(label)
    start = time.monotonic()
    rows = clip_scores(proc, model, root, test)
    print(label, "passages", summarize(rows))
    result = {"model": label, "passages": summarize(rows), "passage_counts": rows}
    rows, stats = song_scores(proc, model, root, songs)
    result.update(
        songs=summarize(rows),
        song_counts=rows,
        stats=stats,
        seconds=round(time.monotonic() - start, 2),
    )
    print(label, "songs", result["songs"], stats)
    write_json(dest / f"{label}.json", result)


def contrast(old, new, artists):
    """Paired bootstrap by credited artist. A negative change favours the new model."""
    from collections import defaultdict

    groups = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    changes = []
    for first, second, artist in zip(old, new, artists, strict=True):
        if first[0] != second[0] or not first[0]:
            raise ValueError("Mismatched references")
        groups[artist] += [first[0], first[1], second[1]]
        changes.append(second[1] - first[1])
    rows = np.stack(list(groups.values()))
    n, before, after = rows.sum(axis=0)
    picks = np.random.default_rng(pilot.SEED).integers(
        len(rows), size=(10000, len(rows))
    )
    samples = rows[picks].sum(axis=1)
    deltas = 100 * (samples[:, 2] - samples[:, 1]) / samples[:, 0]
    return {
        "items": len(changes),
        "artists": len(rows),
        "delta_pp": round(float(100 * (after - before) / n), 4),
        "relative_error_reduction_pct": round(float(100 * (before - after) / before), 2)
        if before
        else None,
        "artist_bootstrap_95_pp": np.percentile(deltas, [2.5, 97.5]).round(4).tolist(),
        "better": sum(c < 0 for c in changes),
        "tied": changes.count(0),
        "worse": sum(c > 0 for c in changes),
    }


def report(root, dest):
    _, test, songs = splits(root, dest)
    runs = {
        tag: json.loads((dest / f"{tag}.json").read_text())
        for tag in ["base", "pilot", "full"]
    }
    results = {}
    for section, field, artists in (
        ("passages", "passage_counts", [c.artist for c in test]),
        ("songs", "song_counts", [a for a, _ in songs.values()]),
    ):
        row = {tag: run[section] for tag, run in runs.items()}
        for tag in ("base", "pilot"):
            row[f"full_vs_{tag}"] = contrast(
                runs[tag][field], runs["full"][field], artists
            )
        results[section] = row
    write_json(dest / "comparison.json", results)
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["prepare", "train", "validate", "base", "pilot", "full", "report"],
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument(
        "--pilot-dir", type=Path, default=Path("outputs/givia-v6-pilot")
    )
    args = parser.parse_args()
    if args.action in ("base", "pilot", "full"):
        measure(args.root, args.dest, args.action, args.pilot_dir)
    else:
        actions = {
            "prepare": prepare,
            "train": train,
            "validate": validate,
            "report": report,
        }
        actions[args.action](args.root, args.dest)


if __name__ == "__main__":
    main()
