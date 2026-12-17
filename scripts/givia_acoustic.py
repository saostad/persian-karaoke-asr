"""Train the Persian letter scorer on frozen Givia intermediate states.

Run from the project root with a local copy of the filtered Karaoke snapshot.
The cache contains manifest.json and numbered train/*.npz shards with frame
counts (n), normalized encoder states (x) and aligned letter log scores (p).
Use a fresh output directory for each run. The private cache, supervision and
clip identifiers are never included in the exported weights.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from scripts import givia_singing_full as full
from scripts import givia_singing_pilot as pilot

SEED = 709331
FRAMES = 1024
SHARD = 32
BATCH = 16
WIDTH = 2560
HIDDEN = 192
EPOCHS = 5
PRIOR = 0.4


class Residual(nn.Module):
    """Use additional context on both sides of a 20 ms encoder frame."""

    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(HIDDEN)
        self.context = nn.Sequential(
            nn.Conv1d(
                HIDDEN,
                HIDDEN,
                5,
                padding=2 * dilation,
                dilation=dilation,
                groups=HIDDEN,
            ),
            nn.GELU(),
            nn.Conv1d(HIDDEN, HIDDEN, 1),
            nn.Dropout(0.15),
        )

    def forward(self, x):
        return x + self.context(self.norm(x).transpose(1, 2)).transpose(1, 2)


class AcousticHead(nn.Module):
    """The default parameter names and shapes match the installed V4 weights."""

    def __init__(self, alphabet_size, extended=False):
        super().__init__()
        self.project = nn.Sequential(
            nn.Dropout(0.10), nn.Linear(WIDTH, HIDDEN), nn.LayerNorm(HIDDEN), nn.GELU()
        )
        self.time = nn.Sequential(
            nn.Conv1d(HIDDEN, HIDDEN, 5, padding=2, groups=HIDDEN),
            nn.GELU(),
            nn.Conv1d(HIDDEN, HIDDEN, 1),
        )
        self.extra = (
            nn.Sequential(*(Residual(d) for d in (2, 4, 8)))
            if extended
            else nn.Identity()
        )
        self.mix = nn.Sequential(
            nn.LayerNorm(HIDDEN),
            nn.Linear(HIDDEN, HIDDEN),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(HIDDEN, alphabet_size),
        )
        nn.init.normal_(self.mix[-1].weight, std=0.008)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, features):
        x = self.project(features)
        x = x + self.time(x.transpose(1, 2)).transpose(1, 2)
        return self.mix(self.extra(x))


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def supervision(clips, meta, weights):
    if (
        meta["train"] != pilot.manifest(clips)
        or meta["train_count"] != len(clips)
        or meta["model"] != pilot.REPO
        or meta["revision"] != pilot.REVISION
        or meta["tap_layers"] != [21, 29]
    ):
        raise ValueError("Incompatible encoder or training snapshot")
    if {c.song for c in clips}.intersection(row[0] for row in meta["evaluation"]):
        raise ValueError("Training and evaluation recordings overlap")
    alphabet = meta["vocabulary"]
    if not alphabet or alphabet[0] != "" or len(alphabet) != len(set(alphabet)):
        raise ValueError("Invalid blank token or duplicate letter")
    if len(weights) != len(clips) or any(not 0 < x <= 1 for x in weights):
        raise ValueError("Invalid confidence weights")
    ids = {letter: i for i, letter in enumerate(alphabet)}
    targets = []
    for c in clips:
        text = pilot.key(c.text.replace("ۀ", "ه"))
        if not text or not all(k in ids for k in text):
            raise ValueError("Empty or unsupported training target")
        targets.append([ids[k] for k in text])
    return targets


def read_shard(path, size, columns):
    with np.load(path, allow_pickle=False) as block:
        n, x, p = block["n"], block["x"], block["p"]
    if (
        n.shape != (size,)
        or n.dtype.kind not in "iu"
        or np.any((n <= 0) | (n > FRAMES))
        or x.shape != (int(n.sum()), WIDTH)
        or p.shape != (len(x), columns)
        or not np.isfinite(p).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Invalid frame data in {path.name}")
    cuts = np.cumsum(n)[:-1]
    return list(zip(np.split(x, cuts), np.split(p, cuts), strict=True))


def loss(model, batch, targets, weights, device):
    n = [len(x) for x, _ in batch]
    sizes = [len(t) for t in targets]
    for steps, seq in zip(n, targets, strict=True):
        repeats = sum(a == b for a, b in itertools.pairwise(seq))
        if steps < len(seq) + repeats:
            raise ValueError("Insufficient frames for the CTC target")
    x = np.zeros((len(n), FRAMES, WIDTH), np.float16)
    p = np.zeros((len(n), FRAMES, batch[0][1].shape[-1]), np.float32)
    for i, (h, z) in enumerate(batch):
        x[i, : len(h)] = h
        p[i, : len(z)] = z
    # The CTC backward pass runs on CPU. The projection can still train on MPS.
    z = model(torch.from_numpy(x).to(device).float()).cpu()
    probs = (z + PRIOR * torch.from_numpy(p)).log_softmax(-1)
    scores = F.ctc_loss(
        probs.transpose(0, 1).contiguous(),
        torch.tensor([t for seq in targets for t in seq], dtype=torch.long),
        n,
        sizes,
        blank=0,
        reduction="none",
    )
    w = torch.tensor(weights, dtype=torch.float32)
    return ((scores / torch.tensor(sizes)) * w).sum() / w.sum()


def train(snapshot, cache, confidence, dest, extended=False, device="mps"):
    clips, _, _ = full.training_pool(snapshot)
    manifest = cache / "manifest.json"
    meta = json.loads(manifest.read_text())
    if checksum(confidence) != meta["weights"]:
        raise ValueError("Confidence weights have changed")
    weights = json.loads(confidence.read_text())
    targets = supervision(clips, meta, weights)
    columns = len(meta["vocabulary"])
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(5)
    torch.manual_seed(SEED)
    if device == "mps":
        torch.mps.manual_seed(SEED)
    rng = random.Random(SEED)
    model = AcousticHead(columns, extended=extended).to(device)
    lr = 0.0018
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        lr,
        EPOCHS * math.ceil(len(clips) / BATCH),
        pct_start=0.08,
        cycle_momentum=False,
        div_factor=8,
        final_div_factor=3,
    )
    plan = {
        "source": checksum(manifest),
        "seed": SEED,
        "extended": extended,
        "parameters": sum(v.numel() for v in model.parameters()),
        "alphabet": meta["vocabulary"],
        "prior": PRIOR,
        "epochs": EPOCHS,
        "batch": BATCH,
        "revision": pilot.REVISION,
        "lr": lr,
        "training_clips": len(clips),
    }
    dest.mkdir(parents=True, mode=0o700)
    full.write_json(dest / "plan.json", plan)
    history = []
    start = time.monotonic()
    for epoch in range(1, EPOCHS + 1):
        order = list(range(0, len(clips), SHARD))
        rng.shuffle(order)
        costs = []
        for offset in order:
            parts = read_shard(
                cache / "train" / f"{offset}.npz",
                min(SHARD, len(clips) - offset),
                columns,
            )
            ids = list(range(len(parts)))
            rng.shuffle(ids)
            for j in range(0, len(ids), BATCH):
                indexes = ids[j : j + BATCH]
                opt.zero_grad(set_to_none=True)
                cost = loss(
                    model,
                    [parts[q] for q in indexes],
                    [targets[offset + q] for q in indexes],
                    [weights[offset + q] for q in indexes],
                    device,
                )
                cost.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
                opt.step()
                schedule.step()
                costs.append(cost.item())
            if device == "mps" and len(costs) % 32 == 0:
                torch.mps.empty_cache()
        tensors = {
            k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
        }
        if not all(torch.isfinite(v).all() for v in tensors.values()):
            raise ValueError("Nonfinite checkpoint")
        file = dest / f"pass-{epoch}.safetensors"
        temp = file.with_suffix(".part")
        save_file(
            tensors,
            str(temp),
            metadata={"revision": pilot.REVISION, "purpose": "Persian vocal spelling"},
        )
        temp.replace(file)
        row = {
            "epoch": epoch,
            "ctc": float(np.mean(costs)),
            "steps": len(costs),
            "sha": checksum(file),
            "elapsed": time.monotonic() - start,
        }
        history.append(row)
        full.write_json(dest / "fit.json", {"passes": history})
        print(
            "Pass",
            epoch,
            "mean CTC loss",
            round(row["ctc"], 4),
            "seconds",
            round(row["elapsed"], 1),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("snapshot", "cache", "confidence", "dest"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Try three additional dilated temporal layers",
    )
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
