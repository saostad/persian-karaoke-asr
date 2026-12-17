"""Train a Persian spacing model from four independent transcriptions per song.

Each input JSONL row contains the recording's sha256 and a list named sources,
in this order: matched lyrics, Givia, Taraneh, Taraneh with breath cuts. The
exclusion JSONL has a sha256 per independent recording. Text is private. Only
numeric tensors, aggregate losses and alphabet metadata go to the new folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from scripts.text_norm import normalize_persian_eval
from scripts.givia_wer import index, read

ALPHABET = ("", *"?آئءؤۀةيىابتثجحخدذرزسشصضطظعغـفقلمنهوپچژکگی")
CODE = {c: i for i, c in enumerate(ALPHABET)}
HEADS = 4


def sequence(text):
    """The input omits spaces. The target indicates the last character in each word."""
    x, y = [], []
    for word in normalize_persian_eval(text).split():
        x.extend(CODE.get(c, 1) for c in word)
        y.extend([0.0] * len(word))
        y[-1] = 1.0
    return x, y


def prepare(rows, excluded):
    songs = index(rows)
    if not excluded:
        raise ValueError("Specify independent recordings")
    if set(songs).intersection(excluded):
        raise ValueError("Independent recordings in training data")
    examples = []
    for record in songs.values():
        sources = record.get("sources")
        if (
            not isinstance(sources, list)
            or len(sources) != HEADS
            or not all(isinstance(t, str) for t in sources)
        ):
            raise ValueError("Each track requires four transcriptions")
        for head, text in enumerate(sources):
            x, y = sequence(text)
            if len(x) >= 12:
                examples.append((head, x, y))
    if {i for i, _, _ in examples} != set(range(HEADS)):
        raise ValueError("Insufficient material for every head")
    return examples


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.l = nn.Sequential(nn.LayerNorm(width), nn.Dropout(0.16))
        self.c = nn.Conv1d(width, width, 3, dilation=dilation, padding=dilation)
        self.f = nn.Sequential(nn.GELU(), nn.Linear(width, width), nn.Dropout(0.18))

    def forward(self, x):
        x1 = self.c(self.l(x).transpose(1, 2)).transpose(1, 2)
        return x + self.f(x1)


class Breaks(nn.Module):
    def __init__(self):
        super().__init__()
        width = 80
        self.enc = nn.Sequential(
            nn.Embedding(len(ALPHABET), width, padding_idx=0),
            *[Block(width, d) for d in (1, 1, 2, 4, 2, 1)],
            nn.LayerNorm(width),
            nn.Linear(width, HEADS),
        )

    def forward(self, x):
        return self.enc(x)


def chunks(examples, rng):
    """Vary the starting offset. The context on each side has zero loss weight."""
    n = 176
    for head, x, y in examples:
        for i in range(-int(rng.integers(n)), len(x), n):
            a = max(0, i - 16)
            b = min(len(x), i + n + 16)
            tokens = np.zeros(n + 32, np.int64)
            target = np.zeros((n + 32, HEADS), np.float32)
            mask = np.zeros_like(target)
            lo = 16 + a - i
            hi = lo + b - a
            tokens[lo:hi] = x[a:b]
            target[lo:hi, head] = y[a:b]
            mask[max(16, lo) : min(n + 16, hi), head] = 1
            yield tokens, target, mask


def train(examples, dest, device):
    char_count = sum(len(x) for _, x, _ in examples)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    torch.manual_seed(1401)
    rng = np.random.default_rng(2302)
    torch.set_num_threads(3)
    net = Breaks().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=0.0002)
    history = []
    for epoch in range(1, 13):
        rows = list(chunks(examples, rng))
        rng.shuffle(rows)
        losses = []
        seen = 0
        for start in range(0, len(rows), 96):
            x, y, mask = [
                torch.from_numpy(np.stack(v)).to(device)
                for v in zip(*rows[start : start + 96], strict=True)
            ]
            opt.zero_grad(set_to_none=True)
            z = net(x)
            loss = (
                F.binary_cross_entropy_with_logits(z, y, reduction="none") * mask
            ).sum() / mask.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            losses.append(loss.item())
            seen += int(mask.sum().item())
        scheduler.step()
        if seen != char_count or not np.isfinite(losses).all():
            raise RuntimeError("Invalid character coverage or loss")
        entry = {"epoch": epoch, "loss": float(np.mean(losses))}
        if epoch % 3 == 0:
            path = dest / f"pass-{epoch}.safetensors"
            params = {
                k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()
            }
            save_file(params, str(path))
            entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        history.append(entry)
        report = {"characters": char_count, "alphabet": ALPHABET, "history": history}
        (dest / "fit.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(f"Pass {epoch} mean training loss {entry['loss']:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--exclude", type=Path, required=True)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    args = parser.parse_args()
    data = prepare(read(args.examples), index(read(args.exclude)))
    train(data, args.dest, args.device)


if __name__ == "__main__":
    main()
