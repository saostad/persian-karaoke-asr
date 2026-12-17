"""Run on one mono vocal track. No network lookup or lyric database access."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import align, correct, persian_singing as ps, transcribe
from .device import torch_device
from .lyrics import Lyrics, from_plain_text, split_for_display


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--raw", choices=["v412", "givia"],
        help="Output a scorer row before lyric matching and display timing",
    )
    mode.add_argument(
        "--lyrics", type=Path, help="Optional UTF-8 lyrics to check against"
    )
    parser.add_argument(
        "--device", choices=["auto", "mps", "cuda", "cpu"], default="auto"
    )
    args = parser.parse_args()
    wave, sr = sf.read(args.wav, dtype="float32")
    if sr != 16000 or wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
        parser.error("Supply nonempty mono vocals at 16000 Hz")
    torch.set_num_threads(2)
    options = transcribe.AsrOptions(
        backend="transformers",
        model_hf=ps.GIVIA if args.raw == "givia" else ps.MODEL_ID,
        model_mlx="",
        model_faster="",
        compute_type="int8",
        language="fa",
        beam_size=1,
        condition_on_previous=False,
        initial_prompt="متن ترانه‌ی یک آهنگ فارسی.",
        suppress_words="موسیقی",
        max_words_per_line=10,
        vad_threshold=0.1,
        vad_min_gap=1.5,
        chunk_seconds=28,
        device=torch_device(args.device),
    )
    result, model, stats = transcribe.transcribe(wave, options)
    if args.raw:
        with args.wav.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        print(json.dumps({"sha256": digest, "audio": result.plain_text()}, ensure_ascii=False))
        return
    used = False
    if args.lyrics and result.lines and stats.singing is not None:
        ref = from_plain_text(args.lyrics.read_text(encoding="utf-8-sig"))
        if ref.lines:
            match = correct.match(result, ref)
            if match.score >= 0.4:
                fixed = correct.fix(result, match)
                result = ps.reconcile(result, ref, stats.singing, fixed).lyrics
                used = True
    if result.lines and stats.emissions is not None:
        em = stats.emissions
        result, _ = align.drop_unheard(em, result, 0.25)
        if result.lines:
            result, timing = align.align(
                em, result, -4.0, align.WINDOW_PAD_S if used else align.PASSAGE_PAD_S
            )
            result, _ = ps.recover_timing(em, result, timing)
            result = Lyrics(split_for_display(result.lines, 10, 0.08))
            align.follow_voice(result.lines, wave, 0.2)
    print(
        json.dumps(
            dict(model=model, used_lyrics=used, **result.to_dict()), ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
