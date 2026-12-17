"""Score a frozen Farsi singing set without exposing its lyrics in the report.

Each JSONL file is keyed by the SHA-256 of the input recording. Reference rows
contain sha256 and text. Prediction rows contain sha256 and audio, plus assisted
when evaluating automatic lyrics lookup. If lookup fails, include the app's
actual fallback. Empty predictions count as deletions. Do not omit recordings.
An optional exclusion file has one sha256 per JSON line, e.g. training inputs.
For a paired comparison, pass --baseline with predictions for the same recordings
and modes. The interval is computed on within-recording WER differences.

Example
    python -m scripts.givia_wer refs.jsonl outputs.jsonl --exclude train.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from fractions import Fraction
from pathlib import Path

import jiwer
import numpy as np

from scripts.text_norm import normalize_persian_eval


def index(rows):
    result = {}
    for number, row in enumerate(rows, 1):
        key = row.get("sha256") if isinstance(row, dict) else None
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError(f"Missing or invalid recording digest at row {number}")
        if key in result:
            raise ValueError(f"Duplicate recording at row {number}")
        result[key] = row
    return result


def normalized(row, field):
    value = row.get(field)
    if not isinstance(value, str):
        raise TypeError(f"Every recording needs a string in {field}")
    return normalize_persian_eval(value)


def interval(rates):
    """Descriptive 95% bootstrap interval, resampling whole recordings."""
    rng = np.random.default_rng(122)
    means = []
    n = len(rates)
    for _ in range(100):
        means.extend(rng.choice(rates, size=(200, n)).mean(axis=1))
    return np.percentile(means, [2.5, 97.5]).round(4).tolist()


def _summary(pairs):
    words = subs = deletes = inserts = 0
    rates = []
    for ref, hyp in pairs:
        if not ref:
            raise ValueError("WER requires a nonempty normalized reference")
        score = jiwer.process_words(ref, hyp)
        subs += score.substitutions
        inserts += score.insertions
        deletes += score.deletions
        size = score.hits + score.deletions + score.substitutions
        words += size
        rates.append(
            Fraction(score.substitutions + score.insertions + score.deletions, size)
        )
    if not rates:
        raise ValueError("Empty evaluation set")
    average = 100 * sum(rates) / len(rates)
    errors = subs + inserts + deletes
    return {
        "recordings": len(rates),
        "words": words,
        "errors": errors,
        "substitutions": subs,
        "insertions": inserts,
        "deletions": deletes,
        "average_wer": round(float(average), 4),
        "pooled_wer": round(100 * errors / words, 4),
        "recording_interval": interval([100 * float(r) for r in rates]),
        "sample_at_most_four_percent": average <= 4,
    }, rates


def summarize(pairs):
    return _summary(pairs)[0]


def _compare(current, original):
    now, after = current
    initial, before = original
    changes = [b - a for a, b in zip(after, before, strict=True)]
    delta = sum(changes)
    start = sum(before)
    return {
        "baseline": initial,
        "current": now,
        "decrease_percentage_points": round(float(100 * delta / len(changes)), 4),
        "relative_decrease_percent": round(float(100 * delta / start), 4)
        if start
        else None,
        "fewer_errors": initial["errors"] - now["errors"],
        "improved": sum(d > 0 for d in changes),
        "tied": sum(d == 0 for d in changes),
        "worse": sum(d < 0 for d in changes),
        "paired_interval_points": interval([100 * float(d) for d in changes]),
    }


def evaluate(references, predictions, exclude=(), *, baseline=None):
    refs, predictions = index(references), index(predictions)
    if not refs or refs.keys() != predictions.keys():
        raise ValueError("Reference and prediction recordings must match exactly")
    if refs.keys() & index(exclude).keys():
        raise ValueError("An excluded recording appears in the evaluation")
    fields = ["audio"]
    original = index(baseline) if baseline is not None else None
    if original is not None and original.keys() != refs.keys():
        raise ValueError("Baseline recordings must match references exactly")
    if any("assisted" in row for row in predictions.values()) or (
        original is not None and any("assisted" in row for row in original.values())
    ):
        fields.append("assisted")
    keys = sorted(refs)

    def score(rows, field):
        return _summary(
            (normalized(refs[k], "text"), normalized(rows[k], field)) for k in keys
        )

    result = {}
    for field in fields:
        current = score(predictions, field)
        result[field] = (
            current[0]
            if original is None
            else _compare(current, score(original, field))
        )
    return result


def read(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--exclude", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    excluded = read(args.exclude) if args.exclude else ()
    original = read(args.baseline) if args.baseline else None
    result = evaluate(
        read(args.references), read(args.predictions), excluded, baseline=original
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
