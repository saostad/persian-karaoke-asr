# Reproducing and extending the experiments

The [report](../paper/report.pdf) describes several studies. The metrics, cohorts and baselines differ. Use the [post-training guide](post-training.md) and [experiment template](experiment-template.md) before selecting a new candidate.

## Check the published numbers without audio

From the repository root, install `requirements-research.txt` and run `python -m pytest -q`. [Release tests](../tests/test_release.py) check model shapes, the raw scoring interface, totals, paired counts and agreement with the stage summary. No original recordings are needed for these checks. They cannot independently validate the transcripts.

| Public record | Contents |
| --- | --- |
| [Adapter](../results/adapter.json) | Pooled character errors and paired intervals by artist. A positive candidate-minus-stock change means more errors. |
| [Full songs](../results/paired.json) | Equal-weight mean word error rates, pooled counts and paired intervals by recording. A positive baseline-minus-candidate change means fewer errors. |
| [Development stages](../results/stages.json) | Intermediate comparisons and public excerpt evaluations. Read each protocol before comparing. |

In the full-song file, `development38`, `check14` and `new4` are disjoint groups within the experiment. The latter two form `later18`. All three form `combined`. Adding all five rows would count the same material multiple times. The `assisted` rows are tied to saved matches. Do not compare them against an audio-only baseline.

For public short clips see `public_full_audio_only_2000.scores.all.systems` for raw Givia and Taraneh Medium, then `public_excerpt_v41.scores.all.proposed` for the final short route. This protocol uses source-separated vocals. An original mixture is a different input.

## Score new recordings

1. Obtain independent, nonempty references. Record the SHA-256 of the exact WAV passed to both recognizers. Keep all segments from one source on the same side of the split.
2. Follow the [raw CLI example](../README.md#compare-models-on-your-own-audio) once per WAV. Use fresh JSONL files, one line per recording. Correctly processed inputs with no output must retain an empty string. Document any failed task and the actual production fallback.
3. Prepare `refs.jsonl` with string fields `sha256` and `text`. The ID must be 64 lowercase hexadecimal characters. Use an independent exclusion file with a `sha256` field per training recording. A hash check alone cannot detect alternate encodings or performances.
4. Run the paired scorer below. For assisted comparisons, add an `assisted` string to every prediction in both files, including fallback transcript text when retrieval fails. Never supply the evaluation answer as the retrieved sheet.

```sh
python -m scripts.givia_wer refs.jsonl candidate.jsonl \
  --baseline baseline.jsonl --exclude train.jsonl
```

The scorer rejects duplicate IDs, missing rows and overlap with supplied exclusions. It uses the [same normalization](../scripts/text_norm.py) on both sides. A separate silence test is needed for zero-word references. For repeated singers also resample whole artist groups together. Record timing and word omissions in addition to WER.

## Training utilities and their input requirements

These scripts document the training methods and allow work with compatible, separately supplied data. The release excludes private examples, trained LoRA checkpoints, feature matrices, application databases and intermediate per-song caches. The scripts do not recreate the private study from a fresh checkout. They do not automatically deploy new parameters.

### Singing adapters and frozen acoustic features

The [pilot](../scripts/givia_singing_pilot.py) reads a compatible [Karaoke](https://github.com/saostad/karaoke) catalog in read-only mode. The caller supplies the root explicitly. Its `catalog` function documents the join of songs, lyrics, applied reference text and alignment steps. The audio layout is `songs/<id>/vocals16k.wav`. Review the SQL and schema before use. Start with an authorized, frozen copy. Keep a record of song and artist exclusions separate from the local application.

For a compatible catalog, inspect the candidate pool without training. Replace the argument with the path to your snapshot.

```sh
python - /path/to/snapshot <<'PY'
import sys
from pathlib import Path
from scripts import givia_singing_pilot as pilot

pool, _, counts = pilot.catalog(Path(sys.argv[1]))
clips = [clip for group in pool.values() for clip in group]
if not clips:
    raise SystemExit("No qualifying training clips")
print(counts, pilot.describe(clips))
print(pilot.manifest(clips))
PY
```

After validating the split, set the environment variable `KARAOKE_TRAINING_DIGEST` to that manifest digest. The public [full adapter script](../scripts/givia_singing_full.py) accepts this value in place of the original private snapshot identifier. Its preparation and training require MPS and cached Givia v6 weights. Use `--help` to inspect the actions. The historical evaluation expects the application checkout, compatible settings and sufficient held-out singers. It can fail on smaller collections. Use a separate output directory for each run.

[Acoustic cache preparation](../scripts/givia_acoustic_cache.py) additionally expects the tokenizer vocabulary mapping and per-song wav2vec emissions. Each sidecar named `<id>.json` supplies `id`, the input WAV hash in `audio`, and a `frames` filename for a NumPy matrix with one row per time step and one column per vocabulary entry. Use the same checkpoint and log-score convention as [alignment](../persian_karaoke/align.py). The training-only export expects you to exclude evaluation parents before extraction. [Acoustic fitting](../scripts/givia_acoustic.py) consumes the cache directory, its `weights.json` confidence file and the matching snapshot.

### Spacing and edit selectors

- The [spacing trainer](../scripts/givia_spacing.py) reads one JSON object per recording with `sha256` and `sources`, an ordered list of four transcript strings. Each output head predicts word endings for one source. Keep the source order fixed across training and evaluation.
- The [selector trainer](../scripts/givia_rankers.py) reads an NPZ with numeric feature matrix `x`, edit gains per word `y`, Unicode recording hashes `recording` and integer artist fold IDs `fold`. The expected dimensions are in `WIDTHS`. The [synthetic tests](../tests/test_givia_rankers.py) demonstrate the format. The trainer assumes candidate features were already generated. The [recognizer](../persian_karaoke/persian_singing.py) contains inference-time feature logic.
- Supply independent hashes with `--exclude` and use a new output path. For a grouped development estimate, fit each selector excluding its evaluation fold. Keep the original release files immutable.

## Build the report

The Typst source reads the three aggregate JSON files from the parent directory. Compile from the repository root with Typst 0.15.2 or its Python binding.

```sh
python -m pip install typst==0.15.2
python -c 'import typst; typst.compile("paper/report.typ", root=".", output="report-local.pdf")'
```

The public release adds the raw scoring switches to the standalone CLI and uses the model identifier `saostad/avaznevis`. The recognition algorithm and all three trained files are unchanged. The original private evaluation used the Karaoke worker, cached matches and partial replay of unchanged outputs. The standalone program accepts a sheet from the caller and does not implement online retrieval.
