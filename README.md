# AvazNevis · Persian singing transcription

**آوازنویس · V4.12** by [Saeid Ostad](https://github.com/saostad)

[Hugging Face model](https://huggingface.co/saostad/avaznevis) · [GitHub release](https://github.com/saostad/persian-karaoke-asr/releases/tag/v4.12) · [Citation](CITATION.cff)

Transcribe Persian singing from an isolated vocal track, with optional correction against a lyric sheet you supply. The system combines frozen Givia and Taraneh recognizers with trained acoustic, spacing and word selection models. It runs locally once the four upstream checkpoints are cached.

**[Read the technical report (PDF)](paper/report.pdf)** · [Editable source](paper/report.typ) · [Post-training guide](docs/post-training.md) · [Research code and data format](docs/reproduction.md) · [Model dependencies and notices](NOTICE.md)

## Findings

On 56 full songs, the combined system reduced mean word error rate (WER) relative to the original system. Each song had equal weight. Lower is better.

| Input available | Original | V4.12 | Relative WER reduction | Songs improved / tied / worse |
| --- | ---: | ---: | ---: | ---: |
| Vocals only | 25.91% | 15.60% | 39.8% | 56 / 0 / 0 |
| Vocals and stored automatic lyric matches | 11.51% | 8.31% | 27.8% | 43 / 5 / 8 |

**Interpretation.** This is an exploratory study. The 56 include 38 development songs evaluated with artist folds and 18 repeatedly examined checks. The references are AI listening drafts without independent human verification. The audio comparison uses raw Givia v6 as its baseline. The assisted comparison uses the earlier saved lyrics. Neither tests live search. The results do not establish accuracy on new libraries or spoken Persian.

A separate 15.16-hour LoRA experiment reduced character errors on short passages and increased them on complete tracks. The released pipeline keeps the original upstream weights frozen and omits that adapter. See the [adapter results](results/adapter.json), [paired full-song scores](results/paired.json) and [intermediate and public evaluations](results/stages.json).

## Transcribe a recording

Start in the repository root with Python 3.12. Supply an isolated vocal WAV, mono, 16 kHz. The program does not separate a music mix or search the web for lyrics. Use a complete song to exercise the full recording-level methods.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m persian_karaoke vocals.wav > timed.json
python -m persian_karaoke vocals.wav --lyrics words.txt > assisted.json
```

The optional sheet is plain UTF-8 text. The output includes the model identifier, whether lyrics were used, and lines with word times in seconds. Inspect uncertain words, quiet introductions, repetitions, names, long gaps and endings. Alignment can be approximate.

The first inference may download several gigabytes from the [upstream repositories](NOTICE.md). Review their terms first. After caching all required files, set `HF_HUB_OFFLINE=1` for offline use. The output identifies the local pipeline as `saostad/avaznevis`. No private model access or Karaoke database is required for inference. Apple Silicon MPS was the research platform. CPU and CUDA are unvalidated.

## Compare models on your own audio

Use the same input for both models. These commands write one JSON object per recording before any lyric lookup or display timing filter.

```sh
python -m persian_karaoke vocals.wav --raw givia > baseline.jsonl
python -m persian_karaoke vocals.wav --raw v412 > candidate.jsonl
```

To evaluate a collection, append one row per recording to each file and keep independent references in a separate file. The [scoring instructions](docs/reproduction.md) describe the input format, how to preserve failures and how to avoid training overlap.

## What is available

- The [inference package](persian_karaoke/) contains three learned artifacts, the recognizer, optional correction and alignment. The [checksums](SHA256SUMS) cover the public files.
- The [research utilities](scripts/) cover scoring, LoRA experiments, acoustic feature preparation, and fitting the acoustic, spacing and word selection models. Use the [experiment record](docs/experiment-template.md) to plan a replication.
- [Synthetic tests](tests/) check numerical exports, data separation, metrics and the CLI. They do not download music or run new recognition experiments.
- The [technical report](paper/report.pdf) includes references and a disclosure of AI assistance. It has not been peer reviewed.

We exclude the private training and evaluation material, including audio, vocals, lyrics, subtitles, track lists, per-recording transcripts, features and database contents. Raw inputs are required to reproduce the private experiment exactly. No third-party model checkpoints or separator are redistributed.

## Cite AvazNevis

Saeid Ostad (2026). *AvazNevis — Persian Lyrics Transcription Beyond Short Clips*. Technical report, version 4.12. [Report and versioned release](https://github.com/saostad/persian-karaoke-asr/releases/tag/v4.12).

## Verify the release

```sh
shasum -a 256 -c SHA256SUMS
python -m pip install -r requirements-research.txt
HF_HUB_OFFLINE=1 python -m pytest -q
```

The [MIT notice](LICENSE) accompanies the software. Read [NOTICE.md](NOTICE.md) for the scope of the release and the separate upstream dependencies.
