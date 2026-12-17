# Attribution and scope

The software includes adapted modules from [Karaoke](https://github.com/saostad/karaoke). The original copyright and MIT terms are preserved in [LICENSE](LICENSE). The software notice does not grant rights in third-party recordings, text, datasets or upstream checkpoints. This release makes no separate license grant for the report or the new learned parameters.

## Upstream dependencies

Inference loads the following models directly from their original repositories. The table records the public model card labels checked on 17 December 2026. Review each upstream project's terms before use or redistribution.

| Source | Revision used | Role and notice |
| --- | --- | --- |
| [Givia Persian Whisper v6](https://huggingface.co/givia/whisper-large-v3-turbo-persian) | `e817c3218df7ef652590f3e53b9035ab8f2c5fb2` | Primary reading and frozen intermediate features. Givia, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |
| [Taraneh-WMedium](https://huggingface.co/areffarhadi/Taraneh-WMedium) | `09b6de55ecb64bb450360dbd30a7d3d88d08165b` | Alternative readings. Aref Farhadipour, MIT. See the upstream notice and [OpenAI Whisper](https://github.com/openai/whisper/blob/main/LICENSE). |
| [Persian wav2vec2 XLSR-53](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-persian) | `234714078a1398a9db88194c5a40fefe6f376dc1` | Letter evidence and timing. Jonatas Grosman, [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). |
| [FaBERT](https://huggingface.co/sbunlp/fabert) | `4cad2850ab81452041924fad29010ec0361322b6` | Context scoring. See [Masumi et al.](https://aclanthology.org/2025.wnut-1.10/). We could not establish a license from its model card. Check with the provider for your intended use. |

The upstream checkpoints remain unmodified. This distribution contains separately fitted numeric parameters for comparing alternatives, predicting letters and resolving spacing. A previous Givia LoRA experiment is described for research purposes. Its adapter weights are excluded.

## Data boundaries

[Persian Music Eval](https://huggingface.co/datasets/areffarhadi/persian-music-eval) was an evaluation source. Consult its provider for access. The local study used private vocals, previously retrieved lyric text as weak supervision and AI listening drafts as provisional evaluation references. No permission to use the underlying songs is conveyed here.

We distribute aggregate statistics and research code. Removing source material from a release does not by itself resolve all questions about training data rights or guarantee that a learned system cannot reproduce fragments. Use audio and reference material you are authorized to process. Do not treat predictions as verified lyrics.
