# A practical guide to post-training a recognition model

Start with a failure you can reproduce in the application. A better checkpoint is useful only if it improves the output people receive. In this study a singing adapter improved selected excerpts and made complete songs worse.

Use the [experiment template](experiment-template.md) for each candidate. The [technical report](../paper/report.pdf) gives the measurements and decisions behind this guide. The workflow also applies to other models. Replace the recording with the unit a user cares about, such as a document or conversation, and choose a metric appropriate to that task.

## 1. Decide what counts as a win

Write down one task, one primary metric, a minimum useful improvement and the regressions you will accept **before** looking at candidate scores. Specify the baseline revision, hardware, latency and memory budgets. Keep the original model and the deployed system as separate baselines if they differ.

| Question | Comparison to run | What else to measure |
| --- | --- | --- |
| Did the weights improve? | Change only the checkpoint. Freeze decoding, segmentation, inputs and scoring. | Errors by type, domain and duration |
| Did the application improve? | Run both complete pipelines on the same original inputs. | Missing sections, repetition, timing, latency, memory and failures |
| Does external text help? | Compare audio alone, then rerun with the same saved retrieval results. Test live retrieval separately. | Lookup coverage, wrong matches and fallback quality |
| Will it generalize? | Reserve new speakers, artists or source groups before development. | Performance on each group and the most damaging regressions |

For example, a proposal to improve Persian dictation must be tested on speech, including long microphone recordings. A karaoke test with a matching lyric sheet answers a different question.

## 2. Build a manifest before training

1. **Inventory existing artifacts.** Check local caches, prior runs and any authorized persistent volumes before regenerating features or downloading datasets. Record model, processor and code revisions, environment, source version and usage restrictions.
2. **Keep provenance per example.** Store a stable ID, input hash, parent recording, speaker or artist group, source, duration, segment offsets, label origin, review status and split. Preserve the original and transformed text separately. Track exclusions and reasons in the same units as the inventory.
3. **Split at the parent level.** Assign whole source groups first. Keep crops, mixes, stems, augmentations, covers and near-duplicates together where possible. Check exact audio hashes, normalized text, repeated passages and aliases across splits. A different speaker can read the same sentence.
4. **Reserve an independent final test.** Use development data for thresholds, prompts and checkpoint selection. Tune on validation or out-of-fold predictions. Once a test result guides a change, label that set as a recurring check and reserve fresh material for the next independent claim.

### What a label can support

| Label source | Suitable use | Main risk |
| --- | --- | --- |
| Independent human transcription of the exact input | Final evaluation after review and dispute resolution | Inconsistent rules for repetitions, uncertainty and formatting |
| Matched external text or imported subtitles | Filtered training, alignment and exploratory checks | Alternate versions, omitted repetitions, selection biased toward the current model |
| AI listening notes or model-generated corrections | Triage, candidate generation and provisional comparisons | Shared errors and bias toward a visible draft |
| Raw recognition without corroboration | Failure analysis, unlabeled data or separately controlled self-training | Teaching the model to repeat its own mistakes |

For a verified set, sample easy and difficult inputs **before** checking whether lookup succeeds. Include silence, unmatched material and uncommon speakers. Have a fluent reviewer transcribe the exact audio blind to candidates and retrieved text. Define how to treat ad-libs, backing voices, numbers, dialect, punctuation and inaudible spans. Have a second reviewer resolve disputed spans. Freeze the references and exclusions before decoding. Keep silence as a separate false-positive test when the reference has zero words.

## 3. Diagnose the baseline and choose the smallest useful experiment

Save raw output at each stage. Listen to a sample of the worst regressions as well as improvements. Trace a missing phrase from the original audio through detection, chunking, decoding, correction and display. Stop at the first stage where it disappears.

| Observed failure | First experiment | Check for a trade-off |
| --- | --- | --- |
| Long inputs skip sentences or endings | Compare current chunks with pause-based cuts on identical audio. Vary overlap separately. | Duplicated words, lost context, dropped final chunks |
| Silence produces invented phrases | Include quiet negatives, inspect voice detection and require acoustic support for additions. | Deleting quiet words and short utterances |
| Character errors fall while word errors rise | Inspect word boundaries and score both the original and a fixed spelling-normalized version. | Hiding real mistakes by changing the scorer |
| Different recognizers get different words right | Compare each alone, then test a selector with independent acoustic evidence and a fallback. | Improved text on one domain at the expense of another, plus extra inference cost |
| Every candidate misses the same phrase | Inspect the source, detection and candidate coverage. Try new windows, different data or an acoustic model. | A selector cannot recover words absent from all its options |
| Persistent domain errors with trustworthy labels | Pilot an adapter or a small output head, then consider a larger update. | Loss of existing capabilities, overfitting to one source |

When testing a selector, measure the best score achievable by choosing among its proposals **with access to the reference**. This diagnostic is called an oracle. If even that score misses the target, improve the proposals. If the gap between the oracle and the system is large, investigate selection. Never report the oracle as model accuracy.

## 4. Run a controlled pilot

- Pin the starting weights and tokenizer or processor. Use separate run directories. Resume only a matching configuration. A mutable model name can silently turn an old baseline into the current model.
- Verify a small batch, the longest example under augmentation, a saved checkpoint reload and a real decode. Check audio sampling, truncation, transcript alignment, language prompt, loss masks and which parameters receive gradients.
- Keep the validation and test inputs unchanged. Apply training augmentation only to the training split. Learn spelling repairs and dictionaries from training text. Compare the baseline and candidate with the same normalization.
- Start with a representative subset. Record seed, trainable layers, batch size, optimizer, schedule, passes and selection criterion. Change one factor per comparison where practical. If several factors change, attribute the result to the combined recipe.
- Cache a frozen encoder only when its input, preprocessing and weights stay fixed. Key caches by those dependencies. A cached feature cannot reflect a new waveform augmentation. Verify cached output against a fresh pass.
- Estimate wall time from measured preparation, steps per epoch, time per step, validation, export and end-to-end evaluation. Measure cold start, warm latency, peak memory and temporary disk space separately. A small cached head gives a poor estimate for a full fine-tune.

Select the checkpoint by the agreed validation metric. Keep the original, best validation checkpoint and final checkpoint distinguishable. Use a fixed budget and stop if a trial fails its predefined conditions.

## 5. Score the same inputs twice

Save predictions before opening the reference set. Match baseline, candidate and reference by stable ID. Reject duplicates, mismatched reference text, missing rows and training overlap. Record inference failures and the actual fallback. A blank transcript on spoken audio counts as deletions.

- **Word error rate (WER)** is `100 × (substitutions + deletions + insertions) / reference words`. Character error rate (CER) uses characters. Report all three error counts. A model that omits fewer words can still invent enough words to lose.
- **Pooled WER** divides total errors by total reference words. **Mean recording WER** averages individual recording rates equally. Declare one primary measure in advance. For a 10-word clip with one error and a 90-word clip with none, these are 1% and 5% respectively.
- **Absolute improvement** in percentage points is `baseline − candidate`. **Relative error reduction** is `100 × (baseline − candidate) / baseline` for a nonzero baseline. Calculate from unrounded values. Avoid interpreting relative error reduction as percentage points of accuracy.
- **Uncertainty** should preserve pairs. Resample the same speakers or artists for both systems, keeping their recordings together. Report the interval, its sign convention and the counts improved, tied and worse. Repeat after dropping the largest contributor. An interval spanning zero leaves the direction uncertain. Resampling cannot fix biased references or repeated tuning on the test set.

See the [scoring protocol](reproduction.md) for a worked example using the included software.

## 6. Decide, verify and preserve

| Decision | Evidence and action |
| --- | --- |
| Reject | The main task regressed, a critical failure increased or leakage invalidated the result. Preserve counts, diagnosis and configuration. |
| Hold | Gains depend on a single group, a reused check, a new scorer or an unsustainable cost. Keep the existing system and name the independent test that could resolve the question. |
| Promote | The candidate clears the predefined criteria on representative data. Verify in the target application, document remaining risks and obtain release authorization. |

For a release, compare fresh application output against cached replay on changed inputs and unchanged controls. Check timings, empty results, offline behavior and exported or quantized model parity. Keep a manifest of approved files, revisions and hashes. Test restoring the previous version before switching. Treat model deployment, content edits and publishing as separate operations. Preserve user edits and skip records modified since the backup.

For this project, keep recordings, lyrics, prediction logs, local databases, credentials and caches out of Git and release bundles. Verify the contents of any authorized upload against the manifest.
