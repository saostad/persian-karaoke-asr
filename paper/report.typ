#let ink = rgb("#182c3d")
#let teal = rgb("#00665e")
#let muted = rgb("#455c6d")
#let wash = rgb("#edf5f3")
#let rule = rgb("#c9d8dc")
#let ochre = rgb("#a74921")
#let sans = "Libertinus Sans"
#let label(body) = text(font: sans, size: 9pt, fill: teal, weight: "bold", body)
#let title = "AvazNevis — Persian Lyrics Transcription Beyond Short Clips"
#set document(title: title, author: "Saeid Ostad", keywords: ("AvazNevis", "Persian", "lyrics transcription", "weak supervision", "speech recognition"))
#set page(paper: "a4", margin: (x: 21mm, top: 21mm, bottom: 22mm),
  header: block[
    #grid(columns: (1fr, auto), label[TECHNICAL REPORT], text(font: sans, size: 9pt, fill: muted)[AVAZNEVIS   ·   PERSIAN SINGING RECOGNITION   ·   V4.12])
    #v(3pt)
    #line(length: 100%, stroke: 0.65pt + rule)
  ],
  footer: context [
    #line(length: 100%, stroke: 0.65pt + rule)
    #v(2pt)
    #grid(columns: (1fr,auto), text(font: sans, size: 9pt, fill: muted)[17 December 2026   ·   Technical report   ·   No peer review], label[#counter(page).display("1 / 1", both: true)])
  ])
#set text(font: "Libertinus Serif", size: 12pt, fill: ink, lang: "en")
#set par(leading: 0.73em, justify: true, first-line-indent: 0pt)
#set block(spacing: 11pt)
#show heading: it => block(above: if it.level == 1 { 12pt } else { 10pt }, below: 9pt, text(font: sans, weight: "bold", size: if it.level == 1 { 19pt } else { 13pt }, fill: if it.level == 1 {ink} else {teal}, it.body))
#let caption(body) = block(above: 4pt, below: 10pt, text(font: sans, size: 10pt, fill: muted, body))
#let note(body) = block(width: 100%, inset: 11pt, fill: wash, stroke: (left: 2pt + teal), body)
#let tab(n,cols,..args) = {
 set text(font: sans,size: 10.8pt)
 table(columns: cols, inset: (x: 5pt, y: 6.5pt), stroke: none, align: (x, y) => if x==0 {left} else {right},
 fill: (_,y) => if y==0 {ink} else if calc.odd(y) {wash} else {white},
 ..args.pos().enumerate().map(((i,z)) => if i < n {text(fill:white,weight:"bold",z)} else {z}))
}
#let cite(url, body) = link(url, text(fill: teal, body))
#let pairs = json("../results/paired.json")
#let results = json("../results/stages.json")
#let adapters = json("../results/adapter.json")
#let pct(v) = str(calc.round(v, digits: 2)) + "%"
#let pairrow(name, row) = (name, pct(row.baseline.average_wer), pct(row.current.average_wer), str(calc.round(row.relative_decrease_percent,digits:1)) + "%", str(row.improved)+" / "+str(row.tied)+" / "+str(row.worse))
#let cerrow(name,row) = (name, pct(row.base.cer),pct(row.pilot.cer),pct(row.full.cer))
#block(above: 2pt, below: 19pt)[
  #set par(spacing: 1pt)
  #text(font: sans, size: 30pt, weight: "bold", top-edge: "ascender")[AvazNevis]
  #v(9pt)
  #text(font: sans, size: 20pt, weight: "bold")[Persian Lyrics Transcription Beyond Short Clips]
  #v(11pt)
  #text(font: sans, size: 14pt, fill: teal, weight: "bold")[Saeid Ostad]
]
#label[ABSTRACT]

A recognizer can make fewer errors on selected passages and more errors on complete songs. We examine this failure in Persian lyrics transcription. A low-rank adaptation of a Persian Whisper model trained on 15.16 hours of weakly aligned vocals lowered pooled character error rate from 7.77% to 7.47% on 70 excerpts. On 25 songs it increased from 13.63% to 14.26%. Neither difference was conclusive across artists. The adapter produced 201 additional insertions, outweighing 86 avoided substitutions and deletions.

AvazNevis keeps the original recognizers frozen and compares readings at different time scales. We trained small models to check proposed edits against the vocals. On 56 full recordings, mean word error rate (WER) decreased from 25.91% to 15.60% without lyrics and from 11.51% to 8.31% with stored lyric matches. These are exploratory comparisons against AI-assisted reference drafts. The evaluation includes development material and repeatedly examined recordings. We release inference code, learned components, training utilities and aggregate results to enable independent evaluation.

= 1. What should a singing recognizer optimize?

A karaoke application needs the sung words in the right order, including repeated lines, quiet entries and the ends of songs. A missing passage is invisible to an evaluation that begins with correctly cropped excerpts. Conversely, a recognizer trained mostly on passages containing words may supply plausible words in a gap.

Whisper provides a broadly trained recognizer [1]. Low-rank adaptation (LoRA) offers an economical way to specialize its weights [2]. Prior work studies how separation and input duration affect Whisper lyrics transcription [3]. Taraneh-ASR supplies Persian recognizers and a public music benchmark [4]. Our question is how to choose between adapting a decoder and checking competing readings when verified full-song transcripts are scarce.

#note[*Design.* We first compare checkpoints with the recognition pipeline held fixed. We then compare entire systems, scoring audio alone and lyric-assisted output separately. Different test sets and different error units prevent a direct comparison between those two experiments.]

*Contributions.* We document a reversal between selected clips and whole tracks, quantify how error types changed, and provide a reusable decision procedure for comparing acoustic and text-assisted systems. We distinguish what can be checked from aggregate statistics from what requires new listening data.

#pagebreak()
= 2. Data and evaluation design

== Weak supervision from a local collection

We examined 857 Persian recordings. The application had previously matched some recordings to externally supplied lyrics. No Persian revision in the catalog was identified as a manual correction. We discarded 115 recordings without an applied source, 143 below a match score of 0.90, 95 with uncertain artist or alignment information, and 15 without a qualifying passage. We kept passages matching consecutive normalized reference lines. The result was 4,068 passages from 489 songs, spanning 15.158 hours.

A match score expresses agreement with the earlier recognition system. It favors material that system can already recognize. Written lyrics may omit backing voices or repeated sections, or correspond to another performance. This selection can train a useful acoustic model while providing a poor measure of real error.

== Three evaluation designs

#tab(3,(1.2fr,1.1fr,2.2fr),[Experiment],[Unit],[Reference and use],
[Adapter],[70 clips, 25 songs],[Matched text, pooled character error],
[Full system],[38 + 18 songs],[AI listening drafts, mean song WER],
[Short route],[2,000 excerpts],[Public Persian Music Eval, mean clip WER])
#caption[Table 1. Each row defines a separate comparison. The 70 clips and 25 songs overlap in 12 recordings. The 18 checks are included in the total of 56.]

For the adapter, a prior pilot's evaluation songs entered the expanded training pool. We therefore evaluated stock, pilot and full adapters again on fresh inputs. We screened artist credits, repeated text and audio hashes. Aliases, covers and shared pretraining remain possible. The new song comparison used one recording per artist credit. The selected excerpts covered 15 credits.

For the system study, 38 development songs supplied artist-grouped folds for learned corrections. Listening drafts for those songs could use earlier lyrics. The other 18 drafts were prepared from isolated vocals without viewing candidate predictions. Only 14 of 15 and 4 of 10 planned checks received completed references. Those 18 were excluded from fitting and subsequently consulted repeatedly. They are a diagnostic sample.

== Metrics

With unit-cost substitutions, deletions and insertions, the error rate for item $i$ is $e_i = (S_i + D_i + I_i) / N_i$, where $N_i$ counts reference units. The adapter experiment pools character counts after removing spacing and punctuation. The system experiment gives each recording equal weight, $100 sum_i e_i / n$, using words. It normalizes Persian character variants, removes punctuation and diacritics, and converts half-spaces to spaces. Blank predictions incur all reference deletions. We report pooled WER separately. Relative reduction divides the drop in mean error rate by the original mean. A reduction of 10 percentage points from 25% to 15% therefore removes 40% of the original error rate.

#pagebreak()
= 3. An adapter that added words

== Protocol

The base model was Givia v6, a Persian adaptation of Whisper large-v3 turbo [5]. A 2.9-hour pilot added low-rank updates to decoder attention. The larger run updated query and value projections in the final two encoder blocks and all four decoder blocks, freezing all original weights. We used rank 8, scaling parameter 16, AdamW, batches of eight and a one-cycle schedule with peak learning rates of 0.00008 and 0.0002 for encoder and decoder updates respectively.

The third of three passes minimized pooled character errors on 64 development excerpts. The pilot and the full run differ in data and trainable layers. Their difference alone cannot establish the value of additional data. The primary comparison uses the same original model with and without the full adapter, before lyric correction.

#tab(4,(1fr,auto,auto,auto),[Pooled CER],[Stock],[Pilot],[Full adapter],
..cerrow([70 selected excerpts],adapters.passages),
..cerrow([25 complete songs],adapters.songs))
#caption[Table 2. Full minus stock was −0.31 percentage points on excerpts and +0.63 on songs. Paired 95% intervals from 10,000 resamples of artist credits were [−1.72, +0.93] and [−0.30, +1.69] points respectively.]

== What the aggregate concealed

#let err = adapters.songs
#let countrow(name, key) = {
  let a = err.base.at(key)
  let b = err.full.at(key)
  (name, str(a), str(b), if b > a {"+"+str(b - a)} else {str(b - a)})
}
#tab(4,(1fr,auto,auto,auto),[Character errors],[Stock],[Full adapter],[Change],
..countrow([Substitutions],"substitutions"),..countrow([Deletions],"deletions"),
..countrow([Insertions],"insertions"),..countrow([Total],"errors"))
#caption[Table 3. The denominator is 18,216 reference characters over 291 detected passages. A positive change means more errors.]

The full adapter improved 9 songs, tied 1 and worsened 15. Empty responses decreased from 26 passages to 10, yet the extra words were costly. Two songs accounted for 113 of the 115 additional errors. Some disputed additions might be audible ad-libs absent from the written reference. We retained both songs and declined to deploy the adapter.

== Local computation

On Apple M5 Max hardware with 36 GB unified memory, frozen feature preparation took 299.1 seconds. Training on MPS took 649.8 seconds for 1,527 optimizer steps. These measurements exclude validation, transcription and model loading. A temporary cache used approximately 15 GB. The first 30 encoder blocks were frozen and their outputs cached. That optimization depends on reusing the same waveform and preprocessing. Its timings do not predict the cost of updating the entire model.

#note[*Decision rule.* Evaluate complete recordings with the same voice detection and retry behavior before promoting an adapter. Analyze both false additions and missing material, and inspect the few tracks responsible for most of a change.]
#pagebreak()
= 4. Checking competing readings against vocals

The deployed system keeps four upstream checkpoints frozen. It omits the LoRA adapter. It takes isolated mono vocals sampled at 16 kHz. Source separation and lyric search sit outside the distributed inference package.

#let step(n, name, body) = block(width: 100%, inset: 8pt, fill: wash, grid(columns: (21pt, 1fr), gutter: 4pt, label(n), [#text(font:sans,weight:"bold")[#name] #body]))
#step[01][Decode.][Detect vocal passages. Compare a Givia reading with Taraneh Medium readings over whole passages and shorter pieces cut near pauses.]
#step[02][Check.][Compare candidate text against a Persian wav2vec 2.0 model [6]. Preserve an earlier reading if a proposed correction lacks support.]
#step[03][Correct and align.][Save the audio-only result. If a matching sheet is supplied, evaluate corrections separately. Align words to the vocals for display.]
#caption[Figure 1. The two evaluation points are the raw audio transcript before retrieval and the assisted transcript after correction and timing checks. The normal command-line display also applies timing checks to unassisted text.]

== Duration and acoustic evidence

For recordings up to 28 seconds, a rule favors the whole Taraneh hypothesis if agreement with recognized letters reaches 20%. A second check considers short clips spanning multiple vocal regions. Longer recordings provide more context for repeated phrases. Recordings over 56 seconds can also use a trained acoustic head.

The head concatenates normalized hidden states from Givia encoder blocks 21 and 29. A 2,560-to-192 projection feeds temporal convolutions and a letter classifier. Training adds 0.4 times the aligned wav2vec letter log scores to the logits, then minimizes confidence-weighted connectionist temporal classification loss [7] normalized by target length. The 574,692-parameter head used the 4,068 weakly labeled passages, AdamW, a peak learning rate of 0.0018, batches of 16 and five epochs. Fitting took 48.68 seconds after feature extraction.

== Word and boundary decisions

Two early selectors learned from 72 songs. A later ranker used 28,482 edit proposals from the 489-song pool. Features capture agreement, position, recurrence and frame evidence. Subsequent stages consider missing endings, contextual support from FaBERT [8], boundary changes and single-letter corrections. A 159,444-parameter boundary predictor learns four writing styles. Persian spacing deserves separate attention because word boundaries can change without any change in spoken content [9].

Development corrections used five artist folds. For a held-out fold, training used the other folds. For the 18 additional checks, development fitting used all 38 songs. This design limits direct reuse within a fit while leaving model-selection bias from inspecting the same recordings.

#pagebreak()
= 5. Results on songs and excerpts

#tab(5,(1fr,auto,auto,auto,auto),[Mean song WER],[Original],[V4.12],[Rel. drop],[Better / tied / worse],
..pairrow([Audio · all 56],pairs.combined.audio),..pairrow([Assisted · all 56],pairs.combined.assisted),
..pairrow([Audio · 18 checks],pairs.later18.audio),..pairrow([Assisted · 18 checks],pairs.later18.assisted))
#caption[Table 4. Original means Givia v6 for raw audio and the earlier saved lyric result for assisted output. Assisted evaluation reused stored retrieval results. The subset of 18 is also in the 56. Relative reductions use unrounded recording means.]

On 56 songs the mean audio WER decrease was 10.31 percentage points (paired 95% interval 8.67 to 12.04). The assisted decrease was 3.20 points (2.15 to 4.33). On the 18 checks the decreases were 11.42 (8.51 to 14.47) and 3.79 (2.16 to 5.67) points. These descriptive intervals resample whole recording pairs 20,000 times. They cannot account for repeated model selection, shared artists or transcription errors in the references.

#let stages = results.full_recordings_v4.combined
#let prog(name, a, b) = {
  let bar(v, color) = grid(columns:(1fr,39pt),gutter:6pt,align:horizon,
    block(width:100%,height:7pt,fill:rgb("#e5edef"))[#block(width:(v/30)*100%,height:7pt,fill:color)],
    align(right,text(font:sans,size:9.3pt)[#pct(v)]))
  grid(columns:(76pt,1fr,1fr),gutter:12pt,align:horizon,text(font:sans,size:10pt,name),bar(a,teal),bar(b,ochre))
}
#grid(columns:(76pt,1fr,1fr),gutter:12pt,label[System],label[Audio only],label[With lyric matches])
#prog([Original],pairs.combined.audio.baseline.average_wer,pairs.combined.assisted.baseline.average_wer)
#prog([V3],stages.audio3.average_wer,stages.matched3.average_wer)
#prog([V4],stages.audio4.average_wer,stages.matched4.average_wer)
#prog([V4.6],results.full_recordings_v46.combined.audio46.average_wer,results.full_recordings_v46.combined.matched46.average_wer)
#prog([V4.10],results.full_recordings_v410.combined.audio410.average_wer,results.full_recordings_v410.combined.matched410.average_wer)
#prog([V4.12],pairs.combined.audio.current.average_wer,pairs.combined.assisted.current.average_wer)
#caption[Figure 2. Mean WER on the same 56 recordings, both axes from 0 to 30%. These selected development milestones describe a sequence of changes. They cannot isolate individual causal contributions.]

Across 12,591 reference words, audio errors fell from 3,304 to 1,982 (pooled WER 26.24% to 15.74%). Of the 1,322 fewer errors, 1,134 were substitutions, 182 insertions and six deletions. Assisted errors fell from 1,457 to 1,048. Eight saved transcripts still had lower WER than the new assisted outputs. An average gain does not warrant overwriting every transcript.

== What the last change contributed

Compared with V4.10 on the 18 checks, V4.12 improved the audio mean from 17.15% to 16.23%. Fourteen improved and four tied. The assisted mean moved from 12.79% to 12.48%. The paired interval for that assisted improvement included zero (−0.02 to +0.68 points). Evidence for this marginal change is weaker than for the total change.

== A public short-input check

On 2,000 Persian Music Eval clips [4], our pipeline used separated vocals, voice detection and equal clip weights. Givia scored 45.85% mean WER, Taraneh Medium 25.62% and the V4.1 short route retained in V4.12 scored 24.01% (22.92% pooled). The short-route update reprocessed 61 affected clips and kept 1,939 unchanged predictions. These scores use our own preprocessing. Some subsets informed development. The clips do not exercise the full-song acoustic head.

#pagebreak()
= 6. Limitations and release

== Where the evidence ends

The principal result describes one local collection under imperfect supervision. The 56 recordings lack independently verified human references. Some drafts could favor the earlier system, and related conventions in training and evaluation text could favor learned corrections. Subsets of public data informed decisions. Our full-song results exclude failures in source separation and live search. No matched evaluation establishes performance on spoken Persian or superiority over a dictation model.

Additional spelling and letter proposals showed diminishing returns. A later trial saved only two errors per mode on the 18 checks. Both paired intervals included zero. We kept V4.12. A useful independent test would lock a fresh artist-disjoint sample, include recordings without matching lyric sheets and have fluent reviewers transcribe the audio without seeing model predictions. Report missed sections, hallucinations during silence and alignment errors alongside WER. The study does not establish 4% mean WER.

== Reproducibility and data availability

The #cite("https://github.com/saostad/persian-karaoke-asr")[project repository] contains the learned numeric components, inference, scoring and selected training code, synthetic tests, aggregate measurements and this report's source. The #cite("https://huggingface.co/saostad/avaznevis")[AvazNevis model package] loads upstream models separately. The private dataset, external lyric sheets, recording identifiers, derived audio features and per-song predictions are withheld. Readers can inspect the pipeline, verify the reported aggregate arithmetic and evaluate material they are authorized to use. Exact reconstruction of the private study requires the original data.

*AI assistance.* An AI coding assistant contributed to implementation, analysis and manuscript preparation. AI listening drafts served as provisional references in the full-song study. No independent human verification of those drafts is claimed.

== References

#set text(size: 10.2pt)
#set par(leading: 0.53em, justify:false)
#set block(spacing: 5pt)
#let ref(n, url, body) = grid(columns: (20pt,1fr), label(n), cite(url,body))
#ref("[1]","https://arxiv.org/abs/2212.04356")[A. Radford et al. Robust Speech Recognition via Large-Scale Weak Supervision. ICML, 2023.]
#ref("[2]","https://arxiv.org/abs/2106.09685")[E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022.]
#ref("[3]","https://arxiv.org/abs/2506.15514")[J. Syed, I. M. Higgs, O. Cífka and M. Sandler. Exploiting Music Source Separation for Automatic Lyrics Transcription with Whisper. arXiv:2506.15514, 2025.]
#ref("[4]","https://github.com/areffarhadi/persian-asr")[A. Farhadipour. Taraneh-ASR: Scaling Persian Speech Recognition and Forced Alignment Across Singing and Conversational Domains. Project report and Persian Music Eval.]
#ref("[5]","https://huggingface.co/givia/whisper-large-v3-turbo-persian")[Givia. Whisper large-v3 turbo Persian, v6. Model card and checkpoint e817c32.]
#ref("[6]","https://arxiv.org/abs/2006.11477")[A. Baevski et al. wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations. NeurIPS, 2020. Persian checkpoint by J. Grosman.]
#ref("[7]","https://doi.org/10.1145/1143844.1143891")[A. Graves et al. Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks. ICML, 2006.]
#ref("[8]","https://aclanthology.org/2025.wnut-1.10/")[M. Masumi et al. FaBERT: Pre-training BERT on Persian Blogs. W-NUT, 2025.]
#ref("[9]","https://aclanthology.org/2025.ranlp-1.40/")[M. Ebrahimkhani and E. Ansari. PerSpaCor: Correcting Space and ZWNJ Errors in Persian Text with Transformer Models. RANLP, 2025.]
