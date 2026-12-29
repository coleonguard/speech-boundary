# Speech boundary repair for an offline editor

The validation-selected **local repair** cut mean absolute timing error from **153.7 to 141.6 ms** on a new holdout. P95 fell from **907.5 to 835.1 ms**, with a wide uncertainty interval. Local repair recovered more speech segments and made fewer false splits. It also crossed more real pauses. This remains a research prototype for reversible previews.

## What changed

Each value below is an average of three runs on the same fresh recordings. The error columns pool matched starts and stops. Split and merge counts use every segment, including unmatched ones. The chart can be regenerated with `chart.py`.

| Method | Mean ms | P95 ms | Splits | Merges | Segment recall | Segment precision |
|---|---:|---:|---:|---:|---:|---:|
| Original detector | 153.7 | 907.5 | 2,042 | 396 | 77.0% | 39.3% |
| Merge only | 151.8 | 892.0 | 2,006 | 409 | 76.8% | 39.6% |
| Local repair | **141.6** | 835.1 | 1,732 | 448 | **78.5%** | 40.2% |
| Reopen long joins | 144.9 | **783.1** | 1,761 | 399 | 77.9% | **43.2%** |

All ten methods, including two that failed validation safeguards, are in `results/averages.csv`. Counts are rounded here. The bold values are best among the four rows shown.

- **Primary comparison.** Local repair reduced mean error by 12.10 ms or 7.87%. Its paired 95% interval for the change was −23.95 to −1.86 ms. P95 fell 72.35 ms or 7.97%, with an interval of −279.70 to +22.75 ms. The data support a smaller mean. More recordings are needed to establish the size or direction of the P95 change.
- **Same segments.** The baseline and local repair both matched 7,003 of the 9,626 reference trials in every run. On that fixed set, mean fell from 135.36 to 125.68 ms and P95 from 810.09 to 616.61 ms. The paired P95 change interval was −351.08 to −79.09 ms. This easier subset excludes misses and should stay secondary.
- **Where the gain came from.** Average onset error fell from 130.52 to 121.00 ms and offset error from 176.96 to 162.28 ms. The median barely moved, from 21.71 to 22.06 ms. The benefit came mostly from avoiding large mistakes. Misses fell from 2,218 to 2,074 per run. About 11,229 predictions per run still lacked a one-to-one reference match, including extra fragments. Duration F1 moved from 91.09% to 91.20%. Even among matched speech, a start more than 40 ms late or a stop more than 40 ms early occurred in 38.8% of segments, up from 37.3%.
- **The specific failure left to fix.** Local repair averaged 310 fewer splits and 52 more merges per run. The paired intervals for these changes were −597 to −132 splits and −13 to +126 merges. About 567 previously affected references became clean one-to-one matches, while 326 previously clean matches acquired at least one structural error. Of the latter, about 269 became involved in a merge. These reference counts differ from the number of merged predictions. Of 935 matched endpoint errors over 500 ms, about 829 still involved a split or merge.
- **Alternative for a new test.** Reopening long joins had the lowest observed P95, down 124.37 ms or 13.7%, with only 3.3 additional merges per run. It also produced 1,548 fewer unmatched predictions. This comparison attracted attention after scoring the holdout. Its intervals in `guard_exploratory.csv` are descriptive and omit any correction for comparing ten methods. Keep local repair as the validation pick. Test both with new creators and manually marked pauses. A practical next experiment would reject a proposed join when a second pass finds a clear internal pause. Compare against the frozen two systems and require that merge frequency and clipped speech stay within prespecified limits.

No challenger reduced both raw split and merge event counts on this holdout. Lowering splits alone can make the tail worse. The unconstrained hybrid, for example, cut splits to 1,113 but increased merges to 759 and P95 to 1,424.1 ms.

## How data were kept separate

The control is the prior three-seed bidirectional Silero detector plus the local EdgeNet refiner trained on LibriSpeech and L2-ARCTIC. The earlier test results motivated this experiment. We kept those files out of fitting and model selection, and used them only as a historical replay. The primary test here is new.

| Role | Independent units for this study | Audio conditions | Signal tracks |
|---|---|---|---:|
| Fit new models | 219 audiobook readers, 6 read speakers, 12 meetings | MP3 and noisy MP3 | 474 |
| Validation | 36 audiobook readers, 6 read speakers, 3 meetings | MP3 and noisy MP3 | 90 |
| New holdout | 25 other readers, 8 other meetings with 32 participants | MP3 and noisy MP3 | 66 |
| Historical replay | 31 other readers, 12 read speakers also heard in spontaneous speech, 8 other meetings, 4 Korean environments | Same versions as prior experiment | 79 |

- The new holdout used 1,545 eligible LibriSpeech dev-other files and 8 session-a AMI meetings. These are custom roles. The AMI material comes from the official training partition. No official benchmark score is claimed. The file list in `fresh_files.csv` and `prior/items.csv` describes the samples. `prior` retains the earlier study's audit records and documentation. Its subset T is absent from this comparison.
- `results/overlap.csv`, `holdout.json` and `pcm_check.json` record the role checks. Exclude shared reader, book, project, chapter, meeting series, mapped participant, normalized read text and read prompt across roles. Compare audio hashes of source pieces and processed tracks. The pilot IDs were reserved. Identity checks depend on the available corpus metadata. No independent speaker identification was performed across corpora. Pretraining overlap for Silero cannot be ruled out.
- Each fresh sample contributes a 24 kbps MP3 version and a version with deterministic filtered noise at +10 dB relative to track RMS, followed by the same MP3 encoder. There were 4,813 underlying segments and 9,626 reference trials across 15.93 hours of processed audio, about 7.96 hours before duplicating conditions. Short utterances were joined with 500 ms digital gaps. Repeated versions share a sampling unit. This does not establish performance on music, arbitrary phone codecs, cross-talk, or real editing decisions.
- FFmpeg decoded mono PCM at 16 kHz. All 709 signal records reported zero lag under the beginning-of-track check, with native inputs passed through. The first audit check had assumed equal raw MP3 lengths. The existing transform already trims encoder tail padding to the source length. The corrected audit allows up to one frame of trailing padding and requires zero measured lag. Thirty-nine tracks had 5–46 extra samples before trimming, at most 2.875 ms. No reference, waveform or prediction changed for this check. Six were fresh tracks. See `all_tracks.csv`.
- The fresh labels use automatically forced word alignments. They do not resolve the exact perceptual boundary of every consonant, breath or listener-preferred edit. The reference merges speech separated by gaps strictly under 180 ms. That convention also defines which short pauses count as true separations. The historical read benchmark instead uses corrected phone annotations.

## Scoring and decisions

1. Model outputs are disjoint half-open sample intervals. Treat a reference overlapping two or more predictions by any positive duration as one split. Count a prediction touching more than one reference by positive duration as one merge. A region may exhibit both. Tiny overlaps count. A split or merge can occur even if one interval passes the timing match.
2. Pair intervals within each track by descending intersection over union, with a minimum of 0.50 and one use of each interval. There is no timing forgiveness window. Take the absolute difference in samples for each matched start and stop, then divide by 16 to get milliseconds. Within a run pool endpoints across all groups and both versions, compute the arithmetic mean and linearly interpolated P95, then average each statistic across the three seeds. The headline is weighted by matched endpoints. P95 means 95% of these absolute errors are at or below the reported threshold within a run.
3. Missed references and unmatched predictions contribute to recall and precision. They never receive a fabricated timing error. The `scope` column distinguishes all matches, the shared reference trials for control and local repair across every seed, and the shared trials for all ten methods. For shared rows only timing and conditional endpoint statistics use the restricted set. Coverage and structural counts retain the full sample. `evaluated` counts pairs of endpoints.
4. The original `plan.md` fixed the groups, objective and selection safeguards before fitting. The first 90 settings covered eight methods, including the baseline. The 70 ms merge rule won on validation. The two additional methods in `supplement.md` arose from validation errors on long joins. We compared 84 further settings on the same validation data and froze the final choice before running the new test. This extra validation search increases overfitting risk, especially with three validation meetings. Both rounds and the first pick are recorded. Hashes are local consistency checks without an external timestamp.
5. Minimize the mean of relative MAE and relative P95, with half the weight on the overall result and half on an equal average across the three validation sources. Require segment recall and precision to fall by at most 0.25 percentage points each, and duration F1 by at most 1 point. Split only and split then merge had no eligible setting. Their least-violating variants are displayed for diagnosis. No test score determined a model setting.
6. Resample 25 readers and 8 complete meetings separately with replacement 10,000 times. Keep both signals and all runs together, bootstrap changes against the baseline on the same sampled groups, and use the 2.5th and 97.5th percentiles. These are marginal intervals conditional on the fitted systems. They exclude uncertainty about annotation conventions, training populations and search over models. Leave-one-group-out sensitivity is in `omit_one.csv`.

## Methods and research

| Code | Chart name | Frozen rule |
|---|---|---|
| control | Original detector | Forward and reversed Silero scores, hysteresis and local median endpoint refinement |
| merge | Merge only | Close gaps shorter than 70 ms after refinement |
| split | Split only | Reopen pauses of at least 320 ms from a more sensitive second pass |
| joint | Split then merge | Split and then merge with a shared 220 ms threshold |
| trees | Pause classifier | Keep a candidate gap if the boosted tree probability is at least 0.42 |
| dense | Neural threshold | Threshold the joint speech model at 0.55 and fill gaps below 210 ms |
| path | Viterbi decoder | Use predicted starts and stops to discount transition penalties, cost 12 and zero bias |
| hybrid | Hybrid decoder | Combine neural scores, tree probabilities and Silero, cost 20, bias −0.08, full EdgeNet refinement |
| guard | Reopen long joins | In a hybrid segment longer than 2.5 s, restore original pauses of at least 180 ms with at least 80 ms left on both sides |
| local | Local repair | Compare hybrid with the original split at additional pauses of at least 190 ms. In overlapping groups up to 5.5 s use the hybrid. In longer disagreements use the finer result. Keep isolated segments predicted by just one system. |

The learned pause classifier uses 28,158 training gap candidates and 57 acoustic features. Each true pause may supervise at most one positive candidate. The temporal convolutional network uses 32 inputs, 24 hidden channels, seven dilated blocks and four outputs for raw speech, joined speech, starts and stops. Each fit used 650 steps and 24 windows of 3.84 s per step. Three seeds train each learned component. Input features contain no transcript, speaker ID, corpus ID or reference boundaries. Learned approaches use meeting training data in addition to the original LR training sources. Their differences combine architectural and training-data effects.

- [Silero VAD implementation](https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/utils_vad.py) informed the threshold and pause-duration baselines.
- [Li, Si and Hu, Interspeech 2025](https://www.isca-archive.org/interspeech_2025/li25c_interspeech.html) motivated using temporal convolution and greater loss weight near speech transitions.
- [Medennikov et al., Interspeech 2020](https://arxiv.org/abs/2005.07272) compare speech/pause rules and Viterbi postprocessing for target-speaker activity. We adapted the sequence idea to a single speech mask.
- [Ishikawa et al., Alleviating Over-segmentation Errors by Detecting Action Boundaries](https://arxiv.org/abs/2007.06866) inspired the separate boundary and activity heads. That work concerns temporal action segmentation. The present methods are adaptations, and all numbers here are measurements from this experiment.

## Source record

- [LibriSpeech, OpenSLR 12](https://www.openslr.org/12/) and [Lugosch et al. word alignments](https://zenodo.org/records/2619474). The additional dev-other archive matched the published MD5 c8d0bcc9cca99d4f8b62fcc847357931. The download used ranges from OpenSLR mirrors.
- [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/), [alignment procedure](https://groups.inf.ed.ac.uk/ami/corpus/transcription.shtml), [BUT Speech@FIT word-only speech union](https://github.com/BUTSpeechFIT/AMI-diarization-setup/tree/2509d8933721023fab4def2618aabd5c28eb82e9). Mixed-headset audio for ES2015a came from the university. Seven files came from a [public mirror](https://huggingface.co/datasets/ggfox00000/dia-AMICorpus-all/tree/main). All eight matched the recorded SHA-256 digests. Matching the mirror verifies byte integrity against that source, without establishing independent provenance.
- [L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/) is distributed under CC BY-NC 4.0. See `prior/SOURCES.md` for credits, links and conditions, including the Korean conversation replay. Treat the bundled weights as noncommercial research material. For a commercial editor, obtain the necessary rights or retrain on cleared audio.

## Historical replay

The control exactly reproduced all 237 prior LR track-by-seed predictions on the 79 older signals. Across that replay, the mean and P95 went from 131.05 and 783.81 ms to 121.42 and 744.88 ms with local repair. On the prior 12-speaker read benchmark alone the corresponding numbers were 76.55 and 222.82 ms versus 76.67 and 217.56 ms. Reopening long joins gave 74.12 and 199.72 ms on that subset. These figures are continuity checks. They are excluded from the fresh headline and the figure.

See [RUN.md](RUN.md) to audit the saved outputs, run the detector or rebuild from source.
