# Automatic noise suppression on real recordings

[Worker controls and installation](../../../prod/#optional-background-noise-suppression) · [Earlier comparison of seven methods](../README.md) · [Measurements](results/)

**Auto checks for steady noise and quieter sound between phrases.** On held-out 10-second recordings, it left **96 of 115 clean audiobook clips unchanged** and processed **163 of 223 field clips rated noisy by DNSMOS**. It handled fans and running water more consistently than typing and doors. For known intermittent noise, select the affected range and preview `on`. To preserve an existing cut list, keep detection on the original with `--detect-on original`.

![Automatic decisions by recording group and p95 boundary error with suppression off, forced and automatic](results/bypass.png)

## What changed

The [original rule](https://github.com/coleonguard/speech-boundary/tree/bf0f6a11013bde53a0bdfe92514cdc2777d50cbf/lab/suppression/bypass) estimated one background level for the entire clip. In **Speech over conversation**, the quietest frames pulled the estimated background level down even though chatter was audible during other pauses. The clip scored 43.36 dB, above the 41 dB processing threshold. As a diagnostic, leaving out seconds 12–14 on the first channel brought the score down to 41.22 dB. The clean example was close at 43.78 dB.

We kept the original check and added a second one. When a clip would otherwise be bypassed, the worker looks for quieter sound that lasts through dips in the foreground. It uses the same energy measurements with the silent frames restored in their original positions. It still makes one decision for the requested range.

| Original MP3 | Whole-clip contrast | Prior auto | Current auto |
|---|---:|---|---|
| Phrases with long pauses | 43.78 dB | Bypass | Bypass |
| Speech over conversation | 43.36 dB | Bypass | Process, intermittent |
| Counting over chatter | 35.76 dB | Process | Process, persistent |

Both noisy examples matched forced processing sample for sample at 75% and 100% strength. The clean example retained the original samples. The repo's [demo test](../../../tools/test_suppression.py) also checks the AAC versions. These examples guided development and are excluded from the benchmark.

### How the second check works

At the default setting the worker scans a 400 ms window every 20 ms. A window qualifies if at most two frames exceed −15 dB and at most two fall below −33 dB, both relative to the clip's 95th-percentile frame power. The latter limit follows `bypass_db - 8`. That places the window between foreground peaks and very quiet room tone. It is a heuristic and can mistake a soft voice for background sound.

The rule requires at least 40 qualifying window starts, coverage of at least 8% of the windows, and at least two seconds between the first and last qualifying starts. Windows overlap, so a count of 40 does not imply 16 seconds of independent evidence. For recordings over 40 seconds the worker uses 20 evenly distributed, contiguous two-second blocks for this check. It never crosses a block boundary. A clip shorter than 2.4 seconds uses only the first check.

### How we chose the rule

We used the existing development split to compare alternatives and froze the change before running the updated worker on the held-out panel. Raising the global cutoff to 44 dB caught the demo but cost 13 clean bypasses. A vote based only on one-second noise floors also reacted to clean continuous narration. We checked 192 additional utterances of at least three seconds from the same four development readers, excluding the 40 original controls. The second check did not change any of their 181 prior bypasses.

| Development decision | Clean books bypassed | Quiet field bypassed | Noisy field processed |
|---|---:|---:|---:|
| Global 41 dB | 39 / 40 | 8 / 8 | 48 / 69 |
| Global 44 dB | 26 / 40 | 7 / 8 | 53 / 69 |
| Global 41 dB plus intermittent check | 39 / 40 | 8 / 8 | 51 / 69 |

### Same-panel regression test

The two additional field selections were running water and air conditioning. Their predicted overall quality improved by 0.33 and 0.26 points, respectively, while their speech-only scores fell by 0.36 and 0.23. No previously processed recording switched to bypass. The increase was **0.9 percentage points** in the noisy field group. This is a small paired change on a previously used benchmark. It does not establish a population-wide improvement.

| Measure | Previous | Updated |
|---|---:|---:|
| Noisy field clips processed | 161 / 223 | 163 / 223 |
| Quiet field clips bypassed | 8 / 9 | 8 / 9 |
| Clean books bypassed | 96 / 115 | 96 / 115 |
| Clean VoiceBank references bypassed | 821 / 824 | 821 / 824 |
| Noisy VoiceBank mixtures processed | 718 / 824 | 718 / 824 |
| Clean boundary mean / p95 | 43.9 / 82.7 ms | 43.9 / 82.7 ms |
| Noisy boundary mean / p95 | 53.1 / 204.4 ms | 53.1 / 204.4 ms |

All 96 timing outputs, including every predicted segment, matched the previous release. We also made [345 two-reader mixtures](results/overlap.csv) from the same 115 clean controls after choosing the rule. We mixed in a different reader during two three-second intervals with 20 ms fades. At 5, 10 and 15 dB target-to-interferer ratios, both rules processed 42, 41 and 36 mixtures out of 115, respectively. These reused recordings are a separate stress test. Detecting sustained overlap and isolating an intended speaker remain open problems.

## What did the bypass do?

We evaluated the production worker on 380 real excerpts from contributors excluded from threshold selection. We compared each input with both full-strength automatic and forced cleanup. **All 187 bypassed excerpts were sample-identical to their decoded inputs.** The bypass makes one decision per requested range. It does not switch the effect on and off inside a clip.

| Held-out input | Clips | Bypassed | Processed | Bypassed % | 95% interval by contributor |
|---|---:|---:|---:|---:|---:|
| Clean audiobook controls | 115 | 96 | 19 | 83.5% | 69.6–95.5% |
| Field, little noise | 9 | 8 | 1 | 88.9% | 40.0–100% |
| Field, intermediate | 33 | 23 | 10 | 69.7% | 40.0–89.2% |
| Field, noisy | 223 | 60 | 163 | 26.9% | 14.0–42.3% |
| All field recordings | 265 | 91 | 174 | 34.3% | 18.9–50.6% |

The field groups use the **input** background score from DNSMOS, a quality prediction. Only four contributors supplied the nine quiet field recordings. The audiobook control set gives a larger independent check on how often clean material changes. The clean bypass rate fell from 39/40 in development to 96/115 on held-out readers.

The detector for persistent noise can miss isolated bursts. Among the 223 noisy field clips, the following counts use the exact scene tags in the [observations](results/trials.csv). Spelling variants remain separate.

| Scene | Processed | Bypassed |
|---|---:|---:|
| Fan | 28 / 28 | 0 |
| Air conditioner | 10 / 10 | 0 |
| Running water | 21 / 21 | 0 |
| Typing | 14 / 24 | 10 |
| Door shutting | 11 / 20 | 9 |
| Dog barking | 4 / 10 | 6 |

## What did cleanup change?

Mean DNSMOS P.835 estimates across **all 265 field recordings** use a 1–5 scale with higher scores preferred. We did not collect listener judgments.

| Predicted quality | Off | Auto | Forced |
|---|---:|---:|---:|
| Speech | 2.93 | 3.10 | 3.09 |
| Background | 2.31 | 3.53 | 3.96 |
| Overall | 2.09 | 2.63 | 2.81 |

Forced cleanup produced the highest mean background and overall scores. On the 60 noisy excerpts that auto skipped, forcing cleanup raised the estimated overall score by 0.66 points on average. For those clips, deciding when to enable the effect is the main opportunity for improvement. A blind listening test should check whether the extra suppression is worth changes to voice and ambience.

## Does the bypass protect cut timing?

We ran full-strength auto through the commercial worker on all 96 previously scored tracks. Every set of predicted intervals exactly matched the saved result for the selected path. A match requires one-to-one segment IoU of at least 0.5. Timing pools absolute errors of **both endpoints on matched segments**. Different coverage changes which endpoints enter those metrics.

| Panel | Mode | Tracks processed | Matched | Segment F1 | Mean ms | P95 ms | Splits / merges |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | Off | 0 / 24 | 52 / 59 | 91.23% | 30.3 | 56.5 | 0 / 4 |
| Clean | On | 24 / 24 | 53 / 59 | 92.98% | 50.3 | 140.3 | 0 / 4 |
| Clean | Auto | 4 / 24 | 53 / 59 | 92.98% | 43.9 | 82.7 | 0 / 4 |
| Added noise | Off | 0 / 72 | 97 / 177 | 61.98% | 129.4 | 771.8 | 2 / 43 |
| Added noise | On | 72 / 72 | 170 / 177 | 93.15% | 53.1 | 204.4 | 4 / 4 |
| Added noise | Auto | 71 / 72 | 170 / 177 | 93.15% | 53.1 | 204.4 | 4 / 4 |

Auto kept the noisy timing gains, while some clean speech still suffered. For playback cleanup with unchanged cuts, select `--detect-on original`. The ground truth here is derived from forced alignments. The noisy panel repeats the same 59 spans under three backgrounds. No hand-labeled cut times are available for the Microsoft recordings.

## Controlled check against paired audio

The 48 kHz VoiceBank test pairs supply a known clean side and an artificially mixed side. We applied the production decision rule to both sides of every pair, then used the [original study's](../README.md) stored scores for that path. This is a routing check on two voices. It complements the real recordings above.

| Input | Correct routing | Rate |
|---|---:|---:|
| Clean reference bypassed | 821 / 824 | 99.6% |
| All noisy mixtures processed | 718 / 824 | 87.1% |
| 2.5 dB SNR processed | 207 / 207 | 100.0% |
| 7.5 dB SNR processed | 203 / 206 | 98.5% |
| 12.5 dB SNR processed | 179 / 207 | 86.5% |
| 17.5 dB SNR processed | 129 / 204 | 63.2% |

Mean SI-SDR gain on noisy pairs was +9.56 dB with auto versus +10.54 dB forced. The change in STOI was +0.0238 versus +0.0239. Even when noise is present the listener may prefer the original, especially at high SNR.

## Test design

The 41 dB setting was fixed using a development group before scoring automatic decisions on the held-out group. No speech detector or denoising weights changed. The controls and field clips use different corpora and matched **durations**, so cross-corpus performance can reflect microphones, rooms and recording practice. None of these data establish how listeners would rate exported edits.

| Source | Development | Held out | How we use it |
|---|---:|---:|---|
| [Microsoft ICASSP 2021 DNS Challenge](https://arxiv.org/abs/2009.06122) · [official archive script](https://github.com/microsoft/DNS-Challenge/blob/master/download-dns-challenge-2.sh) | 96 clips, 7 contributor IDs | 265 clips, 21 contributor IDs | First 10 seconds of every `ms_realrec_english` and `ms_realrec_emotional` recording in the development archive. No artificial noise added. Excludes the instrumental subset. Contributor IDs are a grouping proxy. They do not prove unique speaker identity. |
| [LibriSpeech test-clean](https://www.openslr.org/12/) · Panayotov et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 40 clips, 4 readers | 115 clips, 12 readers | First 10 seconds of up to 10 eligible recordings per reader. Quiet audiobook controls. Real recordings may still contain room noise. |
| [VoiceBank + DEMAND](https://doi.org/10.7488/ds/2117) · Valentini-Botinhao, University of Edinburgh, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | None for the threshold | 824 clean/noisy pairs | Secondary check using the original 48 kHz test WAVs. The prior model comparison used these recordings. Two speakers limit generalization. |
| [Prior timing panel](../protocol.md#suggested-cuts) | None for the threshold | 24 tracks, 3 additional noisy versions each | Run the actual commercial worker in auto mode. Compare with frozen original and forced predictions. The three backgrounds are real recordings mixed with speech under controlled conditions. |

1. **Separate sources.** Hash recording groups with a fixed prefix. Allocate seven Microsoft contributor IDs and four audiobook readers for development. Exclude readers used in the previous timing study as well as any reader, chapter, project or book in the commercial detector cohort. Verify disjoint audiobook IDs, chapters, books and projects across the new splits. The previous timing panel is a separate regression check.
2. **Calibrate conservatively.** Compare frame-level and spectral contrasts on development clips. Use 20 ms Hann-windowed frames, ignoring near-digital silence. Compute the ratio in dB of the 95th percentile of frame power to the sum of the 10th-percentile powers of individual frequency bins from about 100 Hz through 8 kHz. Increasing the threshold processes more audio. Use 41 dB to favor preserving quiet controls. This number describes a contrast statistic. The [threshold sweep](results/calibration.csv) is for the original global check alone. The additional 400 ms check is described above.
3. **Score the actual worker.** Run forced processing at strength 1 on every recording and independently run automatic mode on the held-out clips. Both use mono 16 kHz PCM through the same pinned 48 kHz DeepFilterNet3 release. Check length, exact PCM identity on bypass and agreement between each automatic score and its corresponding original or forced score. The native stereo path has separate integration tests.
4. **Evaluate without a clean reference.** Run the non-personalized [DNSMOS P.835 model](https://arxiv.org/abs/2110.01763) locally on a centered 9.01-second slice of each 10-second clip. Follow [Microsoft's calibration](https://github.com/microsoft/DNS-Challenge/blob/master/DNSMOS/dnsmos_local.py). Background, speech and overall scores are separate model predictions. For diagnostics, group by the **input** background score. Scores up to 3.0 form the noisy group, scores at least 3.8 form the quiet group and the remainder are intermediate. These thresholds are study choices. DNSMOS never runs inside the worker.
5. **Estimate variability.** The [summary](results/summary.csv) gives per-clip means and 95% percentile intervals for bypass rates. Resample contributing IDs or readers with replacement, keeping their clips together, 5,000 times at seed 1701. These intervals capture sampling variability within the observed contributors. They cannot account for rating-model error or new acoustic domains. Small scene counts are descriptive only.

Only IDs and measurements are published. The Microsoft evaluation archives and DNSMOS checkpoint stay local. Respect [Microsoft's source-specific terms](https://github.com/microsoft/DNS-Challenge#dataset-licenses) and the [original study's credits](../review.md#data-inventory-and-attribution). These inputs do not enter the deployed weights. The independent DeepFilterNet3 checkpoint has [separate upstream terms](https://github.com/Rikorose/DeepFilterNet#license).

## Reproduce

Recalculate the tables and plot from the published observations without downloading media. Run from the repository root with Python 3.12.

```sh
python -m pip install -r lab/suppression/requirements.txt
python -m unittest lab.suppression.bypass.test_bypass
python -m lab.suppression.bypass.plot
```

For new inference on the real recordings, use the following commands. Only the explicit installer and dataset fetches need network access. The output and temporary audio go under `build/bypass/`. The evaluation commands resume completed IDs. Start with a fresh directory after any change to the model, corpus or parameters.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python prod/suppression.py --install
python -m lab.suppression.bypass.prepare
python -m lab.suppression.bypass.evaluate --jobs 2
python -m lab.suppression.bypass.evaluate --auto --jobs 2
python -m lab.suppression.bypass.report
```

To replay this update using the published input and forced scores, omit the first evaluation call, run the `--auto` call on a fresh output directory and pass `--reuse-reference` to the report command. The report validates clip IDs, original contrast and computed quality scores. Use `python -m lab.suppression.bypass.overlap` to generate the secondary two-reader check.

To repeat the paired rule check and controlled boundary comparison, add the [original study's pinned downloads](../sources.json) and panel. The paired check reuses the published quality measurements. The cut check runs auto end to end on all 96 tracks.

```sh
python -m lab.suppression.fetch
python -m lab.suppression.panel
python -m lab.suppression.bypass.pairs
python -m lab.suppression.bypass.cuts --jobs 2
```

During this replay the original archive host returned errors. We reconstructed each timing input from the [published cohort](../results/cohort.csv), verified LibriSpeech audio, frozen [reference intervals](../results/predictions.jsonl) and the 16 kHz channel-one WAVs from the [DEMAND mirror](https://www.kaggle.com/datasets/chrisfilo/demand). Every contrast matched the original run to four decimal places. Every selected prediction matched the earlier per-method output exactly. The commands above use the original archive paths.

[Development decisions](results/development.csv) · [Threshold sweep](results/calibration.csv) · [Held-out observations](results/trials.csv) · [Grouped results](results/summary.csv) · [Paired test](results/pairs.csv) · [Cut metrics](results/cuts.csv) · [Predicted intervals](results/routes.jsonl)
