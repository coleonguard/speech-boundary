# Reproducing the suppression study

[Findings](README.md) · [Papers, licenses and data credits](review.md) · [Pinned downloads](sources.json)

## Run locally

The reference environment used Python 3.12.16, Linux x86-64, FFmpeg 7.1.6, the [pinned packages](requirements.txt) and CPU inference. Use a fresh environment in the repository root. The released detector is already in this repository.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r lab/suppression/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Recalculate the published tables offline. No audio downloads.
python -m unittest lab.suppression.test_suppression
python -m lab.suppression.plot
```

To listen to your own material, review the [upstream software and terms](review.md) first. The following downloads the DeepFilterNet executable and two DPDFNet ONNX files. The Python installation supplies RNNoise. The probe runs the executable and checks the timing of every method on the bundled demo. The preview command writes to a new directory. It leaves the input untouched. Pick up to 60 seconds of a local mono dialogue track. Multichannel input is downmixed for this preview.

```sh
python -m lab.suppression.fetch --models-only
python -m lab.suppression.preview --probe
python -m lab.suppression.preview input.mp4 --start 0 --seconds 12 --out build/listen
```

For the repository's “Counting over chatter” example, use the original playback offset from [recordings.json](../../docs/examples/recordings.json).

```sh
python -m lab.suppression.preview docs/examples/Speech_Boundary_Comparison.mp4 \
  --start 101.55 --seconds 13.4269388 --out build/counting
```

For a full rerun, allow about 2 GB of additional disk space for downloads and intermediates. The fetcher uses HTTPS and verifies byte counts and SHA-256 digests. Review upstream changes if verification fails. The first command also fetches the models if absent. Commands write to the ignored `build/suppression/` directory.

```sh
python -m lab.suppression.fetch
python -m lab.suppression.fetch --check-only
python -m lab.suppression.preview --probe
python -m lab.suppression.voicebank --jobs 3
python -m lab.suppression.panel
python -m lab.suppression.boundaries --jobs 2
python -m lab.suppression.uncertainty
python -m lab.suppression.plot --source build/suppression
```

Both long-running comparisons accept `--resume` after a clean interruption with unchanged inputs, code and dependencies. Each JSONL line stores one completed trial. Use a fresh run when changing any of these. The [archived audio scores](results/voicebank.jsonl.gz) are the losslessly compressed `voicebank.jsonl` file. [Saved predictions](results/predictions.jsonl) and reference intervals use half-open sample indices at 16,000 Hz.

## Fixed comparators

| Key | Operation |
|---|---|
| `raw` | Unprocessed mono PCM, 16-bit for all paths. |
| `roundtrip` | Only in the detector comparison. Convert 16 → 48 → 16 kHz with polyphase resampling and no enhancement. |
| `highpass` | Second-order Butterworth at 100 Hz, applied forward and backward. Uses the worker's native `reduce_rumble=True` at 16 kHz for timing. The listening path uses the analogous 48 kHz filter. |
| `afftdn` | FFmpeg `afftdn=nr=12:nf=-40:tn=1` with noise-floor tracking. |
| `rnnoise` | Native RNNoise through `pyrnnoise==0.4.6`. Fresh state per clip, 480-sample frames. Native library SHA-256 on this host was `a56029e070ccc69b3c052160e5eec11c5f414774cc43f41ff5283f19ab526540`. |
| `df3` | DeepFilterNet3 through the Rust `deep-filter` v0.5.6 binary with `-D` delay compensation. A separate invocation per recording prevents dependence on preceding clips in a batch. |
| `df3_mix` | 75% of the aligned DeepFilterNet3 output and 25% of the original waveform, mixed in linear amplitude. |
| `dpdf2` and `dpdf8` | Ceva's `dpdfnet2_48khz_hr` and `dpdfnet8_48khz_hr`, offline mode through sherpa-onnx, one CPU thread per model. |

The [implementation](methods.py) adds 200 ms of zero padding to flush delayed output and trims to the original sample count. For these builds the compensation is 960 samples for RNNoise and 1,200 for FFmpeg. Calibration used material outside the benchmark. No per-utterance alignment to the clean target is allowed. An invalid length, sample rate or nonfinite result fails the run. The 48 kHz paths use PCM16 quantization and saturation with no independent gain normalization after filtering.

The [probe](preview.py) compares each output with the first 5.002 seconds of the demo by cross-correlation. It checks equality across four passes and reports median CPU seconds per audio second after one warm-up. This counts child processes, including launch and temporary WAV I/O for DeepFilterNet3. The mix is charged for its parent render. ONNX sessions are reused. The reported run used a virtualized AMD EPYC 9V74 after the benchmark jobs finished. A [second measurement](results/probe_concurrent.csv) during both benchmark jobs shows how much these implementation-specific numbers vary with contention. They exclude decoding, scoring and detection. They are unsuitable as client latency guarantees. Repeat the probe on the target hardware, particularly after a build change. A single correlation peak can miss local drift.

## Listening quality proxies

[VoiceBank runner](voicebank.py) · [All slices](results/voicebank.csv)

- Run the released VoiceBank + DEMAND test log in ID order. Match clean and noisy files by key and sample count. There are 824 mono pairs spanning 34.53 minutes, with speakers p232 and p257. Environments include bus, café, living room, office and public square. Nominal SNRs are 2.5, 7.5, 12.5 and 17.5 dB.
- Score the clean file itself as input for the first ID in each speaker × noise × SNR cell. These 40 controls reuse sources and assess damage to already-clear audio. No parameter fitting or model updates use these files.
- [SI-SDR](https://arxiv.org/abs/1811.02508) subtracts each signal's mean, projects the estimate onto the clean waveform and compares the projected energy with the residual in dB. Higher is closer to the reference up to global scale. A gain in SI-SDR combines distortion and residual noise. It cannot be read as that many dB of noise removed. Skip this ratio for clean controls with an exact reference.
- [STOI](https://ceestaal.nl/code/) uses `pystoi` with `extended=False`. It estimates intelligibility from short-time envelope similarity. It does not count correctly understood words. Flag a drop larger than 0.03 from the same original as a diagnostic threshold chosen for this study. It has no validated perceptual interpretation here.
- Give each clip equal weight, subtract its unprocessed score before averaging changes, and report median output RMS level relative to the clean reference. Include both speakers separately. Two speakers are insufficient for a credible population interval. Known public test sets can influence upstream checkpoint selection. Their complete training histories have not been audited.

## Suggested cuts

[Panel selection](panel.py) · [Reader list](results/cohort.csv) · [Timing runner](boundaries.py) · [Scorer](../score.py) · [Paired intervals](uncertainty.py)

1. Start with LibriSpeech `test-clean`. Exclude any reader, chapter, book or project in the [commercial detector cohort](../commercial/cohort.tsv) across training, validation and evaluation. Rank remaining readers and utterance IDs by SHA-256 of `suppression-v1:` followed by the ID. Select 12 readers in each of the corpus's two recorded sex categories. Require two 2.5–4.5 second utterances with usable word alignments per reader. No score influences inclusion.
2. Keep the 16 kHz samples. Add 500 ms of zeros before, between and after each pair. Take nonempty aligned word intervals and join gaps strictly under 180 ms. The 24 tracks total 203.395 seconds, with 59 reference speech spans. Forced alignment is imperfect, and short read speech with inserted pauses is easier than spontaneous conversation.
3. Compare each clean track with three noisy versions. Use one DEMAND recording per environment, channel 1. The washing machine, street traffic and cafeteria recordings each assign a nonoverlapping 11-second slot to each reader. Set foreground RMS over reference speech to −23 dBFS, and background RMS over the entire track to −28 dBFS, for a nominal +5 dB ratio. Attenuate the combined signal uniformly only if needed to keep peaks at or below 0.95. Evaluate separate 15-second background excerpts from 270 to 285 seconds with no inserted speaker.
4. Run [the commercial worker](../../prod/models/commercial/profile.json), `local-libri-ami-v1`, seed 1701, with identical settings for every input. The 48 kHz paths use the same resampling as the round-trip control. Require identical sample counts at the detector. Compare each prediction with the same foreground intervals. Do not count the separate background-only excerpts in the noisy aggregate. The cafeteria recording contains people speaking. Extra detections can be real speech that the foreground-only target excludes.
5. Match segments greedily in decreasing temporal intersection-over-union, one-to-one at IoU ≥ 0.5. Segment F1 counts misses and extra predictions. Duration F1 uses samples of overlap. Edge F1 at 50 ms separately matches starts and stops within tolerance. A split counts a reference overlapping multiple predictions. A merge counts a prediction overlapping multiple references. Both use any positive overlap.
6. Pool absolute start and stop errors on matched segments, then compute mean and 95th percentile in ms. The `shared_*` columns restrict timing to reference segments matched by **all nine** paths. Interpret both alongside coverage. A method can appear precise by missing difficult phrases.
7. Compute paired changes from original for the noisy panel. Draw 24 readers with replacement 5,000 times, seed 1701. Retain all versions of each sampled reader together and recompute pooled metrics. Report percentile limits at 2.5% and 97.5%. These intervals describe reader variation conditional on the three backgrounds. They omit scene variation, label uncertainty and multiplicity adjustment. The 177 trials repeat the same 59 reference spans. The background recordings come from the same collection used to create VoiceBank mixtures. The two comparisons answer different questions and are not independent replications.
