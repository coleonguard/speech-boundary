# Training the commercial speech boundary profile

The [commercial bundle](../../prod/models/commercial/) contains a new edge refiner, pause network, gap classifier and decoder settings. It reuses the algorithm and the [frozen Silero front end](../../prod/models/shared/). The previous research models are used only for the final comparison. The [training data credits](../../prod/models/commercial/README.md) describe the licenses, authors and transformations.

## Evaluation

Both released ONNX workers ran at seed 1701 on the same 66 held-out audio tracks. All 66 decoded PCM fingerprints agree with the earlier study's [track manifest](../results/all_tracks.csv). Each worker scored 9,626 segment trials. The optional rumble filter was disabled.

| Metric | Research | Commercial | Change | 95% paired interval for change |
|---|---:|---:|---:|---:|
| Mean absolute endpoint error | 142.1 ms | 150.2 ms | +8.1 ms | −7.1 to +24.5 ms |
| P95 absolute endpoint error | 826.7 ms | 865.2 ms | +38.5 ms | −97.6 to +298.3 ms |
| Segment F1 | 54.16% | 50.93% | −3.23 pp | −4.86 to −0.27 pp |
| Duration F1 | 91.44% | 91.22% | −0.23 pp | −0.74 to +0.47 pp |
| Splits | 1,721 | 1,458 | −263 | −441 to −135 |
| Merges | 436 | 654 | +218 | +110 to +339 |

Changes use unrounded values. Percentage-point differences are marked pp. The timing intervals include zero and are too wide to establish equivalent performance.

The commercial model matched 7,419 trials, compared with 7,594 for research. Its segment precision was 38.03% versus 41.23%, and recall was 77.07% versus 78.89%. On the 7,101 trials matched by both models, commercial mean and p95 errors were **126.5 and 669.9 ms** versus **128.9 and 687.3 ms** for research. Which intervals the worker detects affects the overall timing comparison.

| Test slice | Research segment F1 | Commercial segment F1 | Research mean / p95 | Commercial mean / p95 |
|---|---:|---:|---:|---:|
| Audiobooks | 93.09% | 92.05% | 88.7 / 209.6 ms | 93.8 / 230.6 ms |
| Meetings | 16.34% | 15.24% | 437.8 / 2,453.4 ms | 446.1 / 2,511.4 ms |
| MP3 without added noise | 55.69% | 52.31% | 144.2 / 853.6 ms | 149.2 / 947.0 ms |
| MP3 with added noise | 52.62% | 49.58% | 139.8 / 793.6 ms | 151.2 / 842.7 ms |

Meeting speech is the main limitation for both profiles. The commercial profile reached just 9.22% segment precision on AMI despite 87.04% duration F1. A worker can cover much of the right audio while returning many incorrect intervals. Use the segments as edit suggestions and check the gaps before removing audio.

[Full scores](results/heldout.csv) · [Per-track scores and input fingerprints](results/tracks.csv) · [Paired intervals](results/comparison.json) · [Training counts and graph hashes](results/fit.json) · [Validation grid](results/validation.csv) · [Selection](results/selection.json)

- The unit of evaluation is a reference speech interval. A match requires one-to-one temporal IoU of at least 0.5. We use the [original scorer](../score.py) without a forgiveness collar. Segment precision, recall and F1 measure detection. Duration F1 measures speech overlap in samples.
- Timing uses the absolute error of both endpoints of matched segments in milliseconds. Misses and extra predictions are counted separately. The `common_*` columns use only reference intervals matched by **both** profiles, which prevents one detector from benefiting by skipping a difficult boundary.
- A split counts one reference that overlaps multiple predictions. A merge counts one prediction that overlaps multiple references. These counts use any positive overlap, independently of the match threshold.
- The 95% intervals use 2,000 paired bootstrap samples, resampling 25 readers and eight meetings separately with replacement. Each group carries both encodes, both models and all its segments. Differences are commercial minus research. This captures variation across these groups, not training seed variation.
- This reuses an existing study holdout. The models were compared after freezing the decoder. The study may have influenced design choices. The 9,626 trials represent 4,813 underlying segments. Reference word timestamps approximate speech activity and can disagree with an editor's preferred cut. These results do not establish quality for arbitrary languages, microphones or environments.

## Sources and splits

[Source hashes and sizes](sources.json) pin 28 downloads. [The cohort](cohort.tsv) lists split, reader or meeting, and ordered item IDs. The [split audit](results/audit.json) gives each prepared track’s sample count, reference count and SHA-256. The train and validation IDs come from the original study's eligible LibriSpeech and AMI subsets. Test uses its later evaluation panel. No historical predictions or research weights are needed to reconstruct the audio.

| Role | LibriSpeech | AMI headset mixes | Prepared hours | References before augmentation |
|---|---|---|---:|---:|
| Train | `train-clean-100` · 219 readers · 1,314 utterances | 12 meetings · 48 participants | 8.69 | 6,610 |
| Validate | `dev-clean` · 36 readers · 360 utterances | 3 meetings · 12 participants | 1.88 | 1,246 |
| Test | `dev-other` · 25 readers · 1,545 utterances | 8 meetings · 32 participants | 7.96 | 4,813 |

The audit rejects shared LibriSpeech readers, chapters, projects, books, normalized utterance or alignment texts, AMI meeting series, listed participant IDs and identical source PCM across roles. These are checks against available identifiers and exact duplicates. Both transforms of a recording stay together. Only training recordings generate fitting tensors. Validation uses held-out groups. Test metadata enters the split checks, with no test scores used to fit or select models.

[Preparation](data.py) uses 16 kHz mono PCM. Reader tracks include 500 ms between utterances. We use nonempty word intervals from the LibriSpeech alignments and positive-duration nonpunctuation words from all four AMI channels in the original 1.6.2 XML. AMI times are read directly from the consortium release instead of a separate diarization label export. We union overlapping intervals and bridge gaps shorter than 180 ms to define reference segments. Each track is encoded once at 24 kbps and once with deterministic synthetic filtered noise at 10 dB relative to track RMS before the same MP3 encoding. The optional high-pass filter is off.

The original XML and the earlier lab's derived labels disagree on one of the 4,813 underlying test intervals. For AMI EN2006a, we discarded an invalid word timestamp whose end precedes its start. Both workers were scored on the same XML-derived interval, 2162.240–2162.576 s, in both conditions. That interval was 2162.390–2162.580 s in the earlier lab. The other 4,812 intervals agree exactly.

## Fit and selection

1. [Build features](features.py) from the shared VAD, spectrum and training references. The feature manifest identifies the source, condition and tensor hashes. The fit checks every allowed training group and both conditions, rejecting duplicate, missing or modified entries.
2. [Train](train.py) with seed 1701. EdgeNet learns inward shifts within ±250 ms from matched training proposals on a 5 ms grid, using 300 batches of 128 endpoints. The pause model trains on 3.84 s windows for 650 batches of 24. Both networks balance corpus and encoding condition. The gap classifier fits 105 boosted trees to all available training gaps. The [ONNX exporter](../../tools/export_worker.py) receives these three models directly.
3. [Calibrate](calibrate.py) on the 78 validation tracks. Compare 36 combinations of Viterbi cost, bias, split threshold and repair duration. The reference uses basic VAD proposals refined by the new commercial EdgeNet. Rank first by total percentage-point shortfall beyond the allowed drops in precision (0.25), recall (0.25) and duration F1 (1). Break ties by minimizing mean and p95 timing error relative to that reference, with half the weight pooled and half equally divided between sources. Report any remaining shortfall in `selection.json`.
4. Freeze the three ONNX hashes and selected decoder values in `profile.json` and pin its digest in the worker. [Evaluate](evaluate.py) both shipped profiles using the same PCM, spectrum, shared VAD and fixed proposals. Each runs its own production scoring, refinement and repair.

Of the 36 candidates, 19 passed all three validation thresholds. The selected decoder uses cost 10, bias +0.08, a 160 ms split threshold and a 9 s repair limit. The recorded fit used 19,517 eligible endpoints, 6,254,946 frames at 10 ms and 25,832 candidate gaps. Repeating the fit offline from the same training tensors without the research checkpoints or validation and test audio reproduced all three ONNX files and the fit report byte for byte.

## Reproduce

Run from the repository root on Linux with Python 3.12, CPU PyTorch and FFmpeg with libmp3lame. The recorded run used FFmpeg 7.1.6. Allow about 16 GB of working space in addition to installed packages. The download step accepts verified local copies in `build/commercial/raw/` and resumes interrupted range downloads. The AMI archive and recording source is the University of Edinburgh. A recording mirror is accepted only if its bytes match the pinned SHA-256. No other database or login is required.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r lab/commercial/requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m lab.commercial.fetch
python -m lab.commercial.data
python -m lab.commercial.features
python -m lab.commercial.train
python -m lab.commercial.calibrate
```

New candidates stay in `build/commercial/candidate/`. The process leaves both published profiles untouched. For an exact replay, verify the candidate against the released ONNX files and manifest before running the held-out comparison.

```sh
for name in edges.onnx pause.onnx gaps.onnx profile.json
do
    cmp "build/commercial/candidate/$name" "prod/models/commercial/$name" || exit 1
done
python -m lab.commercial.evaluate
cmp build/commercial/heldout.csv lab/commercial/results/heldout.csv
```

The evaluation command always loads the pinned worker profiles. Check any differences in library versions, codecs, floating-point kernels and hashes before accepting a new candidate. Use a new independent test panel for further tuning. Lower `--jobs` on feature extraction, calibration or evaluation to reduce memory use.

To check the published run without downloading audio, install only `prod/requirements.txt` and run `python -m unittest lab.commercial.test_release`. The tests check the source allowlist, overlap failures, model and result fingerprints, selected validation row and paired test coverage.
