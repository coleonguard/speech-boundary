# Speech boundaries in an offline video editor

This lab compares four data sources for a small timing network. It includes all 45 fits, the original checkpoint, per-recording predictions, the frozen protocol and a read-only command that returns speech intervals. It contains no source audio, transcripts or pretrained Silero weights. Treat the lab and its checkpoint collection as noncommercial research material. Obtain suitable rights or retrain with cleared sources before product use.

## Decision

LibriSpeech with L2-ARCTIC (LR) won on validation. Across 12 unseen read-English speakers and both signal conditions, 45.0% of segments had both endpoints within 33.33 ms. L2-ARCTIC alone reached 44.0%. The paired 95% interval for that difference spans −0.8 to +3.0 percentage points. The larger improvement over the TIMIT sample alone was 29.4 points, with a paired 95% interval from +23.7 to +36.1 points.

Use LR as a baseline for reversible previews. Even perfect edge placement within the current ±250 ms window can reach at most 84.8% on these candidates. The next experiment should add missing speech, split merged segments and merge fragments before refining endpoints. Reserve fresh creators and sessions for that test. Repeated recordings of one prompt and transformed versions of a source belong together.

## Start with the data

- Read `plan.md` for the protocol fixed before training. The experiment uses one validation set to pick a training recipe. The scores of all other recipes on test are descriptive. Reusing any of these test sets to change the system makes them development sets next time.
- `results/ablation.csv` has all 15 subsets and two frozen controls. Percentages are the unweighted mean of group scores. A group is a speaker, a meeting or a Korean environment. Each score counts references for which both ends land within one frame at 30 fps. R averages both conditions. A single missed segment contributes zero. Means use three independent fits without combining their outputs.
- `results/selection.json` contains the validation-only winner, every checkpoint digest and the hash of the validation scores. `results/validation_stability.csv` repeats the ranking with one validation speaker or one seed removed. These sensitivity checks do not change the choice. The exported `weights/edge-0.npz` is an exact copy of seed 1701 of the selected subset.
- `results/sources.csv`, `items.csv`, `tracks.csv`, `disjoint.csv`, `origins.json` and `freeze.json` document the sample, its source hashes, role assignments and exclusion checks. Track times include inserted gaps. One row per source recording appears in items. Each signal version has its own row in tracks. `eligible.csv` shows how many training references match a proposal. Model inputs are calculated without using reference timings.
- `results/mean_test.csv` and `mean_val.csv` average seed metrics. In particular, means of medians and percentiles are over per-seed pooled endpoints. Only matched predictions enter endpoint errors. `macro` weights groups equally. `both_30fps_pct` pools segments. A hit on one endpoint alone does not qualify. `edge_f1_33` measures separate endpoint detection and is a different metric.
- `results/test/scores.csv` and `results/val/scores.csv` give the unaveraged runs. Read the row with the selected code and seed 1701 for a single exported model. `by_track.csv` includes hit counts, matches, candidate cuts and risk flags. `by_prompt.csv` groups repeated read material. `pred.jsonl.gz` stores arrays of recipe, seed, corpus, signal, group ID and predicted [start,stop) sample pairs. `references.jsonl.gz` includes continuous speech spans and the merged intervals used for scoring.
- `results/speakers.csv` and `speaker_intervals.csv` use all held-out R speakers. `prompt_sensitivity.csv` repeats the bootstrap over prompt IDs and over both axes. Percentile ranges are conditional on fitted models and this population. They do not estimate uncertainty over new devices or newly sampled training corpora.
- `results/paired_additions.csv` compares each nonempty recipe with the recipe after one source is added. `source_effects.csv` summarizes seven paired additions for each data source. This changes each component’s share of a fixed budget. It does not measure the effect of extra compute.
- `results/upper.csv` gives a relaxed ceiling for this proposal architecture. A candidate can move either edge by at most 250 ms, so both unrefined errors must be at most 250 ms plus a frame. Ordered one-to-one matching counts the most pairs satisfying that necessary condition. The bound ignores the minimum segment duration, midpoint clipping and IoU constraints. It can overstate what training alone can achieve.
- `results/movement_bounds.csv` checks the ceiling with a second algorithm, maximum bipartite matching, across five movement limits. All 79 tracks agreed at 250 ms. The wider windows and the paired comparisons with LR components and all sources in `results/secondary_intervals.csv` are exploratory.
- `results/ami_check.csv` compares the fixed BUT speech union with word spans from the original AMI XML. All 8 test and 3 validation meetings matched exactly. Of the 12 training meetings, ES2006a alone differed. Its channel D XML contains a word from 0 to 27.712 seconds, increasing the union by 10.962 seconds. The original BUT labels were retained throughout.
- `results/speed_3600.csv` times the exported model on an hour assembled from the first four training meetings at 24 kbps. Three warm CPU trials took 20.36, 28.54 and 29.60 seconds. This includes decoding and gap analysis. Setup, hashing, JSON output and transfer time are excluded.

## Verify all saved predictions without downloading a corpus

Run from the extracted folder. The verification needs only Python and NumPy.

```sh
python3 verify.py
```

This rechecks the included checkpoint digests and validation ranking. It also rescores every saved track and independently integrates the labeled speech removed by each proposed gap. Corpus reconstruction is required to independently check waveform hashes. The locks make accidental changes detectable within the bundle. They are not externally timestamped.

## Run the local prototype

The test environment used Linux, Python 3.12, FFmpeg 7.1 with libmp3lame and CPU PyTorch. The launcher uses libseccomp to disable networking for each inference or training job on Linux. Install the dependencies separately. The detector uses the local PyTorch model in silero-vad. It creates no ONNX session.

```sh
python3 -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements.txt
python3 offline.py detect.py input.mp3 -o speech.json
```

Use the default median decoder. The two optional alternative decision modes are exploratory and were not selected in this experiment. Output times are seconds from decoded audio sample zero. Use the sample indices on the 16 kHz decoded clock for precise work. Carry the original audio stream presentation offset into the source timeline when placing clips. An arbitrary MP3 with unknown encoder delay can be shifted. For an editor, retain a timing map at import.

The command never modifies media. Each proposed interior gap leaves 160 ms after speech and 120 ms before the next segment. The cut simulation scores every gap of at least 600 ms before any review veto. A flag means more than 40 ms of the underlying labeled speech falls inside the deleted interval. This is an acoustic proxy. No listener study was conducted and the optional veto flag is not an approval to cut. Keep previews reversible.

## Reproduce the experiment from source audio

Use a fresh working directory for corpora. The acquisition commands access third-party servers and can transfer over 17 GB. Check the source terms in `SOURCES.md` first. The lab uses the NLTK sample only, with no requirement for the full licensed TIMIT release. The noncommercial L2-ARCTIC v5.0 archives came from a public mirror. If you obtain them directly from the researchers, retain the same v5 folder structure and verify that the extracted items and text hashes match. The downloads are separate from the offline compute.

```sh
export V4="$PWD/dataset"
export DATA_DIR="$PWD/input"
export RESULTS="$PWD/reproduced"
export EDGE_WEIGHTS="$PWD/reproduced_weights"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 sources.py
python3 download.py other 2
python3 download.py ami 2
python3 download.py arctic 2
python3 libri_download.py dev-clean
python3 libri_download.py test-other
python3 libri_download.py train-clean-100
python3 offline.py data4.py TRASKL
JOBS=3 bash experiments.sh
python3 offline.py additions.py
python3 offline.py limits.py
python3 offline.py ami_check.py
python3 offline.py speed.py 3600 3
```

The alternative `python3 libri_parallel.py` uses ranged downloads from the OpenSLR mirrors for the same train-clean-100 file. It retains the archive parts until deleted and checks the complete archive against the published MD5. During the recorded run, feature extraction overlapped the download. The training-reader waveforms were rechecked against the completed archive, content hashes filled in, and the full manifest audited before fitting. The sequential path above produces the same selection. `sources.py` uses the old test-clean archive solely for global chapter metadata. `prior_ids.json` records the pilot exclusions.

Rerun failed downloads if needed. Compare the counts, speaker IDs and checksums with the bundled files before interpreting a replication. Encoder and tensor-library versions can change numeric results. Use a fresh directory for each distinct input or protocol. Repeating the run checks reproducibility and does not constitute fresh test evidence.

## Method

The first stage runs frozen Silero in both directions. A fixed rule converts scores to candidate intervals. The network sees 141 frames on a 5 ms grid with oriented audio features, speech probabilities, a direction indicator and a proposal coordinate. It predicts a distribution over 101 inward offsets from −250 through +250 ms. The default timestamp uses an interpolated median. The refiner neither inserts nor deletes candidates.

Only training references matched one-to-one at intersection over union of at least 0.5 supervise a fit. A single network sees 300 AdamW updates of 128 endpoints. Sample a source and signal with exact balance across the full run, a group uniformly among groups with a match, and a matched segment uniformly in that group. The two ends are paired. A soft target with 8 ms scale, cross-entropy and a cumulative-probability penalty train the direction-specific outputs. The proposal coordinate is jittered and log-spectrum gain is perturbed during training. The three fixed seeds pair initialization across recipes. The earlier checkpoint used different augmentation and update counts, so the new fixed-budget T recipe is the primary control.

All training conditions are 24 kbps MP3, with or without deterministic filtered noise at +10 dB relative to whole-track RMS. The original K recordings stay native. Other transfer sets use the MP3 condition only. Short utterances are joined with 500 ms of digital silence before processing. The phone-derived references omit silent labels and use the perceived phone for annotated pronunciation changes. Reference gaps shorter than 180 ms are merged. Every metric in the comparison uses the same candidates per signal, decoding rule, overlap matching and sample clock. Endpoint errors are in milliseconds. Positive start bias means late. Positive stop bias means late.
