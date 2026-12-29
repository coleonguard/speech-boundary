# Running the speech repair study

Work in the extracted Pause_Repair_Lab directory. No source audio, transcripts, personal clips or third-party Silero weights are bundled. The command outputs timing only. It never edits a video.

## Check the saved study with Python and NumPy

The saved predictions make scoring independent of the audio downloads. The original environment used Python 3.12 and NumPy 2.3.5. Use the default Python interpreter settings so assertions stay enabled.

```sh
sha256sum -c CHECKSUMS.sha256
python3 test_metrics.py
python3 verify_choices.py
export REPORT="$PWD/rescored"
mkdir -p "$REPORT"
python3 report.py
python3 diagnose.py
python3 sensitivity.py
```

For a faster first pass use `python3 report.py --quick` to skip resampling. The full commands recreate the six analysis CSVs. `REPORT` redirects the new files. To redraw the bundled static PNG from the archived averages, install reportlab 4.4.10 and PyMuPDF 1.26.6 and run `python3 chart.py`. The DM Sans fonts and their license are included. The chart is specific to this study's methods and sample sizes.

- `results/averages.csv` and `runs.csv` contain every method. Use sample fresh and scope all_matches for the overall chart. Error, percentile and bias fields use milliseconds. Bias is the median signed prediction minus reference. Percentage fields use 0 to 100. Count fields are averages in the first file. The truth, hyp and covered fields are durations in 16 kHz samples.
- `paired.csv` reports the planned comparisons, and `guard_exploratory.csv` contains the follow-up for reopening long joins. Differences are candidate minus baseline. A negative timing change is an improvement. `omit_one.csv` measures changes after leaving out one complete group at a time.
- `diagnostics.csv` counts references associated with merges, references associated with either error, severe endpoint errors and transitions from the original results. A clean match is an IoU match without any split or merge. The same reference may participate in both kinds of error. The two columns for timing on common references here compare each candidate and the original within the same seed. In contrast, the shared scopes in the main CSV require matches across all seeds.
- `validation.csv`, `supplement.csv` and their corresponding decision records `selection.json` and `supplement.json` preserve every setting, constraints, and the two choices. The hashes document order and detect accidental changes. They are not signatures.
- The compressed reference records contain a source code, group, split, condition, signal length in samples and reference intervals. Prediction lines contain method or setting, seed, track ID and a list of start/stop pairs. Intervals are half-open in 16 kHz samples. Each added prediction file includes an intermediate row called support used to independently check local repair. The stage named test is the historical replay. The new test is fresh.
- `prior` is a historical snapshot from the earlier data ablation. Its README and plan refer to the prior package and its filenames. Use the instructions here to run this experiment.

## Run a research detector

The tested environment was Linux with FFmpeg 7.1, libmp3lame, gcc, libseccomp and the pinned packages. Install dependencies separately. The launcher disables outbound network access before loading recordings. Both the original and new detectors use CPU inference.

```sh
python3 -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements.txt
gcc -std=c99 -O3 -shared -fPIC path.c -o path.so
python3 offline.py test_repair.py
python3 offline.py detect_pause.py input.mp3 -o speech.json
python3 offline.py detect_pause.py input.mp3 --method guard -o reopened.json
python3 offline.py detect_pause.py input.mp3 --method control -o original.json
```

The default is local repair, seed 1701. The other seeds are 2903 and 4709. The benchmark averaged the three per-run metrics and did not ensemble timestamps. Use the method codes in README.md. Output keys include start_time and stop_time in seconds plus integer start_sample and stop_sample. They are relative to the first sample of decoded mono audio. Retain the original track's presentation offset when returning timestamps to a video timeline. The CLI decodes the whole recording and uses bidirectional context, so it has no streaming guarantee. Use a new output path each time.

A direct MP3 replay of N_3663_mp3 reproduced every one of 18 predicted intervals for local repair and 18 for reopening long joins, seed 1701. This is an integration check, separate from the timing evaluation.

## Reconstructing from audio

For verifying this release, the saved-prediction path is fastest. To rebuild and refit from the original corpora, first check the provider terms in prior/SOURCES.md and README.md. Expect substantially more than 17 GB of network transfer and allow space for extracted audio and feature caches. Third-party hosts, download limits, distribution formats and file permissions can change.

```sh
unset REPORT V4 DATA_DIR P5
python3 replicate.py ../pause_replica --acquire
```

Use a new directory. The helper copies the source, previous manifest and frozen LR checkpoints, then runs the stages sequentially. Use absolute V4, DATA_DIR and P5 paths with existing acquisition folders to reuse raw inputs. Omit --acquire for a fully populated cache. Run from a separate copy if the cache is valuable. Leave the original bundle intact. Slow or unavailable mirrors may require retrying the acquisition. Keep acquisition separate from inference.

This helper orchestrates the individual scripts. The reported run used several workers, overlapping cache preparation, range downloads for some archives and a separate validation pass. The helper has not been run as a second end-to-end download and refit. Re-encoding, inference libraries and hardware can affect reproducibility. It checks the original choices, binds the follow-up to the replication's newly produced decision hash and aborts on changed settings. The original experiment stays unchanged. Reproduction does not provide new held-out evidence. Any further tuning should reserve new recordings, speakers, sessions and related signal versions.
