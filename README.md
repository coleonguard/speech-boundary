# Speech Boundary

Find where speech starts and stops in a recording. The offline Python worker returns sample indices and seconds for an editor to preview. It accepts local files through FFmpeg or decoded PCM and leaves the original media untouched.

[Choose a model](#choose-a-model) · [Python worker](prod/) · [Compare profiles](#compare-profiles) · [Noise suppression](#background-noise-suppression) · [See the edits](#see-the-edits) · [Make a video](#make-a-video) · [Research benchmark](#benchmark) · [Training data](#training-and-test-data) · [Study PDF](docs/Speech_Repair_Study.pdf)

## Choose a model

**For a commercial worker, set `--profile commercial` or `profile="commercial"` on each call.** The profiles have separate boundary, pause and gap models and separate decoder settings.

| Option | Python | Model and training data | Use |
|---|---|---|---|
| [Commercial](prod/models/commercial/) | `profile="commercial"` | [`local-libri-ami-v1`](prod/models/commercial/profile.json) · LibriSpeech recordings, LibriSpeech Alignments and AMI recordings and word timestamps | All three sources are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep the [credits and changes](prod/models/commercial/README.md). |
| [Research](prod/models/research/) | `profile="research"` | [`local-libri-arctic-ami-v1`](prod/models/research/profile.json) · original weights including L2-ARCTIC | Noncommercial research and evaluation. Existing Python calls without a profile keep this behavior. |

Both profiles share the frozen [Silero VAD](prod/models/shared/) with its [MIT notice](prod/SILERO_LICENSE.txt). We retrained all three local models from scratch and selected the commercial decoder on separate validation recordings. The training-data review covers those local models. Silero supplies its own pretrained detector.

From the repository root, run the following with Python 3.12 and FFmpeg.

```sh
python -m pip install -r prod/requirements.txt
python prod/speech_boundary.py input.mp3 --profile commercial > speech.json
python tools/package_worker.py --profile commercial
```

The last command creates `build/speech-boundary-commercial.zip` with only the chosen model family, shared VAD, source, requirements and notices. See the [deployment instructions](prod/README.md). If a model file is missing or fails verification, the worker raises an error.

```python
from prod.speech_boundary import detect

result = detect("input.mp3", profile="commercial")
print(result["model_id"], result["segments"])
```

## Compare profiles

Both workers ran at seed 1701 on the same 66 tracks, covering **4,813 underlying segments** from 25 audiobook readers and eight meetings. Each recording had two 24 kbps MP3 versions, one with added noise. The test panel was held out from fitting and selection and reuses recordings from the research study.

| Worker | Mean boundary error | P95 boundary error | Segment F1 | Duration F1 | Splits | Merges |
|---|---:|---:|---:|---:|---:|---:|
| Commercial | 150.2 ms | 865.2 ms | 50.93% | 91.22% | 1,458 | 654 |
| Research | 142.1 ms | 826.7 ms | 54.16% | 91.44% | 1,721 | 436 |

Timing is measured on matched speech segments. On the **7,101 segment trials both workers matched**, the commercial model averaged 126.5 ms versus 128.9 ms for research. The commercial worker found 175 fewer matches overall. It split fewer phrases and merged more neighboring phrases. Review proposed cuts before applying them, especially in meetings where both models had low segment precision.

The demo, figures and original three-seed benchmark below document the **research** profile. The [commercial training procedure](lab/commercial/) and [same-recording comparison](lab/commercial/results/heldout.csv) are separate.

## Background noise suppression

The [production worker](prod/#optional-background-noise-suppression) now supports optional DeepFilterNet3 cleanup with adjustable strength. Detection defaults to `off`. Select `auto` to bypass likely clean audio or `on` to force cleanup. Export a separate WAV, run detection only, or do both in one call.

```sh
python prod/suppression.py --install
python prod/speech_boundary.py input.mov --profile commercial --suppression auto \
    --strength 0.75 --detect-on original --output-wav cleaned.wav > segments.json
```

This example uses the original signal for detection. Select `--detect-on processed` to analyze cleaned audio. For audio alone, use `--audio-only` and omit both `--profile` and `--detect-on`. The separate `reduce_rumble` filter still changes only the analysis signal.

Auto checks for steady noise and for quieter sound that persists between louder phrases. On the [same held-out recordings](lab/suppression/bypass/#what-changed), the update processed **163 of 223** field excerpts estimated to be noisy by DNSMOS, up from 161. It left the same **96 of 115** clean audiobook excerpts and **821 of 824** clean VoiceBank references untouched. All 96 timing trials produced identical cuts before and after the update.

On a controlled timing panel of 24 readers, full-strength auto processing improved noisy segment F1 from **61.98% to 93.15%** and cut p95 boundary error from **772 to 204 ms**. Clean p95 was **56 ms off, 83 ms auto, 140 ms forced**.

[Bypass chart](lab/suppression/bypass/results/bypass.png) · [Seven processing options](lab/suppression/) · [Literature and dataset licenses](lab/suppression/review.md) · [Reproduce the benchmark](lab/suppression/protocol.md)

## See the edits

[**Download the comparison video**](https://github.com/coleonguard/speech-boundary/raw/refs/heads/main/docs/examples/Speech_Boundary_Comparison.mp4) · 2 min 13 s · 1080p at 60 fps · 10 MB · [View the segment files](docs/examples/)

[![The fourth green band connects a phrase from 8.719 to 10.442 seconds on the input waveform to the same phrase in the shorter output. Orange hatching marks removed audio.](docs/images/Speech_Boundary_Comparison.png)](https://github.com/coleonguard/speech-boundary/raw/refs/heads/main/docs/examples/Speech_Boundary_Comparison.mp4)

Each original plays first, followed by its edit at the same speed. The upper waveform shows the input. Green bands link retained speech to the output below. During orange gaps, the lower clock pauses. On the second pass, the upper playhead jumps over those gaps. Each row has its own time scale.

| Recording | Input chapter | Edit chapter | Segments | Original | Edited |
|---|---:|---:|---:|---:|---:|
| [Phrases with long pauses](docs/examples/sample_audio.json) | 0:00 | 0:35 | 12 | 34.25 s | 11.67 s |
| [Speech over conversation](docs/examples/sample_audio2.json) | 0:48 | 1:16 | 7 | 26.80 s | 23.74 s |
| [Counting over chatter](docs/examples/sample_audio3.json) | 1:41 | 1:55 | 3 | 13.43 s | 11.87 s |

Local repair with seed 1701 kept **22 segments** and removed **27.20 seconds** in total. Listen to the overlapping voices in the last two examples. Any speaker can trigger detection. The recordings have no reference labels, so the duration changes measure how much audio was cut. See the [benchmark](#benchmark) for accuracy.

## Make a video

To try the [renderer](tools/visualize.py) without installing PyTorch, start in the repository root with Python 3.12 and FFmpeg with libx264 and AAC support. The demo reads the original playback sections of the included MP4 and the saved predictions. The source MP3s are unnecessary for this replay.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r tools/requirements.txt
python tools/visualize.py --example -o build/preview.png
python tools/visualize.py --example -o build/comparison.mp4
```

To process your own media, complete the [detector setup](#run-the-detector) in the same environment. Supply one or more files in playback order. Use new output paths for each run.

```sh
python tools/visualize.py first.mp3 second.wav -o build/review.mp4 --edits-dir build/edits
python tools/visualize.py first.mp3 --segments-dir build/edits -o build/first.png
```

- **MP4** includes every original recording, its edit, chapter markers and a duration summary. It defaults to 60 fps. Use `--fps 15` or `--fps 30` for faster rendering. Check the audio before sharing the video.
- **PNG** selects a still inside the longest retained segment of the first recording with detected speech. If all recordings are silent, it shows the first input.
- **`--edits-dir`** saves the detector JSON, edited stereo WAVs and a CSV mapping source intervals to output intervals. Boundaries round to the nearest 44.1 kHz sample. Short fades of up to 3 ms at cut edges reduce clicks without adding gaps or changing duration.
- **`--reduce-rumble`** is optional for new detections in both the video renderer and the detector CLI. It applies a 100 Hz high-pass filter forward and backward on the analysis copy. Try it for low traffic or HVAC rumble. The original audio supplies playback and exports. Other voices can still trigger speech detection.
- **`--segments-dir`** reads matching predictions such as `first.json` for `first.mp3` and skips inference. Pair each file with predictions from the same audio. For a fresh detection, use `--method` and `--seed` to override the defaults.

Run `make test-visualize` with FFmpeg and ffprobe installed to check the timeline, edits and rendered files. The renderer uses the bundled [DM Sans](lab/fonts/OFL.txt), [DM Mono](tools/fonts/dm-mono/OFL.txt) and [Space Grotesk](tools/fonts/space-grotesk/OFL.txt) fonts.

## Run the detector

This section reproduces the original research CLI. For the standalone ONNX worker and commercial models, use [Choose a model](#choose-a-model).

The tested setup uses Linux, Python 3.12, FFmpeg with MP3 support, a C compiler, Make and libseccomp. Run these commands from the repository root. Dependency installation requires internet access. Inference runs locally on CPU.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r lab/requirements.txt
make build
python lab/offline.py lab/detect_pause.py input.mp3 -o speech.json
```

Use a new output path for each run. The result below shows the first segment of a recorded test run.

```json
{
  "sample_rate": 16000,
  "method": "local",
  "seed": 1701,
  "segments": [
    {
      "start_sample": 3908,
      "stop_sample": 41769,
      "start_time": 0.24425,
      "stop_time": 2.6105625
    }
  ]
}
```

Times are in seconds from decoded sample zero. Each interval includes its start and excludes its stop. Use the integer sample indices for editing and apply the original stream's presentation offset when mapping back to a video timeline. The full track is decoded into memory, and the detector uses future as well as past audio. It does not transcribe speech.

## How local repair works

The settings in this example are the original [research defaults](prod/models/research/profile.json). The [commercial decoder](prod/models/commercial/profile.json) uses its own validation result.

A single pause threshold can give opposite results in nearly identical situations. In the first clip below, joining across a 190 ms gap fixes a false split. In the second clip, joining across a 200 ms reference pause loses an entire segment.

![Two waveform examples comparing the reference labels, original detector and local repair](docs/images/Pause_Examples.png)

1. **Propose segments.** Run Silero VAD forward and backward. EdgeNet adjusts each boundary using nearby audio. A second pass looks for internal pauses of at least 190 ms.
2. **Score the pauses.** A temporal convolutional network predicts speech, starts and stops. A boosted tree estimates whether each candidate gap separates speech. A Viterbi decoder combines that evidence, then EdgeNet refines the result.
3. **Resolve disagreements.** Group overlapping predictions. Where both passes make proposals, use the learned result for groups up to 5.5 seconds and the finer split for longer groups. Keep isolated proposals.

Use `--method control` to reproduce the original detector or `--method guard` to reopen long joins. The latter restores original pauses of at least 180 ms inside learned segments longer than 2.5 seconds, leaving at least 80 ms of speech on each side. The [method table](lab/README.md#methods-and-research) lists all ten options.

## Benchmark

The original research study compared 174 settings over two validation rounds and three training seeds. We froze both choices before scoring fresh test audio. The figures average per-run results across the same three seeds. The CLI defaults to a single run, seed 1701.

| Method | Mean error | P95 error | Splits | Merges | Segment recall | Segment precision |
|---|---:|---:|---:|---:|---:|---:|
| Original detector | 153.7 ms | 907.5 ms | 2,042 | 396 | 77.0% | 39.3% |
| Local repair | **141.6 ms** | 835.1 ms | **1,732** | 448 | **78.5%** | 40.2% |
| Reopen long joins | 144.9 ms | **783.1 ms** | 1,761 | 399 | 77.9% | **43.2%** |

**Timing and coverage answer different questions.** We matched segments one to one at an intersection over union of at least 0.50. Timing errors pool the absolute differences between matched starts and stops and their reference times. Unmatched references count as misses. At ±40 ms, local repair placed both ends in range for 46.3% of matched segments and 36.3% of all reference segments.

![Real speech waveforms showing the reference and predicted boundary, plus accuracy at six timing tolerances](docs/images/Local_Repair_Timing.png)

Local repair had 15.2% fewer splits and 13.2% more merges than the original. A split means one reference overlaps multiple predictions. A merge means one prediction overlaps multiple references. Counts include any positive overlap and are rounded per-run averages.

![All ten methods on the pooled holdout, with mean error, P95, splits and merges](docs/images/Speech_Pause_Repair.png)

The paired 95% interval for the change in mean error was −23.95 to −1.86 ms. For P95 it was −279.70 to +22.75 ms, so the P95 improvement is uncertain. Reopening long joins had the lowest observed P95. That finding emerged after scoring and needs a new holdout before it can guide model selection.

## Training and test data

![Audio hours, file counts, segment counts and duration distributions across training, validation and test](docs/images/Speech_Dataset.png)

The held-out test covered **4,813 underlying speech segments** from 25 audiobook readers and eight meetings with 32 participants. Each track was encoded at 24 kbps with and without added noise, producing 9,626 trials. Both versions stayed in the same split. The original study's test clips appear only in the separate historical replay.

The reference times come from forced alignment, so they can differ from where a human editor would cut. The [split checks](lab/results/overlap.csv) cover known identities, recordings, books, projects and prompts. The [waveform checks](lab/results/pcm_check.json) cover exact audio duplicates. The upstream Silero training inventory is unknown.

## Reproduce the results

The saved predictions allow independent rescoring without the original recordings. From a fresh checkout, the first two commands below require only Python 3.12, NumPy, Make and the system checksum utility.

```sh
python3 -m pip install numpy==2.3.5
make check
make score
```

- `make check` verifies the research archive, matching tests, bootstrap implementation and validation choices.
- `make score` rescores the fresh holdout and the historical replay and compares both regenerated CSVs to the originals.
- `make test` also builds and checks the native decoder. Install the detector dependencies first.
- `python3 -m pip install -r docs/requirements.txt` followed by `make figures` rebuilds the four PNGs and PDF under `build/figures/`.

| Resource | Contents |
|---|---|
| [Commercial profile](lab/commercial/) and [training sources](prod/models/commercial/README.md) | Licensed inputs, split checks, calibration, exported models and paired results |
| [Research notes](lab/README.md) and [run guide](lab/RUN.md) | Methods, full training procedure, resampling and limitations |
| [First protocol](lab/plan.md) and [follow-up](lab/supplement.md) | Selection criteria and the two validation rounds |
| [Detector](lab/detect_pause.py), [decoders](lab/repair.py) and [repair rules](lab/guard.py) | Inference and boundary decisions |
| [Averages](lab/results/averages.csv), [per-run results](lab/results/runs.csv) and [intervals](lab/results/paired.csv) | Pooled timing, coverage, fixed-match checks and uncertainty |
| [Timing ranges](docs/data/tolerance.csv) and [dataset totals](docs/data/roles.csv) | Values behind the illustrations |

The next experiment should test whether a second pause check can prevent false merges without giving back the reduction in split errors. Reserve new speakers and manually mark the boundaries before comparing methods.

## Sources and use

The lab includes research checkpoints, predictions and derived measurements. Raw recordings and full transcripts are excluded. The waveform figures use binned amplitude envelopes from [LibriSpeech](https://www.openslr.org/12/) by Panayotov et al. and [AMI](https://groups.inf.ed.ac.uk/ami/) by Carletta et al., under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The plots show normalized excerpts from the MP3 condition.

[L2-ARCTIC](https://psi.engr.tamu.edu/l2-arctic-corpus/) is distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The original research checkpoints and lab results retain their research-only scope. For commercial integration, package only the [commercial profile](prod/models/commercial/) and [shared detector](prod/models/shared/) with their notices. See [source credits](lab/prior/SOURCES.md) and the [DM Sans license](lab/fonts/OFL.txt).
