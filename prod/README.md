# Speech boundary worker

Detect speech in local audio on CPU. The detector uses a shared voice activity detector and three ONNX graphs from one selected profile. The optional [noise suppressor](#optional-background-noise-suppression) runs separately. It needs no PyTorch, training data or network connection.

## Model profiles

| Option | Model ID | Data used for fitting and calibration |
|---|---|---|
| [`--profile commercial`](models/commercial/) | `local-libri-ami-v1` | LibriSpeech, LibriSpeech Alignments and AMI. All three sources are CC BY 4.0. Keep the [credits and changes](models/commercial/README.md). |
| [`--profile research`](models/research/) | `local-libri-arctic-ami-v1` | Original checkpoints, including L2-ARCTIC. Noncommercial research and evaluation only. |

Both profiles use the same [Silero VAD 6.3](models/shared/) front end. Include its [MIT license](SILERO_LICENSE.txt). The commercial profile retrains every local repair model and selects its decoder settings independently. The original training data for the frozen third-party detector is outside this review.

**Pass `profile="commercial"` explicitly in production.** Existing Python callers that omit `profile` select `research` for compatibility. The CLI requires a profile for detection. A missing file, wrong checksum or unknown profile fails the call. The worker never substitutes the other profile.

## Commercial deployment

From the repository root with Python 3.12, install the runtime packages and build a package that excludes research weights.

```sh
python -m pip install -r prod/requirements.txt
python tools/package_worker.py --profile commercial
python -m zipfile -e build/speech-boundary-commercial.zip build/worker
python build/worker/speech_boundary.py input.mp3 --profile commercial > segments.json
```

Extract the ZIP into a clean directory on your worker. Install its `requirements.txt` and add that directory to the Python path. Paths to media require FFmpeg on `PATH`. Cleanup, stream selection, range selection and WAV export also use ffprobe for media files. In-memory PCM skips FFmpeg. The archive contains both Python modules, dependencies list, README, notices, `models/shared/` and `models/commercial/`. Keep the model directories beside `speech_boundary.py`. For an existing full checkout you can run `python prod/speech_boundary.py input.wav --profile commercial` directly.

```python
from speech_boundary import detect

def handle_job(path, has_rumble=False):
    return detect(path, profile="commercial", reduce_rumble=has_rumble)
```

For predecoded audio, supply mono, 16 kHz, signed 16-bit PCM. The caller must supply the correct sample rate since an array carries no rate metadata.

```python
import numpy as np
from speech_boundary import detect

result = detect(np.frombuffer(pcm_bytes, dtype="<i2"), profile="commercial")
for segment in result["segments"]:
    start = segment["start_sample"]
    stop = segment["stop_sample"]
```

## Optional background noise suppression

Use `off` to keep the detector's previous behavior, `auto` to skip likely clean audio, or `on` to force [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet/releases/tag/v0.5.6) on non-silent material. The detector defaults to `off`. The standalone cleanup functions default to `auto`. There is one decision for the entire selected time range. Choose a new range when the recording environment changes.

### Provision the optional effect

```sh
# From a checkout
python prod/suppression.py --install

# Or, inside an extracted deployment directory
python suppression.py --install
```

Run **one** installer in the directory from which the worker will execute. It downloads a pinned upstream executable to `bin/` and verifies SHA-256. The executable includes the model. Both worker ZIPs include `suppression.py` and exclude the executable. For offline deployment, provision the target in advance or point `--deep-filter PATH`, `deep_filter=` or `SPEECH_BOUNDARY_DEEP_FILTER` to an identical verified binary. Inference makes no network calls. Off, zero strength and bypass paths work without the binary. A requested render with a missing or mismatched binary raises an error.

The pinned targets are x86-64 Linux, arm64 Linux, Intel and Apple silicon macOS, and x86-64 Windows. Runtime verification for this study used x86-64 Linux. Review [upstream model terms](https://github.com/Rikorose/DeepFilterNet#license) and dependency notices before redistributing any binary. Source builds with different digests are rejected. Cleanup is separate from the detector's profile choice.

### CLI

From the repository root with FFmpeg and ffprobe installed, run a plain detection or write a cleaned listening copy. These two calls use the same source.

```sh
python prod/speech_boundary.py input.mov --profile commercial > original.json
python prod/speech_boundary.py input.mov --profile commercial \
    --suppression auto --strength 0.75 --detect-on original \
    --output-wav dialogue.wav > decisions.json
```

To base the cuts on enhanced audio, select `--detect-on processed`. This example forces full cleanup on the second audio stream between 8 and 23 seconds and returns proposed edits on the source timeline.

```sh
python prod/speech_boundary.py input.mov --profile commercial \
    --stream 1 --start 8 --stop 23 --suppression on --strength 1 \
    --detect-on processed --output-wav excerpt.wav > excerpt.json
```

For audio alone, replace the profile with `--audio-only`. This returns the cleanup decision as JSON and skips detector loading. All CLI modes default to suppression off.

```sh
python prod/speech_boundary.py input.mov --audio-only --suppression auto \
    --strength 0.75 --output-wav preview.wav > cleanup.json
```

| Python argument | CLI equivalent | Behavior |
|---|---|---|
| `suppression` | `--suppression off/auto/on` | Opt into cleanup. Use `mode` in `enhance` and `suppress`. |
| `strength` | `--strength` | Linear wet fraction between 0 and 1. At 0 the worker skips the model. At 0.75 it returns 75% enhanced audio and 25% aligned original. Default 1. |
| `bypass_db` | `--bypass-db` | Auto only. Default 41 dB. Higher values enable more cleanup. The setting controls the whole-clip threshold and the lower energy limit of the intermittent check. |
| `detect_on` | `--detect-on original/processed` | Default `processed`. A bypass always analyzes the original. Choose `original` to audition the effect without moving the suggested cuts. |
| `output_wav` | `--output-wav` | Optional path to a **new** WAV in an existing directory. Exports the selected range, including pauses. Nothing is written by default. Existing files are refused. |
| `stream` | `--stream` | Zero-based index among audio streams, default 0. |
| `start`, `stop` | `--start`, `--stop` | Seconds from decoded sample zero, inclusive start and exclusive stop. Default is the whole track. Rounding is to the nearest sample. |
| `sample_rate` | Automatic for files | Supply the actual rate for predecoded PCM. Mono int16 defaults to 16 kHz. |

### Python

```python
from prod.speech_boundary import detect
from prod.suppression import enhance, suppress

# A JSON-compatible result and, optionally, a separate output WAV.
report = detect("input.mov", profile="commercial", suppression="auto",
                strength=0.75, detect_on="original", output_wav="preview.wav")
print(report["suppression"]["reason"], report["segments"])

# In-memory cleanup only. No speech-boundary models are loaded.
pcm, decision = enhance("input.mov", mode="auto", start=8, stop=23)
# A decoded array can be processed directly. Use the original sample rate.
dry, info = enhance("input.mov", mode="off")
wet, decision = suppress(dry, info["sample_rate"], mode="on", strength=0.6)
```

Inside an extracted ZIP, import `speech_boundary` and `suppression` without the `prod.` prefix. `enhance` also accepts a NumPy array with `sample_rate=`. Use signed int16 PCM shaped `(frames,)` or `(frames, channels)`. The enhanced path accepts mono and stereo from 8 to 192 kHz. Files decode once to native-rate PCM16 for rendering. The detector may separately decode the original to preserve its existing FFmpeg sample clock. A bypass preserves decoded samples exactly, while exported WAVs always use PCM16. The worker leaves the source file untouched. For bypassed arrays the returned samples can share memory with the input.

### Timing and decisions

- `segments` use **16 kHz, source-relative** indices. The `suppression` block reports **native-rate** `start_sample`, `stop_sample`, `frames`, `sample_rate` and `channels` for the rendered interval. Subtract its start time before using a source-relative cut in an excerpt. Running on a subrange changes the detector's available context.
- The block also gives the requested `mode`, `strength`, `applied`, `reason`, `range_db`, `bypass_db`, `model` and actual `detected_on`. The original call with all defaults preserves the old JSON schema. `off`, `zero_strength`, `silence`, `too_short`, `insufficient_audio` and `clean` leave the inputs dry. `forced` and `noise` invoke the model.
- In auto mode, `trigger` reports `persistent` when the whole-clip spectral contrast (`range_db`) falls below `bypass_db`. If the first check passes the audio through, `intermittent` can still activate cleanup. A measured clean bypass has `trigger: null`. The field is absent if the worker skips measurement. Use `applied` for the overall decision.
- The first check compares loud frames against the persistent background in each channel. It uses up to 2,000 evenly spaced 20 ms frames and requires 25 usable frames on at least one channel.
- The second check looks for repeated quieter sound in 400 ms windows. It needs at least 2.4 seconds of audio. For tracks longer than 40 seconds it samples 20 contiguous two-second blocks across the track. It never treats time gaps between blocks as continuous audio. Either channel can turn on cleanup for the whole range.
- Short noises or voices that overlap throughout a phrase can still get through. A sustained quiet passage can also trigger the effect. Use `on` for a known noisy interval and `off` for a clean take you want to preserve.
- Each processed range uses one local render at 48 kHz, with delay compensation and 200 ms of end padding. The worker restores the original rate and frame count before blending. `reduce_rumble` remains a separate analysis-only option. Use dialogue tracks, as suppression can change ambience and music. Processing uses memory and temporary disk proportional to the selected duration.

On held-out real recordings, auto bypassed 96/115 clean audiobook clips and processed 163/223 field clips with low predicted background quality. It missed 10/24 noisy typing clips. For short bursts, select the affected range and try `on`.

[Bypass results and limitations](../lab/suppression/bypass/) · [Comparison of enhancement methods](../lab/suppression/)

## What the worker returns

- The JSON-compatible result includes `profile`, `model_id`, `seed`, `method`, `sample_rate` and `segments`. Each interval includes the start sample and excludes the stop sample. `start_time` and `stop_time` are seconds from decoded sample zero. Apply the original stream offset when placing edits on the video timeline.
- Silence returns an empty list. Invalid PCM raises `ValueError`. FFmpeg decode failures raise `subprocess.CalledProcessError`. Keep these errors distinct from silence.
- `reduce_rumble=True` or `--reduce-rumble` applies a zero-phase 100 Hz high-pass to the analysis copy and adds `analysis_highpass_hz`. Try it for low traffic or HVAC noise. Any speaker can trigger detection. Keep the original recording for playback and export.

## How it runs

The first call loads the shared ONNX session and just the requested profile relative to the module. Later calls reuse sessions and reset recurrent state for every recording and direction. Each profile ships its own `profile.json` with a model ID, decoder settings and graph hashes. The Python module pins the manifest hashes and the shared model hash.

| Graph | Role |
|---|---|
| `shared/vad.onnx` | Estimate speech probability forward and backward. |
| `edges.onnx` | Move proposed starts and stops using local audio features. |
| `pause.onnx` | Score speech, filled pauses, starts and stops on a 10 ms grid. |
| `gaps.onnx` | Estimate whether adjacent proposals should stay separate. |

A Viterbi decoder combines these scores. Local repair compares its spans with the refined detector proposals and applies the profile's pause and duration thresholds. Supply a full track per call because the detector uses future context and track-wide levels. It holds decoded PCM in memory and uses up to three active CPU threads per call.

## Verification and maintenance

From a checkout with both profiles installed, run the following commands.

```sh
make test-worker
python lab/offline.py tools/test_worker.py --compare --rounds 9
```

The first command verifies the published training records and exercises both standalone packages, commercial CLI and PCM input, simultaneous requests, missing files and checksum failures. The second needs the [research environment](../README.md#run-the-detector) and compares the original research worker against the lab with both rumble modes. It permits one sample of rounding per boundary and requires the same number of intervals.

For the new weights see [commercial training and held-out results](../lab/commercial/). To reproduce only the research graphs and the shared VAD, install the lab dependencies, Silero VAD 6.3 and `onnx==1.20.0` and run `python tools/export_worker.py`. Rebuilds should reproduce the pinned digests. Review any difference before updating a pin.
