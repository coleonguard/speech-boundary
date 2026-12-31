# Speech boundary worker

Detect speech in local audio on CPU. The worker uses a single Python source file, a shared voice activity detector, and three ONNX files from one selected profile. It needs no PyTorch, training data or network connection.

## Model profiles

| Option | Model ID | Data used for fitting and calibration |
|---|---|---|
| [`--profile commercial`](models/commercial/) | `local-libri-ami-v1` | LibriSpeech, LibriSpeech Alignments and AMI. All three sources are CC BY 4.0. Keep the [credits and changes](models/commercial/README.md). |
| [`--profile research`](models/research/) | `local-libri-arctic-ami-v1` | Original checkpoints, including L2-ARCTIC. Noncommercial research and evaluation only. |

Both profiles use the same [Silero VAD 6.3](models/shared/) front end. Include its [MIT license](SILERO_LICENSE.txt). The commercial profile retrains every local repair model and selects its decoder settings independently. The original training data for the frozen third-party detector is outside this review.

**Pass `profile="commercial"` explicitly in production.** Existing Python callers that omit `profile` select `research` for compatibility. The CLI requires a profile. A missing file, wrong checksum or unknown profile fails the call. The worker never substitutes the other profile.

## Commercial deployment

From the repository root with Python 3.12, install the runtime packages and build a package that excludes research weights.

```sh
python -m pip install -r prod/requirements.txt
python tools/package_worker.py --profile commercial
python -m zipfile -e build/speech-boundary-commercial.zip build/worker
python build/worker/speech_boundary.py input.mp3 --profile commercial > segments.json
```

Extract the ZIP into a clean directory on your worker. Install its `requirements.txt` and add that directory to the Python path. Paths to media require FFmpeg on `PATH`. In-memory PCM skips FFmpeg. The archive contains the source, dependencies list, README, notices, `models/shared/` and `models/commercial/`. Keep the model directories beside `speech_boundary.py`. For an existing full checkout you can run `python prod/speech_boundary.py input.wav --profile commercial` directly.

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
