# Speech boundary worker

[Download speech_boundary.py](https://raw.githubusercontent.com/coleonguard/speech-boundary/main/prod/speech_boundary.py) and put it on the worker's Python path. This one file includes the four ONNX models for local repair, seed 1701. It runs offline on CPU. There is no model download, compiler, PyTorch dependency or dependency on the rest of this repository.

**Use the current weights for noncommercial research only.** The training data includes L2-ARCTIC. For commercial use, obtain the necessary rights or retrain with cleared data. See the [data credits](../lab/prior/SOURCES.md) and [Silero MIT license](SILERO_LICENSE.txt).

## Integration

Install the [three runtime packages](requirements.txt) in a Python 3.12 environment. File input also requires FFmpeg on the worker's PATH.

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0 onnxruntime==1.23.2
```

Import once at process startup. Each call uses fresh audio state and reuses the loaded models.

```python
from speech_boundary import detect

def handle_job(path, has_rumble=False):
    return detect(path, reduce_rumble=has_rumble)
```

If the importer has already decoded the first audio stream, skip FFmpeg and pass **mono, 16 kHz, signed 16-bit PCM**. The caller supplies the correct sample rate. An array carries no rate metadata.

```python
import numpy as np

result = detect(np.frombuffer(pcm_bytes, dtype="<i2"))
for segment in result["segments"]:
    start = segment["start_sample"]
    stop = segment["stop_sample"]
```

- The result is a JSON-compatible dictionary with `sample_rate`, `method`, `seed` and `segments`. Each segment also has `start_time` and `stop_time` in seconds. Intervals include the start sample and exclude the stop sample. Silence returns an empty list.
- Timestamps start at decoded sample zero. Apply the stream's presentation offset when placing cuts on the video timeline. Keep the original media for playback and exports.
- Enable `reduce_rumble=True` for low-frequency HVAC or traffic noise. It applies a 100 Hz high-pass to the analysis copy and adds `analysis_highpass_hz` to the result. Leave it off for clean speech. Any speaker can trigger a detection.
- Pass worker-controlled local paths. Invalid PCM raises `ValueError`. A failed FFmpeg decode raises `subprocess.CalledProcessError`. Treat failures separately from silence.
- Pass a full recording per call. The detector uses future context and track-wide statistics. It holds the decoded track in memory, batches model inputs and runs the two audio directions alongside spectral analysis. Size job concurrency for up to three active CPU threads per call.

## Verification and maintenance

Run the following from the repository root. The first test uses the bundled demo and only needs the runtime packages and FFmpeg. The second adds the [lab setup](../README.md#run-the-detector) to compare both rumble modes with the original implementation. Append local file paths to measure your own recordings.

```sh
python tools/test_worker.py
python lab/offline.py tools/test_worker.py --compare --rounds 9
```

On the three original MP3s, all 22 default segments matched the lab sample for sample. With the filter on, all 21 matched as well. Nine alternating warm runs took a median 271 ms for the worker and 498 ms for the lab over 74.475 seconds of 16 kHz PCM on an AMD EPYC 9V74 CPU. This measures all three calls together, excluding startup and decoding. The re-encoded demo audio can differ from the source MP3s. The comparison permits one sample (0.0625 ms) of floating-point rounding per boundary and requires identical segment counts.

The final four lines are generated model data. Edit the readable Python above that block. To rebuild the data, install the lab dependencies, Silero VAD 6.3 and `onnx==1.20.0`, then run `python tools/export_worker.py` and repeat the comparison. The exporter rewrites only the four model assignments. It uses the pinned Silero network and the repository's edge, pause and gap checkpoints.
