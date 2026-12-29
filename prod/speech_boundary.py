"""Local speech detection. Noncommercial research weights. Call detect(path) or detect(mono_int16_16k)."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft

RATE = 16000


def _load(filename):
    path = Path(__file__).resolve().parent / "models" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Deploy models/ beside speech_boundary.py.")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


_VAD, _PAUSE, _GAPS, _EDGES = (
    _load(name) for name in ("vad.onnx", "pause.onnx", "gaps.onnx", "edges.onnx")
)


def _voice(x):
    h = c = np.zeros((1, 1, 128), np.float32)  # Reset on every recording and direction.
    window = np.hanning(257)[:-1].astype("f") / 32768
    out = []
    step = 512 * 512  # 512 frames, including 64 samples of context at each batch boundary
    for i in range(0, len(x), step):
        end = min(i + step, len(x))
        chunk = np.pad(x[max(0, i - 64) : end], (max(0, 64 - i), -end % 512))
        frames = sliding_window_view(chunk, 576)[::512]
        padded = np.pad(frames, ((0, 0), (0, 64)), mode="reflect")
        bands = abs(rfft(sliding_window_view(padded, 256, axis=1)[:, ::128] * window))
        probs, h, c = _VAD.run(None, {"input": bands.reshape(-1, 516), "h": h, "c": c})
        out.append(probs)
    return np.concatenate(out)


def _spectrum(x):
    # Match the training clock, including its 90 s spectral flux resets.
    w = np.hanning(320).astype("f") / 32768
    previous = None
    result = np.empty(((len(x) + 79) // 80, 10), "f")
    for a in range(0, len(x), RATE * 10):
        b = min(a + RATE * 10, len(x))
        z = np.pad(x[max(0, a - 160) : b + 160], (0 if a else 160, max(0, b + 160 - len(x))))
        frames = sliding_window_view(z, 320)[::80][: (b - a + 79) // 80]
        amp = abs(rfft(frames * w, 512))
        power = np.add.reduceat(amp**2, [0, 5, 11, 20, 38, 66, 114, 174], axis=1)
        total = power.sum(1)
        first = amp[:1] if a % (90 * RATE) == 0 else previous
        flux = np.sqrt((np.diff(amp, axis=0, prepend=first) ** 2).sum(1) / (1e-7 + total))
        previous = amp[-1:].copy()
        values = (10 * np.log10(power.clip(1e-9)), 10 * np.log10(1e-9 + total), flux.clip(0, 4))
        result[a // 80 : (b + 79) // 80] = np.column_stack(values).astype("e")
    return result


def _runs(mask, n, gap, minimum=1280):
    turns = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    spans = np.minimum(n, turns * 160).reshape(-1, 2)
    if not len(spans):
        return spans
    split = spans[1:, 0] - spans[:-1, 1] >= gap
    merged = np.column_stack((spans[np.r_[True, split], 0], spans[np.r_[split, True], 1]))
    return merged[merged[:, 1] - merged[:, 0] >= minimum]


def _refine(data, spans):
    if not len(spans):
        return []
    batches = (spans[i : i + 128] for i in range(0, len(spans), 128))
    pred = np.concatenate([_EDGES.run(None, dict(data, spans=batch))[0] for batch in batches])
    mid = (spans[:-1, 1] + spans[1:, 0]) // 2
    pred[:, 0] = np.maximum(pred[:, 0], np.r_[0, mid])
    pred[:, 1] = np.minimum(pred[:, 1], np.r_[mid, data["length"]])
    short = pred[:, 1] - pred[:, 0] < 1280
    pred[short] = spans[short]
    return pred.tolist()


def _path(prob, onset, offset):
    """Binary Viterbi. Remember only forced switches for the backward pass."""
    steps = (2 * prob - 1 - 0.08, -10 * (1 - 0.8 * onset), 10 * (1 - 0.8 * offset))
    delta, switches = 0.0, [0] * len(prob)
    for i, (margin, lo, hi) in enumerate(zip(*(v.tolist() for v in steps))):
        switches[i] = -1 if delta < lo else 1 if delta > hi else 0
        delta = min(hi, max(delta, lo)) + margin
    active = delta > 0
    for i in range(len(switches) - 1, -1, -1):
        saved, switches[i] = switches[i], active
        if saved:
            active = saved > 0
    return np.asarray(switches)


def _learned(data, tracks, fine):
    spec, n = data["spec"], int(data["length"])
    grid = spec[1::2] if len(spec) % 2 == 0 else np.vstack((spec[1::2], spec[-1]))
    levels = np.percentile(grid[::3, :9], (8, 90), axis=0).astype("f")
    outputs = []
    for a in range(0, len(grid), 6000):
        start, stop = max(0, a - 160), a + 6160
        feed = {"spec": grid[start:stop], "tracks": tracks[:, start:stop], "levels": levels}
        outputs.append(_PAUSE.run(None, feed)[0][:, a - start : a - start + 6000])
    coarse, raw, on, off = np.concatenate(outputs, axis=1)
    state = np.zeros(len(grid), "f")
    if len(fine) > 1:
        q = np.percentile(spec[::10, :9], (8, 40, 90), axis=0)
        batches = (fine[i : i + 257] for i in range(0, len(fine) - 1, 256))
        gaps = np.concatenate([_GAPS.run(None, dict(data, spans=batch, levels=q))[0] for batch in batches])
    for i, (a, b) in enumerate(fine // 160):
        state[a:b] = 1
        if i:
            state[fine[i - 1, 1] // 160 : a] = 1 - gaps[i - 1]
    prob = 0.55 * coarse + 0.20 * raw + 0.15 * state + 0.10 * tracks.mean(0)
    return _refine(data, _runs(_path(prob, on, off), n, 1280))


def _repair(basic, fine, learned):
    # Reopen supported 190 ms pauses. Prefer finer cuts on disagreements over 5.5 s.
    gaps = [(b, c) for (_, b), (c, _) in pairwise(fine) if c - b >= 3040]
    split, j = [], 0
    for a, b in basic:
        while j < len(gaps) and gaps[j][0] < b:
            u, v = gaps[j]
            if u - a >= 1280 and b - v >= 1280:
                split.append((a, u))
                a = v
            j += 1
        split.append((a, b))
    runs = sorted((a, b, k) for k, group in enumerate((split, learned)) for a, b in group)
    result, i = [], 0
    while i < len(runs):
        start, end, _ = runs[i]
        parts = ([], [])
        while i < len(runs) and runs[i][0] < end:
            a, b, k = runs[i]
            parts[k].append((a, b))
            end = max(end, b)
            i += 1
        rule, net = parts
        result.extend(net if net and (not rule or end - start <= 88000) else rule)
    return result


def _segments(x):
    n = len(x)
    if n < 960 or not x.any():
        return []
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(_voice, audio) for audio in (x, x[::-1])]
        spec = _spectrum(x)
        vad = np.stack([job.result() for job in jobs])
    data = {"spec": spec, "vad": vad, "length": np.array(n, np.int64)}
    t = np.arange(80, n + 80, 160)
    centers = np.arange(vad.shape[1]) * 512 + 256
    tracks = np.stack([np.interp(t, centers, vad[0]), np.interp(n - t, centers, vad[1])]).astype("f")
    p = tracks.mean(0)

    def propose(high, low, gap, minimum):
        last = np.maximum.accumulate(np.where((p >= high) | (p < low), np.arange(len(p)), 0))
        return _runs(p[last] >= high, n, gap, minimum)

    basic, fine = propose(0.45, 0.33, 2880, 1280), propose(0.58, 0.50, 800, 960)
    return _repair(_refine(data, basic), _refine(data, fine), _learned(data, tracks, fine))


def detect(source, *, reduce_rumble=False):
    """Return half-open intervals on the decoded audio clock. Pass a path or 16 kHz mono int16."""
    if isinstance(source, np.ndarray):
        if source.ndim != 1 or source.dtype != np.int16:
            raise ValueError("Expected mono int16 PCM at 16000 Hz")
        x = source
    else:
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i"]
        cmd.append(str(Path(source).resolve()))
        cmd += ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
        x = np.frombuffer(subprocess.check_output(cmd), "<i2")
    result = {"sample_rate": RATE, "method": "local", "seed": 1701}
    if reduce_rumble:
        from scipy.signal import butter, sosfiltfilt

        if len(x) > 9:
            y = sosfiltfilt(butter(2, 100, btype="highpass", fs=RATE, output="sos"), x)
            x = np.rint(y).clip(-32768, 32767).astype("<i2")
        result["analysis_highpass_hz"] = 100
    result["segments"] = [
        {"start_sample": a, "stop_sample": b, "start_time": a / RATE, "stop_time": b / RATE}
        for a, b in _segments(x)
    ]
    return result
