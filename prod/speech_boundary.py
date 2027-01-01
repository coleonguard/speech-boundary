"""Local speech detection. Select commercial or research weights with detect(source, profile=...)."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft

RATE = 16000


MODELS = Path(__file__).resolve().parent / "models"
PROFILES = {
    "research": "8faddd2bf95525c463ee2c264d2dddbb91727c95883f650090bc50a209f798c3",
    "commercial": "d4cce0a0e401627551429db0c64df52347f03d0c117447f8e3a20ce9df8625c3",
}
VAD_SHA = "3b976c352c74cfc7bcf1755cddd3c69a0dc0604f215d9efcca7f4aec82c86b3e"


def _checked(path, expected):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return content


def _session(path, sha):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(_checked(path, sha), opts, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def _vad():
    return _session(MODELS / "shared/vad.onnx", VAD_SHA)


def _read_bundle(folder, profile, digest):
    cfg = json.loads(_checked(folder / "profile.json", digest))
    if cfg["profile"] != profile:
        raise ValueError("Model profile mismatch")
    sessions = {
        name: _session(folder / name, cfg["sha256"][name])
        for name in ("pause.onnx", "gaps.onnx", "edges.onnx")
    }
    return SimpleNamespace(
        id=cfg["id"],
        seed=cfg["seed"],
        decoder=cfg["decoder"],
        pause=sessions["pause.onnx"],
        gaps=sessions["gaps.onnx"],
        edges=sessions["edges.onnx"],
    )


@lru_cache(maxsize=2)
def _bundle(profile):
    if profile not in PROFILES:
        raise ValueError("Expected profile 'commercial' or 'research'")
    return _read_bundle(MODELS / profile, profile, PROFILES[profile])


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
        probs, h, c = _vad().run(None, {"input": bands.reshape(-1, 516), "h": h, "c": c})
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


def _refine(bundle, data, spans):
    if not len(spans):
        return []
    batches = (spans[i : i + 128] for i in range(0, len(spans), 128))
    pred = np.concatenate([bundle.edges.run(None, dict(data, spans=batch))[0] for batch in batches])
    mid = (spans[:-1, 1] + spans[1:, 0]) // 2
    pred[:, 0] = np.maximum(pred[:, 0], np.r_[0, mid])
    pred[:, 1] = np.minimum(pred[:, 1], np.r_[mid, data["length"]])
    short = pred[:, 1] - pred[:, 0] < 1280
    pred[short] = spans[short]
    return pred.tolist()


def _path(prob, onset, offset, cost, bias):
    """Binary Viterbi. Remember only forced switches for the backward pass."""
    steps = (2 * prob - 1 + bias, -(cost / 2) * (1 - 0.8 * onset), (cost / 2) * (1 - 0.8 * offset))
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


def _scores(bundle, data, tracks, fine):
    spec = data["spec"]
    grid = spec[1::2] if len(spec) % 2 == 0 else np.vstack((spec[1::2], spec[-1]))
    levels = np.percentile(grid[::3, :9], (8, 90), axis=0).astype("f")
    outputs = []
    for a in range(0, len(grid), 6000):
        start, stop = max(0, a - 160), a + 6160
        feed = {"spec": grid[start:stop], "tracks": tracks[:, start:stop], "levels": levels}
        outputs.append(bundle.pause.run(None, feed)[0][:, a - start : a - start + 6000])
    coarse, raw, on, off = np.concatenate(outputs, axis=1)
    state = np.zeros(len(grid), "f")
    if len(fine) > 1:
        q = np.percentile(spec[::10, :9], (8, 40, 90), axis=0)
        batches = (fine[i : i + 257] for i in range(0, len(fine) - 1, 256))
        gaps = np.concatenate(
            [bundle.gaps.run(None, dict(data, spans=batch, levels=q))[0] for batch in batches]
        )
    for i, (a, b) in enumerate(fine // 160):
        state[a:b] = 1
        if i:
            state[fine[i - 1, 1] // 160 : a] = 1 - gaps[i - 1]
    prob = 0.55 * coarse + 0.20 * raw + 0.15 * state + 0.10 * tracks.mean(0)
    return prob, on, off


def _learned(bundle, data, scores, cost, bias):
    return _refine(bundle, data, _runs(_path(*scores, cost, bias), int(data["length"]), 1280))


def _repair(basic, fine, learned, gap_ms, limit_ms):
    gaps = [(b, c) for (_, b), (c, _) in pairwise(fine) if c - b >= 16 * gap_ms]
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
        result.extend(net if net and (not rule or end - start <= 16 * limit_ms) else rule)
    return result


def _features(x):
    n = len(x)
    _vad()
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
    return data, tracks, basic, fine


def _segments(x, bundle):
    if len(x) < 960 or not x.any():
        return []
    return _decode(bundle, *_features(x))


def _decode(bundle, data, tracks, basic, fine):
    scores = _scores(bundle, data, tracks, fine)
    cfg = bundle.decoder
    learned = _learned(bundle, data, scores, cfg["cost"], cfg["bias"])
    return _repair(
        _refine(bundle, data, basic), _refine(bundle, data, fine), learned, cfg["gap_ms"], cfg["limit_ms"]
    )


def _audio_module():
    if __package__:
        from . import suppression as audio
    else:
        import suppression as audio
    return audio


def _original(source, stream, start, stop):
    if isinstance(source, np.ndarray):
        if source.ndim != 1 or source.dtype != np.int16:
            raise ValueError("Expected mono int16 PCM at 16000 Hz")
        return source[round(start * RATE) : None if stop is None else round(stop * RATE)]
    else:
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i"]
        cmd.append(str(Path(source).resolve()))
        cmd += ["-map", f"0:a:{stream}", "-vn", "-ac", "1", "-ar", "16000"]
        if start or stop is not None:
            trim = f"atrim=start_sample={round(start * RATE)}"
            if stop is not None:
                trim += f":end_sample={round(stop * RATE)}"
            cmd += ["-af", "aformat=sample_fmts=s16:sample_rates=16000:channel_layouts=mono," + trim]
        cmd += ["-f", "s16le", "pipe:1"]
        x = np.frombuffer(subprocess.check_output(cmd), "<i2")
    return x


def detect(
    source,
    *,
    profile="research",
    reduce_rumble=False,
    suppression="off",
    strength=1.0,
    bypass_db=41.0,
    detect_on="processed",
    output_wav=None,
    deep_filter=None,
    sample_rate=None,
    stream=0,
    start=0.0,
    stop=None,
):
    """Return half-open intervals on the source timeline. Cleanup and WAV output are opt-in."""
    if detect_on not in ("original", "processed"):
        raise ValueError("detect_on must be original or processed")
    if not 0 <= strength <= 1 or not 0 <= bypass_db <= 100:
        raise ValueError("Expected strength 0..1 and bypass_db 0..100")
    if sample_rate is not None and not isinstance(source, np.ndarray):
        raise ValueError("sample_rate is only for PCM input")
    bundle = _bundle(profile)
    _vad()
    result = {
        "sample_rate": RATE,
        "method": "local",
        "seed": bundle.seed,
        "profile": profile,
        "model_id": bundle.id,
    }
    if (
        suppression == "off"
        and output_wav is None
        and sample_rate is None
        and stream == 0
        and start == 0
        and stop is None
    ):
        x = _original(source, 0, 0, None)
    else:
        audio = _audio_module()
        rate = RATE if sample_rate is None else sample_rate
        processed, meta = audio.enhance(
            source,
            mode=suppression,
            strength=strength,
            bypass_db=bypass_db,
            deep_filter=deep_filter,
            output_wav=output_wav,
            sample_rate=rate,
            stream=stream,
            start=start,
            stop=stop,
        )
        use_wet = meta["applied"] and detect_on == "processed"
        meta["detected_on"] = "processed" if use_wet else "original"
        result["suppression"] = meta
        if not meta["applied"] and processed.ndim == 1 and meta["sample_rate"] == RATE:
            x = processed
        elif use_wet or isinstance(source, np.ndarray):
            chosen = processed if use_wet else source[meta["start_sample"] : meta["stop_sample"]]
            if chosen.ndim == 2:
                chosen = audio._pcm(chosen.mean(axis=1))
            x = audio._resample(chosen, meta["sample_rate"], RATE)
            if stop is not None:
                x = x[: round(stop * RATE) - round(start * RATE)]
        else:
            # Keep FFmpeg's original detector samples, including on a clean bypass.
            x = _original(source, stream, start, stop)
    if reduce_rumble:
        from scipy.signal import butter, sosfiltfilt

        if len(x) > 9:
            y = sosfiltfilt(butter(2, 100, btype="highpass", fs=RATE, output="sos"), x)
            x = np.rint(y).clip(-32768, 32767).astype("<i2")
        result["analysis_highpass_hz"] = 100
    origin = round(start * RATE)
    result["segments"] = []
    for lo, hi in _segments(x, bundle):
        a, b = lo + origin, hi + origin
        result["segments"].append(
            {"start_sample": a, "stop_sample": b, "start_time": a / RATE, "stop_time": b / RATE}
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    job = cli.add_mutually_exclusive_group(required=True)
    job.add_argument("--profile", choices=tuple(PROFILES))
    job.add_argument("--audio-only", action="store_true", help="Write audio without running detection")
    cli.add_argument("--reduce-rumble", action="store_true")
    cli.add_argument("--suppression", choices=("off", "auto", "on"), default="off")
    cli.add_argument("--strength", type=float, default=1.0, help="Wet fraction from 0 to 1")
    cli.add_argument("--bypass-db", type=float, default=41.0, help="Auto bypass contrast threshold, 0 to 100")
    cli.add_argument("--detect-on", choices=("original", "processed"))
    cli.add_argument("--output-wav", type=Path, help="Write the selected audio to a new PCM16 WAV")
    cli.add_argument("--deep-filter", type=Path, help="Path to the pinned DeepFilterNet3 executable")
    cli.add_argument("--stream", type=int, default=0, help="Zero-based audio stream index")
    cli.add_argument("--start", type=float, default=0.0, help="Inclusive source time in seconds")
    cli.add_argument("--stop", type=float, help="Exclusive source time in seconds")
    opts = vars(cli.parse_args())
    if opts.pop("audio_only"):
        if not opts["output_wav"] or opts["reduce_rumble"] or opts["detect_on"]:
            cli.error("--audio-only requires --output-wav and excludes --reduce-rumble and --detect-on")
        for key in ("profile", "detect_on", "reduce_rumble"):
            del opts[key]
        opts["mode"] = opts.pop("suppression")
        _, result = _audio_module().enhance(**opts)
    else:
        opts["detect_on"] = opts["detect_on"] or "processed"
        result = detect(**opts)
    print(json.dumps(result))
