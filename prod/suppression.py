"""Optional, offline DeepFilterNet3 dialogue processing for the speech worker."""

import argparse
import hashlib
import math
import os
import platform
import subprocess
import tempfile
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

MODEL_RATE = 48_000
RELEASE = "https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-"
BINARIES = {
    "x86_64-unknown-linux-musl": "70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da",
    "aarch64-unknown-linux-gnu": "14e02a1c0028f3ca0bdf83b62b3336e56ba0556894ef295a95e8573f06557166",
    "aarch64-apple-darwin": "4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081",
    "x86_64-apple-darwin": "d3be84003acb7c23e738ad7f70a158ec779a8d233a82e7fa3e717d112eb5b50f",
    "x86_64-pc-windows-msvc.exe": "75e11fa16445f560cb6b021521ddb89e89270d13b83089705d98776f58fd7915",
}
DEFAULT_BINARY = (
    Path(__file__).resolve().parent / "bin" / ("deep-filter.exe" if os.name == "nt" else "deep-filter")
)


def _platform():
    arch = platform.machine().lower()
    arch = {"arm64": "aarch64", "amd64": "x86_64"}.get(arch, arch)
    suffix = {
        "Darwin": "apple-darwin",
        "Linux": "unknown-linux-gnu" if arch == "aarch64" else "unknown-linux-musl",
        "Windows": "pc-windows-msvc.exe",
    }.get(platform.system())
    tag = f"{arch}-{suffix}"
    if tag not in BINARIES:
        raise RuntimeError(f"No pinned DeepFilterNet3 binary for {platform.system()} {arch}")
    return tag


@lru_cache(maxsize=4)
def _verify(path, tag, fingerprint):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != BINARIES[tag]:
            raise ValueError(f"DeepFilterNet3 checksum mismatch for {path}")
    return path


def _binary(value=None):
    path = Path(value or os.getenv("SPEECH_BOUNDARY_DEEP_FILTER") or DEFAULT_BINARY).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run suppression.py --install or provide --deep-filter.")
    stat = path.stat()
    return _verify(path, _platform(), (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


def install():
    """Explicit provisioning only. Inference never downloads a binary."""
    from urllib.request import urlopen

    if DEFAULT_BINARY.exists():
        return _binary(DEFAULT_BINARY)
    tag = _platform()
    DEFAULT_BINARY.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEFAULT_BINARY.parent) as folder:
        path = Path(folder) / DEFAULT_BINARY.name
        with urlopen(RELEASE + tag, timeout=120) as response, path.open("wb") as f:
            f.write(response.read(64 << 20))
        _binary(path)
        path.chmod(0o755)
        os.link(path, DEFAULT_BINARY)
    return _binary(DEFAULT_BINARY)


def _pcm(x):
    return np.clip(np.rint(x), -32768, 32767).astype("<i2")


def _resample(x, source, target):
    if source == target or not len(x):
        return x
    return _pcm(resample_poly(x.astype("f"), target, source, axis=0))


def _write(path, x, rate):
    # Never replace a source file or an existing derivative.
    with Path(path).open("xb") as dest, wave.open(dest, "wb") as w:
        w.setparams((1 if x.ndim == 1 else x.shape[1], 2, rate, 0, "NONE", "not compressed"))
        w.writeframes(x.astype("<i2", copy=False).tobytes())


def _render(x, rate, deep_filter):
    binary = _binary(deep_filter)
    samples = _resample(x, rate, MODEL_RATE)
    channels = 1 if x.ndim == 1 else x.shape[1]
    with tempfile.TemporaryDirectory(prefix="speech-") as d:
        path = Path(d) / "audio.wav"
        out = Path(d) / "out"
        # Flush lookahead. The executable compensates its own algorithmic delay.
        padding = [(0, MODEL_RATE // 5)] + [(0, 0)] * (x.ndim - 1)
        _write(path, np.pad(samples, padding), MODEL_RATE)
        subprocess.run([binary, "-D", "-o", out, path], check=True, stdout=subprocess.DEVNULL)
        with wave.open(str(out / path.name), "rb") as w:
            if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (channels, 2, MODEL_RATE):
                raise ValueError("Unexpected DeepFilterNet3 output format")
            wet = np.frombuffer(w.readframes(len(samples)), "<i2")
            if wet.size != samples.size:
                raise ValueError("Truncated DeepFilterNet3 output")
    return _resample(wet.reshape(samples.shape), MODEL_RATE, rate)[: len(x)]


def _validate(samples, rate):
    if not isinstance(rate, int) or not 8000 <= rate <= 192000:
        raise ValueError("Expected an integer sample rate from 8000 to 192000 Hz")
    if (
        not isinstance(samples, np.ndarray)
        or samples.dtype != np.int16
        or (samples.ndim != 1 and (samples.ndim != 2 or samples.shape[1] not in (1, 2)))
    ):
        raise ValueError("Expected int16 PCM shaped (frames,) or (frames, 1 or 2)")


def _decision(samples, rate, mode, strength, bypass_db, details=None):
    if mode not in ("auto", "on", "off") or not 0 <= strength <= 1 or not 0 <= bypass_db <= 100:
        raise ValueError("Expected off/auto/on, strength 0..1 and bypass_db 0..100")
    if mode == "off":
        return "off", None
    if not strength:
        return "zero_strength", None
    if not samples.any():
        return "silence", None
    if mode == "on":
        return "forced", None
    return _auto(samples, rate, bypass_db, details)


def suppress(samples, sample_rate=16000, *, mode="auto", strength=1.0, bypass_db=41.0, deep_filter=None):
    """Return (PCM, decision). Unchanged audio shares storage with the input."""
    _validate(samples, sample_rate)
    details = {}
    reason, span = _decision(samples, sample_rate, mode, strength, bypass_db, details)
    apply = reason in ("forced", "noise")
    result = samples
    if apply:
        wet = _render(samples, sample_rate, deep_filter)
        if wet.shape != samples.shape:
            raise ValueError("DeepFilterNet3 changed the sample clock")
        result = (
            wet if strength == 1 else _pcm(strength * wet.astype("f") + (1 - strength) * samples.astype("f"))
        )
    return result, {
        **details,
        "mode": mode,
        "applied": apply,
        "reason": reason,
        "model": "DeepFilterNet3" if apply else None,
        "strength": float(strength),
        "bypass_db": float(bypass_db),
        "range_db": span,
        "sample_rate": sample_rate,
        "channels": 1 if samples.ndim == 1 else samples.shape[1],
        "frames": len(samples),
    }


def _spectrum(frames):
    # Bins are ~50 Hz apart. Keep the speech band and avoid DC.
    return abs(np.fft.rfft(frames * np.hanning(frames.shape[-1]), axis=-1)[..., 2:161]) ** 2


def _intermittent(energy, peak, threshold):
    # Look for a quieter source that persists through dips in foreground speech.
    # Each row contains contiguous frames. Never join disjoint samples into a window.
    windows = np.lib.stride_tricks.sliding_window_view(energy, 20, axis=-1)
    quiet = peak * 10 ** (-(threshold - 8) / 10)
    loud = peak * 10 ** (-15 / 10)
    hits = ((windows < quiet).sum(-1) <= 2) & ((windows > loud).sum(-1) <= 2)
    starts = np.flatnonzero(hits)
    # Require time coverage as well as separation. One short burst is insufficient.
    return len(starts) >= max(40, 0.08 * hits.size) and starts[-1] - starts[0] >= 100


def _auto(samples, rate, threshold, details=None):
    size = round(rate / 50)
    count = len(samples) // size
    if count < 25:
        return "too_short", None
    ranges = []
    candidates = []
    for channel in samples.reshape(len(samples), -1).T:
        frames = channel[: count * size].reshape(count, size)
        sampled = frames if count <= 2000 else frames[np.linspace(0, count - 1, 2000, dtype=int)]
        sampled = sampled.astype("f")
        good = (sampled**2).mean(1) > 4
        if good.sum() < 25:
            continue
        power = _spectrum(sampled[good])
        energy = power.sum(1)
        peak = np.percentile(energy, 95)
        floor = np.percentile(power, 10, axis=0).sum()
        ranges.append(10 * math.log10(max(peak, 1e-9) / max(floor, 1e-9)))
        if count >= 120 and threshold > 23 and peak > 1e-9:
            candidates.append((frames, good, energy, peak))
    if not ranges:
        return "insufficient_audio", None
    span = min(ranges)
    trigger = None
    if span < threshold:
        trigger = "persistent"
    else:
        for frames, good, energy, peak in candidates:
            if count <= 2000:
                # Restore silent frames to their original positions before scanning.
                local = np.zeros(count)
                local[good] = energy
            else:
                # Preserve the original global sample. Bound the extra work to 20 two-second blocks.
                starts = np.linspace(0, count - 100, 20, dtype=int)
                blocks = frames[starts[:, None] + np.arange(100)].astype("f")
                local = _spectrum(blocks).sum(-1)
                local[(blocks**2).mean(-1) <= 4] = 0
            if _intermittent(local, peak, threshold):
                trigger = "intermittent"
                break
    if details is not None:
        details["trigger"] = trigger
    return ("noise" if trigger else "clean"), round(span, 4)


def _bounds(start, stop, rate):
    if (
        not math.isfinite(start)
        or start < 0
        or (stop is not None and (not math.isfinite(stop) or stop <= start))
    ):
        raise ValueError("Expected 0 <= start < stop, in seconds")
    a = round(start * rate)
    b = None if stop is None else round(stop * rate)
    if b is not None and b <= a:
        raise ValueError("Requested interval is shorter than a sample")
    return a, b


def _load(source, sample_rate, stream, start, stop):
    if not isinstance(stream, int) or stream < 0:
        raise ValueError("Expected a nonnegative audio stream index")
    if isinstance(source, np.ndarray):
        if stream:
            raise ValueError("PCM input has one stream")
        _validate(source, sample_rate)
        a, b = _bounds(start, stop, sample_rate)
        return source[a:b], sample_rate
    path = str(Path(source).resolve())
    selector = f"a:{stream}"
    limits = ["-v", "error", "-protocol_whitelist", "file,pipe"]
    query = [
        "ffprobe",
        *limits,
        "-select_streams",
        selector,
        "-show_entries",
        "stream=sample_rate,channels",
        "-of",
        "csv=p=0",
        path,
    ]
    info = subprocess.check_output(query, text=True).strip().split(",")
    if len(info) != 2:
        raise ValueError(f"No audio stream {stream} in {path}")
    rate, channels = map(int, info)
    if channels not in (1, 2) or not 8000 <= rate <= 192000:
        raise ValueError("Use a mono or stereo dialogue track from 8 to 192 kHz")
    a, b = _bounds(start, stop, rate)
    trim = f"atrim=start_sample={a}" + (f":end_sample={b}" if b is not None else "")
    args = [
        "ffmpeg",
        "-nostdin",
        *limits,
        "-i",
        path,
        "-map",
        "0:" + selector,
        "-vn",
        "-af",
        trim,
        "-ac",
        str(channels),
        "-ar",
        str(rate),
        "-f",
        "s16le",
        "pipe:1",
    ]
    x = np.frombuffer(subprocess.check_output(args), "<i2")
    return (x if channels == 1 else x.reshape(-1, channels)), rate


def enhance(
    source,
    *,
    mode="auto",
    strength=1.0,
    bypass_db=41.0,
    deep_filter=None,
    sample_rate=16000,
    stream=0,
    start=0.0,
    stop=None,
    output_wav=None,
):
    """Process a file or decoded PCM without running speech detection. Return (audio, report)."""
    if output_wav is not None:
        out = Path(output_wav)
        if out.suffix.lower() != ".wav":
            raise ValueError("Use a .wav file for output")
        if out.exists():
            raise FileExistsError(out)
    x, rate = _load(source, sample_rate, stream, start, stop)
    if not len(x) and (start or stop is not None):
        raise ValueError("No audio within requested bounds")
    audio, meta = suppress(
        x, rate, mode=mode, strength=strength, bypass_db=bypass_db, deep_filter=deep_filter
    )
    meta.update(stream=stream, start_sample=round(start * rate), stop_sample=round(start * rate) + len(x))
    if output_wav is not None:
        _write(out, audio, rate)
        meta["output_wav"] = str(out)
    return audio, meta


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--install", action="store_true", required=True, help="Download and check the pinned optional binary"
    )
    cli.parse_args()
    print(install())
