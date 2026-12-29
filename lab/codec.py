"""Matched audio transforms from the previous benchmark."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal
from segments import RATE, decode


def pcm(z):
    return (np.rint(z).clip(-32768, 32767)).astype("<i2")


def encode(x, fmt):
    if fmt == "wav":
        return x.copy()
    dest = "narrow.wav" if fmt == "8k" else "test.mp3"
    codec = (
        ["-ar", "8000", "-c:a", "pcm_s16le"]
        if fmt == "8k"
        else [
            "-c:a",
            "libmp3lame",
            "-b:a",
            fmt if fmt in ("48k", "64k") else "24k",
            "-write_xing",
            str(int(fmt != "no_xing")),
        ]
    )
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / dest
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "s16le",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            *codec,
            str(path),
        ]
        subprocess.run(cmd, input=x.tobytes(), check=True)
        return decode(path)


def lag(x, y):
    # Positive lag means the proxy is later. Compare up to 30 seconds, +/- 250 ms.
    a = x[: 30 * RATE].astype(float)
    b = y[: 30 * RATE].astype(float)
    z = signal.correlate(b - b.mean(), a - a.mean(), method="fft")
    l = signal.correlation_lags(len(b), len(a))
    keep = np.abs(l) <= RATE // 4
    return int(l[keep][np.argmax(z[keep])])


def noisy(x, ref, seed, snr_db=10):
    rng = np.random.default_rng(seed)
    z = signal.lfilter([1.0], [1.0, -0.85], rng.standard_normal(len(x)))
    amp = lambda v: np.sqrt(
        np.mean(np.concatenate([v[a:b] for a, b in ref]).astype(float) ** 2)
    )
    z *= amp(x) / (amp(z) * 10 ** (snr_db / 20))
    return pcm(x + z)
