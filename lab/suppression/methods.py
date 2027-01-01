"""Local 48 kHz mono comparators. Input and output share a sample clock."""

import ctypes
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from . import INPUTS

RATE = 48_000
METHODS = ("raw", "highpass", "afftdn", "rnnoise", "df3", "df3_mix", "dpdf2", "dpdf8")


def pcm(x):
    return np.clip(np.rint(x * 32768.0), -32768, 32767).astype("<i2")


def run_rn(x):
    from pyrnnoise.rnnoise import FRAME_SIZE, create, destroy, lib

    if FRAME_SIZE != 480:
        raise ValueError("Unexpected RNNoise frame size")
    buf = np.pad(x * 32768, (0, -len(x) % FRAME_SIZE)).astype("f")
    state = create()
    if not state:
        raise RuntimeError("Cannot initialize RNNoise")
    try:
        for frame in buf.reshape(-1, FRAME_SIZE):
            ptr = frame.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            lib.rnnoise_process_frame(state, ptr, ptr)
    finally:
        destroy(state)
    # This wheel has two frames of delay. Check again if changing the build.
    return buf[960:] / 32768


def run_fft(x):
    args = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(RATE),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        "-af",
        "afftdn=nr=12:nf=-40:tn=1",
        "-f",
        "f32le",
        "pipe:1",
    ]
    y = subprocess.check_output(args, input=x.astype("<f4").tobytes())
    return np.frombuffer(y, "<f4")[1200:]


def run_df(x):
    # One invocation per recording. Passing multiple paths to the v0.5.6
    # binary produced different output when the preceding recording changed.
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "in.wav"
        out = Path(d) / "out"
        sf.write(wav, pcm(x), RATE, subtype="PCM_16")
        subprocess.run([INPUTS / "deep-filter", "-D", "-o", out, wav], check=True, stdout=subprocess.DEVNULL)
        y, sr = sf.read(out / wav.name, dtype="float32")
        if sr != RATE:
            raise ValueError("Unexpected DeepFilterNet output rate")
        return y


@lru_cache(maxsize=2)
def dpdf(k):
    import sherpa_onnx as so

    cfg = so.OfflineSpeechDenoiserConfig()
    cfg.model.dpdfnet.model = str(INPUTS / f"dpdfnet{k}_48khz_hr.onnx")
    cfg.model.num_threads = 1
    cfg.model.provider = "cpu"
    if not cfg.validate():
        raise ValueError("Invalid model")
    return so.OfflineSpeechDenoiser(cfg)


def run_dpdf(x, k):
    audio = dpdf(k).run(x, RATE)
    if audio.sample_rate != RATE:
        raise ValueError("Unexpected DPDFNet rate")
    return np.asarray(audio.samples, dtype="f")


def variants(x):
    if x.ndim != 1 or not len(x):
        raise ValueError("Expected nonempty mono PCM")
    # Quantize once for every arm, including the unprocessed reference path.
    raw = pcm(x).astype("f") / 32768
    padded = np.pad(raw, (0, 9600))
    hp = butter(2, 100, btype="highpass", fs=RATE, output="sos")
    for method in METHODS:
        if method == "raw":
            pred = raw
        elif method == "highpass":
            pred = sosfiltfilt(hp, raw)
        elif method == "afftdn":
            pred = run_fft(padded)
        elif method == "rnnoise":
            pred = run_rn(padded)
        elif method == "df3":
            wet = run_df(padded)[: len(raw)]
            pred = wet
        elif method == "df3_mix":
            pred = 0.75 * wet + 0.25 * raw
        else:
            pred = run_dpdf(padded, int(method[-1]))
        y = pred[: len(raw)]
        if y.shape != raw.shape or not np.isfinite(y).all():
            raise ValueError(f"Invalid audio from {method}")
        yield method, pcm(y).astype("f") / 32768
