"""Offline research detector. All intervals are [start, stop) relative to decoded PCM."""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

RATE = 16000


def decode(file):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(Path(file).resolve()),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(RATE),
        "-f",
        "s16le",
        "pipe:1",
    ]
    return np.frombuffer(subprocess.check_output(cmd), "<i2").copy()


def frames(x, hop):
    return np.pad(x, (0, (-len(x)) % hop)).reshape(-1, hop)


@lru_cache(None)
def load_silero():
    # Use the local PyTorch weights. No ONNX Runtime session is created.
    from silero_vad import load_silero_vad

    return load_silero_vad(onnx=False).eval()


def post(scores, hop, n, entry=0.50, exit=0.35, join_ms=180, min_ms=80):
    """Bridge gaps strictly shorter than join_ms, then drop spans shorter than min_ms."""
    if not 0 <= exit <= entry <= 1:
        raise ValueError("thresholds must satisfy 0 <= exit <= entry <= 1")
    pieces = []
    a = None
    for j, p in enumerate(scores):
        t = j * hop
        if t >= n:
            break
        if a is None and p >= entry:
            a = t
        elif a is not None and p < exit:
            pieces.append((a, t))
            a = None
    if a is not None:
        pieces.append((a, n))
    merged = []
    for a, b in pieces:
        if merged and a - merged[-1][1] < join_ms * 16:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if b - a >= min_ms * 16]


def silero(x):
    import torch

    model = load_silero()
    model.reset_states()
    with torch.inference_mode():
        scores = []
        for a in range(0, len(x), 512 * 1000):
            part = frames(x[a : a + 512 * 1000], 512).astype(np.float32) / 32768
            for row in torch.from_numpy(part):
                scores.append(model(row, 16000).item())
    return np.array(scores), 512
