"""Measure the effect of forcing DeepFilterNet3, then replay the frozen bypass on identical PCM."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import onnxruntime as ort
import soundfile as sf

from prod import suppression as worker

from .prepare import DIR, verify


@lru_cache(maxsize=1)
def scorer():
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    return ort.InferenceSession(str(verify("mos")), opt, providers=["CPUExecutionProvider"])


def scores(x):
    # Standard non-personalized P.835 calibration from Microsoft's dnsmos_local.py.
    # Take a fixed centered 9.01 s window inside each ten-second recording.
    crop = x[7920:152080].astype("f")[None] / 32768
    if crop.shape != (1, 144160):
        raise ValueError("Expected a 10 s recording")
    raw = scorer().run(None, {"input_1": crop})[0][0]
    coefficients = [
        [-0.08397278, 1.22083953, 0.0052439],
        [-0.13166888, 1.60915514, -0.39604546],
        [-0.06766283, 1.11546468, 0.04602535],
    ]
    return {
        k: float(np.polyval(c, v))
        for k, c, v in zip(("signal", "background", "overall"), coefficients, raw, strict=True)
    }


def input_pcm(r):
    x, rate = sf.read(DIR / "speech" / (r["id"] + ".wav"), frames=160000, dtype="int16")
    if rate != 16000 or x.shape != (160000,):
        raise ValueError("Invalid speech excerpt")
    return x


def render(r):
    x = input_pcm(r)
    y, meta = worker.suppress(x, mode="on")
    if not meta["applied"]:
        raise ValueError("Expected non-silent speech")
    stats = {f"{label}_{k}": v for label, pcm in (("raw", x), ("wet", y)) for k, v in scores(pcm).items()}
    return {**r, **stats}


def run(jobs, auto):
    rows = []
    for name in ("index.csv", "clean.csv"):
        with (DIR / name).open() as f:
            rows.extend(csv.DictReader(f))
    if auto:
        rows = [r for r in rows if r["split"] == "test"]
    dest = DIR / ("auto.csv" if auto else "forced.csv")
    finished = set()
    if dest.exists():
        with dest.open() as f:
            finished = {r["id"] for r in csv.DictReader(f)}
    with ProcessPoolExecutor(jobs) as pool, dest.open("a", newline="") as f:
        writer = None
        for row in pool.map(automatic if auto else render, [r for r in rows if r["id"] not in finished]):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                if not finished:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
            finished.add(row["id"])
            if len(finished) % 20 == 0:
                print(len(finished), "of", len(rows), flush=True)


def automatic(r):
    x = input_pcm(r)
    y, meta = worker.suppress(x, mode="auto")
    skip = not meta["applied"]
    if len(y) != len(x) or (skip and not np.array_equal(x, y)):
        raise AssertionError("Bypass or sample count changed")
    actual = scores(y)
    return {
        "id": r["id"],
        "reason": meta["reason"],
        "range_db": meta["range_db"],
        "unchanged": int(np.array_equal(x, y)),
        **{f"auto_{k}": v for k, v in actual.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--auto", action="store_true")
    args = parser.parse_args()
    run(args.jobs, args.auto)
