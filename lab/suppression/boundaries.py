"""Test suppression upstream of the pinned commercial detector on independent read speech."""

import argparse
import csv
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from lab.score import aggregate, score_one
from prod import speech_boundary as worker

from . import BUILD, INPUTS, table
from .methods import METHODS, pcm, variants
from .panel import NOISE, RATE

ARMS = ("raw", "roundtrip", *METHODS[1:])


@lru_cache(maxsize=3)
def noise(name):
    with zipfile.ZipFile(INPUTS / (name + "_16k.zip")) as z:
        x, sr = sf.read(io.BytesIO(z.read(name + "/ch01.wav")), dtype="float32")
    if sr != RATE or x.ndim != 1 or len(x) < 285 * RATE:
        raise ValueError(name)
    return x


def rms(x):
    return float(np.sqrt(np.mean(np.square(x.astype(float)))))


def mix(reader, condition):
    if reader == "none":
        # A disjoint noise-only window. Cafeteria audio can contain real voices.
        x = noise(condition)[270 * RATE : 285 * RATE]
        x = x * (10 ** (-28 / 20) / rms(x))
        ref = []
    else:
        with np.load(BUILD / "panel" / (reader + ".npz"), allow_pickle=False) as z:
            clean, ref, start = z["pcm"].astype("f") / 32768, z["ref"].tolist(), int(z["offset"])
        speech = np.concatenate([clean[a:b] for a, b in ref])
        x = clean * (10 ** (-23 / 20) / rms(speech))
        if condition != "clean":
            background = noise(condition)[start : start + len(x)]
            x = x + background * (10 ** (-28 / 20) / rms(background))
    return pcm(x * min(1.0, 0.95 / max(float(np.max(abs(x))), 1.0e-8))), ref


def run(job):
    reader, condition = job
    x, refs = mix(reader, condition)
    results = {}

    def detect(key, audio, highpass=False):
        if audio.shape != x.shape:
            raise ValueError("Sample clock changed")
        result = worker.detect(audio, profile="commercial", reduce_rumble=highpass)
        results[key] = [[s["start_sample"], s["stop_sample"]] for s in result["segments"]]

    detect("raw", x)
    detect("highpass", x, True)
    # An extra control separates sample-rate conversion from enhancement.
    up = resample_poly(x.astype("f") / 32768, 3, 1)
    for name, y in variants(up):
        if name != "highpass":
            detect("roundtrip" if name == "raw" else name, pcm(resample_poly(y, 1, 3)))
    return {"reader": reader, "condition": condition, "ref": refs, "n": len(x), "pred": results}


def score(rows):
    scores = []
    for name in ("all-noisy", "clean", *NOISE):
        group = [
            r
            for r in rows
            if r["reader"] != "none"
            and (r["condition"] == name or (r["condition"] in NOISE and name == "all-noisy"))
        ]
        if not group:
            raise ValueError(f"No rows for {name}")
        shared = None
        values = {}
        for method in ARMS:
            pairs = [score_one(r["reader"], r["n"], r["ref"], r["pred"][method]) for r in group]
            errors = np.array([[v["on_ms"], v["off_ms"]] for _, labels in pairs for v in labels], float)
            hit = np.isfinite(errors[:, 0])
            shared = hit.copy() if shared is None else shared & hit
            values[method] = (aggregate(pairs), np.abs(errors[hit]), np.abs(errors))
        for method, (stats, err, full) in values.items():
            selected = {
                k: stats[k]
                for k in (
                    "ref",
                    "pred",
                    "matched",
                    "unmatched_ref",
                    "unmatched_pred",
                    "segment_f1",
                    "duration_f1",
                    "splits",
                    "merges",
                    "edge_f1_50",
                )
            }
            common = full[shared]
            scores.append(
                dict(
                    condition=name,
                    method=method,
                    **selected,
                    mae_ms=round(float(err.mean()), 3) if len(err) else None,
                    p95_ms=round(float(np.percentile(err, 95)), 3) if len(err) else None,
                    shared_matches=int(shared.sum()),
                    shared_mae_ms=round(float(common.mean()), 3) if len(common) else None,
                    shared_p95_ms=round(float(np.percentile(common, 95)), 3) if len(common) else None,
                )
            )
    return scores


def main(jobs, resume):
    with (BUILD / "cohort.csv").open() as f:
        ids = [r["reader"] for r in csv.DictReader(f)]
    full = [(g, c) for g in ids for c in ("clean", *NOISE)] + [("none", c) for c in NOISE]
    dest = BUILD / "predictions.jsonl"
    seen = {}
    if resume and dest.exists():
        for line in dest.read_text().splitlines():
            r = json.loads(line)
            seen[r["reader"], r["condition"]] = r
    with dest.open("a" if resume else "w") as f, ProcessPoolExecutor(jobs) as pool:
        for r in pool.map(run, [k for k in full if k not in seen]):
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            seen[r["reader"], r["condition"]] = r
            print(len(seen), "of", len(full), flush=True)
    rows = [seen[k] for k in full]
    table(BUILD / "boundaries.csv", score(rows))
    table(
        BUILD / "noise_only.csv",
        [
            {
                "condition": r["condition"],
                "method": method,
                "detected_seconds": round(sum(b - a for a, b in r["pred"][method]) / RATE, 4),
            }
            for r in rows
            if r["reader"] == "none"
            for method in ARMS
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--resume", action="store_true", help="Reuse partial results only with unchanged code and inputs"
    )
    args = parser.parse_args()
    main(args.jobs, args.resume)
