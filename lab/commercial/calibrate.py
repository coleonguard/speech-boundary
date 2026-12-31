"""Select the decoder on validation only and freeze a checksummed candidate."""

import argparse
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import metrics

from prod import speech_boundary as worker

from . import OUT, data, digest, write, write_csv
from .train import CANDIDATE

PATHS = tuple(itertools.product((10, 20), (-0.08, 0.08)))
REPAIRS = tuple(itertools.product((160, 190, 230), (3000, 5500, 9000)))
GUARDS = {"precision": 0.25, "recall": 0.25, "durf": 1.0}
KEYS = ("cost", "bias", "gap_ms", "limit_ms")


def trials(job, bundle):
    if job[0] != "val":
        raise ValueError("Only validation recordings can select the decoder")
    rows = []
    for condition, pcm, meta in data.variants(job):
        arrays, tracks, basic, fine = worker._features(pcm)
        scores = worker._scores(bundle, arrays, tracks, fine)
        base = worker._refine(bundle, arrays, basic)
        pieces = worker._refine(bundle, arrays, fine)
        result = {None: metrics.score(meta, base)}
        for cost, bias in PATHS:
            learned = worker._learned(bundle, arrays, scores, cost, bias)
            for gap, limit in REPAIRS:
                pred = worker._repair(base, pieces, learned, gap, limit)
                result[cost, bias, gap, limit] = metrics.score(meta, pred)
        rows.append(("libri" if job[1].isdigit() else "ami", result))
    print(job[1], "validated", flush=True)
    return rows


def select(rows):
    def summary(key):
        return {
            s: metrics.combine([r[key] for source, r in rows if s in ("all", source)])
            for s in ("all", "libri", "ami")
        }

    # Compare to unmodified VAD regions refined with the new commercial edges.
    ref = summary(None)
    candidates = []
    for path, repair in itertools.product(PATHS, REPAIRS):
        key = path + repair
        scored = summary(key)
        pooled = scored["all"]
        violation = sum(max(0, ref["all"][k] - tol - pooled[k]) for k, tol in GUARDS.items())
        # Half pooled, half source-balanced, with equal weight on MAE and p95.
        loss = sum(
            w * scored[s][k] / ref[s][k]
            for s, w in (("all", 0.25), ("libri", 0.125), ("ami", 0.125))
            for k in ("mae", "p95")
        )
        candidates.append(
            {
                **dict(zip(KEYS, key)),
                "violation_pp": float(violation),
                "loss": float(loss),
                **{
                    k: float(pooled[k])
                    for k in ("mae", "p95", "precision", "recall", "durf", "segf", "splits", "merges")
                },
            }
        )
    best = min(candidates, key=lambda r: (r["violation_pp"], r["loss"]))
    write_csv(OUT / "validation.csv", candidates)
    write(
        OUT / "selection.json",
        {
            "baseline": {k: float(v) for k, v in ref["all"].items()},
            "guards_pp": GUARDS,
            "selected": best,
            "fit": digest(OUT / "fit.json"),
            "validation": digest(OUT / "validation.csv"),
        },
    )
    return {k: best[k] for k in KEYS}


def main(jobs):
    data.verify()
    fit = json.loads((OUT / "fit.json").read_text())
    if fit["audit"] != digest(OUT / "audit.json") or fit["shared_vad"] != worker.VAD_SHA:
        raise ValueError("Inputs changed since fit")
    bundle = SimpleNamespace(
        **{
            name: worker._session(CANDIDATE / (name + ".onnx"), fit["sha256"][name + ".onnx"])
            for name in ("edges", "gaps", "pause")
        }
    )
    worker._vad()
    with ThreadPoolExecutor(jobs) as pool:
        rows = [r for pair in pool.map(lambda j: trials(j, bundle), data.tracks("val")) for r in pair]
    decoder = select(rows)
    profile = {k: fit[k] for k in ("profile", "id", "seed", "sha256")}
    profile["decoder"] = decoder
    output = CANDIDATE / "profile.json"
    write(output, profile)
    print("Frozen", decoder, digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    main(parser.parse_args().jobs)
