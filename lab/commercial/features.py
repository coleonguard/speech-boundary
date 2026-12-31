"""Build training tensors solely from the selected groups and shared MIT detector."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor

import dense
import model
import numpy as np
import pauses
import score

from prod import speech_boundary as worker

from . import OUT, data, digest, write

CACHE = OUT / "features"


def endpoints(f, spans, meta):
    # One-to-one overlap matching. Face each boundary inward, as in EdgeNet.
    _, rows = score.score_one(meta["who"], meta["n"], meta["ref"], spans)
    shifts = np.full((len(spans), 2), np.nan, "f")
    for row in rows:
        if row["pred_i"] is not None:
            shifts[row["pred_i"]] = (-row["on_ms"], row["off_ms"])
    target = shifts.reshape(-1)
    valid = np.abs(target) <= 250
    x = model.inputs(f, meta["n"], spans)
    return x[valid].astype("e"), target[valid]


def prepare(job):
    role, group, path = job
    if role != "train":
        raise ValueError("Training features require training recordings")
    records = []
    for condition, pcm, meta in data.variants(job):
        arrays, _, basic, fine = worker._features(pcm)
        f = {
            "spec": arrays["spec"],
            "silero": arrays["vad"][0],
            "rev": arrays["vad"][1],
        }
        ex, ey = endpoints(f, basic.tolist(), meta)
        fine = fine.tolist()
        gx = pauses.gap_features(f, meta["n"], fine) if len(fine) > 1 else np.empty((0, 57), "f")
        gy = pauses.labels(fine, meta["ref"]) if len(fine) > 1 else np.empty(0, "i")
        dest = CACHE / f"{group}-{condition}.npz"
        np.savez(dest, ex=ex, ey=ey, gx=gx, gy=gy, windows=dense.prepared(meta, f))
        records.append(
            {
                "group": group,
                "condition": condition,
                "input": digest(path),
                "pcm": hashlib.sha256(pcm.tobytes()).hexdigest(),
                "sha256": digest(dest),
            }
        )
    print(group, "ready", flush=True)
    return records


def main(corpus, jobs):
    CACHE.mkdir(exist_ok=True, parents=True)
    worker._vad()
    with ThreadPoolExecutor(jobs) as pool:
        records = [r for rows in pool.map(prepare, data.tracks("train", corpus)) for r in rows]
    write(CACHE / (corpus + ".json"), records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--corpus", choices=["ami", "libri"])
    args = parser.parse_args()
    for corpus in [args.corpus] if args.corpus else ["ami", "libri"]:
        main(corpus, args.jobs)
