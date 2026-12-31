"""Compare both pinned ONNX bundles on exactly the same held-out tracks."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor

import metrics
import numpy as np

from prod import speech_boundary as worker

from . import OUT, SEED, data, digest, write, write_csv

PROFILES = ("research", "commercial")
BOOTSTRAP = 2000


def run(job):
    role, group, _ = job
    if role != "test":
        raise ValueError("Expected the test split")
    records = []
    for condition, pcm, meta in data.variants(job):
        # Both branches use the worker's exact decoder. Share only the immutable
        # spectrum, frozen Silero probabilities and fixed VAD proposals.
        frontend = worker._features(pcm)
        row = {
            "source": "libri" if group.isdigit() else "ami",
            "group": group,
            "condition": condition,
            "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest(),
        }
        for name in PROFILES:
            pred = worker._decode(worker._bundle(name), *frontend)
            row[name] = metrics.score(meta, pred)
        records.append(row)
    print("Scored", group, flush=True)
    return records


def summarize(rows, name):
    counts, errors = metrics.stack([r[name] for r in rows])
    stats = metrics.stats(counts, errors)
    common = np.isfinite(errors[:, 0])
    for other in PROFILES:
        common &= np.isfinite(np.concatenate([r[other][1][:, 0] for r in rows]))
    paired = metrics.stats(counts, errors, mask=common)
    keys = (
        "ref",
        "pred",
        "matched",
        "splits",
        "merges",
        "miss",
        "extra",
        "precision",
        "recall",
        "segf",
        "durf",
        "mae",
        "p95",
        "start_mae",
        "stop_mae",
        "start_p95",
        "stop_p95",
        "within40",
    )
    return {
        "profile": name,
        **{k: round(float(stats[k]), 5) if isinstance(stats[k], float) else int(stats[k]) for k in keys},
        "common_matches": int(common.sum()),
        "common_mae": round(float(paired["mae"]), 5),
        "common_p95": round(float(paired["p95"]), 5),
    }


def bootstrap(pairs):
    # Sample independent groups within corpus. Keep both conditions, both
    # profiles and every segment of the sampled group together.
    rng = np.random.default_rng(SEED)
    strata = [np.array([i for i, p in enumerate(pairs) if p[0]["source"] == s]) for s in ("ami", "libri")]
    pairs_by_model = [[metrics.stack([r[name] for r in pair]) for pair in pairs] for name in PROFILES]

    def values(model, ids):
        totals, errors = metrics.stack([model[i] for i in ids])
        n, m, h, truth, hyp, covered, splits, merges = totals
        x = np.abs(errors[np.isfinite(errors[:, 0])])
        return np.array(
            [x.mean(), np.percentile(x, 95), 200 * h / (n + m), 200 * covered / (truth + hyp), splits, merges]
        )

    deltas = []
    for _ in range(BOOTSTRAP):
        ids = np.concatenate([rng.choice(s, len(s)) for s in strata])
        research, commercial = [values(model, ids) for model in pairs_by_model]
        deltas.append(commercial - research)
    return {
        "draws": BOOTSTRAP,
        "seed": SEED,
        "direction": "commercial minus research",
        "unit": "reader or meeting, resampled within corpus with both encodes together",
        "percentile_95": dict(
            zip(
                ("mae_ms", "p95_ms", "segment_f1_pp", "duration_f1_pp", "splits", "merges"),
                np.percentile(deltas, (2.5, 97.5), axis=0).T.round(5).tolist(),
            )
        ),
    }


def main(jobs):
    data.verify()
    worker._vad()
    for profile in PROFILES:
        worker._bundle(profile)
    with ThreadPoolExecutor(jobs) as pool:
        pairs = list(pool.map(run, data.tracks("test")))
    rows = [r for pair in pairs for r in pair]
    results = []
    for label in ("overall", "libri", "ami", "mp3", "noise"):
        subset = [r for r in rows if label in ("overall", r["source"], r["condition"])]
        for profile in PROFILES:
            results.append({"slice": label, "tracks": len(subset), **summarize(subset, profile)})
    write_csv(OUT / "heldout.csv", results)
    tracks = []
    for r in rows:
        for name in PROFILES:
            result = {k: v for k, v in r.items() if k not in PROFILES}
            result.update(summarize([r], name))
            tracks.append(result)
    write_csv(OUT / "tracks.csv", tracks)
    write(
        OUT / "comparison.json",
        {
            "profiles": worker.PROFILES,
            "shared_vad": worker.VAD_SHA,
            "cohort": digest(data.HERE / "cohort.tsv"),
            "heldout": digest(OUT / "heldout.csv"),
            "tracks": digest(OUT / "tracks.csv"),
            "paired_bootstrap": bootstrap(pairs),
        },
    )
    for r in results[:2]:
        print(r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    main(parser.parse_args().jobs)
