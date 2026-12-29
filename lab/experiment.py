"""Validation, immutable selection, then one prediction pass per test method on every signal."""

from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache
import json, gzip, sys, os, time, itertools
import numpy as np
import torch
import metrics as m
import lock
from cache5 import BASE, OUT, TEMP, features, SEEDS, uid, js, records, d, sha, FEAT
from repair import configs, Evidence, Run

CHOSEN = OUT / "selection.json"
MEASURES = [
    "mae",
    "p95",
    "median",
    "recall",
    "precision",
    "segf",
    "durf",
    "splits",
    "merges",
    "miss",
    "extra",
    "gt500",
]


def grid():
    return {
        f"{k}-{j}": (k, p) for k, seq in configs().items() for j, p in enumerate(seq)
    }


def hashes():
    files = [
        "cache5.py",
        "repair.py",
        "path.c",
        "model.py",
        "pauses.py",
        "front.py",
        "segments.py",
        "dense.py",
        "metrics.py",
        "score.py",
        "experiment.py",
        "plan.md",
        "results/training.json",
        "results/holdout.json",
    ] + [f"weights/{k}-{s}.npz" for k in ["LR", "pause", "gap"] for s in SEEDS]
    return {file: sha(BASE / file) for file in files}


def check():
    lock.checklock()
    z = js(CHOSEN)
    assert z["hashes"] == hashes() and sha(OUT / "validation.csv") == z["validation"]
    return z


def rolelist(stage):
    ts = list(records(stage))
    count = Counter((t["c"], t["condition"]) for t in ts)
    if stage == "val":
        assert count == {
            (k, v): n
            for k, n in [("L", 36), ("R", 6), ("A", 3)]
            for v in ("mp3", "noise")
        }, count
    if stage == "fresh":
        assert count == {
            (k, v): n for k, n in [("N", 25), ("M", 8)] for v in ("mp3", "noise")
        }, count
    if stage == "test":
        assert len(ts) == 79
    if stage != "val":
        pcm = js(OUT / "pcm_check.json")
        assert sha(OUT / "all_tracks.csv") == pcm["sha256"]
        expected = {
            (r["source"], r["group"], r["signal"]): r["meta"]
            for r in m.getcsv(OUT / "all_tracks.csv")
            if r["role"] == stage
        }
        for t in ts:
            assert expected[t["c"], t["who"], t["condition"]] == sha(
                FEAT / (t["c"] + "_" + t["who"] + ".json")
            )
    return ts


def run(stage, jobs, i):
    lock.checklock()
    if stage == "val":
        assert not CHOSEN.exists()
        settings = grid()
    else:
        locked = check()
        settings = {k: (k, v) for k, v in locked["parameters"].items()}
    torch.set_num_threads(1)
    ts = rolelist(stage)
    ts = sorted(ts, key=lambda r: -r["n"])
    loads = [0] * jobs
    todo = []
    for t in ts:
        idx = int(np.argmin(loads))
        loads[idx] += t["n"]
        if idx == i:
            todo.append(t)
    assert todo
    start = time.monotonic()
    print(
        stage,
        len(todo),
        "trials",
        round(loads[i] / 16000),
        "seconds",
        len(settings),
        "settings",
        flush=True,
    )
    out = TEMP / f"{stage}-{i}.jsonl.gz"
    logs = []
    with gzip.open(out.with_suffix(".pend"), "wt", compresslevel=1) as ff:
        for j, t in enumerate(todo):
            x = Evidence(features(t), t["n"])
            assert np.array_equal(x.basic, t["spans"])
            for seed in SEEDS:
                decoder = Run(x, seed)
                for id, (key, params) in settings.items():
                    pr = decoder.decode(key, params)
                    m.writejs(ff, [id, seed, uid(t), pr])
                del decoder
            del x
            print(stage, j + 1, uid(t), round(time.monotonic() - start, 1), flush=True)
    out.with_suffix(".pend").replace(out)


def readstage(stage, jobs):
    for i in range(jobs):
        yield from m.lines(TEMP / f"{stage}-{i}.jsonl.gz")


def select(jobs):
    assert not CHOSEN.exists()
    lock.checklock()
    ts = {uid(t): t for t in rolelist("val")}
    settings = grid()
    acc = defaultdict(list)
    complete = set(itertools.product(settings, SEEDS, ts))
    with gzip.open(
        OUT / "validation_predictions.jsonl.gz", "wt", compresslevel=3
    ) as ff:
        for k, s, i, p in readstage("val", jobs):
            complete.remove((k, s, i))
            t = ts[i]
            z = m.score(t, p)
            acc[k, s, t["c"]].append(z)
            acc[k, s, "overall"].append(z)
            m.writejs(ff, [k, s, i, p])
    assert not complete
    scores = {
        (k, g): m.agg([m.combine(acc[k, s, g]) for s in SEEDS])
        for k in settings
        for g in ["overall", "R", "L", "A"]
    }
    tab = []

    def loss(k, g):
        return 0.5 * sum(
            scores[k, g][v] / scores["control-0", g][v] for v in ["mae", "p95"]
        )

    base = scores["control-0", "overall"]
    for number, (k, (method, params)) in enumerate(settings.items()):
        now = scores[k, "overall"]
        penalty = sum(
            max(0, base[z] - now[z] - lim)
            for z, lim in [("recall", 0.25), ("precision", 0.25), ("durf", 1.0)]
        )
        loss0 = 0.5 * loss(k, "overall") + sum(loss(k, g) for g in "RLA") / 6
        tab.append(
            dict(
                id=k,
                method=method,
                params=json.dumps(params),
                eligible=int(penalty == 0),
                shortfall=penalty,
                objective=loss0,
                **{f: now[f] for f in MEASURES},
                **{
                    f"{g}_{f}": scores[k, g][f]
                    for g in "RLA"
                    for f in ["mae", "p95", "recall", "precision"]
                },
            )
        )
    key = lambda r: (r["shortfall"], round(r["objective"], 12))
    winners = {
        g: min([row for row in tab if row["method"] == g], key=key) for g in configs()
    }
    winner = min(tab, key=key)
    assert winner["eligible"]
    for row in tab:
        row["family_pick"] = int(row["id"] == winners[row["method"]]["id"])
    m.makecsv(OUT / "validation.csv", tab)
    with gzip.open(OUT / "validation_refs.jsonl.gz", "wt") as ff:
        for t in ts.values():
            m.writejs(ff, m.record(t))
    doc = dict(
        choice=winner["method"],
        parameters={k: json.loads(r["params"]) for k, r in winners.items()},
        validation=sha(OUT / "validation.csv"),
        hashes=hashes(),
        predictions=sha(OUT / "validation_predictions.jsonl.gz"),
        refs=sha(OUT / "validation_refs.jsonl.gz"),
    )
    d.writejson(CHOSEN, doc)
    print("Validation selected", doc["choice"], "lock", sha(CHOSEN), flush=True)
    for r in winners.values():
        print(
            r["method"],
            r["params"],
            r["eligible"],
            *[
                round(r[x], 2)
                for x in [
                    "objective",
                    "mae",
                    "p95",
                    "recall",
                    "precision",
                    "durf",
                    "splits",
                    "merges",
                ]
            ],
        )


def collect(stage, jobs):
    doc = check()
    ts = {uid(t): t for t in rolelist(stage)}
    full = set(itertools.product(doc["parameters"], SEEDS, ts))
    with gzip.open(OUT / f"{stage}_refs.jsonl.gz", "wt") as f:
        for t in ts.values():
            m.writejs(f, m.record(t))
    with gzip.open(OUT / f"{stage}_predictions.jsonl.gz", "wt", compresslevel=4) as f:
        for k, s, i, p in readstage(stage, jobs):
            full.remove((k, s, i))
            m.writejs(f, [k, s, i, p])
    assert not full
    print("Verified completeness on", stage, len(ts), "tracks.")


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "select":
        select(int(sys.argv[2]))
    elif action == "collect":
        collect(sys.argv[2], int(sys.argv[3]))
    else:
        assert action in ("val", "test", "fresh")
        run(action, int(sys.argv[2]), int(sys.argv[3]))
