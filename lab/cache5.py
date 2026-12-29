"""Reconstruct prior signals and cache acoustic features. No target information enters features."""

import json, sys, os, io, csv, gzip, hashlib, time
from pathlib import Path
import numpy as np
import torch
import data4 as d
from front import spectrum, fast_silero, propose
from model import load, probabilities, predict
from functools import lru_cache
from get_audio import NEW, MEETS

BASE = Path(__file__).parent
TEMP = Path(os.getenv("P5", "pause_data"))
FEAT = TEMP / "feat"
OUT = BASE / "results"
SEEDS = (1701, 2903, 4709)


def js(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def readcsv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def savecsv(p, rows):
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def feat(x):
    return {"spec": spectrum(x), "silero": fast_silero(x), "rev": fast_silero(x[::-1])}


def trainpath(g, s, v):
    return FEAT / (g + "_" + s + "_" + v + ".npz")


def features(t):
    with np.load(trainpath(t["c"], t["who"], t["condition"])) as ar:
        return {k: ar[k] for k in ar.files}


def levels(t):
    if t["split"] == "fresh":
        return ["mp3", "noise"]
    return list(t["views"].keys())


def light(r):
    return {k: v for k, v in r.items() if k not in ["views", "pieces", "raw", "ref"]}


def newbook(s):
    sel = js(NEW / "chosen.json")[s]
    z = d.archive(d.SRC / "librispeech_alignments.zip")
    pieces = []
    for r in sel:
        k = r["id"]
        v, ch, _ = k.split("-")
        y = d.wav(NEW / "audio" / (k + ".flac"))
        lab = d.grid(z.read("/".join(["dev-other", v, ch, k + ".TextGrid"])), "words")
        pieces.append(
            (
                k,
                y,
                lab,
                "",
                r["text"],
                dict(book=r["book"], chapter=ch, project=r["project"]),
            )
        )
    return d.emit("N", "fresh", s, pieces)


def newmeet(s):
    z = d.archive(d.SRC / "butref.zip")
    f = next(
        x for x in z.namelist() if x.endswith("/only_words/labs/train/" + s + ".lab")
    )
    lab = [
        tuple(round(float(u) * 16000) for u in l.split()[:2])
        for l in z.read(f).decode().splitlines()
        if l.strip()
    ]
    y = d.wav(NEW / (s + ".wav"))
    people = d.meetings()[s]
    assert len(people) == 4
    return d.emit("M", "fresh", s, [(s, y, lab, "", "", {})], people=people)


def store(g, s):
    group = s.split(":")[-1]
    dest = FEAT / (g + "_" + group + ".json")
    if dest.exists():
        return
    if g in "NM":
        meta, x = (newbook if g == "N" else newmeet)(s)
        meta["views"] = {}
        vnames = levels(meta)
    else:
        meta = d.loadjson(d.CACHE / g / (group + ".json"))
        old, x = getattr(d, "make_" + g.lower())(s)
        for f in ("n", "raw", "ref", "pieces", "split"):
            assert json.loads(json.dumps(old[f])) == meta[f], (g, s, f)
        vnames = levels(meta)
    for v in vnames:
        y, shift, delta = d.signal(x, g + s, v)
        h = d.sha(y.tobytes())
        f = feat(y)
        spans = propose(f, len(y), "B")
        if g in "NM":
            meta["views"][v] = {
                "sha256": h,
                "spans": spans,
                "delta": delta,
                "shift": shift,
            }
        else:
            assert h == meta["views"][v]["sha256"], (g, s, v, h)
            assert np.array_equal(spans, meta["views"][v]["spans"]), (g, s, v)
        p = trainpath(g, group, v)
        np.savez(p, **f)
        meta["views"][v]["feat"] = sha(p)
    d.writejson(dest, meta)
    print("ready", g, s, meta["split"], round(len(x) / 16000, 1), flush=True)


def files(gs):
    tasks = []
    for g in gs:
        if g == "N":
            ss = sorted(js(NEW / "chosen.json"))
        elif g == "M":
            ss = [s for s in MEETS if (NEW / (s + ".wav")).exists()]
        else:
            ss = d.available(g)
        for s in ss:
            p = d.CACHE / g / (s.split(":")[-1] + ".json")
            if g in "NM" or js(p)["split"] == "train":
                rank = 0
            elif js(p)["split"] == "val":
                rank = 1
            else:
                rank = 2
            tasks.append((rank, g, s))
    return sorted(tasks)


def records(split):
    for p in sorted(FEAT.glob("*.json")):
        r = js(p)
        if r["split"] != split:
            continue
        for v, info in sorted(r["views"].items()):
            yield dict(**light(r), raw=r["raw"], ref=r["ref"], condition=v, **info)


def uid(t):
    return t["c"] + "_" + t["who"] + "_" + t["condition"]


@lru_cache(None)
def checkpoint(seed):
    dest = BASE / "weights" / f"LR-{seed}.npz"
    assert sha(dest) == js(BASE / "prior/selection.json")["networks"][f"LR_{seed}"]
    return load(dest)


def refine(net, f, n, sp):
    if not len(sp):
        return []
    return predict(n, sp, probabilities(net, f, n, sp))


if __name__ == "__main__":
    torch.set_num_threads(1)
    FEAT.mkdir(parents=True, exist_ok=True)
    for _, g, s in files(sys.argv[1])[int(sys.argv[2]) :: int(sys.argv[3])]:
        store(g, s)
