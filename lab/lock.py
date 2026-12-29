"""Verify independent roles before training, and recheck the realized waveforms before testing."""

import csv, json, hashlib, os, sys
from pathlib import Path
from collections import defaultdict, Counter
from itertools import combinations
from get_audio import NEW, MEETS
from cache5 import (
    BASE,
    OUT,
    FEAT,
    TEMP,
    readcsv,
    savecsv,
    sha,
    js,
    d,
    uid,
    trainpath,
    SEEDS,
)
from mirror import verify

roles = ["train", "val", "test", "fresh"]
plan = "9921266da1dffe11a1a5931ef923e9a2866b7521fc4964b6a607abb64876edb4"


def audit():
    assert sha(BASE / "plan.md") == plan
    old = js(BASE / "prior_ids.json")
    pri = BASE / "prior"
    freeze = js(pri / "freeze.json")
    assert (
        sha(pri / "items.csv") == freeze["sources"]
        and sha(pri / "tracks.csv") == freeze["tracks"]
    )
    assert sha(pri / "freeze.json") == js(pri / "selection.json")["manifest"]
    for seed in SEEDS:
        assert (
            sha(BASE / "weights" / f"LR-{seed}.npz")
            == js(pri / "selection.json")["networks"][f"LR_{seed}"]
        )
    fresh = []
    for s, items in js(NEW / "chosen.json").items():
        for q in items:
            fresh.append(
                dict(
                    source="N",
                    split="fresh",
                    group=s,
                    unit=q["id"],
                    hash="",
                    text_hash=q["text"],
                    book=q["book"],
                    chapter=q["id"].split("-")[1],
                    project=q["project"],
                    prompt="",
                    archive_sha=sha(NEW / "audio" / (q["id"] + ".flac")),
                )
            )
    for s in MEETS:
        wav = NEW / (s + ".wav")
        h = sha(wav)
        assert h == js(BASE / "mirror.json")[s]["sha"]
        fresh.append(
            dict(
                source="M",
                split="fresh",
                group=s,
                unit=s,
                hash="",
                text_hash="",
                book="",
                chapter="",
                project="",
                prompt="",
                archive_sha=h,
            )
        )
    savecsv(OUT / "fresh_files.csv", fresh)
    sample = readcsv(pri / "items.csv") + fresh
    ids = defaultdict(lambda: defaultdict(set))

    def add(k, r, x):
        if x:
            ids[k][r].add(x)

    early = {p for m in old["ami"] for p in d.meetings()[m]}
    for rec in sample:
        s, g, h = rec["group"], rec["source"], rec["split"]
        person = g + "_" + s
        if g in "RS":
            person = "R_" + s
        if g == "K":
            person = "K_same_pair"
        if g in "LN":
            person = "L_" + s
            assert s not in old["readers"]
            for k in ("project", "chapter", "book"):
                assert rec[k] not in old[k]
                add(k, h, rec[k])
        if g in "AM":
            m = rec["unit"]
            add("meeting series", h, m[:-1])
            people = d.meetings()[m]
            assert not early.intersection(people) and len(set(people)) == 4
            for person in people:
                add("AMI participants", h, person)
        else:
            add("other speakers or pair", h, person)
        if g == "R":
            add("read prompt", h, rec["prompt"])
        add("recording", h, rec["unit"])
        add("read text hash", h, rec["text_hash"])
    table = []
    for name, group in sorted(ids.items()):
        out = dict(check=name)
        out.update({k: len(group[k]) for k in roles})
        for k1, k2 in combinations(roles, 2):
            duplicate = group[k1] & group[k2]
            assert not duplicate, (name, k1, k2, duplicate)
            out[k1 + "_" + k2] = len(duplicate)
        table.append(out)
    savecsv(OUT / "overlap.csv", table)
    assert len(fresh) == 1553
    fixed = [
        BASE / "plan.md",
        pri / "selection.json",
        pri / "freeze.json",
        pri / "tracks.csv",
        pri / "items.csv",
        OUT / "fresh_files.csv",
        OUT / "overlap.csv",
    ]
    res = {str(p.relative_to(BASE)): sha(p) for p in fixed}
    p = OUT / "holdout.json"
    if p.exists():
        assert js(p) == res
    else:
        d.writejson(p, res)
    print("Independent split manifest", sha(p), len(fresh), "new recordings.")


def checklock():
    assert sha(BASE / "plan.md") == plan
    for f, v in js(OUT / "holdout.json").items():
        assert sha(BASE / f) == v


def full():
    checklock()
    prior = js(BASE / "prior_ids.json")
    expected = {
        (r["source"], r["group"], r["condition"]): r["pcm"]
        for r in readcsv(BASE / "prior/tracks.csv")
        if r["source"] != "T"
    }
    got = defaultdict(set)
    rows = []
    counts = Counter()
    previous = js(BASE / "prior/freeze.json")["metadata"]
    for p in sorted(FEAT.glob("*.json")):
        r = js(p)
        g, s, role = r["c"], r["who"], r["split"]
        if role != "fresh":
            assert sha(d.CACHE / g / (s + ".json")) == previous[g + "/" + s + ".json"]
        if role != "test":
            assert set(r["views"]) == {"mp3", "noise"}
        for item in r["pieces"]:
            got[role].add(item["sha256"])
        for v, q in r["views"].items():
            h = q["sha256"]
            if (g, s, v) in expected:
                assert expected.pop((g, s, v)) == h
            else:
                assert role == "fresh" or role == "val" and g in "AL" and v == "noise"
            assert sha(trainpath(g, s, v)) == q["feat"]
            # data4.signal records the pre-trim length change and trims encoder padding.
            # Require zero measured lag, no missing samples and at most one extra MP3 frame.
            assert q["shift"] == 0 and 0 <= q["delta"] <= 576
            got[role].add(h)
            counts[g, role] += 1
            rows.append(
                dict(
                    role=role,
                    group=s,
                    source=g,
                    signal=v,
                    items=len(r["pieces"]),
                    samples=r["n"],
                    lag_samples=q["shift"],
                    trimmed_samples=q["delta"],
                    refs=len(r["ref"]),
                    sha256=h,
                    meta=sha(p),
                )
            )
    assert not expected
    assert counts["N", "fresh"] == 50 and counts["M", "fresh"] == 16
    for a, b in combinations(roles, 2):
        assert not got[a] & got[b]
    assert not got["fresh"] & set(prior["prior_pcm"])
    savecsv(OUT / "all_tracks.csv", rows)
    d.writejson(
        OUT / "pcm_check.json",
        dict(
            sets={k: len(q) for k, q in got.items()},
            overlap={
                a + "_" + b: len(got[a] & got[b]) for a, b in combinations(roles, 2)
            },
            sha256=sha(OUT / "all_tracks.csv"),
        ),
    )
    print(counts, "no PCM collisions across roles.")


if __name__ == "__main__":
    if "full" in sys.argv:
        full()
    else:
        audit()
