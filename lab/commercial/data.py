"""Rebuild only the licensed subset. No previous checkpoints or predictions are inputs."""

import argparse
import hashlib
import json
import re
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import HERE, OUT, digest, write

RAW = OUT / "raw"
BANK = OUT / "audio"
PARTS = {"train": "train-clean-100", "val": "dev-clean", "test": "dev-other"}
SOURCES = json.loads((HERE / "sources.json").read_text())


def cohort():
    return [
        (s, g, units.split())
        for s, g, units in (row.split("\t") for row in (HERE / "cohort.tsv").read_text().splitlines())
    ]


def checked(name):
    sha, size = SOURCES[name]
    p = RAW / name
    if p.stat().st_size != size or digest(p) != sha:
        raise ValueError(f"Bad input {name}")
    return p


def extract(part, selected):
    """Read just the chosen FLAC members, plus speaker, book and text metadata."""
    folder = OUT / part
    folder.mkdir(parents=True, exist_ok=True)
    catalog, transcripts = {}, {}
    with tarfile.open(checked(part + ".tar.gz"), "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = Path(member.name)
            if name.name == "CHAPTERS.TXT":
                for row in tar.extractfile(member).read().decode().splitlines():
                    if row and not row.startswith(";"):
                        k, r, _, subset, project, book, *_ = map(str.strip, row.split("|"))
                        if subset == part:
                            catalog[k] = (r, project, book)
            elif name.name.endswith(".trans.txt"):
                for row in tar.extractfile(member).read().decode().splitlines():
                    key, _, text = row.partition(" ")
                    if key in selected:
                        transcripts[key] = text
            elif name.suffix == ".flac" and name.stem in selected:
                (folder / name.name).write_bytes(tar.extractfile(member).read())
    if set(transcripts) != selected:
        raise ValueError("Incomplete LibriSpeech transcripts")
    return catalog, transcripts


def text_hash(text):
    folded = " ".join(re.findall("[a-z0-9]+", text.lower()))
    return hashlib.sha256(folded.encode()).hexdigest()


def store(role, group, items, identity):
    import data4

    meta, audio = data4.emit("L" if group.isdigit() else "A", role, group, items)
    dest = BANK / role / (group + ".npz")
    dest.parent.mkdir(exist_ok=True, parents=True)
    np.savez(dest, pcm=audio, raw=meta["raw"], ref=meta["ref"])
    return {
        "group": group,
        "role": role,
        "items": len(items),
        "samples": len(audio),
        "refs": len(meta["ref"]),
        "sha256": digest(dest),
        "identity": identity,
        "pcm": [x["sha256"] for x in meta["pieces"]],
    }


def readers(role):
    import data4

    part = PARTS[role]
    groups = {g: u for s, g, u in cohort() if s == role and g.isdigit()}
    catalog, texts = extract(part, {k for ids in groups.values() for k in ids})
    rows = []
    with zipfile.ZipFile(checked("librispeech_alignments.zip")) as align:
        for group, units in groups.items():
            info = defaultdict(list)
            info["reader"].append(group)
            items = []
            for key in units:
                reader, chapter, _ = key.split("-")
                author, project, book = catalog[chapter]
                if reader != author or reader != group:
                    raise ValueError(f"Unexpected reader for {key}")
                buf = align.read(f"{part}/{reader}/{chapter}/{key}.TextGrid")
                labels = data4.grid(buf, "words")
                tier = re.split(r"item\s*\[\d+\]:", buf.decode())[1]
                if not re.search(r'name\s*=\s*"words"', tier):
                    raise ValueError("Unknown alignment tier")
                words = " ".join(re.findall(r'text\s*=\s*"([^"]*)"', tier))
                info["text"].extend([text_hash(words), text_hash(texts[key])])
                for kind, value in (
                    ("chapter", chapter),
                    ("project", project),
                    ("book", book),
                ):
                    info[kind].append(value)
                audio = data4.wav(OUT / part / (key + ".flac"))
                items.append((key, audio, labels, "", "", {}))
            rows.append(store(role, group, items, info))
    return rows


def meetings(role):
    import data4

    rows = []
    with zipfile.ZipFile(checked("ami.zip")) as archive:
        metadata = ET.fromstring(archive.read("corpusResources/meetings.xml"))
        speakers = {m.get("observation"): [p.get("global_name") for p in m] for m in metadata}
        for split, name, units in cohort():
            if split != role or name.isdigit():
                continue
            if units != [name] or len(set(speakers[name])) != 4 or not all(speakers[name]):
                raise ValueError("Missing AMI participants")
            labels = []
            for channel in "ABCD":
                words = ET.fromstring(archive.read(f"words/{name}.{channel}.words.xml"))
                for word in words:
                    if word.tag == "w" and word.get("punc") != "true":
                        a, b = [round(16000 * float(word.attrib[t])) for t in ("starttime", "endtime")]
                        if a < b:
                            labels.append((a, b))
            item = (name, data4.wav(checked(name + ".wav")), labels, "", "", {})
            rows.append(
                store(
                    role,
                    name,
                    [item],
                    {"participant": speakers[name], "series": [name[:-1]]},
                )
            )
    return rows


def audit(records):
    roles = defaultdict(set)
    for row in records:
        for field, values in {**row["identity"], "pcm": row["pcm"]}.items():
            for value in values:
                roles[field, value].add(row["role"])
    if any(len(assignments) != 1 for assignments in roles.values()):
        raise ValueError("Overlapping source identity, transcript or waveform across splits")
    return sorted({key for key, _ in roles})


def verify():
    records = []
    for role in PARTS:
        for corpus in ("ami", "libri"):
            records += json.loads((BANK / f"{role}-{corpus}.json").read_text())
    expected = sorted((s, g, len(u)) for s, g, u in cohort())
    if sorted((row["role"], row["group"], row["items"]) for row in records) != expected:
        raise ValueError("Unexpected cohort")
    fields = audit(records)
    print("Disjoint across roles:", ", ".join(fields))
    write(
        OUT / "audit.json",
        {
            "fields": fields,
            "cohort": digest(HERE / "cohort.tsv"),
            "sources": digest(HERE / "sources.json"),
            "tracks": [{k: v for k, v in r.items() if k not in ("identity", "pcm")} for r in records],
        },
    )


def tracks(role, corpus=None):
    for source in ("ami", "libri"):
        if corpus and source != corpus:
            continue
        for row in json.loads((BANK / f"{role}-{source}.json").read_text()):
            group = row["group"]
            path = BANK / role / (group + ".npz")
            if row["role"] != role or group.isdigit() != (source == "libri") or digest(path) != row["sha256"]:
                raise ValueError(f"Bad track {role}/{group}")
            yield role, group, path


def variants(job):
    import data4

    role, group, path = job
    with np.load(path, allow_pickle=False) as z:
        x, raw, ref = z["pcm"], z["raw"], z["ref"]
    if group.isdigit():
        key = "N" + group if role == "test" else "L" + PARTS[role] + ":" + group
    else:
        key = "M" + group if role == "test" else "A" + group[:-1]
    for condition in ("mp3", "noise"):
        pcm, _, _ = data4.signal(x, key, condition)
        yield (
            condition,
            pcm,
            {"who": group, "n": len(pcm), "ref": ref.tolist(), "raw": raw.tolist()},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=PARTS)
    parser.add_argument("--corpus", choices=["libri", "ami"])
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        for role in PARTS:
            for source, func in [("ami", meetings), ("libri", readers)]:
                if args.corpus in (None, source) and args.role in (None, role):
                    print("Preparing", role, source)
                    write(BANK / f"{role}-{source}.json", func(role))
    if not (args.role or args.corpus):
        verify()
