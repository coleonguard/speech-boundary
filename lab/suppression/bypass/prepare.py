"""Fetch the official DNS2 archive and local DNSMOS scorer for evaluation only."""

import collections
import csv
import hashlib
import io
import re
import tarfile
import urllib.request
from pathlib import Path

import soundfile as sf

from .. import INPUTS, ROOT, sha256, table
from ..fetch import get
from ..panel import catalog

DIR = ROOT / "build/bypass"
MS = "https://dns3public.blob.core.windows.net/dns3archive/datasets/datasets.dev_testset.tar.bz2"
MOS = "https://raw.githubusercontent.com/microsoft/DNS-Challenge/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
FILES = {
    "ms.tar.bz2": (MS, 167099243, "9d5bed9c6d319faddcf9ad6bcf44d2dbcd7c23cbbeda880f42983ab04307f3bd"),
    "mos": (MOS, 1157965, "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd"),
}


def verify(name):
    path = DIR / name
    url, size, digest = FILES[name]
    if not path.exists():
        part = path.with_suffix(".download")
        with part.open("wb") as out:
            while out.tell() < size:
                low = out.tell()
                high = min(low + (8 << 20), size) - 1
                req = urllib.request.Request(url, headers={"Range": f"bytes={low}-{high}"})
                with urllib.request.urlopen(req, timeout=120) as stream:
                    if stream.status == 200 and not low:
                        high = size - 1
                    block = stream.read(high - low + 2)
                    if len(block) != high - low + 1:
                        raise ValueError("Unexpected download size")
                    out.write(block)
        if sha256(part) != digest:
            raise ValueError(name)
        part.replace(path)
    if sha256(path) != digest:
        raise ValueError(name)
    return path


def key(s):
    return hashlib.sha256(("bypass-v1:" + s).encode()).hexdigest()[:16]


def prepare():
    folder = DIR / "speech"
    folder.mkdir(parents=True, exist_ok=True)
    verify("mos")
    rows = []
    with tarfile.open(verify("ms.tar.bz2"), "r|bz2") as archive:
        for entry in archive:
            name = Path(entry.name).name
            if (
                not entry.isfile()
                or not name.endswith(".wav")
                or not name.startswith(("ms_realrec_english_", "ms_realrec_emotional_"))
            ):
                continue
            who, scene = re.search(r"_([A-Z0-9]{10,})_([a-zA-Z0-9]+)_", name).groups()
            blob = archive.extractfile(entry).read()
            info = sf.info(io.BytesIO(blob))
            if (info.channels, info.samplerate) != (1, 16000):
                raise ValueError("Unexpected recording format")
            ident = key(name)
            (folder / (ident + ".wav")).write_bytes(blob)
            rows.append(
                {
                    "id": ident,
                    "group": key(who),
                    "category": name.split("_")[2],
                    "scene": scene.lower(),
                    "frames": info.frames,
                }
            )
    groups = sorted({r["group"] for r in rows})
    if len(rows) != 361 or len(groups) != 28 or len({r["id"] for r in rows}) != 361:
        raise ValueError("Unexpected DNS2 selection")
    for r in rows:
        r["split"] = "dev" if r["group"] in groups[:7] else "test"
    table(DIR / "index.csv", sorted(rows, key=lambda r: r["id"]))
    print(len(rows), len(groups), sum(r["frames"] for r in rows) / 16000)


def prepare_clean():
    INPUTS.mkdir(parents=True, exist_ok=True)
    get("test-clean.tar.gz")
    (DIR / "speech").mkdir(parents=True, exist_ok=True)
    with (ROOT / "lab/suppression/results/cohort.csv").open() as f:
        previous = {r["reader"] for r in csv.DictReader(f)}
    old = {
        k.split("-")[1]
        for line in (ROOT / "lab/commercial/cohort.tsv").read_text().splitlines()
        for k in line.split("\t")[2].split()
        if "-" in k
    }
    rows = collections.defaultdict(dict)
    with tarfile.open(INPUTS / "test-clean.tar.gz", "r|gz") as t:
        for e in t:
            tag = Path(e.name)
            if tag.name == "CHAPTERS.TXT":
                cat = {r[0]: r for r in catalog(t.extractfile(e).read())}

                def ids(g, metadata=cat):
                    return {(i, metadata[g][i]) for i in (0, 1, 4, 5)}

                seen = set().union(*(ids(g) for g in old))
            if tag.suffix != ".flac":
                continue
            who, ch, _ = tag.stem.split("-")
            if who in previous or ids(ch) & seen:
                continue
            b = t.extractfile(e).read()
            if sf.info(io.BytesIO(b)).frames >= 160000:
                rows[who][tag.stem] = b
    if len(rows) != 16:
        raise ValueError("Unexpected clean panel")
    out = []
    parts = [set(), set()]
    for i, who in enumerate(sorted(rows, key=key)):
        for filename in sorted(rows[who], key=key)[:10]:
            x, sr = sf.read(io.BytesIO(rows[who][filename]), frames=160000, dtype="int16")
            if sr != 16000:
                raise ValueError("Unexpected sample rate")
            parts[int(i >= 4)].update(ids(filename.split("-")[1]))
            sf.write(DIR / "speech" / (key(filename) + ".wav"), x, sr)
            out.append(
                {
                    "id": key(filename),
                    "group": key(who),
                    "category": "clean",
                    "scene": "audiobook",
                    "frames": len(x),
                    "split": "dev" if i < 4 else "test",
                }
            )
    if len(out) != 155:
        raise ValueError("Unexpected clean cohort")
    if parts[0] & parts[1]:
        raise ValueError("Overlapping clean groups")
    table(DIR / "clean.csv", out)
    print(len(out))


if __name__ == "__main__":
    prepare()
    prepare_clean()
