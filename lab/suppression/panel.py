"""Select a fixed set of short utterances outside the commercial detector cohort."""

import hashlib
import io
import re
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from . import BUILD, INPUTS, ROOT, table

RATE = 16000
NOISE = ("DWASHING", "STRAFFIC", "PCAFETER")


def order(key):
    return hashlib.sha256(("suppression-v1:" + key).encode()).digest()


def words(tg):
    text = tg.decode("utf-8-sig")
    tiers = [s for s in re.split(r"item\s*\[\d+\]:", text) if re.search(r'name\s*=\s*"words"', s)]
    (tier,) = tiers
    intervals = re.findall(
        r'intervals\s*\[\d+\]:\s*xmin\s*=\s*([\d.]+)\s+xmax\s*=\s*([\d.]+)\s+text\s*=\s*"([^"]*)"', tier
    )
    if len(intervals) != int(re.search(r"intervals:\s*size\s*=\s*(\d+)", tier).group(1)):
        raise ValueError("Unexpected alignment format")
    return [(round(float(a) * RATE), round(float(b) * RATE)) for a, b, t in intervals if t.strip()]


def merge(spans):
    out = []
    for a, b in sorted(spans):
        if a >= b:
            continue
        if out and a - out[-1][1] < 2880:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def catalog(blob):
    for row in blob.decode().splitlines():
        if row and not row.startswith(";"):
            yield list(map(str.strip, row.split("|")))


def candidates():
    prior = (ROOT / "lab/commercial/cohort.tsv").read_text().splitlines()
    ids = {unit for line in prior for unit in line.split("\t")[2].split() if "-" in unit}
    old_readers = {k.split("-")[0] for k in ids}
    old_chapters = {k.split("-")[1] for k in ids}
    groups = defaultdict(dict)
    with tarfile.open(INPUTS / "test-clean.tar.gz", "r:gz") as t:
        for entry in t:
            name = Path(entry.name)
            if name.name == "CHAPTERS.TXT":
                chapters = {r[0]: r for r in catalog(t.extractfile(entry).read())}
                old_books = {chapters[k][5] for k in old_chapters}
                old_projects = {chapters[k][4] for k in old_chapters}
            if name.name == "SPEAKERS.TXT":
                speakers = {r[0]: r[1] for r in catalog(t.extractfile(entry).read())}
            if name.suffix != ".flac":
                continue
            reader, chapter, _ = name.stem.split("-")
            _, person, _, part, project, book, *_ = chapters[chapter]
            if person != reader or part != "test-clean":
                raise ValueError(name)
            if (
                reader in old_readers
                or chapter in old_chapters
                or project in old_projects
                or book in old_books
            ):
                continue
            blob = t.extractfile(entry).read()
            audio = sf.info(io.BytesIO(blob))
            if audio.samplerate == RATE and audio.channels == 1 and 2.5 * RATE <= audio.frames <= 4.5 * RATE:
                groups[reader][name.stem] = blob
    return speakers, groups


def prepare():
    dest = BUILD / "panel"
    dest.mkdir(parents=True, exist_ok=True)
    speakers, groups = candidates()
    selected = []
    # Balance by the corpus's recorded categories. Choose recordings by ID hash, never scores.
    with zipfile.ZipFile(INPUTS / "librispeech_alignments.zip") as z:
        for sex in ("F", "M"):
            count = 0
            for reader in sorted(groups, key=order):
                if speakers[reader] != sex:
                    continue
                parts = []
                for key in sorted(groups[reader], key=order):
                    chapter = key.split("-")[1]
                    path = f"test-clean/{reader}/{chapter}/{key}.TextGrid"
                    if path not in z.NameToInfo:
                        continue
                    raw = words(z.read(path))
                    if raw:
                        parts.append((key, raw))
                    if len(parts) == 2:
                        break
                if len(parts) == 2:
                    selected.append((reader, parts))
                    count += 1
                if count == 12:
                    break
            if count != 12:
                raise ValueError("Insufficient readers")
    rows = []
    for i, (reader, parts) in enumerate(selected):
        audio = [np.zeros(RATE // 2, "i2")]
        intervals = []
        for key, times in parts:
            x, _sr = sf.read(io.BytesIO(groups[reader][key]), dtype="int16")
            offset = sum(map(len, audio))
            intervals.extend((offset + max(0, a), offset + min(b, len(x))) for a, b in times)
            audio.extend((x, np.zeros(RATE // 2, "i2")))
        track = np.concatenate(audio)
        refs = merge(intervals)
        if len(track) > RATE * 11 or len(refs) < 2:
            raise ValueError("Invalid test track")
        start = i * 11 * RATE
        np.savez(dest / f"{reader}.npz", pcm=track, ref=refs, offset=start)
        rows.append(
            {
                "reader": reader,
                "clip_a": parts[0][0],
                "clip_b": parts[1][0],
                "samples": len(track),
                "segments": len(refs),
                "noise_start_sample": start,
            }
        )
    table(BUILD / "cohort.csv", rows)
    print(
        len(rows),
        "readers",
        sum(r["samples"] for r in rows) / RATE,
        "seconds",
        sum(r["segments"] for r in rows),
        "references",
    )


if __name__ == "__main__":
    prepare()
