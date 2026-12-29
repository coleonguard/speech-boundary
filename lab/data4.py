"""Build one track per speaker or session, with file and source checks at native and decoded rates."""

import re, hashlib, os, zipfile, io, sys, json, xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.signal import resample_poly, lfilter
import soundfile as sf
import torch
from download import ARCTIC, AMI
from codec import encode, lag, pcm
from front import propose, spectrum, fast_silero
from score import validate
from model import inputs

D = Path(os.getenv("V4", "dataset"))
SRC = Path(os.getenv("DATA_DIR", "input"))
OUT = Path(os.getenv("RESULTS", "results"))
CACHE = D / "computed"
ROLES = ("train", "val", "test")
SEEDS = (1701, 2903, 4709)
GROUPS = ["Arabic", "Mandarin", "Hindi", "Korean", "Spanish", "Vietnamese"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def string(s):
    return sha(s.encode())


def txtid(txt):
    return string(" ".join(re.findall("[a-z0-9]+", txt.lower())))


def prompt(p):
    return ROLES[
        sum(int(string("prompt4:" + p.lower()), 16) % 100 >= x for x in [50, 65])
    ]


def role(s):
    return ROLES[min(2, ARCTIC.index(s) // 6)]


def loadjson(path):
    return json.loads(path.read_text())


def writejson(p, q):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(q, sort_keys=True, separators=(",", ":")))
    tmp.replace(p)


def join(r, n, gap=2880):
    out = []
    for a, b in sorted(r):
        a = max(0, int(a))
        b = min(n, int(b))
        if a >= b:
            continue
        if out and a - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    validate(out, n)
    return out


def wav(inp):
    x, sr = sf.read(inp, dtype="int16")
    assert x.ndim == 1 and len(x) > 0
    if sr != 16000:
        y = resample_poly(x.astype("f"), 16000, sr)
        x = pcm(y)
    return x


def grid(buf, tier):
    s = buf.decode(
        "utf-16" if buf.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig",
        errors="replace",
    )
    units = [
        i
        for i in re.split(r"item\s*\[\d+\]:", s)
        if re.search(r'name\s*=\s*"' + tier + '"', i, re.I)
    ]
    assert len(units) == 1, (tier, s[:160])
    u = units[0]
    intervals = re.findall(
        r'intervals\s*\[\d+\]:\s*xmin\s*=\s*(\S+)\s+xmax\s*=\s*(\S+)\s+text\s*=\s*"([^"]*)"',
        u,
    )
    assert len(intervals) == int(
        re.search(r"intervals:\s*size\s*=\s*(\d+)", u).group(1)
    )

    def speech(label):
        label = label.strip().lower()
        if tier == "words":
            return bool(label)
        tokens = [v.strip().strip("*") for v in label.split(",")]
        if len(tokens) > 1:
            label = tokens[1]
        return label.strip("*") not in ("", "sp", "sil", "pau", "<sil>", "spn", "<eps>")

    return [
        (round(float(a) * 16000), round(float(b) * 16000))
        for a, b, label in intervals
        if speech(label)
    ]


@lru_cache(None)
def archive(p):
    return zipfile.ZipFile(p)


def emit(c, s, who, pieces, **extras):
    x = []
    seq = []
    raw = []
    at = 0
    for k, y, labels, prompt_id, th, more in pieces:
        if x:
            x.append(np.zeros(8000, dtype="<i2"))
            at += 8000
        x.append(y)
        rows = join(labels, len(y), 1)
        assert rows, (c, who, k)
        seq.append(
            dict(
                item=k,
                offset=at,
                n=len(y),
                sha256=sha(y.tobytes()),
                prompt=prompt_id,
                text=th,
                **more,
            )
        )
        raw.extend((a + at, b + at) for a, b in rows)
        at += len(y)
    assert x
    return dict(
        c=c, split=s, who=who, raw=raw, ref=join(raw, at), pieces=seq, n=at, **extras
    ), np.concatenate(x)


def make_t(who):
    z = archive(SRC / "timit.zip")
    parts = []
    for f in sorted(z.namelist()):
        if not f.startswith("timit/" + who + "/") or not f.endswith(".wav"):
            continue
        k = f[:-4]
        txt = z.read(k + ".txt").decode().strip().split(maxsplit=2)[-1]
        labels = [
            (int(a), int(b))
            for a, b, p in [
                l.split() for l in z.read(k + ".phn").decode().splitlines() if l.strip()
            ]
            if p not in ("h#", "pau", "epi")
        ]
        parts.append(
            (k, wav(io.BytesIO(z.read(f))), labels, Path(k).name, txtid(txt), {})
        )
    return emit("T", "train", who, parts)


def make_r(who):
    d = D / "arctic" / who
    s = role(who)
    parts = []
    for p in sorted(d.glob("*.TextGrid"), key=lambda p: string(who + "|" + p.stem)):
        if prompt(p.stem) != s:
            continue
        k = p.stem
        y = wav(p.with_suffix(".wav"))
        th = txtid(p.with_suffix(".txt").read_text(errors="replace"))
        parts.append((who + "_" + k, y, grid(p.read_bytes(), "phones"), k, th, {}))
    return emit("R", s, who, parts, l1=GROUPS[ARCTIC.index(who) % 6])


def make_s(who):
    z = archive(D / "suitcase/corpus.zip")
    f = "suitcase_corpus/"
    label = grid(z.read(f + "annotation/" + who.lower() + ".TextGrid"), "phones")
    y = wav(io.BytesIO(z.read(f + "wav/" + who.lower() + ".wav")))
    return emit(
        "S",
        "test",
        who,
        [(who + "_story", y, label, "", "", {})],
        l1=GROUPS[ARCTIC.index(who) % 6],
    )


@lru_cache(None)
def meetings():
    z = archive(SRC / "ami.zip")
    root = ET.fromstring(z.read("corpusResources/meetings.xml"))
    return {
        k.get("observation"): [s.get("global_name") for s in k if s.get("global_name")]
        for k in root
    }


def make_a(who):
    s = next(g for g, ids in AMI.items() if who in ids)
    key = who + "a"
    z = archive(SRC / "butref.zip")
    f = next(
        x for x in z.namelist() if x.endswith("/only_words/labs/train/" + key + ".lab")
    )
    label = [
        tuple(round(16000 * float(v)) for v in l.split()[:2])
        for l in z.read(f).decode().splitlines()
        if l.strip()
    ]
    y = wav(D / ("ami/" + key + ".wav"))
    people = meetings()[key]
    assert len(set(people)) == 4
    return emit("A", s, who, [(key, y, label, "", "", {})], people=people)


def make_k(who):
    from scipy.io import loadmat

    z = archive(D / "K/record_data.zip")
    y = wav(io.BytesIO(z.read("record_data/" + who + ".wav")))
    q = loadmat(io.BytesIO(z.read("record_data/" + who + ".mat")))["y_label"].ravel()
    assert len(q) == len(y) and q.min() == 0 and q.max() == 1
    label = (
        np.flatnonzero(np.diff(np.r_[False, q > 0.5, False])).reshape(-1, 2).tolist()
    )
    return emit("K", "test", who, [(who, y, label, "", "", {})])


@lru_cache(None)
def lsdata(part):
    path = D / "libri" / part
    if (
        part == "train-clean-100"
        and (D / "fast/libri" / part / "verified.json").exists()
    ):
        path = D / "fast/libri" / part
    meta = loadjson(path / "verified.json")["content_hash"]
    sel = loadjson(path / "selection.json")
    assert set(meta) == set(sel)
    speakers = defaultdict(list)
    for k, vals in sel.items():
        speakers[vals["reader"]].append(k)
    return path, meta, sel, speakers


def make_l(who):
    part, spk = who.split(":")
    code = {"train-clean-100": "train", "dev-clean": "val", "test-other": "test"}[part]
    path, hashes, sel, people = lsdata(part)
    z = archive(SRC / "librispeech_alignments.zip")
    parts = []
    for k in sorted(people[spk], key=lambda k: string(k)):
        reader, chap, _ = k.split("-")
        lab = grid(z.read("/".join([part, reader, chap, k + ".TextGrid"])), "words")
        y = wav(path / (k + ".flac"))
        parts.append(
            (
                k,
                y,
                lab,
                "",
                hashes[k],
                dict(chapter=chap, project=sel[k]["project"], book=sel[k]["book"]),
            )
        )
    return emit("L", code, spk, parts)


def signal(x, key, level):
    if level == "native":
        return x, 0, 0
    y = x
    if level == "noise":
        # Use the recording RMS. No test label informs this transform.
        rng = np.random.default_rng(int(string(key + "-noise4")[:12], 16))
        e = lfilter(
            [1.0], [1.0, -0.85], rng.standard_normal(len(x), dtype=np.float32)
        ).astype("f")
        e *= np.sqrt(np.mean(x.astype("f") ** 2) / (10 * np.mean(e**2)))
        y = pcm(x + e)
    z = encode(y, "mp3")
    shift = lag(y, z)
    d = len(z) - len(y)
    if abs(shift) > 2 or abs(d) > 576:
        raise ValueError((key, level, shift, d))
    z = np.pad(z[: len(y)], (0, max(0, -d)))
    return z, shift, d


def compute(c, who):
    folder = CACHE / c
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / (who.split(":")[-1] + ".json")
    if dest.exists():
        return
    t, x = globals()["make_" + c.lower()](who)
    t["views"] = {}
    levels = (
        ["native"]
        if c == "K"
        else ["mp3", "noise"]
        if t["split"] == "train" or c == "R"
        else ["mp3"]
    )
    for j, level in enumerate(levels):
        y, shift, d = signal(x, c + who, level)
        v = {"silero": fast_silero(y), "rev": fast_silero(y[::-1]), "spec": spectrum(y)}
        spans = propose(v, len(y), "B")
        X = inputs(v, len(y), spans)
        assert np.isfinite(X).all() and X.shape[0] == 2 * len(spans)
        f = dest.with_suffix("." + level + ".npy")
        np.save(f, X)
        t["views"][level] = dict(
            spans=spans, shift=shift, delta=d, sha256=sha(y.tobytes())
        )
    writejson(dest, t)
    print(
        "ready",
        c,
        who,
        t["split"],
        len(t["pieces"]),
        round(t["n"] / 16000, 1),
        flush=True,
    )


def available(c):
    if c == "T":
        return sorted(
            {
                f.split("/")[1]
                for f in archive(SRC / "timit.zip").namelist()
                if f.endswith(".wav")
            }
        )
    if c == "R":
        return [s for s in ARCTIC if (D / "arctic" / (s + ".info.json")).exists()]
    if c == "A":
        return [
            s
            for group in AMI.values()
            for s in group
            if (D / "ami" / (s + "a.info.json")).exists()
        ]
    if c == "S":
        return ARCTIC[12:]
    if c == "K":
        return ["bus_stop", "construction_site", "park", "room"]
    if c == "L":
        return [
            g + ":" + s
            for g in ["train-clean-100", "dev-clean", "test-other"]
            if any(
                (base / "libri" / g / "verified.json").exists()
                for base in [D, D / "fast"]
            )
            for s in sorted(lsdata(g)[3])
        ]


if __name__ == "__main__":
    torch.set_num_threads(1)
    for c in sys.argv[1]:
        for i, w in enumerate(available(c)):
            if len(sys.argv) > 2 and i % int(sys.argv[2]) != int(sys.argv[3]):
                continue
            try:
                compute(c, w)
            except Exception:
                import traceback

                traceback.print_exc()
