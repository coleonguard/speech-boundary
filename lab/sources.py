"""Acquire the supporting indexes and verify local originals before fitting."""

from pathlib import Path
from collections import defaultdict
import tarfile, hashlib, os, json, urllib.request, shutil, re, zipfile

BASE = Path(__file__).parent
SUPPORT = json.loads((BASE / "support.json").read_text())
HF = json.loads((BASE / "archives.json").read_text())
D = Path(os.getenv("V4", "dataset"))
INPUT = Path(os.getenv("DATA_DIR", "input"))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def support():
    D.mkdir(exist_ok=True, parents=True)
    INPUT.mkdir(exist_ok=True, parents=True)
    for k, r in SUPPORT.items():
        p = INPUT / k
        if not p.exists():
            print("getting", k, flush=True)
            tmp = p.with_suffix(".partial")
            with (
                urllib.request.urlopen(r["url"], timeout=120) as f,
                tmp.open("wb") as t,
            ):
                shutil.copyfileobj(f, t, 1024 * 1024)
            assert sha(tmp) == r["sha256"], k
            tmp.replace(p)
        assert sha(p) == r["sha256"], k
    with tarfile.open(INPUT / "test-clean.tar.gz", "r:gz") as z:
        (D / "CHAPTERS.TXT").write_bytes(
            z.extractfile("LibriSpeech/CHAPTERS.TXT").read()
        )


def verify_archives(stock):
    import data4 as m
    from download import AMI
    from libri_download import MD, choose

    info = {}
    for name, s in SUPPORT.items():
        assert sha(INPUT / name) == s["sha256"], name
        info["support/" + name] = s
    with tarfile.open(INPUT / "test-clean.tar.gz", "r:gz") as z:
        assert (D / "CHAPTERS.TXT").read_bytes() == z.extractfile(
            "LibriSpeech/CHAPTERS.TXT"
        ).read()
    for meta in sorted(D.glob("*/*.info.json")):
        if meta.parent.name not in ("K", "ami", "arctic", "suitcase"):
            continue
        obj = m.loadjson(meta)
        name = meta.name.split(".")[0]
        folder = meta.parent.name
        if folder == "arctic":
            assert obj["sha256"] == HF[name + ".zip"]
            assert len(list((meta.parent / name).glob("*.TextGrid"))) == obj["manual"]
        else:
            p = meta.parent / (name + (".wav" if folder == "ami" else ".zip"))
            assert sha(p) == obj["sha256"] and p.stat().st_size == obj["bytes"]
            if folder == "suitcase":
                assert obj["sha256"] == HF["suitcase_corpus.zip"]
        info[folder + "/" + name] = obj
    selection = choose()
    for g, sel in selection.items():
        path, hashes, local, _ = m.lsdata(g)
        assert sel == local
        obj = m.loadjson(path / "verified.json")
        info["LibriSpeech/" + g] = {k: obj[k] for k in ["url", "sha", "bytes"]}
        info["LibriSpeech/" + g]["openslr_md5"] = MD[g]
        for r in stock:
            if r["c"] != "L":
                continue
            for p in r["pieces"]:
                if p["item"] in sel:
                    assert hashes[p["item"]] == p["text"] and p["text"]
    have = {k.split("/")[1][:-1] for k in info if k.startswith("ami/")}
    assert have == {r["who"] for r in stock if r["c"] == "A"}
    info["unavailable_AMI_series"] = sorted(
        {m for ids in AMI.values() for m in ids} - have
    )
    m.writejson(m.OUT / "origins.json", info)


def normalized(stock):
    # Second comparison using consistent punctuation folding, substituting aligned word
    # strings for the audiobook metadata. Unknown words can reduce the sensitivity.
    from data4 import SRC, txtid

    grouped = defaultdict(set)
    with zipfile.ZipFile(SRC / "librispeech_alignments.zip") as z:
        for r in stock:
            if r["c"] not in "RTL":
                continue
            for p in r["pieces"]:
                h = p["text"]
                if r["c"] == "L":
                    k = p["item"]
                    reader, chap, _ = k.split("-")
                    src = dict(
                        train="train-clean-100", val="dev-clean", test="test-other"
                    )[r["split"]]
                    t = z.read("/".join([src, reader, chap, k + ".TextGrid"])).decode(
                        "utf8"
                    )
                    layer = re.split(r"item\s*\[\d+\]:", t)[1]
                    assert re.search(r'name\s*=\s*"words"', layer)
                    h = txtid(" ".join(re.findall(r'text\s*=\s*"([^"]*)"', layer)))
                assert h
                grouped[r["split"]].add(h)
    return grouped


if __name__ == "__main__":
    support()
