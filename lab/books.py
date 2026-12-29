"""Identify fresh readers, remove known text and catalog overlaps before computing test outcomes."""

from pathlib import Path
from collections import defaultdict, Counter
import os, csv, re, json, hashlib, tarfile, zipfile
from get_audio import NEW


def txt(s):
    return hashlib.sha256(
        " ".join(re.findall("[a-z0-9]+", s.lower())).encode()
    ).hexdigest()


def main():
    old = json.load(open("prior_ids.json"))
    pri = list(csv.DictReader(open("prior/items.csv")))
    banned = {
        k: {r[k] for r in pri if r["source"] == "L"}
        | set(old[k if k != "group" else "readers"])
        for k in ("chapter", "group", "project", "book")
    }
    existing = {r["text_hash"] for r in pri if r["text_hash"]}
    src = Path(os.getenv("DATA_DIR", "input"))
    parts = dict(train="train-clean-100", val="dev-clean", test="test-other")
    ali = zipfile.ZipFile(src / "librispeech_alignments.zip")

    def lex(p, k):
        v, ch, _ = k.split("-")
        content = ali.read(f"{p}/{v}/{ch}/{k}.TextGrid").decode()
        layer = re.split(r"item\s*\[\d+\]:", content)[1]
        assert re.search(r'name\s*=\s*"words"', layer)
        return txt(" ".join(re.findall(r'text\s*=\s*"([^"]*)"', layer)))

    for r in pri:
        if r["source"] == "L":
            existing.add(lex(parts[r["split"]], r["unit"]))
    p = NEW / "fresh.tgz"
    if not p.exists():
        p = NEW / "dev-other.tar.gz"
    with p.open("rb") as f:
        assert (
            hashlib.file_digest(f, "md5").hexdigest()
            == "c8d0bcc9cca99d4f8b62fcc847357931"
        )
    with tarfile.open(p, "r:gz") as z:
        chapters = {}
        for line in (
            z.extractfile("LibriSpeech/CHAPTERS.TXT").read().decode().splitlines()
        ):
            if line.startswith(";") or not line.strip():
                continue
            ch, r, _, part, proj, book, *_ = [s.strip() for s in line.split("|")]
            if part != "dev-other":
                continue
            if any(
                v in banned[k]
                for k, v in [
                    ("chapter", ch),
                    ("group", r),
                    ("project", proj),
                    ("book", book),
                ]
            ):
                continue
            chapters[ch] = dict(book=book, project=proj)
        texts = {}
        for m in z:
            if not m.name.endswith(".trans.txt"):
                continue
            for l in z.extractfile(m).read().decode().splitlines():
                k, _, s = l.partition(" ")
                if k.split("-")[1] in chapters:
                    texts[k] = s
    selected = defaultdict(list)
    for k in sorted(texts):
        r, ch, _ = k.split("-")
        raw = txt(texts[k])
        aligned = lex("dev-other", k)
        if aligned in existing or raw in existing:
            continue
        existing.update([raw, aligned])
        selected[r].append(dict(id=k, text=raw, mfa=aligned, **chapters[ch]))
    for s in selected:
        selected[s].sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    plans = {r["id"] for q in selected.values() for r in q}
    made = set()
    target = NEW / "audio"
    target.mkdir(exist_ok=True)
    with tarfile.open(p, "r|gz") as z:
        for m in z:
            k = Path(m.name).stem
            if m.name.endswith(".flac") and k in plans:
                (target / (k + ".flac")).write_bytes(z.extractfile(m).read())
                made.add(k)
    assert made == plans
    print(
        "Selected",
        len(plans),
        "of",
        len(texts),
        "eligible files across",
        len(selected),
        "readers.",
        flush=True,
    )
    (NEW / "chosen.json").write_text(json.dumps(selected, sort_keys=True))


if __name__ == "__main__":
    main()
