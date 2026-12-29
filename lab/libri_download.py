"""Stream the official archives, verify their published checksums and retain a fixed speaker-balanced sample."""

import os, sys, hashlib, tarfile, zipfile, urllib.request, json, time
from collections import defaultdict
from pathlib import Path

D = Path(os.getenv("V4", "dataset"))
SRC = Path(os.getenv("DATA_DIR", "input"))
MD = {
    "train-clean-100": "2a93770f6d5c6c964bc36631d331a522",
    "dev-clean": "42e2234ba48799c1f50f24a7926300a1",
    "test-other": "fb5a50374b501bb3bac4815ee91d3135",
}
LIMIT = {"train-clean-100": 6, "dev-clean": 10, "test-other": 20}


def choose():
    chapters = {}
    for line in (D / "CHAPTERS.TXT").read_text().splitlines():
        if line.startswith(";") or not line.strip():
            continue
        i, r, _, g, project, book, *_ = [s.strip() for s in line.split("|")]
        chapters[i] = dict(reader=r, project=project, book=book, split=g)
    align = defaultdict(list)
    with zipfile.ZipFile(SRC / "librispeech_alignments.zip") as z:
        for v in z.namelist():
            if v.split("/")[0] in LIMIT and v.endswith(".TextGrid"):
                k = Path(v).stem
                align[k.split("-")[1]].append(k)
    held = set()
    answer = {}
    for g in ("test-clean", "test-other", "dev-clean", "train-clean-100"):
        group = defaultdict(list)
        reserved = set()
        for i, row in chapters.items():
            if row["split"] != g:
                continue
            ids = {(f, row[f]) for f in ["book", "project", "reader"]}
            if not ids & held:
                group[row["reader"]].extend(align[i])
            reserved.update(ids)
        held.update(reserved)
        if g not in LIMIT:
            continue
        chosen = {}
        for r, paths in group.items():
            for k in sorted(
                paths, key=lambda k: hashlib.sha256(("p4-283:" + k).encode()).digest()
            )[: LIMIT[g]]:
                chosen[k] = chapters[k.split("-")[1]]
        answer[g] = chosen
        print(
            g, len(chosen), len(set(r["reader"] for r in chosen.values())), flush=True
        )
    return answer


class Monitor:
    def __init__(self, response):
        self.data = response
        self.h = hashlib.md5(usedforsecurity=False)
        self.sha = hashlib.sha256()
        self.total = 0

    def read(self, n):
        b = self.data.read(n)
        self.h.update(b)
        self.sha.update(b)
        if (self.total + len(b)) // 400000000 > self.total // 400000000:
            print("consumed", self.total, flush=True)
        self.total += len(b)
        return b


def run(g, stream=None):
    selected = choose()[g]
    path = D / "libri" / g
    path.mkdir(exist_ok=True, parents=True)
    (path / "selection.json").write_text(json.dumps(selected, sort_keys=True))
    url = "https://www.openslr.org/resources/12/" + g + ".tar.gz"
    done = set()
    text = {}
    if stream is None:
        for i in range(5):
            try:
                stream = urllib.request.urlopen(url, timeout=120)
                break
            except urllib.error.HTTPError as err:
                print("status", err.code, err.read(120), flush=True)
                if i == 4:
                    raise
                time.sleep(3 + i * 3)
    with stream:
        data = Monitor(stream)
        with tarfile.open(fileobj=data, mode="r|gz", bufsize=1024 * 256) as z:
            for member in z:
                k = Path(member.name).stem
                if member.name.endswith(".flac") and k in selected:
                    buf = z.extractfile(member).read()
                    assert buf.startswith(b"fLaC")
                    (path / (k + ".flac")).write_bytes(buf)
                    done.add(k)
                if member.name.endswith(".trans.txt"):
                    for line in z.extractfile(member).read().decode().splitlines():
                        key, _, payload = line.partition(" ")
                        if key in selected:
                            text[key] = hashlib.sha256(
                                " ".join(payload.lower().split()).encode()
                            ).hexdigest()
        while data.read(1024**2):
            pass
        assert data.h.hexdigest() == MD[g], (data.h.hexdigest(), MD[g])
    assert set(text) == set(selected) == done
    (path / "verified.json").write_text(
        json.dumps(
            dict(sha=data.sha.hexdigest(), content_hash=text, bytes=data.total, url=url)
        )
    )
    print(g, "success", len(done), data.total, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
