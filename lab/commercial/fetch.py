"""Fetch the two licensed corpora and their labels, with pinned SHA-256 checks."""

import argparse
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

from . import data, digest

EDINBURGH = "https://groups.inf.ed.ac.uk/ami"
CHUNK = 16 << 20


def urls(name):
    if name == "ami.zip":
        return [EDINBURGH + "/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"]
    if name == "librispeech_alignments.zip":
        return [
            f"https://zenodo.org/records/2619474/files/{name}?download=1",
            f"https://zenodo.org/api/records/2619474/files/{name}/content",
        ]
    if name in {p + ".tar.gz" for p in data.PARTS.values()}:
        return [
            f"https://{host}/resources/12/{name}"
            for host in ("www.openslr.org", "openslr.elda.org", "openslr.trmal.net")
        ]
    meetings = {g + ".wav" for _, g, _ in data.cohort() if not g.isdigit()}
    if name not in meetings:
        raise ValueError(f"No approved source for {name}")
    group = name[:-4]
    tail = f"/amicorpus/{group}/audio/{group}.Mix-Headset.wav"
    return [
        EDINBURGH + "/AMICorpusMirror" + tail,
        "https://huggingface.co/datasets/ggfox00000/dia-AMICorpus-all/resolve/main" + tail,
    ]


def fetch(name, jobs):
    dest = data.RAW / name
    if dest.is_file():
        return data.checked(name)
    sources = urls(name)
    sha, size = data.SOURCES[name]
    pending = dest.with_name(name + ".part")
    log = dest.with_name(name + ".ranges")
    if not pending.exists() or pending.stat().st_size != size:
        with pending.open("wb") as out:
            out.truncate(size)
        log.write_text("")
    done = set(log.read_text().splitlines()) if log.exists() else set()

    def transfer(start):
        end = min(start + CHUNK, size) - 1
        for attempt in range(6):
            source = sources[attempt % len(sources)]
            request = Request(
                source, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
            )
            try:
                with urlopen(request, timeout=120) as response, pending.open("r+b") as out:
                    whole = start == 0 and end == size - 1 and response.status == 200
                    if not whole and response.headers["Content-Range"] != f"bytes {start}-{end}/{size}":
                        raise ValueError("Server returned a different byte range")
                    out.seek(start)
                    shutil.copyfileobj(response, out, 512 << 10)
                    if out.tell() != end + 1:
                        raise ValueError("Short transfer")
                return start
            except (OSError, ValueError):
                if attempt == 5:
                    raise
                time.sleep(2 + attempt)

    todo = [i for i in range(0, size, CHUNK) if str(i) not in done]
    with ThreadPoolExecutor(jobs) as pool, log.open("a") as progress:
        for start in pool.map(transfer, todo):
            print(start, file=progress, flush=True)
    if digest(pending) != sha:
        log.unlink(missing_ok=True)
        raise ValueError(f"Unexpected content for {name}. Run again for a clean download.")
    pending.replace(dest)
    log.unlink()
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    data.RAW.mkdir(parents=True, exist_ok=True)
    for name in data.SOURCES:
        print("Verified", fetch(name, args.jobs), flush=True)
