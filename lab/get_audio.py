"""Additional official audio, independent of the previous test split."""

import sys, os, urllib.request, hashlib, struct, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

NEW = Path(os.getenv("P5", "pause_data")) / "new"
MEETS = "ES2012a ES2013a ES2014a ES2015a ES2016a EN2004a EN2005a EN2006a".split()


def url_for(s):
    if s == "dev-other.tar.gz":
        return "https://www.openslr.org/resources/12/dev-other.tar.gz"
    return f"https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{s}/audio/{s}.Mix-Headset.wav"


def pull(s):
    dest = NEW / (s if s.endswith(".gz") else s + ".wav")
    dest.parent.mkdir(exist_ok=True, parents=True)
    path = dest.with_suffix(".part")
    if dest.exists():
        return
    for i in range(5):
        start = path.stat().st_size if path.exists() else 0
        try:
            h = {"Range": f"bytes={start}-"} if start else {}
            with urllib.request.urlopen(
                urllib.request.Request(url_for(s), headers=h), timeout=120
            ) as f:
                if f.status == 200:
                    start = 0
                else:
                    assert f.status == 206 and f.headers["Content-Range"].startswith(
                        f"bytes {start}-"
                    )
                with path.open("ab" if start else "wb") as out:
                    while data := f.read(256 * 1024):
                        out.write(data)
                if f.headers.get("Content-Length"):
                    assert (
                        path.stat().st_size == int(f.headers["Content-Length"]) + start
                    )
            if s.endswith(".gz"):
                with path.open("rb") as f:
                    assert (
                        hashlib.file_digest(f, "md5").hexdigest()
                        == "c8d0bcc9cca99d4f8b62fcc847357931"
                    )
            else:
                with path.open("rb") as f:
                    assert (
                        path.stat().st_size == struct.unpack("<I", f.read(8)[4:])[0] + 8
                    )
            path.replace(dest)
            print(s, dest.stat().st_size, flush=True)
            return
        except Exception as e:
            print(s, i, start, repr(e)[:120], flush=True)
            time.sleep(5 * (i + 1))
    print(s, "unavailable")


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(pull, MEETS + (["dev-other.tar.gz"] if "all" in sys.argv else [])))
