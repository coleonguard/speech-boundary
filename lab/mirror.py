from get_audio import *
import json, shutil

base = "https://huggingface.co/datasets/ggfox00000/dia-AMICorpus-all/resolve/main/"


def verify(p, h):
    with p.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == h


def pull_mirror(s):
    d = json.loads(Path(__file__).with_name("mirror.json").read_text())[s]
    dest = NEW / (s + ".wav")
    path = dest.with_suffix(".mirrortmp")
    if dest.exists():
        verify(dest, d["sha"])
        return
    for i in range(4):
        if dest.exists():
            verify(dest, d["sha"])
            return
        start = path.stat().st_size if path.exists() else 0
        try:
            h = {"Range": f"bytes={start}-{d['size'] - 1}"} if start else {}
            urls = [
                base + d["path"],
                "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/HeadsetAudio/"
                + s
                + ".Mix-Headset.wav",
                url_for(s),
            ]
            with urllib.request.urlopen(
                urllib.request.Request(urls[i % len(urls)], headers=h), timeout=99
            ) as f:
                if f.status == 200:
                    start = 0
                else:
                    assert f.status == 206 and f.headers["Content-Range"].startswith(
                        f"bytes {start}-"
                    )
                with path.open("ab" if start else "wb") as out:
                    shutil.copyfileobj(f, out, 1024**2)
            verify(path, d["sha"])
            path.replace(dest)
            print("verified", s, urls[i % len(urls)], flush=True)
            return
        except Exception as e:
            print(s, repr(e)[:100], flush=True)
            time.sleep(2 + i)


if __name__ == "__main__":
    NEW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as q:
        list(q.map(pull_mirror, MEETS))
