"""Download research corpora from author URLs or public redistributions. Keep audio separate from reports."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import urllib.request, zipfile, json, os, time, hashlib, sys, re

D = Path(os.getenv("V4", "dataset"))
MIR = "https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/"
ARCTIC = "ABA LXC ASI HJK EBVS PNV SKA BWC TNI HKK MBMPS TLV YBAA NCC RRBI YDCK ERMS THV ZHAA TXHC SVBI YKWK NJS HQTV".split()
AMI = {
    "train": "ES2002 ES2003 ES2005 ES2006 IS1000 IS1001 IS1003 IS1004 TS3005 TS3006 TS3007 TS3008".split(),
    "val": "ES2007 IS1005 TS3009".split(),
    "test": "ES2008 ES2009 ES2010 IS1006 IS1007 TS3010 TS3011 TS3012".split(),
}


def finalize(name, tmp, path, meta, info):
    if name.startswith(("arctic/", "suitcase/")):
        hashes = json.loads(Path(__file__).with_name("archives.json").read_text())
        assert hashes[info["url"].split("/")[-1]] == info["sha256"]
    if name.startswith("arctic/"):
        with zipfile.ZipFile(tmp) as z:
            ids = [
                v
                for v in z.namelist()
                if "/annotation/" in v
                and v.lower().endswith(".textgrid")
                and not Path(v).name.startswith(".")
            ]
            assert len(ids) > 100, (len(ids), z.namelist()[:4])
            base = path.with_suffix("")
            base.mkdir(exist_ok=True)
            for v in ids:
                k = Path(v).stem
                assert re.fullmatch(r"arctic_[ab]\d+", k), k
                w = v.split("/annotation/")[0]
                for dest, entry in [
                    (".TextGrid", v),
                    (".wav", w + "/wav/" + k + ".wav"),
                    (".txt", w + "/transcript/" + k + ".txt"),
                ]:
                    (base / (k + dest)).write_bytes(z.read(entry))
            info["manual"] = len(ids)
        tmp.unlink()
    else:
        tmp.replace(path)
    meta.write_text(json.dumps(info, indent=1))


def fetch(pair):
    name, url = pair
    path = D / name
    meta = path.with_suffix(".info.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    if meta.exists():
        return
    for n in range(4):
        try:
            tmp = path.with_suffix(".part")
            t = time.monotonic()
            h = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=125) as src, tmp.open("wb") as w:
                size = src.headers.get("Content-Length")
                while data := src.read(1024**2):
                    h.update(data)
                    w.write(data)
                    if w.tell() > 800000000:
                        raise ValueError("oversize archive")
                if size:
                    assert int(size) == w.tell()
            info = dict(bytes=tmp.stat().st_size, url=url, sha256=h.hexdigest())
            finalize(name, tmp, path, meta, info)
            print(
                "ready", name, info["bytes"], round(time.monotonic() - t, 1), flush=True
            )
            return
        except Exception as e:
            print("error", name, n, repr(e)[:160], flush=True)
            time.sleep((n + 1) * 4)
    print("failed", name, flush=True)


if __name__ == "__main__":
    opts = dict(
        other=[
            (
                "K/record_data.zip",
                "https://dl.dropboxusercontent.com/s/jvwepe4hvonona5/record_data.zip",
            ),
            ("suitcase/corpus.zip", MIR + "suitcase_corpus.zip"),
        ],
        ami=[
            (
                "ami/" + m + "a.wav",
                "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/"
                + m
                + "a/audio/"
                + m
                + "a.Mix-Headset.wav",
            )
            for group in AMI.values()
            for m in group
        ],
        arctic=[("arctic/" + s + ".zip", MIR + s + ".zip") for s in ARCTIC],
    )
    with ThreadPoolExecutor(int(sys.argv[2])) as pool:
        list(pool.map(fetch, opts[sys.argv[1]]))
