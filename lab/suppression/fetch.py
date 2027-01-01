"""Retrieve verified public benchmark inputs into build/, away from the worker."""

import argparse
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from urllib.request import Request, urlopen

from . import HERE, INPUTS, sha256

CHUNK = 12 << 20
FILES = json.loads((HERE / "sources.json").read_text())


def check(name):
    path = INPUTS / name
    _, expected, size = FILES[name]
    if path.stat().st_size != size or sha256(path) != expected:
        raise ValueError(f"Check the source and remove the bad copy of {name}")
    return path


def get(name):
    url, expected, size = FILES[name]
    path = INPUTS / name
    if path.is_file():
        return check(name)
    hosts = [url]
    if "www.openslr.org" in url:
        hosts.extend(
            url.replace("www.openslr.org", host) for host in ("openslr.elda.org", "openslr.trmal.net")
        )
    if "zenodo.org/records/" in url:
        hosts.append(url.split("?")[0].replace("/records/", "/api/records/") + "/content")
    part = INPUTS / (name + ".part")
    start = part.stat().st_size if part.exists() else 0
    for offset in range(start, size, CHUNK):
        end = min(size, offset + CHUNK) - 1
        for attempt in range(6):
            try:
                req = Request(
                    hosts[attempt % len(hosts)],
                    headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"},
                )
                with urlopen(req, timeout=120) as r:
                    if r.status == 200 and offset == 0 and int(r.headers.get("Content-Length", 0)) == size:
                        end = size - 1
                    elif r.headers["Content-Range"] != f"bytes {offset}-{end}/{size}":
                        raise ValueError("Incorrect byte range")
                    body = r.read(end - offset + 2)
                    if len(body) != end - offset + 1:
                        raise ValueError("Wrong response size")
                break
            except (OSError, ValueError, IncompleteRead):
                if attempt == 5:
                    raise
                time.sleep(2 + attempt)
        with part.open("ab") as out:
            out.write(body)
        if end + 1 == size:
            break
    if sha256(part) != expected:
        raise ValueError(f"SHA-256 mismatch for {name}. Check and discard {part} before retrying.")
    part.replace(path)
    return path


def main(args):
    if not args.check_only and (platform.system() != "Linux" or platform.machine() != "x86_64"):
        raise RuntimeError("The pinned DeepFilterNet binary is for x86-64 Linux")
    INPUTS.mkdir(parents=True, exist_ok=True)
    names = [
        name for name in FILES if not args.models_only or name == "deep-filter" or name.endswith(".onnx")
    ]
    with ThreadPoolExecutor(args.jobs) as pool:
        for p in pool.map(check if args.check_only else get, names):
            print("Verified", p.name, flush=True)
    if not args.check_only:
        check("deep-filter").chmod(0o700)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check-only", action="store_true")
    cli.add_argument("--models-only", action="store_true", help="Skip the audio and alignment archives")
    cli.add_argument("--jobs", type=int, default=3)
    main(cli.parse_args())
