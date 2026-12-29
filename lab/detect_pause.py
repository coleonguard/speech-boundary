"""Offline, read-only research detector. Times reference decoded sample zero."""

import argparse, json, sys
from pathlib import Path
from segments import decode, RATE
from cache5 import SEEDS, feat, torch, BASE
from report import verify, read, METHODS
from repair import Run, Evidence, validate
from guard import run


def detect(x, method, seed):
    args = read(BASE / "results/selection.json")["parameters"]
    extra = read(BASE / "results/supplement.json")["parameters"]
    if len(x) == 0:
        return []
    dec = Run(Evidence(feat(x), len(x)), seed)
    if method in args:
        a = dec.decode(method, args[method])
    else:
        params = extra[method]
        ms = extra["local"][1]
        candidates = {ms: dec.decode("split", [ms])} if method == "local" else {}
        a = run(
            method, params, dec.old, dec.decode("hybrid", args["hybrid"]), candidates
        )
    validate(a, len(x))
    return a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--method", choices=METHODS, default=None)
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("-o", "--out", type=Path)
    opt = p.parse_args()
    chosen = verify()
    method = opt.method or chosen
    torch.set_num_threads(1)
    y = decode(opt.file)
    spans = detect(y, method, opt.seed)
    data = dict(
        sample_rate=RATE,
        method=method,
        seed=opt.seed,
        segments=[
            dict(start_sample=a, stop_sample=b, start_time=a / RATE, stop_time=b / RATE)
            for a, b in spans
        ],
    )
    s = json.dumps(data, indent=2)
    if opt.out:
        with opt.out.open("x") as f:
            f.write(s + "\n")
    else:
        print(s)


if __name__ == "__main__":
    main()
