"""Add a matched +10 dB condition to previously clean-only validation groups."""

from cache5 import *


def generate():
    for g in "AL":
        for s in d.available(g):
            who = s.split(":")[-1]
            q = d.loadjson(d.CACHE / g / (who + ".json"))
            if q["split"] != "val":
                continue
            p = FEAT / (g + "_" + who + ".json")
            if p.exists() and "noise" in js(p)["views"]:
                continue
            _, x = getattr(d, "make_" + g.lower())(s)
            y, shift, delta = d.signal(x, g + s, "noise")
            f = feat(y)
            ft = trainpath(g, who, "noise")
            np.savez(ft, **f)
            entry = dict(
                sha256=d.sha(y.tobytes()),
                spans=propose(f, len(y), "B"),
                shift=shift,
                delta=delta,
                feat=sha(ft),
            )
            d.writejson(TEMP / ("nv_" + who + ".json"), entry)
            print(g, who, flush=True)


def combine():
    for p in TEMP.glob("nv_*.json"):
        s = p.stem[3:]
        dest = FEAT / (("L" if s.isdigit() else "A") + "_" + s + ".json")
        r = js(dest)
        assert r["split"] == "val"
        r["views"]["noise"] = js(p)
        d.writejson(dest, r)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if "combine" in sys.argv:
        combine()
    else:
        generate()
