"""Recompute the comparison and paired intervals from bundled predictions using just NumPy."""

import csv, os, json, sys, itertools
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import metrics as m

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "results"
DEST = Path(os.getenv("REPORT", SRC))
SEEDS = (1701, 2903, 4709)
METHODS = "control merge split joint trees dense path hybrid guard local".split()


def read(p):
    return json.loads(p.read_text())


def verify():
    doc = read(SRC / "selection.json")
    for table in [doc["hashes"], read(SRC / "holdout.json")]:
        for path, h in table.items():
            assert m.sha(ROOT / path) == h, path
    for filename, entry in [
        ("validation.csv", "validation"),
        ("validation_predictions.jsonl.gz", "predictions"),
        ("validation_refs.jsonl.gz", "refs"),
    ]:
        assert m.sha(SRC / filename) == doc[entry]
    assert m.sha(SRC / "all_tracks.csv") == read(SRC / "pcm_check.json")["sha256"]
    extra = read(SRC / "supplement.json")
    for path, h in extra["hashes"].items():
        assert m.sha(ROOT / path) == h
    assert m.sha(SRC / "supplement.csv") == extra["validation"]
    params = {**doc["parameters"], **extra["parameters"]}
    assert set(params) == set(METHODS)
    grid = m.getcsv(SRC / "validation.csv") + m.getcsv(SRC / "supplement.csv")
    base = grid[0]
    for row in grid:

        def rel(k):
            return 0.5 * sum(
                float(row[k + a]) / float(base[k + a]) for a in ("mae", "p95")
            )

        cost = 0.5 * rel("") + sum(rel(c + "_") for c in "RLA") / 6
        bad = sum(
            max(0, float(base[k]) - float(row[k]) - lim)
            for k, lim in [("precision", 0.25), ("recall", 0.25), ("durf", 1)]
        )
        assert (
            abs(float(row["shortfall"]) - bad) < 1e-10
            and abs(float(row["objective"]) - cost) < 1e-10
        )
        assert (bad == 0) == bool(int(row["eligible"]))
    key = lambda r: (float(r["shortfall"]), round(float(r["objective"]), 12))
    for method in METHODS:
        rows = [r for r in grid if r["method"] == method]
        win = min(rows, key=key)
        assert win["family_pick"] == "1" and json.loads(win["params"]) == params[method]
    assert min(grid[:90], key=key)["method"] == doc["choice"]
    assert min(grid, key=key)["method"] == extra["choice"]
    return extra["choice"]


def predictions(stage):
    from guard import run

    buf = defaultdict(dict)
    opts = read(SRC / "supplement.json")["parameters"]
    for k, s, i, p in m.lines(SRC / f"{stage}_predictions.jsonl.gz"):
        if k in ("control", "hybrid"):
            buf[s, i][k] = p
        yield k, s, i, p
    for k, s, i, p in m.lines(SRC / f"{stage}_added.jsonl.gz"):
        buf[s, i][k] = p
    for (s, i), e in buf.items():
        for k, params in opts.items():
            assert (
                run(
                    k,
                    params,
                    e["control"],
                    e["hybrid"],
                    {opts["local"][1]: e["support"]},
                )
                == e[k]
            )
            yield k, s, i, e[k]


def load(stage):
    ts = {m.ident(t): t for t in m.lines(SRC / f"{stage}_refs.jsonl.gz")}
    assert len(ts) == {"fresh": 66, "test": 79}[stage]
    expected = set(itertools.product(METHODS, SEEDS, ts))
    scores = {}
    for key, s, i, pr in predictions(stage):
        expected.remove((key, s, i))
        scores[key, s, i] = m.score(ts[i], pr)
    assert not expected
    assert all(t["split"] == stage for t in ts.values())
    return ts, scores


def group(ts, scores, ids, label, pick):
    keys = list(itertools.product(METHODS, SEEDS))
    raw = {q: m.stack([scores[q + (i,)] for i in ids]) for q in keys}
    common = np.logical_and.reduce([np.isfinite(e[:, 0]) for a, e in raw.values()])
    pair = np.logical_and.reduce(
        [
            np.isfinite(e[:, 0])
            for (k, s), (a, e) in raw.items()
            if k in ("control", pick)
        ]
    )
    pooled = []
    runs = []
    for mask, scope in [
        (None, "all_matches"),
        (pair, "shared_choice_baseline"),
        (common, "shared_all_ten"),
    ]:
        for k in METHODS:
            if scope == "shared_choice_baseline" and k not in ("control", pick):
                continue
            by_seed = [m.stats(*raw[k, s], mask=mask) for s in SEEDS]
            prefix = dict(
                sample=label,
                scope=scope,
                method=k,
                selected=int(k == pick),
                seconds=sum(ts[i]["n"] for i in ids) / 16000,
            )
            pooled.append({**prefix, **m.agg(by_seed)})
            for seed, r in zip(SEEDS, by_seed):
                runs.append(dict(**prefix, seed=seed, **r))
    return pooled, runs


def boot_values(counts, errs, gidx, w):
    # For every sample use integer bootstrap multiplicities in increasing error order.
    # A prefix count selects the same two order statistics as np.quantile(method='linear').
    a = np.abs(errs.ravel())
    g = np.repeat(gidx, 2)
    keep = np.flatnonzero(np.isfinite(a))
    order = keep[np.argsort(a[keep])]
    a, g = a[order], g[order]
    n = w @ np.bincount(g, minlength=w.shape[1])
    mu = (w @ np.bincount(g, weights=a, minlength=w.shape[1])) / n
    q = 0.95 * (n - 1)
    k = np.floor(q).astype(np.int64)
    p = np.empty(len(w))
    for start in range(0, len(w), 96):
        z = slice(start, start + 96)
        c = np.cumsum(w[z][:, g], axis=1, dtype=np.int32)
        k0 = k[z, None]
        lo = np.argmax(c > k0, axis=1)
        hi = np.argmax(c > (k0 + 1), axis=1)
        p[z] = a[lo] + (a[hi] - a[lo]) * (q[z] - k[z])
    np.testing.assert_allclose([mu[0], p[0]], [a.mean(), np.percentile(a, 95)])
    if counts is None:
        return {"mae": mu, "p95": p}
    r, h, t, true, pred, over, split, merge = (w @ counts).T
    return dict(
        mae=mu,
        p95=p,
        recall=100 * t / r,
        precision=100 * t / h,
        durf=200 * over / (true + pred),
        splits=split,
        merges=merge,
        miss=r - t,
        extra=h - t,
        geometric_overlap=split + merge,
    )


def intervals(ts, scores, pick):
    rng = np.random.default_rng(58133)
    groups = sorted({(t["c"], t["who"]) for t in ts.values()})
    ns = Counter(c for c, s in groups)
    assert ns == dict(M=8, N=25)
    wt = np.column_stack(
        [rng.multinomial(n, np.ones(n) / n, size=10000) for c, n in sorted(ns.items())]
    )
    w = np.vstack([np.ones(len(groups), dtype=int), wt]).astype("i")
    ids = sorted(ts)
    ix = [groups.index((ts[i]["c"], ts[i]["who"])) for i in ids]
    gidx = np.repeat(ix, [len(ts[i]["ref"]) for i in ids])
    assert all(ix.count(j) == 2 for j in range(len(groups)))
    subset = list(dict.fromkeys(["control", pick]))
    ref_common = np.logical_and.reduce(
        [
            np.isfinite(m.stack([scores[k, s, i] for i in ids])[1][:, 0])
            for k in subset
            for s in SEEDS
        ]
    )
    out = []
    for scope in ("all_matches", "shared_choice_baseline"):
        values = {}
        for k in subset:
            runs = []
            for s in SEEDS:
                a = [scores[k, s, i] for i in ids]
                _, e = m.stack(a)
                cnt = np.zeros((len(groups), len(m.KEYS)), dtype="i8")
                np.add.at(cnt, ix, np.array([x for x, y in a]))
                if scope == "all_matches":
                    r = boot_values(cnt, e, gidx, w)
                else:
                    r = boot_values(None, e[ref_common], gidx[ref_common], w)
                runs.append(r)
            values[k] = {
                name: np.mean([r[name] for r in runs], axis=0) for name in runs[0]
            }
        for name, v in values[pick].items():
            b = values["control"][name]
            d = v - b
            lo, hi = np.percentile(d[1:], [2.5, 97.5])
            out.append(
                dict(
                    scope=scope,
                    method=pick,
                    metric=name,
                    baseline=b[0],
                    choice=v[0],
                    choice_minus_baseline=d[0],
                    lo95=lo,
                    hi95=hi,
                    draws=len(d) - 1,
                )
            )
            if name in ["mae", "p95"]:
                print(
                    scope,
                    name,
                    "change vs control",
                    *[round(x, 3) for x in [d[0], lo, hi]],
                )
    return out


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    pick = verify()
    print("Choice checked:", pick)
    allstats = []
    byseed = []
    for stage in ["fresh", "test"]:
        ts, scores = load(stage)
        sets = [("fresh" if stage == "fresh" else "replay", sorted(ts))]
        if stage == "test":
            sets.append(
                ("previous_primary", sorted(i for i, t in ts.items() if t["c"] == "R"))
            )
        for sample, idx in sets:
            p, r = group(ts, scores, idx, sample, pick)
            allstats.extend(p)
            byseed.extend(r)
            print(
                sample,
                len(idx),
                "tracks",
                sum(len(ts[i]["ref"]) for i in idx),
                "trials",
            )
            print(
                "method    mean   p95  split merge miss extra recall precision durF1  >500%"
            )
            for row in p:
                if row["scope"] == "all_matches":
                    print(
                        row["method"].ljust(9),
                        *[
                            round(row[x], 2)
                            for x in "mae p95 splits merges miss extra recall precision durf gt500".split()
                        ],
                    )
    m.makecsv(DEST / "averages.csv", allstats)
    m.makecsv(DEST / "runs.csv", byseed)
    if "--quick" not in sys.argv:
        fresh = load("fresh")
        out = []
        for k in dict.fromkeys([read(SRC / "selection.json")["choice"], pick]):
            print("Paired changes:", k, flush=True)
            out.extend(intervals(*fresh, k))
        m.makecsv(DEST / "paired.csv", out)


if __name__ == "__main__":
    main()
