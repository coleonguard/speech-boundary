"""Post hoc scoring only. Unmatched references remain missing, never zero-penalized or imputed."""

import gzip, json, csv, hashlib
from pathlib import Path
import numpy as np
from collections import defaultdict
from score import score_one
from dataclasses import dataclass

KEYS = "ref pred matched truth hyp covered splits merges".split()


def score(t, pr):
    st, rows = score_one(t["who"], t["n"], t["ref"], pr)
    v = np.array([[r["on_ms"], r["off_ms"]] for r in rows], float)
    z = np.array(
        [
            st[k]
            for k in (
                "n_ref",
                "n_pred",
                "n_match",
                "truth",
                "hyp",
                "covered",
                "splits",
                "merges",
            )
        ],
        np.int64,
    )
    return z, v


def stats(z, err, mask=None):
    n, m, h, tr, pr, over, split, merge = z
    matched = np.isfinite(err[:, 0])
    assert len(err) == n and matched.sum() == h
    if mask is not None:
        assert np.all(~mask | matched)
        matched = mask
    pair = err[matched]
    x = np.abs(pair)
    median, p90, p95, p99 = np.percentile(x, [50, 90, 95, 99])
    tab = {k: int(w) for k, w in zip(KEYS, z)}
    tab.update(
        mae=x.mean(),
        p95=p95,
        median=median,
        p90=p90,
        p99=p99,
        miss=n - h,
        extra=m - h,
        recall=100 * h / n,
        precision=100 * h / m,
        segf=200 * h / (n + m),
        durf=200 * over / (tr + pr),
        evaluated=len(x),
        gt500=100 * (x > 500).mean(),
        within40=100 * (x <= 40).mean(),
        geometric_overlap=split + merge,
        inward40=100 * ((pair[:, 0] > 40) | (pair[:, 1] < -40)).mean(),
    )
    for j, k in enumerate(("start", "stop")):
        tab[k + "_mae"] = x[:, j].mean()
        tab[k + "_p95"] = np.percentile(x[:, j], 95)
        tab[k + "_bias"] = np.median(pair[:, j])
    return tab


def agg(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def stack(trials):
    return np.sum([a for a, b in trials], axis=0), np.concatenate(
        [b for a, b in trials]
    )


def combine(trials):
    return stats(*stack(trials))


def lines(p):
    with gzip.open(p, "rt") as f:
        yield from map(json.loads, f)


def ident(t):
    return t["c"] + "_" + t["who"] + "_" + t["condition"]


def record(t):
    return {key: t[key] for key in ("c", "condition", "who", "ref", "n", "split")}


def writejs(f, doc):
    f.write(json.dumps(doc, separators=(",", ":")) + "\n")


def getcsv(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def makecsv(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
