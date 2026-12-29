"""Generate pause candidates from bidirectional speech scores and score each valley with acoustic context."""

import sys, os, time
from functools import lru_cache
import numpy as np
from scipy.special import expit
from cache5 import BASE, OUT, SEEDS, trainpath, js, sha, d, records, features, uid
from front import track
from segments import post
import lock


def overseg(f, n):
    t = np.arange(80, n + 80, 160, dtype=np.int32)
    prob = (track(f["silero"], t) + track(f["rev"], n - t)) * 0.5
    return post(prob, 160, n, 0.58, 0.50, 50, 60)


def gap_features(f, n, pr):
    ab = np.asarray(pr, dtype=np.int64).reshape(-1, 2)
    x = ab[:-1, 1]
    y = ab[1:, 0]
    dur = y - x
    mid = (x + y) // 2
    fields = [
        np.log1p(dur / 16),
        np.log1p((x - ab[:-1, 0]) / 16),
        np.log1p((ab[1:, 1] - y) / 16),
    ]
    spec = f["spec"][:, :9].astype("f")
    q = np.percentile(spec[::10], [8, 40, 90], axis=0)

    def vals(t):
        a = track(f["silero"], t)
        b = track(f["rev"], n - t)
        e = spec[((t + 40) // 80).clip(0, len(spec) - 1)]
        return a, b, e

    # Subsample the proposed silence and two flanking speech windows.
    u = np.linspace(0.03, 0.97, 21)[None, :]
    a, b, e = vals((x[:, None] + dur[:, None] * u).round().astype(int))
    for p in (a, b, (a + b) * 0.5):
        fields.extend(
            [p.min(1), p.mean(1), p[:, 10], (p < 0.2).mean(1), (p < 0.65).mean(1)]
        )
    floor = e.mean(1)
    fields.extend(
        [floor[:, -1], e[:, :, -1].std(1), e[:, :, -1].min(1), e[:, :, -1].max(1)]
    )
    for r in q:
        fields.extend([floor[:, -1] - r[-1], np.mean(abs(floor - r), axis=1)])
    for g in [q[0, -1], q[2, -1], q[2, -1] - q[0, -1]]:
        fields.append(np.full(len(x), g))
    for l in (x - 1600, y + 1600, mid):
        a, b, e = vals(l[:, None] + np.arange(-1600, 1600, 160))
        fields.extend(
            [
                a.mean(1),
                b.mean(1),
                abs(a - b).mean(1),
                e[:, :, -1].mean(1) - floor[:, -1],
                e[:, :, -1].std(1),
                e[:, :, -1].max(1) - floor[:, -1],
            ]
        )
    for l in (x, y):
        a, b, e = vals(l[:, None] + np.arange(-3840, 3841, 480))
        fields.extend(
            [np.mean(z, axis=1) for z in ((a + b) * 0.5 < 0.40, (a + b) * 0.5 < 0.15)]
        )
        en = e[:, :, -1]
        for frac in [0.15, 0.32]:
            fields.append(np.mean(en < q[0, -1] + frac * (q[2, -1] - q[0, -1]), axis=1))
    return np.column_stack(fields).astype("f")


def labels(q, rows):
    rr = np.asarray(rows, dtype=int).reshape(-1, 2)
    gaps = np.column_stack([rr[:-1, 1], rr[1:, 0]])
    m = gaps.mean(1)
    answer = np.zeros(len(q) - 1, dtype=np.int32)
    if not len(m):
        return answer
    # At most one positive candidate for a true gap, selected by maximum gap overlap.
    best = {}
    for i, ((_, a), (b, _)) in enumerate(zip(q, q[1:])):
        mid = (a + b) / 2
        j = np.searchsorted(m, mid)
        for k in (j - 1, j):
            if not 0 <= k < len(m):
                continue
            l, r = gaps[k]
            overlap = min(r, b) - max(l, a)
            if overlap <= 0 or not (a <= m[k] <= b or l <= mid <= r):
                continue
            score = (overlap / (max(r, b) - min(l, a)), -abs(mid - m[k]), i)
            if k not in best or score > best[k]:
                best[k] = score
    for _, _, i in best.values():
        answer[i] = 1
    return answer


def joinby(spans, keep):
    out = []
    for i, (a, b) in enumerate(spans):
        if i and not keep[i - 1]:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def name(seed):
    return BASE / "weights" / f"gap-{seed}.npz"


@lru_cache(None)
def forest(seed):
    with np.load(name(seed)) as z:
        return z["bias"], z["nodes"]


def probability(seed, X):
    bias, trees = forest(seed)
    y = np.repeat(bias, len(X)).astype("d")
    active = np.arange(len(X))
    for tree in trees:
        node = np.zeros(len(X), np.int32)
        for k in range(6):
            arr = tree[node]
            nxt = np.where(
                X[active, arr[:, 0].astype("i")] <= arr[:, 1], arr[:, 2], arr[:, 3]
            ).astype("i")
            if np.array_equal(nxt, node):
                break
            node = nxt
        y += tree[node, 4]
    return expit(y)


def train():
    from sklearn.ensemble import HistGradientBoostingClassifier

    lock.checklock()
    assert not (OUT / "selection.json").exists()
    data = []
    paths = {}
    for r in records("train"):
        assert r["c"] in "ALR"
        p = trainpath(r["c"], r["who"], r["condition"])
        assert sha(p) == r["feat"]
        f = features(r)
        paths[uid(r)] = r["feat"]
        pr = overseg(f, r["n"])
        if len(pr) < 2:
            continue
        X = gap_features(f, r["n"], pr)
        y = labels(pr, r["ref"])
        data.append((X, y, np.full(len(y), 2.5 if r["c"] == "R" else 1.0)))
    assert len(paths) == 474
    X, y, w = [np.concatenate(v) for v in zip(*data)]
    print("Pause classifier", X.shape, y.sum(), flush=True)
    for seed in SEEDS:
        learner = HistGradientBoostingClassifier(
            max_iter=105,
            max_leaf_nodes=20,
            max_depth=6,
            learning_rate=0.065,
            l2_regularization=2.0,
            max_features=0.80,
            early_stopping=False,
            random_state=seed,
        )
        learner.fit(X, y, sample_weight=w)
        buf = np.zeros((len(learner._predictors), 39, 5), float)
        for j, holder in enumerate(learner._predictors):
            for i, v in enumerate(holder[0].nodes):
                buf[j, i] = (
                    [0, 0, i, i, v["value"]]
                    if v["is_leaf"]
                    else [
                        v["feature_idx"],
                        v["num_threshold"],
                        v["left"],
                        v["right"],
                        0,
                    ]
                )
        np.savez_compressed(
            name(seed), bias=learner._baseline_prediction[0, 0], nodes=buf
        )
        diff = np.max(abs(probability(seed, X) - learner.predict_proba(X)[:, 1]))
        assert diff < 1e-8, diff
        d.writejson(
            name(seed).with_suffix(".json"),
            dict(
                n=len(X),
                positive=int(y.sum()),
                seed=seed,
                checkpoint=sha(name(seed)),
                max_export_difference=float(diff),
                manifest=sha(OUT / "holdout.json"),
            ),
        )
        print("verified tree export", seed, diff, flush=True)


if __name__ == "__main__":
    train()
