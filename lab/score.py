"""Interval scoring without a forgiveness collar. Compare half-open integer spans."""

from collections import Counter

import numpy as np


def validate(rows, n):
    last = 0
    for a, b in rows:
        if not last <= a < b <= n:
            raise ValueError(f"out of order, overlapping or out of bounds: {(a, b)}")
        last = b


def intersect(ref, pred):
    i = j = 0
    overlap = 0
    pairs = []
    while i < len(ref) and j < len(pred):
        a, b = ref[i]
        c, d = pred[j]
        v = max(0, min(b, d) - max(a, c))
        overlap += v
        if v > 0:
            pairs.append((v / (max(b, d) - min(a, c)), i, j))
        if b <= d:
            i += 1
        else:
            j += 1
    return overlap, pairs


def count_edges(a, b, tol):
    # Sorted one-to-one matches for same-type endpoints within a fixed tolerance.
    i = j = m = 0
    while i < len(a) and j < len(b):
        if a[i] < b[j] - tol:
            i += 1
        elif b[j] < a[i] - tol:
            j += 1
        else:
            m += 1
            i += 1
            j += 1
    return m


def score_one(name, n, ref, pred):
    validate(ref, n)
    validate(pred, n)
    overlap, pairs = intersect(ref, pred)
    matched = {}
    used = set()
    for v, i, j in sorted(pairs, key=lambda p: (-p[0], p[1], p[2])):
        if v >= 0.5 and i not in matched and j not in used:
            matched[i] = j
            used.add(j)
    T = sum(b - a for a, b in ref)
    P = sum(d - c for c, d in pred)
    stats = {
        "n_ref": len(ref),
        "n_pred": len(pred),
        "n_match": len(matched),
        "length": n,
        "truth": T,
        "hyp": P,
        "covered": overlap,
        "merges": sum(x > 1 for x in Counter(j for _, _, j in pairs).values()),
        "splits": sum(x > 1 for x in Counter(i for _, i, _ in pairs).values()),
    }
    for tol in (20, 1000 / 30, 50, 100):
        stats[f"edge_{tol:.0f}"] = sum(
            count_edges([q[t] for q in ref], [q[t] for q in pred], tol * 16)
            for t in (0, 1)
        )
    rows = []
    for i, (a, b) in enumerate(ref):
        j = matched.get(i)
        entry = {
            "file": name,
            "ref_i": i,
            "start": a,
            "stop": b,
            "pred_i": j,
            "on_ms": None,
            "off_ms": None,
        }
        if j is not None:
            c, d = pred[j]
            entry.update(on_ms=(c - a) / 16, off_ms=(d - b) / 16)
        rows.append(entry)
    return stats, rows


def aggregate(records):
    s = {k: sum(r[0][k] for r in records) for k in records[0][0]}
    rows = [d for _, items in records for d in items if d["pred_i"] is not None]
    truth = s["truth"]
    hyp = s["hyp"]
    n = s["n_ref"]
    m = s["n_pred"]
    hits = s["n_match"]
    ratio = lambda a, b: round(100 * a / b, 3) if b else None
    rep = {
        "ref": n,
        "pred": m,
        "matched": hits,
        "unmatched_ref": n - hits,
        "unmatched_pred": m - hits,
        "merges": s["merges"],
        "splits": s["splits"],
        "segment_f1": ratio(2 * hits, n + m),
        "duration_f1": ratio(2 * s["covered"], truth + hyp),
        "speech_miss_pct": ratio(truth - s["covered"], truth),
        "false_ms": (hyp - s["covered"]) / 16,
        "false_alarm_pct": ratio(hyp - s["covered"], s["length"] - truth),
    }
    for label in ("20", "33", "50", "100"):
        rep["edge_f1_" + label] = ratio(s["edge_" + label], n + m)
    for key in ("on", "off"):
        z = np.array([d[key + "_ms"] for d in rows])
        for name, values, p in [
            ("bias", z, 50),
            ("abs50", abs(z), 50),
            ("abs95", abs(z), 95),
        ]:
            rep[key + "_" + name + "_ms"] = (
                round(float(np.percentile(values, p)), 3) if len(z) else None
            )
    rep["both_30fps_n"] = sum(
        max(abs(d["on_ms"]), abs(d["off_ms"])) <= 1000 / 30 for d in rows
    )
    rep["both_30fps_pct"] = ratio(rep["both_30fps_n"], n)
    rep["late_start_gt40"] = sum(d["on_ms"] > 40 for d in rows)
    rep["early_end_gt40"] = sum(d["off_ms"] < -40 for d in rows)
    rep["inward_gt40"] = sum(d["on_ms"] > 40 or d["off_ms"] < -40 for d in rows)
    return rep
