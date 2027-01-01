"""Paired percentile intervals for the noisy boundary panel, conditional on the three backgrounds."""

import json

import numpy as np

from lab.score import score_one

from . import BUILD, table
from .boundaries import ARMS, NOISE


def statistics(groups, method, weights):
    counts, errors, owners = [], [], []
    for i, trials in enumerate(groups):
        records = [score_one(r["reader"], r["n"], r["ref"], r["pred"][method]) for r in trials]
        counts.append(
            [
                sum(m[k] for m, _ in records)
                for k in ("n_ref", "n_pred", "n_match", "edge_50", "splits", "merges")
            ]
        )
        for _, matches in records:
            for label in matches:
                if label["pred_i"] is not None:
                    errors.extend([abs(label["on_ms"]), abs(label["off_ms"])])
                    owners.extend([i, i])
    ref, pred, match, edge, splits, merges = (weights @ np.array(counts)).T
    # Exact linear percentile on pooled endpoints. Each draw gives both
    # endpoints of each match the multiplicity of the source reader.
    order = np.argsort(errors)
    values = np.array(errors)[order]
    w = weights[:, np.array(owners)[order]]
    n = w.sum(axis=1)
    if not np.all(n > 0):
        raise ValueError("A draw has no matched endpoints")
    cdf = w.cumsum(axis=1)
    rank = (n - 1) * 0.95
    low = values[np.argmax(cdf > np.floor(rank)[:, None], axis=1)]
    high = values[np.argmax(cdf > np.ceil(rank)[:, None], axis=1)]
    return {
        "segment_f1_pp": 200 * match / (ref + pred),
        "edge_f1_50_pp": 100 * edge / (ref + pred),
        "mae_ms": (w @ values) / n,
        "p95_ms": low + (rank % 1) * (high - low),
        "splits": splits,
        "merges": merges,
    }


def intervals(rows, draws=5000):
    ids = sorted({r["reader"] for r in rows} - {"none"})
    groups = [[r for r in rows if r["reader"] == reader and r["condition"] in NOISE] for reader in ids]
    if len(ids) != 24 or any(sorted(x["condition"] for x in g) != sorted(NOISE) for g in groups):
        raise ValueError("Incomplete reader panel")
    k = len(ids)
    rng = np.random.default_rng(1701)
    weights = np.vstack([np.ones(k, dtype=int), rng.multinomial(k, np.full(k, 1 / k), size=draws)])
    baseline = statistics(groups, "raw", weights)
    out = []
    for method in ARMS[1:]:
        for metric, scores in statistics(groups, method, weights).items():
            diff = scores - baseline[metric]
            lo, hi = np.percentile(diff[1:], [2.5, 97.5])
            out.append(
                {
                    "method": method,
                    "metric": metric,
                    "change": round(float(diff[0]), 3),
                    "lower": round(float(lo), 3),
                    "upper": round(float(hi), 3),
                }
            )
    return out


if __name__ == "__main__":
    data = [json.loads(line) for line in (BUILD / "predictions.jsonl").read_text().splitlines()]
    table(BUILD / "paired.csv", intervals(data))
