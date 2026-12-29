"""Post-test diagnostic for the method with the smallest observed p95. No reselection."""

from report import DEST, load, intervals, m, SEEDS, METHODS
from score import intersect, score_one
import numpy as np


def main():
    ts, scores = load("fresh")
    m.makecsv(DEST / "guard_exploratory.csv", intervals(ts, scores, "guard"))
    # Withhold each cluster in turn. No model or thresholds change.
    groups = sorted({(t["c"], t["who"]) for t in ts.values()})
    rows = []
    for c, g in groups:
        ids = [i for i, t in ts.items() if (t["c"], t["who"]) != (c, g)]

        def calc(k):
            return m.agg([m.combine([scores[k, s, i] for i in ids]) for s in SEEDS])

        b = calc("control")
        for k in ("local", "merge", "guard"):
            a = calc(k)
            rows.append(
                dict(
                    exclude=g,
                    source=c,
                    method=k,
                    **{
                        key: a[key] - b[key]
                        for key in (
                            "mae",
                            "p95",
                            "splits",
                            "merges",
                            "recall",
                            "precision",
                            "durf",
                        )
                    },
                )
            )
    m.makecsv(DEST / "omit_one.csv", rows)


if __name__ == "__main__":
    main()
