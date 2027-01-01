"""Join the two production passes and calculate bypass rates and paired quality changes."""

import argparse
import csv
from pathlib import Path

import numpy as np

from prod.suppression import _decision

from .. import table
from .evaluate import input_pcm
from .prepare import DIR

RESULTS = Path(__file__).resolve().parent / "results"
METRICS = ("signal", "background", "overall")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def collect(reuse_reference=False):
    if reuse_reference:
        # Only reuse the unprocessed and forced scores. Always read new auto results.
        forced = [dict(r, split="dev") for r in read(RESULTS / "development.csv")]
        forced += [dict(r, split="test") for r in read(RESULTS / "trials.csv")]
    else:
        forced = read(DIR / "forced.csv")
    auto = read(DIR / "auto.csv")
    if len({r["id"] for r in forced}) != len(forced):
        raise ValueError("Duplicate forced recordings")
    if len(forced) != 516 or len(auto) != 380:
        raise ValueError("Incomplete comparisons")
    by_id = {r["id"]: r for r in auto}
    trials = []
    dev = []
    for r in forced:
        if r["split"] == "dev":
            reason, db = _decision(input_pcm(r), 16000, "auto", 1.0, 41.0)
            dev.append(
                {k: r[k] for k in ("id", "group", "category", "raw_background")}
                | {"range_db": db, "reason": reason}
            )
            continue
        row = by_id.pop(r["id"])
        if reuse_reference and r["range_db"] != row["range_db"]:
            raise ValueError(f"Original contrast changed for {r['id']}")
        item = {k: r[k] for k in ("id", "group", "category", "scene")} | {
            "range_db": row["range_db"],
            "reason": row["reason"],
            "unchanged": row["unchanged"],
        }
        for field in METRICS:
            original = float(r["raw_" + field])
            wet = float(r["wet_" + field])
            actual = float(row["auto_" + field])
            expected = wet if row["reason"] == "noise" else original
            if not np.isclose(expected, actual, rtol=0, atol=1.0e-5):
                raise ValueError(f"Unexpected routing for {r['id']} {field}")
            for key, value in (("raw", original), ("wet", wet), ("auto", actual)):
                item[key + "_" + field] = round(value, 6)
        trials.append(item)
    return trials, dev


def subsets(rows):
    field = [r for r in rows if r["category"] != "clean"]
    yield "audiobooks", [r for r in rows if r["category"] == "clean"]
    yield "field", field
    yield "field_low", [r for r in field if float(r["raw_background"]) <= 3]
    yield "field_middle", [r for r in field if 3 < float(r["raw_background"]) < 3.8]
    yield "field_high", [r for r in field if float(r["raw_background"]) >= 3.8]
    for k in ("english", "emotional"):
        yield k, [r for r in field if r["category"] == k]
    for scene in sorted({r["scene"] for r in field}):
        selected = [r for r in field if r["scene"] == scene]
        if len(selected) >= 8:
            yield scene, selected


def summarize(rows):
    summary = []
    for name, items in subsets(rows):
        groups = sorted({r["group"] for r in items})
        unchanged = np.array([int(r["unchanged"]) for r in items])
        applied = np.array([r["reason"] == "noise" for r in items])
        if not unchanged[~applied].all():
            raise ValueError("Audio changed during bypass")
        group = np.array([groups.index(r["group"]) for r in items])
        n = len(groups)
        weights = np.random.default_rng(1701).multinomial(n, np.full(n, 1 / n), size=5000)
        lo, hi = np.percentile(
            100 * (weights @ np.bincount(group, weights=~applied)) / (weights @ np.bincount(group)),
            [2.5, 97.5],
        )
        data = {
            "panel": name,
            "clips": len(items),
            "contributors": n,
            "applied": int(applied.sum()),
            "bypassed": int((~applied).sum()),
            "bypass_pct": round(100 * float((~applied).mean()), 2),
            "low_pct": round(float(lo), 2),
            "high_pct": round(float(hi), 2),
        }
        for metric in METRICS:
            for mode in ("raw", "wet", "auto"):
                key = mode + "_" + metric
                data[key] = round(float(np.mean([float(r[key]) for r in items])), 4)
        summary.append(data)
    return summary


def sweep(rows):
    clean = [r for r in rows if r["category"] == "clean"]
    low = [r for r in rows if r["category"] != "clean" and float(r["raw_background"]) <= 3]
    high = [r for r in rows if r["category"] != "clean" and float(r["raw_background"]) >= 3.8]
    return [
        {
            "threshold": t,
            "clean_bypassed": sum(float(r["range_db"]) >= t for r in clean),
            "clean_n": len(clean),
            "low_applied": sum(float(r["range_db"]) < t for r in low),
            "low_n": len(low),
            "high_bypassed": sum(float(r["range_db"]) >= t for r in high),
            "high_n": len(high),
        }
        for t in (36, 38, 39, 40, 41, 42, 43, 44, 46)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse-reference",
        action="store_true",
        help="Use published input and forced scores with fresh auto runs",
    )
    test, dev = collect(**vars(parser.parse_args()))
    table(DIR / "trials.csv", test)
    table(DIR / "development.csv", dev)
    table(DIR / "calibration.csv", sweep(dev))
    table(DIR / "summary.csv", summarize(test))
