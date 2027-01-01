"""Run the released detector with auto routing on the earlier, controlled timing panel."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lab.score import aggregate, score_one
from prod.speech_boundary import detect

from .. import HERE, table
from ..boundaries import NOISE, mix
from .prepare import DIR


def run(r):
    x, ref = mix(r["reader"], r["condition"])
    if ref != r["ref"] or len(x) != r["n"]:
        raise ValueError("Reconstructed panel differs from saved inputs")
    result = detect(x, profile="commercial", suppression="auto")
    r["pred"]["auto"] = [[s["start_sample"], s["stop_sample"]] for s in result["segments"]]
    meta = result["suppression"]
    r["route"] = "df3" if meta["applied"] else "raw"
    r["range_db"] = meta["range_db"]
    return r


def summarize(rows):
    out = []
    for name in ("clean", "all-noisy", *NOISE):
        trials = [
            r for r in rows if r["condition"] == name or (name == "all-noisy" and r["condition"] in NOISE)
        ]
        for method in ("raw", "df3", "auto"):
            results = [score_one(r["reader"], r["n"], r["ref"], r["pred"][method]) for r in trials]
            stats = aggregate(results)
            err = [
                abs(q[k])
                for _, pairs in results
                for q in pairs
                if q["pred_i"] is not None
                for k in ("on_ms", "off_ms")
            ]
            applied = sum((r["route"] if method == "auto" else method) == "df3" for r in trials)
            out.append(
                {
                    "group": name,
                    "method": method,
                    "trials": len(trials),
                    "applied": applied,
                    **{
                        k: stats[k]
                        for k in ("ref", "matched", "segment_f1", "edge_f1_50", "splits", "merges")
                    },
                    "mae_ms": round(float(np.mean(err)), 3),
                    "p95_ms": round(float(np.percentile(err, 95)), 3),
                }
            )
    return out


def main(jobs):
    prev = (HERE / "results/predictions.jsonl").read_text().splitlines()
    inputs = [r for r in map(json.loads, prev) if r["reader"] != "none"]
    with ProcessPoolExecutor(jobs) as pool:
        rows = list(pool.map(run, inputs))
    table(DIR / "cuts.csv", summarize(rows))
    (DIR / "routes.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "reader": r["reader"],
                    "condition": r["condition"],
                    "range_db": r["range_db"],
                    "route": r["route"],
                    "auto": r["pred"]["auto"],
                },
                separators=(",", ":"),
            )
            + "\n"
            for r in rows
        )
    )
    print(
        len(rows), "trials,", sum(r["pred"]["auto"] == r["pred"][r["route"]] for r in rows), "exact matches"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=2)
    main(cli.parse_args().jobs)
