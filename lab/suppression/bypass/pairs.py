"""Apply the fixed routing rule to both sides of the published VoiceBank test pairs."""

import gzip
import json

import numpy as np

from prod.suppression import _decision

from .. import HERE, table
from ..methods import RATE, pcm
from ..voicebank import read
from .prepare import DIR


def route():
    rows = []
    with gzip.open(HERE / "results/voicebank.jsonl.gz", "rt") as f:
        for line in f:
            arms = {r["method"]: r for r in json.loads(line)}
            raw = arms["raw"]
            if raw["condition"] == "clean":
                continue
            ident = raw["id"]

            def check(variant, key=ident):
                return _decision(pcm(read(variant, key)), RATE, "auto", 1.0, 41.0)

            clean, cc = check("clean")
            noisy, nc = check("noisy")
            selected = arms["df3"] if noisy == "noise" else raw
            rows.append(
                {
                    "clip": ident,
                    "snr_db": raw["snr_db"],
                    "clean_action": clean,
                    "clean_range_db": cc,
                    "noisy_action": noisy,
                    "noisy_range_db": nc,
                    "delta_db": round(selected["sisdr_db"] - raw["sisdr_db"], 5),
                    "delta_stoi": round(selected["stoi"] - raw["stoi"], 6),
                }
            )
    if len(rows) != 824:
        raise ValueError("Incomplete pairs")
    table(DIR / "pairs.csv", rows)
    for n in ("all", 2.5, 7.5, 12.5, 17.5):
        subset = [r for r in rows if n == "all" or r["snr_db"] == n]
        print(
            n,
            len(subset),
            sum(r["clean_action"] != "noise" for r in subset),
            sum(r["noisy_action"] == "noise" for r in subset),
            [round(float(np.mean([r[k] for r in subset])), 5) for k in ("delta_db", "delta_stoi")],
        )


if __name__ == "__main__":
    route()
