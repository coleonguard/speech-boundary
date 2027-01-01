"""Run fixed enhancement methods on the public 48 kHz VoiceBank + DEMAND test pairs."""

import argparse
import io
import json
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import soundfile as sf
from pystoi import stoi

from . import BUILD, INPUTS, table
from .methods import METHODS, RATE, variants


def sisdr(clean, estimate):
    x, y = clean.astype(float), estimate.astype(float)
    x -= x.mean()
    y -= y.mean()
    if x @ x == 0:
        raise ValueError("Silent clean reference")
    speech = (x @ y) / (x @ x) * x
    error = y - speech
    return float(10 * np.log10(max(speech @ speech, 1e-15) / max(error @ error, 1e-15)))


@lru_cache(maxsize=2)
def archive(kind):
    return zipfile.ZipFile(INPUTS / f"{kind}_testset_wav.zip")


def read(kind, key):
    wav = archive(kind).read(f"{kind}_testset_wav/{key}.wav")
    x, sr = sf.read(io.BytesIO(wav), dtype="float32")
    if sr != RATE or x.ndim != 1:
        raise ValueError(f"Unexpected audio format for {key}")
    return x


def jobs():
    with zipfile.ZipFile(INPUTS / "logfiles.zip") as z:
        lines = z.read("log_testset.txt").decode().splitlines()
    rows = [line.split() for line in lines if line.strip()]
    if len(rows) != 824 or len({r[0] for r in rows}) != 824:
        raise ValueError("Unexpected test set")
    # Fixed negative controls. One clean recording from each speaker/noise/SNR cell.
    seen = set()
    for key, noise, snr in sorted(rows):
        yield key, noise, float(snr)
        cell = (key.split("_")[0], noise, snr)
        if cell not in seen:
            seen.add(cell)
            yield key, "clean", None


def trial(job):
    key, noise, snr = job
    clean = read("clean", key)
    x = clean if noise == "clean" else read("noisy", key)
    if x.shape != clean.shape:
        raise ValueError(f"Reference length differs for {key}")
    out = []
    for method, y in variants(x):
        value = float(stoi(clean, y, RATE, extended=False))
        if value < 1.0e-4 or not np.isfinite(value):
            raise ValueError(f"Invalid STOI on {key}, {method}")
        out.append(
            {
                "id": key,
                "condition": noise,
                "snr_db": snr,
                "method": method,
                "samples": len(y),
                "sisdr_db": None if noise == "clean" else sisdr(clean, y),
                "stoi": value,
                "level_db": float(20 * np.log10(max(np.linalg.norm(y), 1e-10) / np.linalg.norm(clean))),
            }
        )
    return out


def summary(rows):
    all_stats = []
    for field, subsets in [
        ("panel", ["noisy", "clean"]),
        ("condition", sorted({v["condition"] for v in rows} - {"clean"})),
        ("snr_db", sorted({v["snr_db"] for v in rows if v["snr_db"] is not None})),
        ("speaker", ["p232", "p257"]),
    ]:
        for label in subsets:
            selected = [v for v in rows if (v["condition"] == "clean") == (label == "clean")]
            if field == "speaker":
                selected = [v for v in selected if v["id"].startswith(label + "_")]
            elif field != "panel":
                selected = [v for v in selected if v[field] == label]
            groups = {name: [r for r in selected if r["method"] == name] for name in METHODS}
            ids = [r["id"] for r in groups["raw"]]
            if not ids or len(set(ids)) != len(ids):
                raise ValueError("Missing or duplicate trials")
            for method, g in groups.items():
                if [r["id"] for r in g] != ids:
                    raise ValueError("Unpaired results")
                score = np.array([r["stoi"] for r in g])
                change = score - np.array([r["stoi"] for r in groups["raw"]])
                level = np.array([r["level_db"] for r in g])
                item = {
                    "group": field,
                    "slice": label,
                    "method": method,
                    "n": len(g),
                    "si_sdr_db": None,
                    "delta_db": None,
                    "improved_pct": None,
                    "stoi": round(float(score.mean()), 5),
                    "delta_stoi": round(float(change.mean()), 5),
                    "stoi_drop_gt_003_pct": round(float(100 * np.mean(change < -0.03)), 2),
                    "median_level_db": round(float(np.median(level)), 3),
                }
                if label != "clean":
                    db = np.array([r["sisdr_db"] for r in g])
                    delta = db - np.array([r["sisdr_db"] for r in groups["raw"]])
                    item.update(
                        si_sdr_db=round(float(db.mean()), 4),
                        delta_db=round(float(delta.mean()), 4),
                        improved_pct=round(float(100 * np.mean(delta > 0)), 2) if method != "raw" else None,
                    )
                all_stats.append(item)
    return all_stats


def main(workers, resume):
    dest = BUILD / "voicebank.jsonl"
    done = {}
    if resume and dest.exists():
        for line in dest.read_text().splitlines():
            group = json.loads(line)
            done[group[0]["id"], group[0]["condition"]] = group
    full = list(jobs())
    missing = [job for job in full if job[:2] not in done]
    with dest.open("a" if resume else "w") as f, ProcessPoolExecutor(workers) as pool:
        for block in pool.map(trial, missing):
            print(json.dumps(block, allow_nan=False), file=f, flush=True)
            done[block[0]["id"], block[0]["condition"]] = block
            if len(done) % 25 == 0:
                print(len(done), "of", len(full), flush=True)
    rows = [v for job in full for v in done[job[:2]]]
    table(BUILD / "voicebank.csv", summary(rows))
    print(Counter(v["condition"] for v in rows if v["method"] == "raw"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--resume", action="store_true", help="Reuse partial results only with unchanged code and inputs"
    )
    args = parser.parse_args()
    main(args.jobs, args.resume)
