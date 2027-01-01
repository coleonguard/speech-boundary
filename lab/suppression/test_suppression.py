"""Check the published measurements offline without loading a pretrained model or audio."""

import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import HERE, ROOT, table
from .boundaries import ARMS, score
from .methods import METHODS, pcm
from .panel import NOISE, RATE, merge
from .uncertainty import intervals
from .voicebank import sisdr, summary

RESULTS = HERE / "results"


def read(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


class StudyChecks(unittest.TestCase):
    def same_csv(self, name, rows):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / name
            table(path, rows)
            self.assertEqual(path.read_bytes(), (RESULTS / name).read_bytes(), name)

    def test_metrics(self):
        ref = np.array([-1.0, 1.0, -1.0, 1.0])
        noise = np.array([0.5, 0.5, -0.5, -0.5])
        self.assertAlmostEqual(sisdr(ref, (ref + noise) * 0.25 + 4), 10 * np.log10(4))
        self.assertEqual(pcm(np.array([-2.0, 0.0, 2.0])).tolist(), [-32768, 0, 32767])
        self.assertEqual(merge([(5, 100), (2979, 3050), (5930, 6000)]), [[5, 3050], [5930, 6000]])

    def test_audio_pairs(self):
        with gzip.open(RESULTS / "voicebank.jsonl.gz", "rt") as f:
            groups = [json.loads(line) for line in f]
        tags = set()
        for block in groups:
            self.assertEqual(tuple(r["method"] for r in block), METHODS)
            self.assertEqual(len({(r["id"], r["samples"], r["condition"], r["snr_db"]) for r in block}), 1)
            r = block[0]
            tags.add((r["id"], r["condition"] == "clean"))
            if r["condition"] == "clean":
                self.assertAlmostEqual(r["stoi"], 1.0, places=4)
        self.assertEqual(len(tags), len(groups))
        noisy = {key for key, clean in tags if not clean}
        controls = {key for key, clean in tags if clean}
        self.assertTrue(controls < noisy)
        self.assertEqual((len(noisy), len(controls)), (824, 40))
        self.same_csv("voicebank.csv", summary([r for block in groups for r in block]))

    def test_boundary_holdout(self):
        prior = (ROOT / "lab/commercial/cohort.tsv").read_text().splitlines()
        units = [uid.split("-") for row in prior for uid in row.split("\t")[2].split() if "-" in uid]
        ids = set()
        stop = 0
        for row in read("cohort.csv"):
            ids.add(row["reader"])
            for key in ("clip_a", "clip_b"):
                reader, chapter, _ = row[key].split("-")
                self.assertEqual(row["reader"], reader)
                self.assertNotIn(reader, {u[0] for u in units})
                self.assertNotIn(chapter, {u[1] for u in units})
            self.assertGreaterEqual(int(row["noise_start_sample"]), stop)
            stop = int(row["noise_start_sample"]) + int(row["samples"])
        self.assertEqual(len(ids), 24)
        self.assertLessEqual(stop, 270 * RATE)
        rows = [json.loads(line) for line in (RESULTS / "predictions.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 99)
        actual = {(r["reader"], r["condition"]) for r in rows}
        expected = {(k, c) for k in ids for c in ("clean", *NOISE)} | {("none", c) for c in NOISE}
        self.assertEqual(actual, expected)
        refs = {r["reader"]: r["ref"] for r in rows}
        self.assertEqual(sum(map(len, refs.values())), 59)
        for r in rows:
            self.assertEqual(set(r["pred"]), set(ARMS))
            self.assertEqual(refs[r["reader"]], r["ref"])
        self.same_csv("boundaries.csv", score(rows))
        self.same_csv("paired.csv", intervals(rows))
        self.same_csv(
            "noise_only.csv",
            [
                {
                    "condition": r["condition"],
                    "method": k,
                    "detected_seconds": round(sum(b - a for a, b in r["pred"][k]) / RATE, 4),
                }
                for r in rows
                if r["reader"] == "none"
                for k in ARMS
            ],
        )

    def test_clock(self):
        rows = read("probe.csv")
        self.assertEqual([r["method"] for r in rows], list(METHODS))
        for r in rows:
            self.assertEqual(int(r["samples"]), 240096)
            self.assertLessEqual(abs(int(r["lag_samples"])), 2)
