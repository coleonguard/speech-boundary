"""Offline consistency checks for the published commercial run. No audio required."""

import csv
import json
import unittest
from collections import Counter

from prod import speech_boundary as worker

from . import HERE, data, digest, fetch

RESULTS = HERE / "results"


def rows(filename):
    with (RESULTS / filename).open() as f:
        return list(csv.DictReader(f))


def read(filename):
    return json.loads((RESULTS / filename).read_text())


class ReleaseTests(unittest.TestCase):
    def test_sources(self):
        ids = data.cohort()
        records = Counter((role, g.isdigit()) for role, g, units in ids)
        self.assertEqual(
            records,
            {
                ("train", True): 219,
                ("train", False): 12,
                ("val", True): 36,
                ("val", False): 3,
                ("test", True): 25,
                ("test", False): 8,
            },
        )
        self.assertEqual(len({g for _, g, _ in ids}), len(ids))
        expected = {
            "ami.zip",
            "librispeech_alignments.zip",
            "train-clean-100.tar.gz",
            "dev-clean.tar.gz",
            "dev-other.tar.gz",
        }
        for _, g, units in ids:
            if g.isdigit():
                for unit in units:
                    self.assertRegex(unit, "^" + g + r"-\d+-\d+$")
            else:
                self.assertRegex(g, r"^(?:ES|EN|IS|TS)\d{4}a$")
                self.assertEqual(units, [g])
                expected.add(g + ".wav")
        self.assertEqual(set(data.SOURCES), expected)
        for name in data.SOURCES:
            self.assertTrue(fetch.urls(name))
        with self.assertRaises(ValueError):
            fetch.urls("unapproved.zip")

    def test_overlap_rejected(self):
        for field in ("participant", "reader", "book", "project", "chapter", "series", "text"):
            samples = [{"role": s, "identity": {field: ["same"]}, "pcm": [s]} for s in ("train", "val")]
            with self.assertRaises(ValueError):
                data.audit(samples)
        with self.assertRaises(ValueError):
            data.audit([{"role": s, "identity": {}, "pcm": ["copy"]} for s in ("train", "test")])

    def test_frozen_models(self):
        fit = read("fit.json")
        chosen = read("selection.json")
        self.assertEqual(fit["sources"], digest(HERE / "sources.json"))
        self.assertEqual(fit["cohort"], digest(HERE / "cohort.tsv"))
        self.assertEqual(fit["audit"], digest(RESULTS / "audit.json"))
        audit = read("audit.json")
        self.assertEqual(audit["sources"], fit["sources"])
        self.assertEqual(audit["cohort"], fit["cohort"])
        self.assertEqual(
            sorted((r["role"], r["group"], r["items"]) for r in audit["tracks"]),
            sorted((role, g, len(units)) for role, g, units in data.cohort()),
        )
        self.assertEqual(fit["training_tracks"], 462)
        self.assertEqual(fit["shared_vad"], worker.VAD_SHA)
        self.assertEqual(chosen["fit"], digest(RESULTS / "fit.json"))
        self.assertEqual(chosen["validation"], digest(RESULTS / "validation.csv"))
        options = rows("validation.csv")
        self.assertEqual(len(options), 36)
        best = min(options, key=lambda r: (float(r["violation_pp"]), float(r["loss"])))
        manifest = worker.MODELS / "commercial/profile.json"
        self.assertEqual(digest(manifest), worker.PROFILES["commercial"])
        profile = json.loads(manifest.read_text())
        for k in ("sha256", "profile", "id", "seed"):
            self.assertEqual(profile[k], fit[k])
        for k, v in profile["decoder"].items():
            self.assertEqual(v, float(best[k]))
            self.assertEqual(v, chosen["selected"][k])
        for name, sha in profile["sha256"].items():
            self.assertEqual(sha, digest(manifest.parent / name))
            self.assertNotEqual(sha, digest(worker.MODELS / "research" / name))

    def test_paired_holdout(self):
        comparison = read("comparison.json")
        self.assertEqual(comparison["profiles"], worker.PROFILES)
        self.assertEqual(comparison["shared_vad"], worker.VAD_SHA)
        self.assertEqual(comparison["cohort"], digest(HERE / "cohort.tsv"))
        for key in ("heldout", "tracks"):
            self.assertEqual(comparison[key], digest(RESULTS / (key + ".csv")))
        tracks = rows("tracks.csv")
        ids = {(g, c) for s, g, _ in data.cohort() if s == "test" for c in ("mp3", "noise")}
        self.assertEqual(len(tracks), 2 * len(ids))
        for g, condition in ids:
            matched = [r for r in tracks if (r["group"], r["condition"]) == (g, condition)]
            self.assertEqual({r["profile"] for r in matched}, set(worker.PROFILES))
            self.assertEqual(len({(r["pcm_sha256"], r["ref"], r["common_matches"]) for r in matched}), 1)
        for summary in rows("heldout.csv"):
            if summary["slice"] == "overall":
                parts = [r for r in tracks if r["profile"] == summary["profile"]]
                for key in ("ref", "matched", "miss", "extra", "splits", "merges", "common_matches"):
                    self.assertEqual(int(summary[key]), sum(int(r[key]) for r in parts))


if __name__ == "__main__":
    unittest.main()
