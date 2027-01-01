"""Recreate published routing, quality and timing summaries without any raw media."""

import json
import tempfile
import unittest
from pathlib import Path

from .. import HERE, table
from .cuts import summarize as cuts
from .report import METRICS, RESULTS, read, summarize, sweep


class BypassTests(unittest.TestCase):
    def check_table(self, name, rows):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / name
            table(p, rows)
            self.assertEqual(p.read_bytes(), (RESULTS / name).read_bytes(), name)

    def test_group_disjoint_and_routes(self):
        test = read(RESULTS / "trials.csv")
        dev = read(RESULTS / "development.csv")
        self.assertEqual((len(dev), len(test)), (136, 380))
        self.assertEqual(len({r["id"] for r in dev + test}), 516)
        self.assertFalse({r["group"] for r in dev} & {r["group"] for r in test})
        for rows, expected in ((dev, [7, 4]), (test, [21, 12])):
            self.assertEqual(
                [len({r["group"] for r in rows if (r["category"] == "clean") == c}) for c in (False, True)],
                expected,
            )
            changed = []
            for r in rows:
                original = float(r["range_db"]) < 41
                current = r["reason"] == "noise"
                if current != original:
                    self.assertTrue(current)
                    self.assertNotEqual(r["category"], "clean")
                    self.assertLessEqual(float(r["raw_background"]), 3)
                    changed.append(r["id"])
            self.assertEqual(len(changed), 3 if rows is dev else 2)
        for r in test:
            apply = r["reason"] == "noise"
            if not apply:
                self.assertEqual(int(r["unchanged"]), 1)
            for k in METRICS:
                self.assertAlmostEqual(
                    float(r["auto_" + k]), float(r[("wet_" if apply else "raw_") + k]), places=5
                )
        self.check_table("summary.csv", summarize(test))
        self.check_table("calibration.csv", sweep(dev))

    def test_overlap_controls(self):
        readers = {r["id"]: r["group"] for r in read(RESULTS / "trials.csv") if r["category"] == "clean"}
        rows = read(RESULTS / "overlap.csv")
        self.assertEqual(len(rows), 3 * len(readers))
        for sir, detected in ((5, 42), (10, 41), (15, 36)):
            panel = [r for r in rows if int(r["sir_db"]) == sir]
            for role in ("target", "other"):
                self.assertCountEqual([r[role] for r in panel], list(readers))
            self.assertEqual(sum(r["trigger"] != "bypass" for r in panel), detected)
            for r in panel:
                self.assertNotEqual(readers[r["target"]], readers[r["other"]])
                self.assertEqual(r["trigger"] != "bypass", float(r["range_db"]) < 41)

    def test_cut_tables(self):
        prev = [json.loads(l) for l in (HERE / "results/predictions.jsonl").read_text().splitlines()]
        rows = [r for r in prev if r["reader"] != "none"]
        entries = [json.loads(l) for l in (RESULTS / "routes.jsonl").read_text().splitlines()]
        self.assertEqual(len(entries), 96)
        for r, a in zip(rows, entries, strict=True):
            self.assertEqual((r["reader"], r["condition"]), (a["reader"], a["condition"]))
            r["route"] = a["route"]
            r["pred"]["auto"] = a["auto"]
            self.assertEqual(r["pred"][r["route"]], a["auto"])
        self.check_table("cuts.csv", cuts(rows))

    def test_paired_routes(self):
        pairs = read(RESULTS / "pairs.csv")
        self.assertEqual(len({r["clip"] for r in pairs}), 824)
        for r in pairs:
            for which in ("clean", "noisy"):
                self.assertEqual(r[which + "_action"] == "noise", float(r[which + "_range_db"]) < 41)
            if r["noisy_action"] != "noise":
                self.assertEqual([float(r[k]) for k in ("delta_db", "delta_stoi")], [0, 0])
