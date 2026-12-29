"""Exercise the worker and its local ONNX files, with optional lab parity and timing checks."""

import argparse
import json
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prod"))
import speech_boundary as worker


def examples():
    folder = ROOT / "docs" / "examples"
    args = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(folder / "Speech_Boundary_Comparison.mp4")]
    data = subprocess.check_output(
        args + ["-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]
    )
    pcm = np.frombuffer(data, "<i2")
    for item in json.loads((folder / "recordings.json").read_text()):
        start = round(item["first_sample"] * 16000 / 44100)
        yield pcm[start : start + round(item["frames"] * 16000 / 44100)]


class WorkerTests(unittest.TestCase):
    def test_standalone_deployment(self):
        # The service can start from a different directory with just the worker and its models.
        with tempfile.TemporaryDirectory() as tmp:
            module = Path(tmp) / "speech_boundary.py"
            shutil.copyfile(worker.__file__, module)
            models = shutil.copytree(ROOT / "prod" / "models", module.parent / "models")
            detect = runpy.run_path(str(module))["detect"]
            clip = next(examples())
            self.assertEqual(detect(clip), worker.detect(clip))
            (models / "vad.onnx").unlink()
            with self.assertRaisesRegex(FileNotFoundError, r"vad\.onnx"):
                runpy.run_path(str(module))

    def test_inputs(self):
        for n in (0, 9, 959, 48000):
            data = worker.detect(np.zeros(n, dtype=np.int16), reduce_rumble=True)
            self.assertEqual(data["segments"], [])
            self.assertEqual(data["analysis_highpass_hz"], 100)
        for x in (np.zeros(16000), np.zeros((16000, 2), dtype=np.int16)):
            with self.assertRaises(ValueError):
                worker.detect(x)

    def test_no_leakage(self):
        clips = list(examples())
        before = [x.copy() for x in clips]
        expected = [worker.detect(x) for x in clips]
        with ThreadPoolExecutor(3) as pool:
            self.assertEqual(list(pool.map(worker.detect, clips * 2)), expected * 2)
        for old, x, result in zip(before, clips, expected):
            np.testing.assert_array_equal(x, old)
            self.assertTrue(result["segments"])
            last = 0
            for row in result["segments"]:
                a, b = row["start_sample"], row["stop_sample"]
                self.assertTrue(last <= a < b <= len(x))
                self.assertEqual([a / 16000, b / 16000], [row["start_time"], row["stop_time"]])
                last = b
            json.dumps(result)


def compare(paths, rounds):
    sys.path.insert(0, str(ROOT / "lab"))
    import detect_pause as lab

    lab.torch.set_num_threads(1)
    clips = [lab.decode(p) for p in paths] if paths else list(examples())

    def current(x, rumble=False):
        return lab.detect(lab.reduce_rumble(x) if rumble else x, "local", 1701)

    def packed(x, rumble=False):
        result = worker.detect(x, reduce_rumble=rumble)
        return [[s["start_sample"], s["stop_sample"]] for s in result["segments"]]

    for i, x in enumerate(clips):
        for rumble in (False, True):
            expected = np.asarray(current(x, rumble))
            actual = np.asarray(packed(x, rumble))
            # Different floating-point kernels can round a boundary one sample apart.
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1)
            print(
                f"clip {i + 1}, rumble={rumble}, {len(actual)} spans, exact={np.array_equal(actual, expected)}"
            )
    if rounds:
        times = {current: [], packed: []}
        for i in range(rounds):
            for fn in list(times) if i % 2 == 0 else reversed(times):
                start = perf_counter()
                for x in clips:
                    fn(x)
                times[fn].append(perf_counter() - start)
        print(f"{sum(map(len, clips)) / 16000:.3f} s of decoded audio, {rounds} warm rounds")
        for fn, results in times.items():
            print(f"{fn.__name__} median {median(results) * 1000:.1f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare", action="store_true", help="also compare with the built lab detector"
    )
    parser.add_argument(
        "--rounds", type=int, default=0, help="benchmark warmed models, excluding decoding"
    )
    parser.add_argument(
        "files", nargs="*", type=Path, help="use these files for parity instead of demo excerpts"
    )
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WorkerTests)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        sys.exit(1)
    if args.compare or args.rounds or args.files:
        compare(args.files, args.rounds)
