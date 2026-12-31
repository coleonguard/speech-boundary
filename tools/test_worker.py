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
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "prod"), str(ROOT / "tools")]
import speech_boundary as worker
from package_worker import package


def examples():
    folder = ROOT / "docs" / "examples"
    args = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(folder / "Speech_Boundary_Comparison.mp4")]
    data = subprocess.check_output(args + ["-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"])
    pcm = np.frombuffer(data, "<i2")
    for item in json.loads((folder / "recordings.json").read_text()):
        start = round(item["first_sample"] * 16000 / 44100)
        yield pcm[start : start + round(item["frames"] * 16000 / 44100)]


class WorkerTests(unittest.TestCase):
    def test_standalone_deployment(self):
        clip = next(examples())
        for profile, other in (("commercial", "research"), ("research", "commercial")):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as tmp:
                module = Path(tmp) / "speech_boundary.py"
                target = Path(tmp) / "worker.zip"
                package(profile, target)
                with ZipFile(target) as archive:
                    self.assertIn("SILERO_LICENSE.txt", archive.namelist())
                    self.assertIn(f"models/{profile}/README.md", archive.namelist())
                    self.assertFalse(any(other in f for f in archive.namelist()))
                    archive.extractall(tmp)
                models = module.parent / "models"
                detect = runpy.run_path(str(module))["detect"]
                self.assertEqual(detect(clip, profile=profile), worker.detect(clip, profile=profile))
                with self.assertRaises(FileNotFoundError):
                    detect(clip, profile=other)
                (models / "shared/vad.onnx").unlink()
                with self.assertRaisesRegex(FileNotFoundError, r"vad\.onnx"):
                    runpy.run_path(str(module))["detect"](clip, profile=profile)

    def test_integrity_and_no_fallback(self):
        clip = next(examples())
        with tempfile.TemporaryDirectory() as tmp:
            module = Path(tmp) / "speech_boundary.py"
            shutil.copyfile(worker.__file__, module)
            models = shutil.copytree(worker.MODELS, module.parent / "models")
            for name in ("edges.onnx", "gaps.onnx", "pause.onnx", "profile.json"):
                target = models / "commercial" / name
                original = target.read_bytes()
                target.write_bytes((models / "research" / name).read_bytes())
                with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                    runpy.run_path(str(module))["detect"](clip, profile="commercial")
                target.write_bytes(original)
            (models / "commercial/edges.onnx").unlink()
            with self.assertRaises(FileNotFoundError):
                runpy.run_path(str(module))["detect"](clip, profile="commercial")

    def test_selection(self):
        clip = next(examples())
        self.assertEqual(worker.detect(clip), worker.detect(clip, profile="research"))
        with self.assertRaises(ValueError):
            worker.detect(clip, profile="../research")
        expected = {}
        for name in ("research", "commercial"):
            result = worker.detect(clip, profile=name)
            self.assertEqual(result["profile"], name)
            self.assertTrue(result["segments"])
            expected[name] = result
            self.assertIs(worker._bundle(name), worker._bundle(name))
            self.assertEqual(worker.detect(np.zeros(1000, "i2"), profile=name)["segments"], [])
        self.assertNotEqual(expected["commercial"]["model_id"], expected["research"]["model_id"])
        self.assertNotEqual(expected["commercial"]["segments"], expected["research"]["segments"])
        names = ["research", "commercial"] * 2
        with ThreadPoolExecutor(2) as pool:
            actual = list(pool.map(lambda name: worker.detect(clip, profile=name), names))
        self.assertEqual(actual, [expected[name] for name in names])

    def test_commercial_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            import wave

            path = Path(tmp) / "input.wav"
            clip = next(examples())
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(clip.tobytes())
            cmd = [sys.executable, worker.__file__, str(path), "--profile", "commercial", "--reduce-rumble"]
            result = json.loads(subprocess.check_output(cmd, cwd=tmp))
            self.assertEqual(result, worker.detect(clip, profile="commercial", reduce_rumble=True))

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
    parser.add_argument("--compare", action="store_true", help="also compare with the built lab detector")
    parser.add_argument("--rounds", type=int, default=0, help="benchmark warmed models, excluding decoding")
    parser.add_argument(
        "files", nargs="*", type=Path, help="use these files for parity instead of demo excerpts"
    )
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WorkerTests)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        sys.exit(1)
    if args.compare or args.rounds or args.files:
        compare(args.files, args.rounds)
