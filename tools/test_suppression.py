"""Production mode, timing and packaging checks, including optional live CPU inference."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from prod import speech_boundary as worker
from prod import suppression as audio
from tools.package_worker import package


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(17)
        self.noisy = self.rng.integers(-9000, 9000, 32000, dtype="int16")
        self.clean = self.noisy.copy()
        self.clean[:16000] //= 2000

    def test_bypass_needs_no_binary(self):
        with patch.object(audio, "_render", side_effect=AssertionError("Tried to enhance")):
            for x, options, reason in [
                (self.noisy, {"mode": "off"}, "off"),
                (self.noisy, {"mode": "on", "strength": 0}, "zero_strength"),
                (self.clean, {}, "clean"),
                (self.noisy, {"bypass_db": 0}, "clean"),
                (self.noisy[:25], {}, "too_short"),
                (np.zeros(32000, "i2"), {}, "silence"),
            ]:
                result, meta = audio.suppress(x, **options)
                self.assertEqual(meta["reason"], reason)
                self.assertFalse(meta["applied"])
                np.testing.assert_array_equal(x, result)
                json.dumps(meta, allow_nan=False)

    def test_demo_routes_and_clean_identity(self):
        # The demo retains the unedited audio with exact sample offsets, including the missed clip.
        demo = Path(__file__).resolve().parents[1] / "docs/examples"
        pcm, rate = audio._load(demo / "Speech_Boundary_Comparison.mp4", None, 0, 0, None)
        self.assertEqual(rate, 44100)
        cases = json.loads((demo / "recordings.json").read_text())
        for clip, trigger in zip(cases, [None, "intermittent", "persistent"], strict=True):
            i = clip["first_sample"]
            x = pcm[i : i + clip["frames"]]
            with self.subTest(clip=clip["name"]), patch.object(audio, "_render", return_value=x) as render:
                output, meta = audio.suppress(x, rate, strength=0.75)
                self.assertEqual(meta["trigger"], trigger)
                self.assertEqual(render.called, trigger is not None)
                self.assertEqual(meta["range_db"] < 41, trigger == "persistent")
                if trigger is None:
                    self.assertIs(output, x)

    def test_intermittent_requires_repeated_evidence(self):
        sr = 16000
        x = self.rng.integers(-10, 11, size=10 * sr, dtype="i2")
        x[: 2 * sr] = self.noisy
        x[3 * sr : 4 * sr] = self.noisy[:sr] // 16
        with patch.object(audio, "_render", side_effect=AssertionError("Unexpected cleanup")):
            self.assertEqual(audio.suppress(x)[1]["reason"], "clean")
            # Silent gaps must remain in place when scanning the quieter events.
            chopped = x.copy()
            chopped[3 * sr :] = 0
            for i in range(3, 10):
                chopped[i * sr : i * sr + 3200] = self.noisy[:3200] // 16
            self.assertEqual(audio.suppress(chopped)[1]["reason"], "clean")
        y = x.copy()
        y[7 * sr : 8 * sr] = self.noisy[sr:] // 16
        for sample in (y, np.column_stack((x, y)), np.tile(y, 5)):
            with self.subTest(shape=sample.shape), patch.object(audio, "_render", return_value=sample) as fn:
                _, meta = audio.suppress(sample)
                self.assertEqual(meta["trigger"], "intermittent")
                self.assertGreater(meta["range_db"], 41)
                self.assertEqual(audio.suppress(sample, bypass_db=25)[1]["reason"], "clean")
                self.assertEqual(audio.suppress(sample, mode="off")[1]["reason"], "off")
                self.assertEqual(audio.suppress(sample, strength=0)[1]["reason"], "zero_strength")
                fn.assert_called_once()

    def test_strength_and_override(self):
        dry = self.noisy.copy()
        wet = -dry
        with patch.object(audio, "_render", return_value=wet) as fn:
            y, meta = audio.suppress(self.noisy, strength=0.25)
            np.testing.assert_array_equal(y, np.rint(0.5 * dry))
            self.assertEqual(meta["reason"], "noise")
            z, meta = audio.suppress(self.clean, mode="on")
            self.assertEqual(meta["reason"], "forced")
            np.testing.assert_array_equal(z, wet)
            self.assertEqual(fn.call_count, 2)
        np.testing.assert_array_equal(self.noisy, dry)

    def test_bad_inputs(self):
        for kw in (
            {"mode": "enable"},
            {"strength": -1},
            {"strength": 1.1},
            {"strength": float("nan")},
            {"bypass_db": float("inf")},
            {"start": -1},
            {"stop": 0},
            {"start": 1, "stop": 1},
            {"stream": 1},
            {"sample_rate": 0},
            {"start": 3},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                audio.enhance(self.noisy, **kw)
        for x in (self.noisy.astype("f"), np.zeros((200, 6), "i2")):
            with self.assertRaises(ValueError):
                audio.suppress(x)
        with self.assertRaises(ValueError):
            worker.detect(self.noisy, detect_on="invalid")

    def test_binary_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            binary = Path(d) / "deep-filter"
            with self.assertRaises(FileNotFoundError):
                audio.suppress(self.noisy, mode="on", deep_filter=binary)
            binary.write_bytes(b"wrong executable")
            with (
                patch.object(audio, "_platform", return_value="x86_64-unknown-linux-musl"),
                self.assertRaisesRegex(ValueError, "checksum"),
            ):
                audio.suppress(self.noisy, mode="on", deep_filter=binary)

    def test_stereo_range_and_safe_output(self):
        src = self.rng.integers(-7000, 7000, (44100, 2), dtype="int16")
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "render.wav"
            y, meta = audio.enhance(src, sample_rate=44100, mode="off", start=0.1, stop=0.67, output_wav=dest)
            self.assertEqual((meta["start_sample"], meta["stop_sample"]), (4410, 29547))
            np.testing.assert_array_equal(y, src[4410:29547])
            with wave.open(str(dest), "rb") as f:
                self.assertEqual((f.getframerate(), f.getnchannels()), (44100, 2))
                self.assertEqual(f.readframes(f.getnframes()), y.tobytes())
            with self.assertRaises(FileExistsError):
                audio.enhance(dest, mode="off", output_wav=dest)
            with self.assertRaises(ValueError):
                audio.enhance(src, mode="off", output_wav=dest.with_suffix(".mp3"))

    def test_independent_detection_and_bounds(self):
        with (
            patch.object(audio, "_render", side_effect=lambda x, *_: np.zeros_like(x)),
            patch.object(worker, "_segments", side_effect=lambda x, _: [(0, len(x))] if x.any() else []),
        ):
            original = worker.detect(
                self.noisy, profile="commercial", suppression="on", detect_on="original", start=0.25, stop=1.5
            )
            processed = worker.detect(
                self.noisy,
                profile="commercial",
                suppression="on",
                detect_on="processed",
                start=0.25,
                stop=1.5,
            )
            self.assertEqual(
                original["segments"],
                [{"start_sample": 4000, "stop_sample": 24000, "start_time": 0.25, "stop_time": 1.5}],
            )
            self.assertEqual(processed["segments"], [])

    def test_deployed_cli_and_stream(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            package("commercial", base / "worker.zip")
            with ZipFile(base / "worker.zip") as archive:
                self.assertIn("suppression.py", archive.namelist())
                self.assertFalse(any(f.startswith("bin/") for f in archive.namelist()))
                archive.extractall(base)
            audio._write(base / "first.wav", self.noisy, 16000)
            audio._write(base / "second.wav", self.clean, 16000)
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    "first.wav",
                    "-i",
                    "second.wav",
                    "-map",
                    "0:a",
                    "-map",
                    "1:a",
                    "-c:a",
                    "copy",
                    "tracks.mkv",
                ],
                cwd=d,
                check=True,
            )
            args = [
                sys.executable,
                "speech_boundary.py",
                "tracks.mkv",
                "--stream",
                "1",
                "--profile",
                "commercial",
                "--suppression",
                "auto",
                "--output-wav",
                "clip.wav",
                "--strength",
                ".75",
            ]
            data = json.loads(subprocess.check_output(args, cwd=d))
            self.assertFalse(data["suppression"]["applied"])
            with wave.open(str(base / "clip.wav"), "rb") as f:
                self.assertEqual(f.readframes(f.getnframes()), self.clean.tobytes())
            self.assertEqual(data["segments"], worker.detect(self.clean, profile="commercial")["segments"])
            # The render-only interface also runs without any detector weights.
            (base / "models").rename(base / "unused")
            args = [
                sys.executable,
                "speech_boundary.py",
                "tracks.mkv",
                "--audio-only",
                "--start",
                "0.5",
                "--stop",
                "1.75",
                "--output-wav",
                "dry.wav",
            ]
            meta = json.loads(subprocess.check_output(args, cwd=d))
            self.assertEqual(meta["reason"], "off")
            with wave.open(str(base / "dry.wav"), "rb") as f:
                self.assertEqual(f.readframes(f.getnframes()), self.noisy[8000:28000].tobytes())

    def test_file_bounds_on_original_clock(self):
        source = self.rng.integers(-8000, 8000, (88200, 2), dtype="int16")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "source.wav"
            audio._write(path, source, 44100)
            all_samples = worker._original(path, 0, 0, None)
            selected = worker._original(path, 0, 0.5, 1.75)
            np.testing.assert_array_equal(selected, all_samples[8000:28000])

    @unittest.skipUnless(
        audio.DEFAULT_BINARY.exists() or os.getenv("SPEECH_BOUNDARY_DEEP_FILTER"), "optional binary"
    )
    def test_live_render(self):
        for rate, source in [
            (16000, self.noisy[:16001]),
            (44100, np.stack((self.noisy, -self.noisy), axis=1)),
        ]:
            with self.subTest(rate=rate):
                y, meta = audio.suppress(source, rate, mode="on")
                self.assertTrue(meta["applied"])
                self.assertEqual(y.shape, source.shape)
                self.assertEqual(y.dtype, np.int16)
                self.assertFalse(np.array_equal(source, y))


if __name__ == "__main__":
    unittest.main()
