"""Tests for the two playback clocks, audio joins and files written by the CLI."""

import json
import subprocess as sp
import sys
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from timeline import RATE, Recording, Span, chapter, join, map_spans
from visualize import DEMO, read_json

SCRIPT = Path(__file__).with_name("visualize.py")


def result(*pairs, rate=16000):
    return {
        "sample_rate": rate,
        "segments": [{"start_sample": a, "stop_sample": b} for a, b in pairs],
    }


class TimelineTests(unittest.TestCase):
    def test_pause_and_jump(self):
        r = Recording(
            "x", "X", "local", 100, (Span(10, 20, 0, 10), Span(60, 80, 10, 30))
        )
        self.assertEqual(r.position(False, 0), (0, 0, -1, 0, 10))
        self.assertEqual(r.position(False, 19), (19, 9, 0, 10, 20))
        self.assertEqual(r.position(False, 20), (20, 10, -1, 20, 60))
        self.assertEqual(r.position(False, 59), (59, 10, -1, 20, 60))
        self.assertEqual(r.position(True, 9), (19, 9, 0, 10, 20))
        self.assertEqual(r.position(True, 10), (60, 10, 1, 60, 80))
        self.assertEqual(r.position(True, 30), (80, 30, 1, 60, 80))
        self.assertEqual(r.position(False, 100), (100, 30, -1, 80, 100))

    def test_audio(self):
        x = np.ones((RATE, 2), np.float32)
        spans = map_spans(result((0, 4000), (8000, 16000)), len(x))
        y = join(x, spans)
        self.assertEqual(y.shape, (33075, 2))
        np.testing.assert_array_equal(y[[0, 500, 11024, 11025, -1], 0], [1, 1, 0, 0, 1])
        touching = map_spans(result((0, 8000), (8000, 16000)), len(x))
        np.testing.assert_array_equal(join(x, touching), x)
        self.assertEqual(join(x, ()).shape, (0, 2))
        self.assertEqual(map_spans(result((0, 16000)), RATE - 1)[0].stop, RATE - 1)

    def test_invalid(self):
        for data in (
            result((-1, 1)),
            result((3, 3)),
            result((0, 80), (79, 90)),
            result((0, 17000)),
            result((0, 2.5)),
            result(rate=0),
            {},
        ):
            with self.subTest(value=data), self.assertRaises((TypeError, ValueError)):
                map_spans(data, RATE)

    def test_demo_counts_and_clocks(self):
        for row, count, edited in zip(
            read_json(DEMO / "recordings.json"),
            (12, 7, 3),
            (514615, 1046796, 523455),
            strict=True,
        ):
            spans = map_spans(
                read_json(DEMO / Path(row["name"]).with_suffix(".json")), row["frames"]
            )
            self.assertEqual((len(spans), spans[-1].out_stop), (count, edited))
            r = Recording("x", "X", "local", row["frames"], spans)
            for i, span in enumerate(spans):
                for t in [span.start, span.stop - 1]:
                    pos = r.position(False, t)
                    self.assertEqual(pos.index, i)
                    self.assertEqual(r.position(True, pos.edited), pos)
            for fps in (15, 30, 60):
                ch = chapter(0, True, 0, edited, fps)
                self.assertEqual(ch.step * fps, RATE)
                self.assertLess(ch.run * ch.step - edited, ch.step)
                self.assertGreaterEqual(ch.run * ch.step, edited)


class FileTests(unittest.TestCase):
    def test_playback(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)

            def make_input(name, labels):
                wav = d / (name + ".wav")
                with wave.open(str(wav), "wb") as f:
                    f.setparams((1, 2, 16000, 0, "NONE", ""))
                    f.writeframes(bytes(8000))
                wav.with_suffix(".json").write_text(json.dumps(labels))
                return wav

            silent = make_input("no speech", result())
            sample = make_input("second", result((100, 1234), (2450, 3999)))
            dest = d / "render.mp4"
            cmd = [
                sys.executable,
                str(SCRIPT.resolve()),
                "--fps",
                "15",
                "--segments-dir",
                str(d),
            ]
            sp.run(
                [*cmd, silent, sample, "--edits-dir", d / "edits", "-o", dest],
                check=True,
                cwd=d,
            )
            meta = json.loads(
                sp.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-of",
                        "json",
                        "-show_streams",
                        "-show_chapters",
                        dest,
                    ]
                )
            )
            self.assertEqual(len(meta["chapters"]), 5)
            vid, aud = meta["streams"][:2]
            self.assertEqual(
                (vid["width"], vid["height"], vid["r_frame_rate"]), (1920, 1080, "15/1")
            )
            self.assertEqual((aud["sample_rate"], aud["channels"]), ("44100", 2))
            self.assertLess(
                abs(float(aud["duration"]) - float(vid["duration"])), 1 / 15
            )
            self.assertEqual(
                len((d / "edits/segments.csv").read_text().splitlines()), 3
            )
            for wav in (sample, silent):
                with wave.open(
                    str(d / "edits" / (wav.stem + "_edited.wav")), "rb"
                ) as audio:
                    self.assertEqual(audio.getnframes(), 0 if wav == silent else 7394)
            still = d / "still.png"
            sp.run([*cmd, silent, "-o", still], check=True, cwd=d)
            with Image.open(still) as im:
                self.assertEqual(im.size, (1920, 1080))
                im.verify()
            before = still.read_bytes()
            self.assertNotEqual(
                sp.run(
                    [*cmd, sample, "-o", still], cwd=d, check=False, capture_output=True
                ).returncode,
                0,
            )
            self.assertEqual(still.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
