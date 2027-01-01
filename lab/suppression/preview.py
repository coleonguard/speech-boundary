"""Listen to a short local A/B comparison or verify the demo's delay compensation."""

import argparse
import resource
import subprocess
from pathlib import Path
from statistics import median

import numpy as np
import soundfile as sf
from scipy.signal import correlate

from . import BUILD, ROOT, table
from .fetch import check
from .methods import METHODS, RATE, pcm, variants

DEMO = ROOT / "docs/examples/Speech_Boundary_Comparison.mp4"


def cpu():
    total = 0.0
    for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN):
        usage = resource.getrusage(who)
        total += usage.ru_utime + usage.ru_stime
    return total


def decode(path, start, seconds):
    if not path.is_file() or start < 0 or not 0 < seconds <= 60:
        raise ValueError("Choose a local file, a nonnegative start and up to 60 seconds")
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            str(start),
            "-i",
            path.resolve(),
            "-t",
            str(seconds),
            "-map",
            "0:a:0",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ]
    )
    audio = np.frombuffer(data, "<i2").astype("f") / 32768
    if len(audio) < RATE // 2 or not audio.any():
        raise ValueError("Choose a non-silent excerpt at least 0.5 seconds long")
    return audio


def probe(x):
    measurements = {k: [] for k in METHODS}
    first = {}
    for run in range(4):
        start = cpu()
        for key, y in variants(x):
            elapsed = cpu() - start
            if run:
                measurements[key].append(elapsed)
            if run == 0:
                first[key] = y
            elif not np.array_equal(first[key], y):
                raise ValueError(f"Inconsistent output from {key}")
            start = cpu()
    rows = []
    for key, y in first.items():
        lag = int(np.argmax(correlate(y, x)) - len(x) + 1)
        if abs(lag) > 2:
            raise ValueError(f"{key} lag is {lag} samples on the bundled demo. Recheck the build.")
        # The mix reuses a full-strength render. Charge both operations.
        cost = np.array(measurements[key])
        if key == "df3_mix":
            cost += measurements["df3"]
        rows.append(
            {
                "method": key,
                "samples": len(y),
                "lag_samples": lag,
                "cpu_seconds_per_audio_second": round(median(cost) * RATE / len(y), 5),
            }
        )
    table(BUILD / "probe.csv", rows)
    print((BUILD / "probe.csv").read_text())


def main(args):
    for name in ("deep-filter", "dpdfnet2_48khz_hr.onnx", "dpdfnet8_48khz_hr.onnx"):
        check(name)
    if args.probe:
        if args.path or args.out:
            raise ValueError("The probe uses only the built-in excerpt")
        probe(decode(DEMO, 0, 5.002))
    else:
        if not (args.path and args.out):
            raise ValueError("Specify an input file and a new --out directory")
        x = decode(args.path, args.start, args.seconds)
        args.out.mkdir(parents=True, exist_ok=False)
        for key, y in variants(x):
            dest = args.out / f"{key}.wav"
            sf.write(dest, pcm(y), RATE, subtype="PCM_16")
            print(dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", nargs="?", type=Path)
    cli.add_argument("--start", type=float, default=0)
    cli.add_argument("--seconds", type=float, default=12)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--probe", action="store_true", help="Measure alignment and CPU time on the repo demo")
    main(cli.parse_args())
