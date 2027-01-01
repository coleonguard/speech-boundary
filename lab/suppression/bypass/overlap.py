"""Secondary routing check with intermittent speech from another held-out reader."""

import numpy as np

from prod.suppression import _decision

from .. import table
from .evaluate import input_pcm
from .prepare import DIR
from .report import RESULTS, read


def check():
    inputs = [r for r in read(RESULTS / "trials.csv") if r["category"] == "clean"]
    clips = sorted(inputs, key=lambda r: (r["group"], r["id"]))
    if len(clips) != 115 or len({r["group"] for r in clips}) != 12:
        raise ValueError("Expected the held-out audiobook panel")
    sr = 16000
    mask = np.zeros(10 * sr)
    fade = np.linspace(0, 1, sr // 50)
    for start in (sr // 2, 13 * sr // 2):
        segment = mask[start : start + 3 * sr]
        segment[:] = 1
        segment[: len(fade)] = fade
        segment[-len(fade) :] = fade[::-1]
    out = []
    for i, target in enumerate(clips):
        other = clips[(i + len(clips) // 2) % len(clips)]
        if target["group"] == other["group"]:
            raise ValueError("Same reader on both tracks")
        speech = input_pcm(target).astype(float)
        background = mask * input_pcm(other)
        gain = np.sqrt(np.sum(speech**2) / np.sum(background**2))
        for sir in (5, 10, 15):
            mix = speech + gain * 10 ** (-sir / 20) * background
            samples = np.rint(mix * min(1.0, 31000 / abs(mix).max())).astype("i2")
            info = {}
            _, db = _decision(samples, sr, "auto", 1, 41, info)
            out.append(
                {
                    "target": target["id"],
                    "other": other["id"],
                    "sir_db": sir,
                    "range_db": db,
                    "trigger": info["trigger"] or "bypass",
                }
            )
    table(DIR / "overlap.csv", out)
    for sir in (5, 10, 15):
        rows = [r for r in out if r["sir_db"] == sir]
        print(
            sir, len(rows), sum(r["range_db"] < 41 for r in rows), sum(r["trigger"] != "bypass" for r in rows)
        )


if __name__ == "__main__":
    check()
