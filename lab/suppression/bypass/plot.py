"""Regenerate the held-out routing figure without downloading audio."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from .. import HERE
from .prepare import DIR
from .report import RESULTS, read


def plot(source, dest):
    metrics = {r["panel"]: r for r in read(source / "summary.csv")}
    cuts = read(source / "cuts.csv")
    fig = plt.figure(figsize=(11, 8), dpi=145, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1100), ylim=(800, 0))
    ax.set_axis_off()
    ink, muted, dry, wet, line = "#122F3E", "#476371", "#D8E5F0", "#00705C", "#CDDADF"

    def label(x, y, text, size=12, bold=False, color=ink, end=False):
        file = "DMSans_700Bold.ttf" if bold else "DMSans_400Regular.ttf"
        ax.text(
            x,
            y,
            text,
            fontproperties=FontProperties(fname=HERE.parent / "fonts" / file, size=size),
            ha="right" if end else "left",
            va="center",
            color=color,
        )

    def bar(x, y, width, color):
        ax.plot([x, x + width], [y, y], color=color, lw=13, solid_capstyle="butt")

    label(42, 36, "SPEECH BOUNDARY     /     AUTOMATIC NOISE SUPPRESSION", 11, True, wet)
    label(42, 84, "When does the worker leave audio alone?", 23, True)
    label(42, 132, "01   Decisions on held-out recordings", 15, True)
    bar(713, 130, 21, dry)
    label(746, 130, "Unchanged", 11)
    bar(899, 130, 21, wet)
    label(932, 130, "Processed", 11)
    for i, (name, key) in enumerate(
        [
            ("Clean audiobooks", "audiobooks"),
            ("Field · little noise", "field_high"),
            ("Field · intermediate", "field_middle"),
            ("Field · noisy", "field_low"),
        ]
    ):
        item = metrics[key]
        y = 185 + 49 * i
        n = int(item["clips"])
        b = int(item["bypassed"])
        label(42, y, name, 12, True)
        label(307, y, str(n) + " clips", 11, False, muted, True)
        wide = 502 * b / n
        bar(338, y, 502, dry)
        bar(338 + wide, y, 502 - wide, wet)
        label(1058, y, f"{100 * b / n:.1f}% unchanged", 12, True, ink, True)
    label(
        42,
        382,
        "The 265 field clips are grouped by estimated background quality (DNSMOS). These groups are proxies for audibility.",
        10.5,
        False,
        muted,
    )
    ax.plot([42, 1058], [420, 420], color=line, lw=1)
    label(42, 465, "02   What happened to the cuts?", 15, True)
    label(1058, 465, "Separate timing panel   ·   24 readers", 11, False, muted, True)
    for offset, group, title in [
        (42, "clean", "Clean speech"),
        (580, "all-noisy", "Speech with added noise"),
    ]:
        label(offset, 516, title, 13, True)
        label(offset + 455, 516, "P95 error", 11, False, muted, True)
        for i, (key, desc, color) in enumerate(
            [("raw", "Off", "#869FB4"), ("df3", "Forced", "#305C91"), ("auto", "Auto", wet)]
        ):
            y = 560 + i * 48
            p = float(next(r["p95_ms"] for r in cuts if r["group"] == group and r["method"] == key))
            label(offset, y, desc, 12, True)
            bar(offset + 95, y, 258 * p / 800, color)
            label(offset + 455, y, f"{p:.1f} ms", 12, True, color if key == "auto" else ink, True)
    ax.plot([42, 1058], [703, 703], color=line, lw=1)
    label(
        42,
        737,
        "Lower timing error is better. P95 uses matched starts and stops against automatically aligned word intervals.",
        11,
        False,
        muted,
    )
    label(
        42,
        767,
        "Auto checks for persistent and intermittent noise. Both cleanup modes use full strength in this test.",
        11,
        False,
        muted,
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest)
    plt.close(fig)


if __name__ == "__main__":
    plot(RESULTS, DIR / "bypass.png")
