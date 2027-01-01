"""Render the two distinct outcomes from the published tables, without any audio."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from . import BUILD, HERE

FONT = HERE.parent / "fonts"
NAMES = {
    "raw": "Original",
    "roundtrip": "Resampled only",
    "highpass": "100 Hz high-pass",
    "afftdn": "FFmpeg afftdn",
    "rnnoise": "RNNoise",
    "df3": "DeepFilterNet3",
    "df3_mix": "DeepFilterNet3 · 75%",
    "dpdf2": "DPDFNet2 HR",
    "dpdf8": "DPDFNet8 HR",
}
INK, MUTED, HAIR = "#122F3E", "#476371", "#C8D8DC"
TEAL, BLUE, COPPER = "#00705C", "#215D99", "#AA3E21"


def rows(root, filename):
    with (root / filename).open() as f:
        return list(csv.DictReader(f))


def plot(root, dest):
    audio = {r["method"]: r for r in rows(root, "voicebank.csv") if r["slice"] == "noisy"}
    edges = {r["method"]: r for r in rows(root, "boundaries.csv") if r["condition"] == "all-noisy"}
    ci = {r["method"]: r for r in rows(root, "paired.csv") if r["metric"] == "segment_f1_pp"}
    fig = plt.figure(figsize=(12, 11), facecolor="#FFFFFF", dpi=150)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(1100, 0))
    ax.set_axis_off()

    def text(x, y, label, size=12, bold=False, color=INK, right=False):
        font = FontProperties(
            fname=FONT / ("DMSans_700Bold.ttf" if bold else "DMSans_400Regular.ttf"), size=size
        )
        ax.text(x, y, label, ha="right" if right else "left", va="center", color=color, fontproperties=font)

    def rule(y):
        ax.plot([42, 1158], [y, y], color=HAIR, lw=0.8)

    def stripe(i, y):
        if i % 2 == 0:
            ax.axhspan(y - 17, y + 17, xmin=0.028, xmax=0.972, color="#F2F7F8", lw=0, zorder=-1)

    def value(x, y, v, factor, fmt, label_x):
        color = TEAL if v > 0 else COPPER if v < 0 else MUTED
        ax.plot([x, x + v * factor], [y, y], color=color, lw=6, solid_capstyle="butt")
        ax.plot([x, x], [y - 10, y + 10], color=HAIR, lw=0.9)
        number = format(v, fmt)
        if v and not float(number):
            number = f"{v:+.4f}"
        text(label_x, y, number if v else "0", 12, True, color, True)

    text(42, 36, "SPEECH BOUNDARY     /     NOISE SUPPRESSION", 11, True, TEAL)
    text(42, 79, "Which filters preserve speech and improve cuts?", 22, True)
    rule(112)
    text(42, 146, "01   Signal quality", 16, True)
    text(1158, 146, f"{audio['raw']['n']} noisy clips   ·   2 voices   ·   48 kHz", 12, False, MUTED, True)
    text(42, 188, "Processing", 11, True, MUTED)
    text(324, 188, "SI-SDR change (dB)", 11, True, MUTED)
    text(748, 188, "STOI change", 11, True, MUTED)
    dbscale = 270 / max(abs(float(r["delta_db"])) for r in audio.values())
    stscale = 144 / max(abs(float(r["delta_stoi"])) for r in audio.values())
    for i, (k, r) in enumerate(audio.items()):
        y = 224 + 35 * i
        stripe(i, y)
        text(42, y, NAMES[k], 12, k == "raw")
        value(331, y, float(r["delta_db"]), dbscale, "+.2f", 683)
        value(900, y, float(r["delta_stoi"]), stscale, "+.4f", 1158)
    text(
        42,
        510,
        "Positive values are better. STOI estimates intelligibility against clean speech. Neither score measures listener preference.",
        10.9,
        False,
        MUTED,
    )
    rule(542)
    text(42, 578, "02   Suggested cuts", 16, True)
    text(
        1158,
        578,
        f"{edges['raw']['ref']} noisy segment trials   ·   24 readers   ·   3 backgrounds",
        12,
        False,
        MUTED,
        True,
    )
    text(42, 621, "Detector input", 11, True, MUTED)
    text(310, 621, "F1 change (points)", 11, True, MUTED)
    for x, name in ((768, "F1"), (900, "Merges"), (1032, "Mean ms"), (1158, "P95 ms")):
        text(x, 621, name, 11, True, MUTED, True)
    low = min(0, min(float(r["lower"]) for r in ci.values()))
    high = max(float(r["upper"]) for r in ci.values())

    def pos(v):
        return 310 + 292 * (v - low) / (high - low)

    for i, (k, r) in enumerate(edges.items()):
        y = 659 + 35 * i
        stripe(i, y)
        text(42, y, NAMES[k], 12, k == "raw")
        ax.plot([pos(0)] * 2, [y - 17.5, y + 17.5], color=HAIR, lw=1.2)
        if k in ci:
            c = ci[k]
            lo, mid, hi = [float(c[q]) for q in ("lower", "change", "upper")]
            color = BLUE if mid >= 0 else COPPER
            ax.plot([pos(lo), pos(hi)], [y, y], color=color, lw=1.7)
            ax.scatter([pos(mid)], [y], s=37, color=color, zorder=3)
            text(683, y, f"{mid:+.1f}", 11, True, color, True)
        else:
            text(683, y, "0", 11, True, MUTED, True)
        text(768, y, f"{float(r['segment_f1']):.1f}%", 12, True, INK, True)
        text(900, y, r["merges"], 12, False, INK, True)
        for x, key in ((1032, "mae_ms"), (1158, "p95_ms")):
            text(x, y, f"{float(r[key]):.1f}", 12, False, INK, True)

    rule(973)
    text(
        42,
        1005,
        "Dots show segment F1 change from original. Lines show 95% paired intervals from resampling readers.",
        11,
        False,
        MUTED,
    )
    text(
        42,
        1036,
        "Timing uses matched starts and stops only. Lower errors and fewer merges are better.",
        11,
        False,
        MUTED,
    )
    text(
        42,
        1067,
        "The same detector ran on every input. The two panels use different recordings.",
        11,
        False,
        MUTED,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=BUILD / "comparison.png")
    args = parser.parse_args()
    plot(args.source, args.out)
