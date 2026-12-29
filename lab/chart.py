"""Static, pooled millisecond chart from the exported run averages."""

from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor as hx
from pathlib import Path
import csv, json, sys, fitz, io

root = Path(__file__).resolve().parent


def rows(name):
    return list(csv.DictReader((root / "results" / name).open()))


res = {
    r["method"]: r
    for r in rows("averages.csv")
    if r["sample"] == "fresh" and r["scope"] == "all_matches"
}
choice = json.loads((root / "results/supplement.json").read_text())["choice"]
base = res["control"]
new = res[choice]
assert choice == "local"
paired = {
    r["metric"]: r
    for r in rows("paired.csv")
    if r["scope"] == "all_matches" and r["method"] == choice
}
order = sorted(res, key=lambda k: float(res[k]["mae"]))
names = {
    "control": "Original detector",
    "guard": "Reopen long joins",
    "local": "Local repair",
    "merge": "Merge only",
    "split": "Split only",
    "joint": "Split then merge",
    "dense": "Neural threshold",
    "trees": "Pause classifier",
    "hybrid": "Hybrid decoder",
    "path": "Viterbi decoder",
}
for face, f in [("R", "DMSans_400Regular"), ("B", "DMSans_700Bold")]:
    pdfmetrics.registerFont(TTFont(face, str(root / "fonts" / (f + ".ttf"))))
ink = "#112E40"
dim = "#466071"
faint = "#DBE4E8"
mut = "#6E8797"
line = "#D8E3E7"
slate = "#68889A"
mint = "#E1F5EF"
green = "#00685B"
teal = "#068473"
back = "#F1F5F7"
bronze = "#A8431D"
orange = "#CE5626"
clay = "#FCF0E9"
blue = "#295BA7"
pale = "#EBF2FD"
white = "#FFFFFF"
W, H = 900, 1120
L = 40
R = W - L
temp = io.BytesIO()
c = Canvas(temp, pagesize=(W, H))


def box(x, y, w, h, color):
    c.setFillColor(hx(color))
    c.rect(x, H - y - h, w, h, stroke=0, fill=1)


def line_(x, y, xx, yy, co=line, l=1):
    c.setStrokeColor(hx(co))
    c.setLineWidth(l)
    c.line(x, H - y, xx, H - yy)


def width(t, s, f):
    return pdfmetrics.stringWidth(t, f, s)


def text(x, y, t, s=18, f="R", color=ink, align="left", limit=None):
    w = width(t, s, f)
    x0 = x - ({"left": 0, "right": w, "center": w / 2}[align])
    if limit and w > limit:
        print("Overflow", round(w), limit, t)
    assert x0 >= 0 and x0 + w < W and 0 < y < H
    c.setFont(f, s)
    c.setFillColor(hx(color))
    c.drawString(x0, H - y, t)


def arrow(x, y):
    line_(x, y, x + 32, y, dim, 2.4)
    line_(x + 23, y + 9, x + 32, y, dim, 2.4)
    line_(x + 23, y - 9, x + 32, y, dim, 2.4)


def sig(x):
    return ("+" if x > 0 else "−") + f"{abs(x):.1f}"


box(0, 0, W, H, white)
box(L, 31, 14, 14, teal)
text(L + 25, 44, "SPEECH TIMING     /     OVERALL HOLDOUT", 16, "B", green)
text(R, 44, "10 methods   ·   3 runs each", 17, "B", dim, "right")
text(L, 107, "How close were the speech boundaries?", 39, "B", ink, limit=820)
text(
    L,
    145,
    "Absolute error in predicted starts and stops, measured in milliseconds.",
    21,
    "R",
    dim,
)
line_(L, 172, R, 172, ink, 1.6)
text(L, 201, "Original detector vs. local repair", 22, "B")
text(R, 201, "Selected on validation", 17, "B", green, "right")
box(L, 218, 820, 147, back)
line_(450, 238, 450, 345, "#CAD9E0", 1.2)
for k, x, h in [("mae", 65, "MEAN ABSOLUTE ERROR"), ("p95", 476, "95TH PERCENTILE")]:
    a = float(base[k])
    v = float(new[k])
    row = paired[k]
    text(x, 248, h, 16, "B", dim)
    text(x, 303, f"{a:.1f}", 43, "B", ink)
    arrow(x + 131, 288)
    text(x + 182, 303, f"{v:.1f}", 43, "B", green)
    text(x + 192 + width(f"{v:.1f}", 43, "B"), 303, "ms", 22, "B", green)
    text(x, 340, f"{100 * (1 - v / a):.1f}% lower", 21, "B", green)
    text(x + 143, 340, f"{sig(v - a)} ms", 20, "R", dim)
text(L, 406, "All methods", 26, "B", ink)
text(R, 406, "Lower is better in every column", 18, "R", dim, "right")
for x, title, align in [
    (L + 12, "Method", "left"),
    (254, "Mean (ms)", "left"),
    (459, "P95 (ms)", "left"),
    (762, "Splits", "right"),
    (848, "Merges", "right"),
]:
    text(x, 448, title, 18, "B", dim, align)
line_(L, 462, R, 462, ink, 1.3)
for j, k in enumerate(order):
    t = res[k]
    y = 462 + j * 41
    highlight = k in (choice, "control", "guard")
    bg = (
        mint
        if k == choice
        else (back if k == "control" else (pale if k == "guard" else white))
    )
    color = green if k == choice else (blue if k == "guard" else ink)
    if highlight:
        box(L, y + 1, 820, 40, bg)
    if k == choice:
        box(L, y + 1, 5, 40, teal)
    label = names[k]
    text(L + 12, y + 27, label, 19, "B" if highlight else "R", color, limit=195)
    for field, start, wide, tx, lim in [
        ("mae", 254, 109, 433, 350),
        ("p95", 459, 113, 665, 1500),
    ]:
        val = float(t[field])
        bc = (
            teal
            if k == choice
            else blue
            if k == "guard"
            else ink
            if k == "control"
            else slate
        )
        box(start, y + 15, wide, 11, "#D9E3E9" if highlight else "#EBF0F3")
        box(start, y + 15, wide * val / lim, 11, bc)
        text(
            tx,
            y + 27,
            f"{val:,.1f}",
            19,
            "B" if highlight else "R",
            color,
            "right",
            limit=tx - start - wide - 5,
        )
    for col, x in [("splits", 762), ("merges", 848)]:
        text(
            x,
            y + 27,
            f"{float(t[col]):,.0f}",
            19,
            "B" if highlight else "R",
            bronze if col == "merges" and k == choice else color,
            "right",
        )
    line_(L, y + 41, R, y + 41, line, 0.9)
text(
    L,
    914,
    "Local repair produced 15.2% fewer splits and 13.2% more merges.",
    23,
    "B",
    ink,
    limit=820,
)
text(
    L,
    947,
    "It matched 78.5% of reference segments, up from 77.0%. Timing uses matched pairs.",
    18.5,
    "R",
    dim,
    limit=820,
)
text(
    L,
    978,
    "Reopening long joins had the lowest P95. The P95 gain for local repair is uncertain.",
    18.5,
    "R",
    dim,
    limit=820,
)
line_(L, 1001, R, 1001, ink, 1.4)
text(L, 1031, "95% intervals for the change", 16, "B", ink)
for x, k, label in [(311, "mae", "Mean"), (585, "p95", "P95")]:
    row = paired[k]
    text(
        x,
        1031,
        label
        + "  "
        + sig(float(row["lo95"]))
        + " to "
        + sig(float(row["hi95"]))
        + " ms",
        16,
        "B",
        dim,
        limit=260,
    )
text(
    L,
    1064,
    "4,813 segments × 2 audio conditions. Counts are averages per run, rounded to whole events.",
    16,
    "R",
    dim,
    limit=820,
)
text(
    L,
    1090,
    "10,000 paired resamples by reader or meeting. Reference times come from forced alignment.",
    16,
    "R",
    dim,
    limit=820,
)
c.save()
out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "Speech_Pause_Repair.png"
with fitz.open(stream=temp.getvalue(), filetype="pdf") as doc:
    doc[0].get_pixmap(matrix=fitz.Matrix(2.5, 2.5), alpha=False).save(str(out))
    if len(sys.argv) > 2:
        doc[0].get_pixmap(alpha=False).save(sys.argv[2])
