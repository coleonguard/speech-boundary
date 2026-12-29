"""Rebuild the archived four-page study from aggregate data and binned waveform envelopes."""

from pathlib import Path
import json, csv, sys, runpy
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor as hexcolor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import fitz

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "lab"
D = ROOT / "docs/data"
OUT = ROOT / "build/figures"
OUT.mkdir(exist_ok=True, parents=True)


def rows(p):
    return list(csv.DictReader(p.open()))


examples = json.loads((D / "waveforms.json").read_text())
tol = {
    float(r["tol_ms"]): {k: float(v) for k, v in r.items() if k != "method"}
    for r in rows(D / "tolerance.csv")
    if r["method"] == "local"
}
for face, f in [("R", "DMSans_400Regular"), ("B", "DMSans_700Bold")]:
    pdfmetrics.registerFont(TTFont(face, str(LAB / "fonts" / (f + ".ttf"))))
ink = "#112E40"
dim = "#466071"
mut = "#6E8797"
line = "#D5E1E6"
gray = "#E9EFF2"
slate = "#68889A"
graph = "#34576D"
mint = "#E0F4EF"
green = "#00685B"
teal = "#068473"
back = "#F2F6F8"
bronze = "#A8431D"
orange = "#CC4D17"
clay = "#FCEFE8"
blue = "#295BA7"
pale = "#E9F1FC"
white = "#FFFFFF"
gold = "#DE963E"
steel = "#486CA4"
W, H = 900, 1120
L = 40
R = W - L
BW = R - L


def box(x, y, w, h, co):
    c.setFillColor(hexcolor(co))
    c.rect(x, H - y - h, w, h, stroke=0, fill=1)


def rule(x, y, u, v, co=line, w=1, dash=None):
    c.setStrokeColor(hexcolor(co))
    c.setLineWidth(w)
    c.setDash(dash or [])
    c.line(x, H - y, u, H - v)
    c.setDash([])


def dot(x, y, r, co):
    c.setFillColor(hexcolor(co))
    c.circle(x, H - y, r, stroke=0, fill=1)


def text(x, y, t, size=18, face="R", co=ink, align="l", cap=999):
    t = str(t)
    w = pdfmetrics.stringWidth(t, face, size)
    l = x - (w if align == "r" else w / 2 if align == "c" else 0)
    if l < 0 or l + w > W or w > cap:
        print("OVER", round(l), round(w), cap, t, flush=True)
    c.setFont(face, size)
    c.setFillColor(hexcolor(co))
    c.drawString(l, H - y, t)


def begin(name, eyebrow, kicker, title, sub, fs=39):
    global c
    c = Canvas(str(OUT / (name + ".pdf")), pagesize=(W, H), pageCompression=1)
    c.setTitle(title)
    c.setAuthor("Speech timing study")
    box(0, 0, W, H, white)
    box(L, 31, 14, 14, teal)
    text(65, 44, "SPEECH TIMING     /     " + eyebrow, 16, "B", green)
    text(R, 44, kicker, 17, "B", dim, "r")
    text(L, 107, title, fs, "B", ink, cap=820)
    text(L, 145, sub, 20, "R", dim, cap=820)
    rule(L, 172, R, 172, ink, 1.5)


def end():
    c.save()


def wave(x, top, wide, h, v, co=graph):
    # Only the min/max envelope displayed in the study is stored.
    mid = top + h / 2
    hi = np.array(v["upper"], dtype="f")
    lo = np.array(v["lower"], dtype="f")
    m = len(hi)
    assert m == len(lo) == round(wide * 2.5)
    scale = h * 0.46 / max(hi.max(), -lo.min())
    rule(x, mid, x + wide, mid, "#A5BBC6", 0.7)
    u = x + (np.arange(m) + 0.5) * wide / m
    path = c.beginPath()
    path.moveTo(x, H - mid)
    for a, b in zip(u, hi):
        path.lineTo(a, H - mid + scale * b)
    for a, b in zip(u[::-1], lo[::-1]):
        path.lineTo(a, H - mid + scale * b)
    path.close()
    c.setFillColor(hexcolor(co))
    c.setStrokeColor(hexcolor(co))
    c.setLineWidth(0.23)
    c.drawPath(path, stroke=1, fill=1)


def pct(v):
    return f"{v:.1f}%"


def snd(tag, j):
    a = examples[tag]
    assert a["index"] == j
    return a, a["origin"], a["anchor"]


def performance():
    begin(
        "Performance",
        "LOCAL REPAIR",
        "Overall test results   ·   3 runs",
        "How close did local repair get?",
        "For matched speech, 78.4% of starts and 56.6% of stops were within 40 ms.",
    )
    text(L, 207, "Three real examples", 23, "B")
    rule(341, 189, 341, 209, ink, 2.6, [4, 3])
    text(353, 205, "Reference", 16, "B", ink)
    rule(470, 190, 470, 209, orange, 2.6)
    dot(470, 192, 4.2, orange)
    text(482, 205, "Prediction", 16, "B", bronze)
    box(601, 191, 18, 15, "#ABE6D8")
    text(626, 205, "±40 ms", 16, "B", green)
    box(730, 191, 18, 15, "#DCE9FA")
    text(755, 205, "±100 ms", 16, "B", blue)
    for n, (tag, j, kind, label) in enumerate(
        [
            ("N_8254", 142, "on", "Near the median"),
            ("N_4572", 193, "off", "Near the 90th percentile"),
            ("N_1585", 2, "off", "Near the 95th percentile"),
        ]
    ):
        y = 243 + n * 127
        t = examples[tag]["case"]
        value = float(t[kind])
        name = "Start" if kind == "on" else "Stop"
        text(L, y, label, 19, "B", ink)
        text(
            R,
            y,
            f"{name}  {abs(value):.0f} ms " + ("late" if value > 0 else "early"),
            19,
            "B",
            bronze,
            "r",
        )
        v, org, ref = snd(tag, j)
        assert ref == int(t["label1" if kind == "on" else "label2"])
        assert v["n"] == 32000 and ref - org == 16000
        pos = lambda ms: W / 2 + BW * ms / 2000
        h = 87
        top = y + 10
        xx = pos(value)
        zero = pos(0)
        box(L, top, BW, h, back)
        for ms, co in [(100, "#DCE9FA"), (40, "#ABE6D8")]:
            box(pos(-ms), top, pos(ms) - pos(-ms), h, co)
        for m in [-500, 500]:
            rule(pos(m), top, pos(m), top + h, line, 0.9)
        wave(L, top + 9, BW, h - 10, v)
        rule(zero, top, zero, top + h, white, 3.8)
        rule(zero, top, zero, top + h, ink, 2.1, [5.5, 3.2])
        rule(xx, top + 6, xx, top + h, white, 4.2)
        rule(xx, top + 6, xx, top + h, orange, 2.6)
        if abs(value) > 40:
            rule(min(xx, zero) + 1, top + 7, max(xx, zero) - 1, top + 7, orange, 2.05)
        dot(xx, top + 7, 5, white)
        dot(xx, top + 7, 4, orange)
    for ms, lab, al in [
        (-1000, "−1,000 ms", "l"),
        (-500, "−500", "c"),
        (0, "0 ms", "c"),
        (500, "+500", "c"),
        (1000, "+1,000 ms", "r"),
    ]:
        text(
            pos(ms), 617, lab, 16, "B" if ms == 0 else "R", ink if ms == 0 else dim, al
        )
    text(
        L,
        649,
        "Zero marks the labeled boundary. The last prediction extends into the next segment.",
        17,
        "R",
        dim,
        cap=820,
    )
    rule(L, 671, R, 671, ink, 1.25)
    text(L, 709, "How often did the prediction land in range?", 25, "B")
    text(L, 742, "Tolerance", 17, "B", dim)
    text(385, 742, "Matched segments only", 16, "B", dim, "c")
    text(753, 742, "All reference segments", 16, "B", green, "c", cap=208)
    rule(163, 752, 611, 752, line, 1)
    rule(646, 752, 860, 752, "#80BFB4", 1)
    for x, label in [
        (232, "Start"),
        (387, "Stop"),
        (544, "Both ends"),
        (752, "Both ends"),
    ]:
        text(x, 777, label, 17, "B", green if x > 620 else ink, "c")
    rule(L, 788, R, 788, ink, 1.1)
    for ix, ms in enumerate((20, 40, 100, 250, 500, 1000)):
        y = 788 + ix * 36
        if ms == 40:
            box(L, y + 1, BW, 35, mint)
        else:
            box(646, y + 1, 214, 35, "#F0F8F6")
        text(51, y + 24, f"±{ms:,} ms", 17.5, "B" if ms == 40 else "R", ink)
        for x, wide, field in [
            (165, 66, "within_start"),
            (320, 66, "within_stop"),
            (475, 66, "within_both_match"),
            (658, 122, "within_both_all"),
        ]:
            a = tol[ms][field]
            box(x, y + 13, wide, 10, "#D4E2E5" if ms == 40 or x > 620 else gray)
            box(x, y + 13, wide * a / 100, 10, teal if x > 620 else steel)
            text(
                x + wide + 68,
                y + 24,
                pct(a),
                17.5,
                "B" if ms == 40 or x > 620 else "R",
                green if x > 620 else ink,
                "r",
            )
        rule(L, y + 36, R, y + 36, line, 0.8)
    text(
        L,
        1036,
        "The last column counts missed segments as failures. Local repair matched 78.5% overall.",
        17,
        "B",
        ink,
        cap=820,
    )
    text(
        L,
        1066,
        "Averages across 3 runs on 9,626 trials. Traces are scaled to their own peaks and show one run.",
        15.8,
        "R",
        dim,
        cap=820,
    )
    text(
        L,
        1090,
        "Examples near the pooled error percentiles use LibriSpeech audio at 24 kbps without added noise.",
        15.8,
        "R",
        dim,
        cap=820,
    )
    end()


def dataset():
    info = {
        (r["role"], r["source"]): {
            k: float(v) for k, v in r.items() if k not in ("source", "role")
        }
        for r in rows(D / "roles.csv")
    }
    dur = json.loads((D / "dur.json").read_text())
    roles = ["train", "val", "fresh"]

    def a(r):
        return info[r, "all"]

    h = sum(a(r)["hours"] for r in roles)
    assert [int(a(r)["refs"]) for r in roles] == [7446, 1417, 4813] and round(
        h, 2
    ) == 19.25
    books = "#3867A7"
    meet = "#057F76"
    read = "#D88D32"
    begin(
        "Dataset",
        "DATASET",
        "Training, validation and test",
        "The audio behind local repair",
        "Meetings make up 42% of the training audio and 63% of the test audio.",
    )
    text(L, 212, "Audio by role", 25, "B")
    text(R, 211, "Each recording counted once", 17, "B", dim, "r")
    for x, col, lab in [
        (L, books, "LibriSpeech  ·  audiobooks"),
        (337, meet, "AMI  ·  meetings"),
        (567, read, "L2-ARCTIC  ·  read prompts"),
    ]:
        box(x, 236, 15, 15, col)
        text(x + 23, 250, lab, 17.5, "B", ink)
        links = {
            books: "https://www.openslr.org/12/",
            meet: "https://groups.inf.ed.ac.uk/ami/",
            read: "https://psi.engr.tamu.edu/l2-arctic-corpus/",
        }
        c.linkURL(
            links[col],
            (x, H - 256, x + 23 + pdfmetrics.stringWidth(lab, "B", 17.5), H - 231),
            relative=0,
            thickness=0,
        )
    text(48, 294, "Split", 16, "B", dim)
    text(205, 294, "Hours by source", 16, "B", dim)
    for x, nm in [(591, "Hours"), (702, "Files"), (850, "Segments")]:
        text(x, 294, nm, 16, "B", dim, "r")
    rule(L, 308, R, 308, ink, 1.1)
    names = ["Training", "Validation", "Held-out test"]
    details = [
        "219 audiobook readers   ·   12 meetings with 48 people   ·   6 speakers reading prompts",
        "36 audiobook readers   ·   3 meetings with 12 people   ·   6 speakers reading prompts",
        "25 audiobook readers   ·   8 meetings with 32 people",
    ]
    for j, r in enumerate(roles):
        y = 308 + 78 * j
        if j == 2:
            box(L, y + 1, BW, 77, "#EFF8F6")
        col = green if j == 2 else ink
        text(48, y + 31, names[j], 19.5, "B", col)
        x = 205.0
        for s, co in [("books", books), ("meet", meet), ("read", read)]:
            w = 297 * info[r, s]["hours"] / a("train")["hours"]
            if w > 0:
                box(x, y + 15, w, 18, co)
            x += w
        for xx, field, fmt in [
            (591, "hours", ".2f"),
            (702, "files", ",.0f"),
            (850, "refs", ",.0f"),
        ]:
            text(xx, y + 31, format(a(r)[field], fmt), 20, "B", col, "r")
        text(48, y + 60, details[j], 16, "R", dim)
        rule(L, y + 78, R, y + 78, line)
    text(
        L,
        574,
        "19.25 hours of audio became 38.50 hours across two versions of each track.",
        19.6,
        "B",
        ink,
        cap=820,
    )
    text(
        L,
        601,
        "Both versions used 24 kbps MP3. One had added noise at a signal-to-noise ratio of 10 dB.",
        17,
        "R",
        dim,
        cap=820,
    )
    rule(L, 625, R, 625, ink, 1.25)
    text(L, 666, "How long was each speech segment?", 25, "B")
    for x, col, lab in [(601, slate, "Training"), (728, green, "Held-out test")]:
        box(x, 652, 14, 14, col)
        text(x + 21, 665, lab, 16, "B", dim)
    text(
        L,
        698,
        "The 95th percentile of segment length rose from 8.48 s in training to 15.68 s in testing.",
        17.5,
        "R",
        dim,
        cap=820,
    )
    bottom = 889
    for tick in (0, 10, 20, 30, 40):
        Y = bottom - 3.75 * tick
        rule(85, Y, R, Y, dim if tick == 0 else gray, 1.05)
        text(77, Y + 5, str(tick) + "%", 14, "R", dim, "r")
    for n, label in enumerate(
        ["<0.5 s", "0.5–1 s", "1–2 s", "2–4 s", "4–8 s", "8 s or more"]
    ):
        xx = 85 + (n + 0.5) * (R - 85) / 6
        for i, r in enumerate(["train", "fresh"]):
            raw = dur[r]["hist"]
            assert sum(raw) == a(r)["refs"]
            pct = 100 * raw[n] / sum(raw)
            ht = 3.75 * pct
            x = xx + (-22 if i == 0 else 22)
            box(x - 16, bottom - ht, 32, ht, slate if i == 0 else teal)
            text(
                x,
                bottom - ht - 8,
                f"{pct:.1f}",
                15.3,
                "B",
                dim if i == 0 else green,
                "c",
            )
        text(xx, 915, label, 16, "B", ink, "c")
    rule(L, 939, R, 939, ink, 1.2)
    text(L, 975, "What stayed separate", 22, "B")
    text(
        L,
        1004,
        "We fit the models on training audio, chose settings on validation audio and scored new speakers.",
        17,
        "R",
        ink,
        cap=820,
    )
    text(
        L,
        1030,
        "No known speaker, meeting series or recording crossed splits. Both audio versions stayed together.",
        15.8,
        "R",
        dim,
        cap=825,
    )
    text(
        L,
        1056,
        "Hours include the 0.5 s gaps inserted between short clips. The earlier replay is excluded.",
        15.8,
        "R",
        dim,
        cap=820,
    )
    text(
        L,
        1082,
        "The new models trained on all three sources. The original boundary refiner used the two reading sets.",
        15.8,
        "R",
        dim,
        cap=820,
    )
    end()


def repairs():
    begin(
        "Repairs",
        "LOCAL REPAIR",
        "Original detector vs. local repair",
        "Two gaps, two different outcomes",
        "Closing a gap can fix a false split or erase a labeled pause. Each clip lasts 3.5 seconds.",
    )
    for n, (tag, j, title) in enumerate(
        [
            ("M_EN2006a", 28, "A false split is fixed"),
            ("N_7697", 97, "A labeled pause disappears"),
        ]
    ):
        y = 209 + 393 * n
        text(L, y, title, 25, "B", green if n == 0 else bronze)
        text(
            R,
            y,
            [
                "Stop error fell from 896 to 37 ms",
                "Stop error rose from 17 to 1,343 ms",
            ][n],
            18,
            "B",
            green if n == 0 else bronze,
            "r",
        )
        clip, org, anchor = snd(tag, j)
        t = clip["spans"]
        left = 179
        wide = 681
        assert clip["n"] == 56000
        scale = lambda samples: left + wide * (samples - org) / clip["n"]

        def spans(k):
            return [(a, b) for a, b in t[k] if org <= a and b <= org + clip["n"]]

        truth, orig, pred = map(spans, ["ref", "control", "local"])
        assert len(truth) == 1 + n and len(orig) == 2 and len(pred) == 1
        q = orig if n == 0 else truth
        a, b = q[0][1], q[1][0]
        gx = scale(a)
        gw = scale(b) - gx
        assert round((b - a) / 16) == [190, 200][n]
        text(L, y + 78, "Audio", 17, "B", dim)
        box(left, y + 28, wide, 88, back)
        box(gx, y + 28, gw, 88, mint if n == 0 else "#FBE2D3")
        for k in range(1, 7):
            xx = left + (k / 7) * wide
            rule(xx, y + 28, xx, y + 244, line, 0.75)
        wave(left, y + 28, wide, 88, clip, graph)
        for ix, (name, arr, col) in enumerate(
            [
                ("Reference", truth, ink),
                ("Original", orig, steel),
                ("Local repair", pred, teal),
            ]
        ):
            yy = y + 129 + ix * 40
            text(L, yy + 19, name, 17.6, "B", col)
            box(left, yy, wide, 25, "#EEF3F5")
            for u, v in arr:
                box(scale(u), yy, scale(v) - scale(u), 25, col)
        for xx in [gx, gx + gw]:
            rule(xx, y + 27, xx, y + 239, white, 2.4)
            rule(xx, y + 27, xx, y + 239, green if n == 0 else orange, 1.35, [4, 3])
        for k in range(8):
            xx = left + (k / 7) * wide
            text(
                xx,
                y + 261,
                ("0 s" if k == 0 else f"{k * 0.5:g} s"),
                14.7,
                "R",
                dim,
                ("l" if k == 0 else "r" if k == 7 else "c"),
            )
        if n == 0:
            text(
                L,
                y + 300,
                "The original detector inserted a 190 ms gap inside one labeled speech segment.",
                18.4,
                "B",
                ink,
                cap=820,
            )
            text(
                L,
                y + 327,
                "Local repair joined the two pieces, bringing both boundaries within 40 ms of the reference.",
                17.5,
                "R",
                dim,
                cap=820,
            )
        else:
            text(
                L,
                y + 300,
                "The reference marks a 200 ms pause between two separate speech segments.",
                18.4,
                "B",
                ink,
                cap=820,
            )
            text(
                L,
                y + 327,
                "Local repair joined them. The second segment lost its match, and the first ran too long.",
                17.5,
                "R",
                dim,
                cap=820,
            )
        rule(L, y + 352, R, y + 352, ink if n == 0 else line, 1.15)
    text(
        L,
        994,
        "Across the test, local repair averaged 310 fewer splits and 52 more merges per run.",
        18.4,
        "B",
        ink,
        cap=820,
    )
    text(
        L,
        1028,
        "Bars mark speech. Dashed lines show the gap under review. Times start at the beginning of each clip.",
        15.5,
        "R",
        dim,
        cap=820,
    )
    text(
        L,
        1055,
        "Reference gaps under 180 ms are joined. The two clips were chosen to illustrate success and failure.",
        15.5,
        "R",
        dim,
        cap=820,
    )
    text(
        L,
        1082,
        "AMI EN2006a at 303.19 s and LibriSpeech 7697-105815-0031 at 11.11 s. Seed 1701, no added noise.",
        15.5,
        "R",
        dim,
        cap=820,
    )
    end()


def overview():
    orig = list(sys.argv)
    sys.argv = [str(LAB / "chart.py"), str(OUT / "Speech_Pause_Repair.png")]
    try:
        result = runpy.run_path(str(LAB / "chart.py"))
    finally:
        sys.argv = orig
    (OUT / "Overview.pdf").write_bytes(result["temp"].getvalue())


def assemble():
    filenames = [
        ("Overview", None),
        ("Performance", "Local_Repair_Timing.png"),
        ("Repairs", "Pause_Examples.png"),
        ("Dataset", "Speech_Dataset.png"),
    ]
    titles = [
        "Overall timing across ten methods",
        "Local repair waveforms and timing accuracy",
        "When closing a gap helps or hurts",
        "Training, validation and test audio",
    ]
    full = fitz.open()
    for f, _ in filenames:
        with fitz.open(OUT / (f + ".pdf")) as piece:
            assert len(piece) == 1
            full.insert_pdf(piece)
    full.set_toc([[1, s, j + 1] for j, s in enumerate(titles)])
    full.set_metadata(
        {
            "title": "Speech boundary repair | Timing and data",
            "subject": "Local repair on held-out audio. Normalized waveform excerpts from LibriSpeech by Panayotov et al. and AMI by Carletta et al. Audio licensed CC BY 4.0. The dataset legend links to the sources.",
            "author": "Speech timing study",
            "keywords": "Voice activity detection, speech segmentation, local repair, absolute timing error",
        }
    )
    dest = OUT / "Speech_Repair_Study.pdf"
    full.save(dest, garbage=4, deflate=True)
    full.close()
    with fitz.open(dest) as doc:
        assert len(doc) == 4 and len(doc[3].get_links()) == 3
        for n, (f, outfile) in enumerate(filenames):
            pg = doc[n]
            assert pg.rect.width == W and pg.rect.height == H
            assert all(
                x >= -1 and y >= -1 and r <= W + 1 and b <= H + 1
                for x, y, r, b, *_ in pg.get_text("words")
            )
            assert all(
                w in pg.get_text()
                for w in [
                    ["141.6", "835.1"],
                    ["36.3%", "58.3%", "837 ms late"],
                    ["1,343 ms", "200 ms", "190 ms"],
                    ["7,446", "4,813", "15.68 s"],
                ][n]
            )
            if outfile:
                pg.get_pixmap(matrix=fitz.Matrix(2.5, 2.5), alpha=False).save(
                    OUT / outfile
                )
            print(n + 1, f, len(pg.get_text()), "chars")


if __name__ == "__main__":
    overview()
    performance()
    repairs()
    dataset()
    assemble()
