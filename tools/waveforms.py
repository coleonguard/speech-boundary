"""Draw synchronized waveform comparisons with bundled fonts, using only Pillow and NumPy."""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from timeline import RATE as HZ
from timeline import Recording

W, H = 1920, 1080
# Plot left, right and width, then the input and output vertical bounds.
M = 88
E = W - M
L = E - M
T, A, B, V = 306, 494, 638, 826
ROOT = Path(__file__).resolve().parents[1]
FONTS = {
    "mono": ROOT / "tools/fonts/dm-mono/DMMono_400Regular.ttf",
    "bold": ROOT / "lab/fonts/DMSans_700Bold.ttf",
    "reg": ROOT / "lab/fonts/DMSans_400Regular.ttf",
    "big": ROOT / "tools/fonts/space-grotesk/SpaceGrotesk_700Bold.ttf",
}
PAPER = "#F3F8F9"
MUTED = "#A8B8C5"
FAINT = "#8298AC"
LINE = "#2C404F"
MINT = "#65F3C7"
CUT = "#FFA27B"
INK = "#08111C"


@lru_cache(None)
def font(sz, k="reg"):
    return ImageFont.truetype(str(FONTS[k]), sz)


def truncate(s, size, face, width):
    face = font(size, face)
    s = " ".join(str(s).split())
    if face.getlength(s) <= width:
        return s
    s = s[:100]
    while s and face.getlength(s + "…") > width:
        s = s[:-1]
    return s + "…"


def label(p, x, y, s, size=28, fill=PAPER, k="reg", anc="lm", space=0):
    d = ImageDraw.Draw(p)
    f = font(size, k)
    if space:
        width = sum(f.getlength(c) for c in s) + space * (len(s) - 1)
        if anc[0] == "r":
            x -= width
        if anc[0] == "m":
            x -= width / 2
        for j, c in enumerate(s):
            d.text((round(x), round(y)), c, font=f, anchor="lm", fill=fill)
            x += f.getlength(c) + space
        return
    d.text((round(x), round(y)), s, font=f, anchor=anc, fill=fill)


def rect(p, x, y, r, b, c):
    ImageDraw.Draw(p).rectangle((round(x), round(y), round(r), round(b)), fill=c)


def ln(p, x, y, x1, y1, c, w=1):
    ImageDraw.Draw(p).line((x, y, x1, y1), fill=c, width=w)


def tc(samples):
    i = round(samples * 100 / HZ)
    return f"{i // 6000:02}:{(i // 100) % 60:02}.{i % 100:02}"


def seconds_str(s):
    return f"{s / HZ:.2f} s"


def solid(rgb):
    return tuple(bytes.fromhex(rgb[1:]))


def rgba(c):
    return np.array(solid(c), dtype=np.float32)


@lru_cache(None)
def background():
    yy, xx = np.ogrid[0:H, 0:W]
    gauss = np.exp(-(((xx - 50) / 960) ** 2 + ((yy + 260) / 520) ** 2))
    gauss2 = np.exp(-(((xx - 1880) / 720) ** 2 + ((yy - 1190) / 600) ** 2))
    rgb = (
        rgba(INK)
        + gauss[:, :, None] * np.array([4, 20, 18])
        + gauss2[:, :, None] * np.array([7, 9, 21])
    )
    return Image.fromarray(np.rint(rgb).astype("uint8"))


def brand(p, method):
    d = ImageDraw.Draw(p)
    for j, h in enumerate([9, 23, 42, 25, 16, 29, 12]):
        x = M + j * 8
        d.rounded_rectangle((x, 56 - h // 2, x + 4, 56 + h // 2), 2, fill=MINT)
    label(p, M + 78, 56, "SPEECH BOUNDARY", 24, PAPER, "bold", space=2)
    label(p, M + 359, 56, "/", 26, FAINT, "reg")
    label(
        p,
        M + 388,
        56,
        truncate(
            "LOCAL REPAIR" if method == "local" else method.upper(), 23, "mono", 340
        ),
        23,
        MINT,
        "mono",
        space=2,
    )


def key(p, x, y, c, hatched=False):
    d = ImageDraw.Draw(p)
    if not hatched:
        d.rounded_rectangle([x, y - 8, x + 17, y + 9], radius=4, fill=c)
    else:
        for j in range(3):
            d.line([x + j * 7, y + 8, x + j * 7 + 6, y - 8], fill=c, width=3)


def header(p, asset, i, count, mode):
    brand(p, asset.method)
    label(
        p, E - 225, 56, truncate(asset.name, 25, "mono", 580), 25, MUTED, "mono", "rm"
    )
    if count <= 6:
        step = 201 / count
        for j in range(count):
            a = E - 201 + step * j
            rect(p, a + 13, 54, a + step, 58, MINT if i == j else "#344B58")
    else:
        label(p, E, 56, f"{i + 1} / {count}", 25, MINT, "mono", "rm")
    label(p, M - 2, 131, truncate(asset.title, 60, "big", 1140), 60, PAPER, "big")

    ln(p, M, 188, E, 188, LINE, 2)
    # The active pass uses the same accent as its row.
    for k, y, title, r in [
        (0, 232, "Input", asset.source),
        (1, 903, "Output", asset.edited),
    ]:
        active = k == mode
        label(p, M, y, title, 37, MINT if active else MUTED, "bold")
        if k == 0:
            key(p, M + 158, y, MINT)
            label(p, M + 189, y, "Kept", 26, "#C5D9DA")
            key(p, M + 285, y, CUT, True)
            label(p, M + 320, y, "Removed", 26, "#D8C6C1")
        else:
            label(
                p,
                M + 164,
                y,
                (
                    "No speech detected"
                    if not asset.spans
                    else "1 segment"
                    if len(asset.spans) == 1
                    else str(len(asset.spans)) + " joined segments"
                ),
                26,
                MUTED,
            )
        label(p, E, y, "/ " + tc(r), 31, FAINT, "mono", "rm")
    ln(p, M, 950, E, 950, LINE, 2)
    label(
        p,
        E,
        1006,
        f"{100 * (1 - asset.edited / asset.source):.1f}% shorter",
        32,
        MINT,
        "bold",
        "rm",
    )
    ln(p, E - 258, 985, E - 258, 1026, LINE, 2)
    label(
        p,
        E - 299,
        1006,
        seconds_str(asset.source - asset.edited) + " removed",
        30,
        PAPER,
        "bold",
        "rm",
    )


def ticks(n):
    if n == 0:
        return []
    duration = n / HZ
    step = 10 ** math.floor(math.log10(duration / 15))
    step *= next(k for k in (1, 2, 5, 10) if k * step >= duration / 16)
    return [(M + round(L * t / duration), t) for t in np.arange(0, duration, step)]


def axis(p, n, top):
    y, direction = (T, -1) if top else (V, 1)
    for x, t in ticks(n):
        ln(p, x, y, x, y + direction * 14, FAINT, 2)
        if x < E - 28:
            label(
                p,
                max(M + 10, x),
                y + direction * 31,
                f"{t:g}s",
                21,
                "#90A3B5",
                "mono",
                "mm",
            )
    ln(p, E, y, E, y + direction * 12, FAINT, 2)


def waveform_mask(x, S=3):
    # A true min/max envelope. A shared square-root amplitude scale reveals quieter sounds.
    a = x.mean(1)
    cols = L * S
    height = (A - T) * S
    if len(a) < cols:
        a = np.repeat(a, math.ceil(cols / len(a)))
    start = np.arange(cols + 1, dtype="int64") * len(a) // cols
    lo = np.minimum(0, np.minimum.reduceat(a, start[:-1]))
    hi = np.maximum(0, np.maximum.reduceat(a, start[:-1]))

    def ampl(k):
        return np.sqrt(np.clip(k, 0, 1)) * (height * 0.46)

    yy = np.arange(height)[:, None]
    env = (
        (yy < height * 0.5 + ampl(-lo) + 1) & (yy > height * 0.5 - ampl(hi) - 1)
    ).astype("uint8") * 255
    im = Image.fromarray(env)
    return im.resize((L, A - T), Image.Resampling.LANCZOS)


def draw_track(x, spans, inp, complete):
    h = A - T
    n = len(x)
    p = Image.new("RGB", (L, h), "#231F26" if inp else "#132635")
    if not n:
        label(p, L // 2, h // 2, "No audio retained", 34, MUTED, "bold", "mm")
        return p
    fg = Image.new("RGB", p.size, "#FFAC84" if complete else "#C68069")
    draw = ImageDraw.Draw(p)
    if inp:
        for j in range(-h, L + h, 17):
            draw.line((j, h, j + h, 0), fill="#36282B", width=1)
        draw.rectangle((0, 0, L - 1, 3), fill="#965A4B")
    for i, seg in enumerate(spans):
        a, b = seg[:2] if inp else seg[2:]
        u, v = round(L * a / n), round(L * b / n)
        if u == v:
            continue
        tint = (["#102F36", "#112C35"] if complete else ["#10252D", "#0D222B"])[i % 2]
        rect(p, u, 0, v - 1, h - 1, tint)
        rect(
            fg,
            u,
            0,
            v - 1,
            h - 1,
            (["#72F8D0", "#5CEEC0"] if complete else ["#40BFA6", "#4EBAA8"])[i % 2],
        )
        for j in (u, v - 1):
            ln(p, j, 0, j, h - 1, "#46786F" if inp else "#315658")
        if inp:
            rect(p, u, 0, v - 1, 3, "#46BAA1")
        else:
            rect(p, u, h - 4, v - 1, h - 1, "#46BAA1")
    for x_tick, _ in ticks(n):
        col = x_tick - M
        for y in range(7, h - 6, 11):
            ln(p, col, y, col, y + 3, "#33434C", 1)
    ln(p, 0, h // 2, L - 1, h // 2, "#50636D")
    p.paste(fg, (0, 0), waveform_mask(x))
    if not inp:
        for _, _, c, _ in spans[1:]:
            u = round(L * c / n)
            rect(p, u - 2, 0, u + 1, h - 1, "#0A1621")
            rect(p, u - 3, 0, u + 2, 8, "#8ED3BF")
    return p


def curves(asset):
    ans = []
    for a, b, c, d in asset.spans:
        x0, x1, y0, y1 = [
            L * val / n
            for val, n in [
                (a, asset.source),
                (b, asset.source),
                (c, asset.edited),
                (d, asset.edited),
            ]
        ]
        ans.append([x0, x1, y0, y1])
    return ans


def ribbon(im, edges, i, active, S=3):
    x0, x1, y0, y1 = edges
    h = B - A
    y = np.arange(h * S + 1, dtype=np.float64)
    f = y / (h * S)
    t = f * f * (3 - 2 * f)
    px = np.rint((x0 + (y0 - x0) * t) * S).astype(int)
    qx = np.rint((x1 + (y1 - x1) * t) * S).astype(int)
    a = list(zip(px + 1, y.astype(int)))
    b = list(zip(qx - 2, y.astype(int)))
    d = ImageDraw.Draw(im)
    fill = "#246D63" if active else ["#163537", "#122932"][i % 2]
    edge = "#69EBC2" if active else ["#2E625B", "#25504F"][i % 2]
    d.polygon(a + b[::-1], fill=fill)
    for path in (a, b):
        d.line(path, fill=edge, width=S * 2 if active else S)


def all_bands(c, active):
    # Draw antialiased connections between corresponding [start, stop) intervals.
    S = 3
    h = B - A
    p = Image.new("RGB", (L * S, h * S), INK)
    for j, edges in enumerate(c):
        if j != active:
            ribbon(p, edges, j, False, S)
    if active != -1:
        ribbon(p, c[active], active, True, S)
    return p.resize((L, h), Image.Resampling.LANCZOS)


def meter_data(x, step):
    # A tiny moving waveform of the last 12 frames of audible samples.
    z = x.mean(axis=1)
    z = np.pad(z, (0, (-len(z)) % step)).reshape(-1, step)
    level = np.sqrt(np.mean(np.square(z), axis=1))
    return np.rint(4 + 42 * np.clip((level / 0.155) ** 0.58, 0, 1)).astype(int)


def numtag(i, active):
    q = Image.new("RGBA", (46, 42))
    d = ImageDraw.Draw(q)
    if active:
        d.ellipse((5, 3, 41, 39), fill=MINT)
    else:
        d.ellipse((7, 5, 39, 37), fill="#0D1D27")
    label(
        q,
        23,
        21,
        str(i + 1),
        22 if i < 99 else 15,
        INK if active else "#C1DDDB",
        "bold",
        "mm",
    )
    return q


def heads(p, x, top, active, col):
    y0, y1 = (T, A) if top else (B, V)
    d = ImageDraw.Draw(p)
    u = round(x)
    d.line((u - 2, y0, u - 2, y1 - 1), fill="#19313A", width=2)
    d.line((u + 2, y0, u + 2, y1 - 1), fill="#19313A", width=2)
    d.line((u, y0, u, y1 - 1), fill=col, width=4 if active else 3)
    y = y0 if top else y1
    dy = -1 if top else 1
    if active:
        d.polygon(
            [
                (u, y + dy * 1),
                (u - 11, y + dy * 10),
                (u - 11, y + dy * 19),
                (u + 11, y + dy * 19),
                (u + 11, y + dy * 10),
            ],
            fill=col,
        )
    else:
        d.ellipse([u - 6, y - 6, u + 6, y + 6], fill=col)


def link(p, x0, x1):
    # Interpolate along exactly the same cubic as the interval mapping.
    x0 -= M
    x1 -= M
    start = max(0, int(min(x0, x1)) - 6)
    stop = min(L, math.ceil(max(x0, x1)) + 6)
    height = B - A
    w = stop - start
    S = 3
    tmp = Image.new("L", (w * S, height * S))
    path = [
        (
            round(S * (x0 - start + (x1 - x0) * f * f * (3 - 2 * f))),
            round(S * height * f),
        )
        for f in np.linspace(0, 1, 65)
    ]
    d = ImageDraw.Draw(tmp)
    d.line(path, fill=210, width=S * 3, joint="curve")
    tmp = tmp.resize((w, height), Image.Resampling.LANCZOS)
    p.paste(PAPER, (start + M, A, stop + M, B), tmp)


class Plot:
    """Keep the waveform pixels fixed. Animate the played region and both clocks."""

    def __init__(self, recording: Recording, source, edited, chapter, count):
        self.recording = recording
        self.chapter = chapter
        self.lengths = (recording.source, recording.edited)
        self.curves = curves(recording)
        self.centers = [M + round(sum(c) / 4) for c in self.curves]
        self.levels = meter_data(edited if chapter.output else source, chapter.step)
        self.played = []
        self.base = background().copy()
        header(self.base, recording, chapter.index, count, chapter.output)
        for k, (data, y) in enumerate(((source, T), (edited, B))):
            axis(self.base, len(data), k == 0)
            self.base.paste(draw_track(data, recording.spans, k == 0, False), (M, y))
            self.played.append(draw_track(data, recording.spans, k == 0, True))
        if chapter.output:
            ln(self.base, M, 950, M + 134, 950, MINT, 3)
        else:
            ln(self.base, M, 188, M + 102, 188, MINT, 3)
        self.active = None

    def bands(self, index):
        # Keep a single cached band image, even on recordings with many cuts.
        if index != self.active:
            self.active = index
            self.band_layer = all_bands(self.curves, index)
            self.tags = []
            last = -100
            for j, x in enumerate(self.centers):
                if j != index and (
                    x - last < 42 or (index >= 0 and abs(x - self.centers[index]) < 42)
                ):
                    continue
                self.tags.append((x, numtag(j, j == index)))
                last = x

    def frame(self, frame):
        ch = self.chapter
        t = frame - ch.pre
        playing = 0 <= t < ch.run
        pos = self.recording.position(ch.output, ch.sample(frame))
        j = pos.index
        p = self.base.copy()
        playheads = []
        for k, (val, n, y) in enumerate(
            zip((pos.source, pos.edited), self.lengths, (T, B))
        ):
            x = L * val / max(1, n)
            playheads.append(M + x)
            if round(x) > 0:
                p.paste(self.played[k].crop((0, 0, round(x), A - T)), (M, y))
            label(
                p,
                E - 210,
                [232, 903][k],
                tc(val),
                34,
                PAPER if k == ch.output else "#B4CED1",
                "mono",
                "rm",
            )
        self.bands(j)
        p.paste(self.band_layer, (M, A))
        if j >= 0:
            link(p, *playheads)
        for x, tag in self.tags:
            p.paste(tag, (x - 23, (B + A) // 2 - 21), tag)
        heads(p, playheads[0], True, not ch.output, PAPER if j != -1 else CUT)
        if self.recording.edited:
            heads(p, playheads[1], False, ch.output, PAPER if j != -1 else "#8A9AA7")
        name = "output" if ch.output else "input"
        if ch.run == 0:
            state = "No speech detected"
        elif playing:
            state = "Playing " + name
        else:
            state = name.capitalize() + (" next" if t < 0 else " complete")
        label(p, E - 126, 129, state, 37, MINT if playing else MUTED, "bold", "rm")
        d = ImageDraw.Draw(p)
        for s in range(12):
            m = t - 11 + s
            h = int(self.levels[m]) if 0 <= m < len(self.levels) else 4
            x = E - 94 + 8 * s
            d.rounded_rectangle(
                [x, 129 - h // 2, x + 4, 129 + h // 2],
                2,
                fill=MINT if playing else MUTED,
            )
        color = MINT if j >= 0 else CUT
        rect(p, M, 988, M + 5, 1025, color)
        label(
            p,
            M + 24,
            1005,
            f"Segment {j + 1:02}" if j >= 0 else "Removed",
            32,
            color,
            "bold",
        )
        left = f"{pos.start / HZ:.3f}"
        right = f"{pos.stop / HZ:.3f} s"
        width = font(27, "mono").getlength
        px = M + 265
        label(p, px, 1005, left, 27, PAPER, "mono")
        px += width(left) + 28
        label(p, px, 1005, "→", 28, MUTED, "reg")
        px += 52
        label(p, px, 1005, right, 27, PAPER, "mono")
        label(p, px + width(right) + 30, 1006, "in source", 26, MUTED)
        return p


def summary(recordings, start):
    """Show up to three recordings per page, with totals across the full batch."""
    total = sum(a.source for a in recordings)
    edit = sum(a.edited for a in recordings)
    spans = sum(len(a.spans) for a in recordings)
    p = background().copy()
    methods = {a.method for a in recordings}
    brand(p, methods.pop() if len(methods) == 1 else "multiple methods")
    n = len(recordings)
    noun = "recording" if n == 1 else "recordings"
    label(
        p,
        E,
        56,
        f"{start + 1}–{min(start + 3, n)} OF {n}",
        24,
        MUTED,
        "mono",
        "rm",
        space=2,
    )
    label(
        p,
        M - 1,
        160,
        f"{seconds_str(total - edit)} removed from {n} {noun}",
        64,
        PAPER,
        "big",
    )
    note = (
        f"{seconds_str(total)} of input became {seconds_str(edit)} in {spans} retained segment"
        + ("." if spans == 1 else "s.")
    )
    label(p, M, 245, note, 36, "#BDD0D9")
    widths = [M, 890, 1125, 1350, 1580, E]
    for k, (x, hd) in enumerate(
        zip(widths, ["RECORDING", "SEGMENTS", "INPUT", "OUTPUT", "REMOVED", "SHORTER"])
    ):
        label(p, x, 367, hd, 23, MUTED, "mono", "rm" if k else "lm", space=1.8)
    ln(p, M, 406, E, 406, LINE, 2)
    for i, ob in enumerate(recordings[start : start + 3]):
        y = 487 + i * 166
        a, b = ob.source, ob.edited
        label(p, M, y - 18, truncate(ob.title, 34, "bold", 595), 34, PAPER, "bold")
        v = M + round(565 * b / a)
        rect(p, M, y + 24, M + 564, y + 38, CUT)
        if v > M:
            rect(p, M, y + 24, v - 1, y + 38, MINT)
        if M < v < M + 564:
            rect(p, v - 1, y + 24, v + 1, y + 38, INK)
        for k, txt in enumerate(
            [
                str(len(ob.spans)),
                seconds_str(a),
                seconds_str(b),
                seconds_str(a - b),
                f"{100 * (1 - b / a):.1f}%",
            ]
        ):
            label(
                p,
                widths[k + 1],
                y,
                txt,
                34,
                (PAPER, PAPER, MINT, CUT, PAPER)[k],
                "mono",
                "rm",
            )
        ln(p, M, y + 82, E, y + 82, LINE, 2)
    label(
        p,
        M,
        984,
        "The detector responds to any voice. Overlapping speakers can remain in the edits.",
        32,
        "#C1D0D9",
    )
    return p
