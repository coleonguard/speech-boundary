"""Feature-only repair rules. No file ID or reference labels reach the decoder."""

from functools import cached_property, lru_cache
import ctypes as ct
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d
from cache5 import checkpoint, refine
from front import propose, track
from score import validate
import dense, pauses
from itertools import product


def configs():
    return {
        "control": [()],
        "merge": [
            (k,) for k in (70, 100, 130, 150, 165, 180, 200, 225, 260, 320, 450, 650)
        ],
        "split": [(k,) for k in (100, 130, 150, 170, 190, 215, 235, 270, 320)],
        "joint": [(k,) for k in (100, 130, 150, 165, 180, 195, 220, 250, 310)],
        "trees": [(k,) for k in (0.20, 0.32, 0.42, 0.50, 0.58, 0.66, 0.75, 0.84)],
        "dense": list(product((0.35, 0.46, 0.55, 0.65), (70, 120, 155, 180, 210, 270))),
        "path": list(product((4, 8, 12, 18, 26), (-0.12, 0, 0.12))),
        "hybrid": list(product((6, 12, 20), (-0.08, 0.08), (0.5, 1.0))),
    }


def close(spans, ms):
    return pauses.joinby(
        spans, [a - b >= ms * 16 for (_, b), (a, _) in zip(spans, spans[1:])]
    )


def resplit(spans, source, ms):
    gaps = [(b, a) for (_, b), (a, _) in zip(source, source[1:]) if a - b >= ms * 16]
    j = 0
    out = []
    for a, b in spans:
        while j < len(gaps) and gaps[j][0] < b:
            u, v = gaps[j]
            if u - a >= 1280 and b - v >= 1280:
                out.append([a, u])
                a = v
            j += 1
        out.append([a, b])
    return out


def regions(bits, n, gap, minspeech=80):
    idx = np.flatnonzero(np.diff(np.r_[0, np.asarray(bits, dtype=np.int8), 0]))
    if not len(idx):
        return []
    spans = np.minimum(n, idx * 160).reshape(-1, 2)
    split = np.flatnonzero(spans[1:, 0] - spans[:-1, 1] >= gap * 16)
    result = np.column_stack(
        [spans[np.r_[0, split + 1], 0], spans[np.r_[split, len(spans) - 1], 1]]
    )
    return result[result[:, 1] - result[:, 0] >= minspeech * 16].tolist()


@lru_cache(None)
def clib():
    lib = ct.CDLL(str(Path(__file__).with_name("path.so")))
    f = lib.decode_path
    f.restype = None
    f.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
    ] * 3 + [
        ct.c_int,
        np.ctypeslib.ndpointer(dtype=np.int8, ndim=1, flags="C_CONTIGUOUS"),
    ]
    return f


def viterbi(margin, start, stop):
    assert len(margin) == len(start) == len(stop)
    y = np.empty(len(margin), np.int8)
    clib()(
        *(np.ascontiguousarray(t, dtype="f") for t in (margin, start, stop)), len(y), y
    )
    return y


def combine(a, b, w):
    if not a:
        return []
    return np.rint((1 - w) * np.array(a) + w * np.array(b)).astype(np.int64).tolist()


class Evidence:
    def __init__(self, f, n):
        self.f = f
        self.n = n

    @cached_property
    def basic(self):
        return propose(self.f, self.n, "B")

    @cached_property
    def fine(self):
        return pauses.overseg(self.f, self.n)

    @cached_property
    def X(self):
        return dense.acoustics(self.f, self.n)

    @cached_property
    def G(self):
        return (
            pauses.gap_features(self.f, self.n, self.fine)
            if len(self.fine) > 1
            else None
        )


class Run:
    def __init__(self, e, seed):
        self.e = e
        self.seed = seed
        self.n = e.n
        self.saved = {}

    def refine(self, segments):
        return refine(checkpoint(self.seed), self.e.f, self.n, segments)

    @cached_property
    def old(self):
        return self.refine(self.e.basic)

    @cached_property
    def fine(self):
        return self.refine(self.e.fine)

    @cached_property
    def scores(self):
        return (
            pauses.probability(self.seed, self.e.G)
            if self.e.G is not None
            else np.zeros(0)
        )

    @cached_property
    def neural(self):
        return dense.dense(self.e.X, self.seed)

    @cached_property
    def mix(self):
        # Retain soft confidence throughout each gap, including pauses that did not
        # survive the coarse 180 ms proposal rule.
        coarse, raw, _, _ = self.neural
        state = np.zeros(len(raw), np.float32)
        pr = self.e.fine
        for i, (a, b) in enumerate(pr):
            state[a // 160 : b // 160] = 1.0
            if i:
                state[pr[i - 1][1] // 160 : a // 160] = 1.0 - self.scores[i - 1]
        return (
            0.55 * coarse
            + 0.20 * raw
            + 0.15 * state
            + 0.10 * self.e.X[:, 27:29].mean(1)
        )

    def sequence(self, cost, bias, mix):
        coarse, raw, on, off = self.neural
        speech = self.mix if mix else 0.75 * coarse + 0.25 * raw
        m = (2 * speech - 1) + bias
        st = (cost / 2) * (1 - 0.80 * on)
        ed = (cost / 2) * (1 - 0.80 * off)
        return regions(viterbi(m, st, ed), self.n, 80)

    def decode(self, k, params):
        if k == "control":
            ans = self.old
        elif k == "merge":
            ans = close(self.old, params[0])
        elif k == "split":
            ans = resplit(self.old, self.fine, params[0])
        elif k == "joint":
            ans = close(resplit(self.old, self.fine, params[0]), params[0])
        elif k == "trees":
            ans = pauses.joinby(self.fine, self.scores >= params[0])
        elif k == "dense":
            p, g = params
            ans = regions(
                (0.60 * self.neural[0] + 0.40 * self.neural[1]) >= p, self.n, g
            )
        elif k == "path":
            ans = self.sequence(*params, False)
        elif k == "hybrid":
            cost, bias, w = params
            if (cost, bias) not in self.saved:
                a = self.sequence(cost, bias, True)
                self.saved[cost, bias] = [a, self.refine(a)]
            ans = combine(*self.saved[cost, bias], w)
        else:
            raise KeyError(k)
        validate(ans, self.n)
        return ans
