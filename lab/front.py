"""Mono audio to candidate regions. Same first stage and 5 ms clock as the prior A+B benchmark."""

from functools import lru_cache

import numpy as np
from scipy.fft import rfft
from segments import frames, load_silero, post


@lru_cache(None)
def sil_parts():
    import torch

    torch.set_num_threads(1)
    net = load_silero()._model
    assert net.context_size_samples == 64
    rnn = torch.nn.LSTM(128, 128, 1).eval()
    rnn.load_state_dict({n + "_l0": v for n, v in net.decoder.rnn.state_dict().items()})
    return net, rnn


def fast_silero(x):
    import torch

    net, rnn = sil_parts()
    state = None
    out = []
    with torch.inference_mode():
        for i in range(0, len(x), 512 * 256):
            z = x[max(0, i - 64) : i + 512 * 256].astype(np.float32) / 32768
            pad = 64 if i == 0 else 0
            frame = (
                torch.from_numpy(np.pad(z, (pad, (-len(z) - pad + 64) % 512)))
                .unfold(0, 576, 512)
                .contiguous()
            )
            enc = net.encoder(net.run_extractors(frame))[:, :, 0]
            h, state = rnn(enc.unsqueeze(1), state)
            out.append(net.decoder.decoder(h[:, 0, :, None]).flatten().numpy())
    return np.concatenate(out)


def spectrum(x):
    # 20 ms centered Hann windows, 5 ms hop. Power in eight bands, total energy and spectral flux.
    w = np.hanning(320).astype(np.float32)
    edges = [0, 5, 11, 20, 38, 66, 114, 174, 257]
    feats = []
    for a in range(0, len(x), 16000 * 90):
        b = min(a + 16000 * 90, len(x))
        z = x[max(a - 160, 0) : min(len(x), b + 160)].astype("f") / 32768
        z = np.pad(z, (160 if not a else 0, max(0, b + 160 - len(x))))
        f = np.lib.stride_tricks.sliding_window_view(z, 320)[::80][
            : ((b - a + 79) // 80)
        ]
        amp = abs(rfft(f * w, 512, axis=1))
        energy = np.add.reduceat(amp**2, edges[:-1], axis=1)
        flux = np.sqrt(
            np.sum(np.diff(amp, axis=0, prepend=amp[:1]) ** 2, axis=1)
            / (1e-7 + energy.sum(1))
        )
        feats.append(
            np.column_stack(
                (
                    10 * np.log10(np.maximum(1e-9, energy)),
                    10 * np.log10(1e-9 + energy.sum(1)),
                    flux.clip(0, 4),
                )
            ).astype(np.float16)
        )
    return np.concatenate(feats)


def track(z, t, hop=512, origin=256):
    q = (t - origin) * (1.0 / hop)
    i = np.floor(q).astype(np.int32)
    w = (q - i).astype("f")
    return (1 - w) * z[i.clip(0, len(z) - 1)] + w * z[(i + 1).clip(0, len(z) - 1)]


def signals(vals, n, mode, t):
    f = track(vals["silero"], t)
    data = {"F": f}
    v = f
    if "B" in mode:
        r = track(vals["rev"], n - t)
        data["B"] = r
        v = (f + r) * 0.5
    if "D" in mode:
        for k in ("ten", "webrtc", "fire", "aed"):
            data[k] = track(vals[k], t, 160, 200 if k in ("fire", "aed") else 80)
        v = (
            0.44 * v
            + 0.22 * data["ten"]
            + 0.12 * data["webrtc"]
            + 0.11 * (data["fire"] + data["aed"])
        )
    data["mix"] = v
    return data


def propose(vals, n, mode):
    if not ("B" in mode or "D" in mode):
        return post(vals["silero"], 512, n)
    t = np.arange(80, n + 80, 160, dtype=np.int32)
    v = signals(vals, n, mode, t)["mix"]
    return post(v, 160, n, 0.45, 0.33)


def decode(spans, delta, n):
    if not spans:
        return []
    orig = np.array(spans, dtype=np.int64)
    pred = orig + np.rint(delta.reshape(-1, 2) * [16, -16]).astype("int64")
    middle = (orig[:-1, 1] + orig[1:, 0]) // 2
    pred[:, 0] = np.maximum(pred[:, 0], np.r_[0, middle])
    pred[:, 1] = np.minimum(pred[:, 1], np.r_[middle, n])
    bad = pred[:, 1] - pred[:, 0] < 1280
    pred[bad] = orig[bad]
    return pred.tolist()


def rms(x, k):
    # Keep memory bounded on full meeting files.
    return np.concatenate(
        [
            np.sqrt(
                np.mean(
                    (frames(x[start : start + k * 6000], k).astype(np.float32) / 32768)
                    ** 2,
                    axis=1,
                )
            )
            for start in range(0, len(x), k * 6000)
        ]
    )


import itertools


def prefix(x):
    return np.r_[0, np.cumsum(x, dtype=np.int64)]


def verifier(vals):
    # E uses independent weak evidence in a proposed deletion plus local quietness.
    # All inputs (Silero and RMS) are available even without B, C or D.
    f = vals["silero"] >= 0.05
    weak = prefix(f[:-2] & f[1:-1] & f[2:])
    e = vals["rms"]
    loud = prefix(e > np.percentile(e, 90) * 10 ** (-15 / 20))

    def accept(a, b):
        lo = (a + 511) // 512
        hi = b // 512 - 2
        if hi > lo and weak[hi] > weak[lo]:
            return False
        i = a // 160
        j = (b + 159) // 160
        return 20 * (loud[j] - loud[i]) <= j - i

    return accept


def proposals(spans, minimum):
    return [
        (b + 16 * 80, c - 16 * 120)
        for (_, b), (c, _) in itertools.pairwise(spans)
        if c - b >= 16 * max(minimum, 450)
    ]
