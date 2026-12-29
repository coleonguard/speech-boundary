"""A tiny, direction-aware convolutional network for local speech boundary refinement."""

import os
from pathlib import Path

import numpy as np
import torch
from front import decode, track
from torch import nn

# 5 ms centers. Context extends 100 ms on each side of the 500 ms search region.
GRID = np.arange(-250, 251, 5, dtype="f")
R = np.arange(-350, 351, 5, dtype=np.int32)
WEIGHTS = Path(os.environ.get("EDGE_WEIGHTS", Path(__file__).parent / "weights"))


def inputs(v, n, spans):
    """All endpoints face inwards. Positive shifts remove material for either endpoint."""
    mid = np.asarray(spans, dtype=np.int64).reshape(-1, 1)
    orient = np.tile([1, -1], len(spans)).reshape(-1, 1)
    if not len(spans):
        return np.empty((0, 32, len(R)), dtype="f")
    t = mid + 16 * orient * R
    i = ((t + 40) // 80).clip(0, len(v["spec"]) - 1)
    spec = v["spec"][i].astype("f")
    bins = spec[:, :, :9]
    # Estimate local ambient spectrum and active level with robust quantiles.
    floor = np.partition(bins[:, 10:48], 9, axis=1)[:, 9:10]
    ceiling = np.partition(bins[:, -50:-10], 31, axis=1)[:, 31:32]
    rel = bins - floor
    scale = (ceiling - floor).clip(8, 55)
    f = track(v["silero"], t)
    b = track(v["rev"], n - t)
    direction = np.broadcast_to(orient, t.shape)
    pos = np.broadcast_to(R / 100.0, t.shape)
    data = np.concatenate(
        [
            (bins + 25.0) / 30.0,
            (rel / scale).clip(-1.5, 2.5),
            (rel / 24.0).clip(-2.0, 3.0),
            np.stack(
                [
                    spec[:, :, 9].clip(0, 2),
                    np.where(orient > 0, f, b),
                    np.where(orient > 0, b, f),
                    direction,
                    pos,
                ],
                axis=-1,
            ),
        ],
        axis=-1,
    )
    return np.ascontiguousarray(data.transpose(0, 2, 1), dtype="f")


class EdgeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.inproj = nn.Sequential(
            nn.Conv1d(32, 16, 1, bias=False), nn.BatchNorm1d(16), nn.SiLU()
        )
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(16, 16, 3, padding=d, dilation=d, bias=False),
                nn.BatchNorm1d(16),
                nn.SiLU(),
                nn.Dropout1d(0.06),
            )
            for d in (1, 2, 5, 10)
        )
        self.out = nn.Conv1d(16, 2, 1)

    def forward(self, x):
        start = x[:, 30, 0] > 0
        h = self.inproj(x)
        for layer in self.layers:
            h = h + layer(h)
        logits = self.out(h)[:, :, 20:-20]
        return torch.where(start[:, None], logits[:, 0], logits[:, 1])


def save(net, p):
    p.parent.mkdir(exist_ok=True, parents=True)
    np.savez(p, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})


def load(p=None):
    net = EdgeNet()
    with np.load(p or WEIGHTS / "edge-0.npz", allow_pickle=False) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return net.eval()


@torch.inference_mode()
def probabilities(net, v, n, spans):
    if not spans:
        return np.empty((0, len(GRID)), dtype="f")
    out = []
    for i in range(0, len(spans), 128):
        x = inputs(v, n, spans[i : i + 128])
        z = net(torch.from_numpy(x)).softmax(1).numpy()
        if not np.isfinite(z).all():
            raise ValueError("non-finite model output")
        out.append(z)
    return np.concatenate(out)


def quantile(p, q):
    if not (0 < q < 1):
        raise ValueError("quantile must be in (0,1)")
    c = p.cumsum(1)
    j = (c < q).sum(1).clip(0, len(GRID) - 1)
    i = np.arange(len(p))
    # Assume uniform density inside the 5 ms bin.
    r = ((c[i, j] - q) / np.maximum(1e-9, p[i, j])).clip(0, 1)
    return (GRID[j] + (0.5 - r) * 5).clip(-250, 250)


def predict(n, spans, p, q=0.5):
    return decode(spans, quantile(p, q), n)


def frame_point(p):
    """Secondary metric-specific decision. Maximize probability within a 30 fps frame of each edge."""
    from scipy.ndimage import convolve1d

    # Offsets at +/-35 ms contribute a sixth of one 5 ms bin beyond 32.5 ms.
    w = np.array([1 / 6] + [1.0] * 13 + [1 / 6], dtype="f")
    score = convolve1d(p, w, axis=1, mode="constant", cval=0.0)
    return GRID[score.argmax(1)]
