"""A compact 10 ms multi-task convolutional model for speech, filled speech, starts and stops."""

import os, sys, time, hashlib, json
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d, gaussian_filter1d
import torch
from torch import nn
from torch.nn import functional as F
from cache5 import BASE, TEMP, FEAT, OUT, d, js, sha, trainpath, SEEDS, features, uid
from front import track
import lock

CH = 32
W = 384
STEPS = 650
BATCH = 24


def acoustics(f, n):
    # 10 ms windows centered at +5 ms. Absolute, track-relative and local spectral energy.
    t = np.arange(80, n + 80, 160, dtype=np.int32)
    s = f["spec"][np.minimum(t // 80, len(f["spec"]) - 1)].astype(np.float32)
    a = track(f["silero"], t)
    b = track(f["rev"], n - t)
    bins = s[:, :9]
    lo, hi = np.percentile(bins[::3], (8, 90), axis=0).astype("f")
    spread = (hi - lo).clip(8, 70)
    rel = ((bins - lo) / spread).clip(-1.0, 2.0)
    smooth = uniform_filter1d(bins, 61, axis=0, mode="nearest")
    local = ((bins - smooth) / 20).clip(-2.0, 2.0)
    c = np.stack(
        (
            a,
            b,
            s[:, 9].clip(0, 2),
            np.full_like(a, lo[-1] / 60),
            np.full_like(a, spread[-1] / 45),
        ),
        axis=1,
    )
    return np.column_stack((((bins + 28) / 32).clip(-2, 2), rel, local, c)).astype("f")


def prepared(t, f):
    x = acoustics(f, t["n"])
    ts = np.arange(len(x)) * 160 + 80
    r = np.asarray(t["ref"])
    raw = np.asarray(t["raw"])

    def mask(q):
        return (np.searchsorted(q.ravel(), ts, side="right") % 2).astype("f")

    def pulse(z):
        j = np.searchsorted(z, ts)
        dist = np.minimum(
            abs(ts - z[(j - 1).clip(0, len(z) - 1)]), abs(ts - z[j.clip(0, len(z) - 1)])
        )
        return np.exp(-0.5 * (dist / 320.0) ** 2).astype("f")

    y = np.stack([mask(r), mask(raw), pulse(r[:, 0]), pulse(r[:, 1])], axis=1)
    assert len(x) > W
    return np.column_stack([x, y]).astype("e")


def bank():
    dest = TEMP / "bank"
    dest.mkdir(exist_ok=True)
    index = {}
    need = {
        (r["source"], r["group"], r["condition"])
        for r in __import__("cache5").readcsv(BASE / "prior/tracks.csv")
        if r["split"] == "train" and r["source"] in "ALR"
    }
    assert len(need) == 474
    while True:
        for p in sorted(FEAT.glob("*.json")):
            g, w = p.stem.split("_", 1)
            if (g, w, "mp3") not in need:
                continue
            r = js(p)
            assert r["split"] == "train"
            for v, pst in sorted(r["views"].items()):
                assert (g, w, v) in need
                t = dict(**r, condition=v)
                assert sha(trainpath(g, w, v)) == pst["feat"]
                a = prepared(t, features(t))
                name = uid(t)
                out = dest / (name + ".npy")
                np.save(out, a)
                index[name] = dict(length=len(a), sha=sha(out), c=g)
                need.remove((g, w, v))
            if len(index) % 50 == 0:
                print("training tracks prepared", len(index), flush=True)
        if not need:
            break
        if "watch" not in sys.argv:
            raise RuntimeError(sorted(need)[:5])
        time.sleep(4)
    d.writejson(OUT / "training.json", index)
    print("Training acoustic windows ready", len(index), flush=True)


class Block(nn.Module):
    def __init__(self, c, dilation):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(c),
            nn.SiLU(),
            nn.Dropout1d(0.055),
        )

    def forward(self, x):
        return x + self.block(x)


def make():
    c = 24
    return nn.Sequential(
        nn.Conv1d(CH, c, 1, bias=False),
        nn.BatchNorm1d(c),
        nn.SiLU(),
        *(Block(c, k) for k in (1, 2, 4, 8, 16, 32, 64)),
        nn.Conv1d(c, 4, 1),
    )


def path(seed):
    return BASE / "weights" / f"pause-{seed}.npz"


def fit(seed):
    lock.checklock()
    assert not (OUT / "selection.json").exists()
    meta = js(OUT / "training.json")
    assert len(meta) == 474
    pools = []
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = make()
    # Per source, condition and training time proportional to the available center positions.
    for g in "LLLRAA":
        for v in ["mp3", "noise"]:
            names = [k for k, z in meta.items() if z["c"] == g and k.endswith("_" + v)]
            xx = [
                np.load(TEMP / "bank" / (name + ".npy"), mmap_mode="r")
                for name in names
            ]
            pools.append((xx, np.cumsum([len(a) - W + 1 for a in xx])))
    optim = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim, 0.0035, total_steps=STEPS, pct_start=0.08
    )
    losslog = []
    tic = time.monotonic()
    for it in range(STEPS):
        batch = np.empty((BATCH, W, CH + 4), np.float32)
        for j, (xx, lens) in enumerate(pools):
            for b in [j, j + 12]:
                off = rng.integers(lens[-1])
                k = np.searchsorted(lens, off, side="right")
                base = off - (lens[k - 1] if k else 0)
                batch[b] = xx[k][base : base + W]
        x = torch.from_numpy(batch[:, :, :CH].copy()).transpose(1, 2).contiguous()
        y = torch.from_numpy(batch[:, :, CH:].copy()).transpose(1, 2).contiguous()
        # Gain jitter. Reverse full windows with time-sensitive channels swapped.
        which = torch.rand(BATCH) < 0.5
        xr = x[which].flip(2)
        xr[:, 27:29] = xr[:, [28, 27]]
        x[which] = xr
        y[which] = y[which][:, [0, 1, 3, 2]].flip(2)
        gain = 0.13 * torch.randn(BATCH, 1, 1)
        x[:, :9] += gain
        x[:, 30:31] += gain * (32 / 60)
        optim.zero_grad(set_to_none=True)
        pred = net(x)[:, :, 36:-36]
        target = y[:, :, 36:-36]
        focus = 1.0 + 2 * target[:, 2:].amax(1)
        ce = F.binary_cross_entropy_with_logits(
            pred[:, :2], target[:, :2], reduction="none"
        )
        boundary = F.binary_cross_entropy_with_logits(
            pred[:, 2:], target[:, 2:], pos_weight=torch.tensor(15.0)
        )
        loss = (focus * (ce[:, 0] + 0.6 * ce[:, 1])).mean() + 0.45 * boundary
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        optim.step()
        sched.step()
        if it % 100 == 99 or it == STEPS - 1:
            losslog.append(float(loss.detach()))
            print(
                "fit",
                seed,
                it + 1,
                round(losslog[-1], 4),
                round(time.monotonic() - tic, 2),
                flush=True,
            )
    np.savez(
        path(seed),
        **{k: t.detach().cpu().numpy() for k, t in net.eval().state_dict().items()},
    )
    d.writejson(
        path(seed).with_suffix(".json"),
        dict(
            seed=seed,
            steps=STEPS,
            loss=losslog,
            batch=BATCH,
            train=sha(OUT / "training.json"),
            manifest=sha(OUT / "holdout.json"),
            checkpoint=sha(path(seed)),
            parameters=sum(p.numel() for p in net.parameters()),
        ),
    )


@lru_cache(None)
def network(seed):
    p = path(seed)
    assert sha(p) == js(p.with_suffix(".json"))["checkpoint"]
    net = make()
    with np.load(p) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return net.eval()


@torch.inference_mode()
def dense(x, seed):
    net = network(seed)
    y = []
    for a in range(0, len(x), 6000):
        b = min(len(x), a + 6000)
        start = max(0, a - 150)
        v = torch.from_numpy(x[start : min(len(x), b + 150)].T.copy())[None]
        y.append(net(v)[0, :, a - start : b - start].sigmoid().numpy())
    return np.concatenate(y, axis=1)


if __name__ == "__main__":
    if sys.argv[1] == "bank":
        bank()
    else:
        fit(int(sys.argv[1]))
