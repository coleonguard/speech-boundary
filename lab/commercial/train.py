"""Fit all three repair models from scratch. Never load a research checkpoint."""

import json
import platform
from importlib.metadata import version

import dense
import model
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch.nn import functional as F

from prod import speech_boundary as worker
from tools.export_worker import trained_graphs

from . import HERE, OUT, SEED, data, digest, write
from .features import CACHE

CANDIDATE = OUT / "candidate"
EDGE_STEPS = 300
USAGE = "Commercial profile. LibriSpeech, LibriSpeech Alignments and AMI, CC BY 4.0. See prod/models/commercial/README.md."


def training_records():
    data.verify()
    # Reject any missing, duplicated, held-out or differently sourced tensor.
    pools = {}
    for corpus in ("libri", "ami"):
        expected = {
            (g, condition): digest(path)
            for _, g, path in data.tracks("train", corpus)
            for condition in ("mp3", "noise")
        }
        for row in json.loads((CACHE / (corpus + ".json")).read_text()):
            g, condition = row["group"], row["condition"]
            p = CACHE / f"{g}-{condition}.npz"
            if expected.pop((g, condition), None) != row["input"] or digest(p) != row["sha256"]:
                raise ValueError(f"Unexpected or changed training feature {p}")
            with np.load(p, allow_pickle=False) as z:
                pools.setdefault((corpus, condition), []).append(dict(z))
        if expected:
            raise ValueError("Incomplete training set")
    return list(pools.values())


def optimise(net, steps, max_lr, objective):
    opt = torch.optim.AdamW(net.parameters(), lr=max_lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr, total_steps=steps, pct_start=0.08)
    for i in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = objective(net)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i % 100 == 0 or i == steps:
            print(type(net).__name__, i, round(loss.item(), 5), flush=True)
    return net.eval()


def edges(pools):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    groups = [[r for r in pool if len(r["ex"])] for pool in pools]
    grid = torch.from_numpy(model.GRID)

    def objective(net):
        # Equal draws per source and condition, then uniform by reader or meeting.
        x = np.empty((128, 32, 141), "f")
        y = np.empty(128, "f")
        for i in range(len(x)):
            pool = groups[i % len(groups)]
            r = pool[rng.integers(len(pool))]
            k = rng.integers(len(r["ex"]))
            x[i], y[i] = r["ex"][k], r["ey"][k]
        inputs = torch.from_numpy(x)
        inputs[:, :9] += 0.13 * torch.randn(len(x), 1, 1)
        target = torch.from_numpy(y)[:, None]
        distribution = (-0.5 * ((grid - target) / 10.0).square()).softmax(1)
        return F.cross_entropy(net(inputs), distribution)

    return optimise(model.EdgeNet(), EDGE_STEPS, 0.005, objective)


def pause(pools):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    n, w, c = dense.BATCH, dense.W, dense.CH
    banks = []
    for pool in pools:
        xx = [r["windows"] for r in pool]
        banks.append((xx, np.cumsum([len(a) - w + 1 for a in xx])))

    def objective(net):
        # Same four tasks as dense.fit with balanced CC BY sources and conditions.
        batch = np.empty((n, w, c + 4), "f")
        for j in range(n):
            xx, lens = banks[j % len(banks)]
            off = rng.integers(lens[-1])
            k = np.searchsorted(lens, off, side="right")
            start = off - (lens[k - 1] if k else 0)
            batch[j] = xx[k][start : start + w]
        x, y = torch.from_numpy(batch).transpose(1, 2).contiguous().split([c, 4], 1)
        reverse = torch.rand(n) < 0.5
        xr = x[reverse].flip(2)
        xr[:, 27:29] = xr[:, [28, 27]]
        x[reverse] = xr
        y[reverse] = y[reverse][:, [0, 1, 3, 2]].flip(2)
        gain = 0.13 * torch.randn(n, 1, 1)
        x[:, :9] += gain
        x[:, 30:31] += gain * (32 / 60)
        pred, target = net(x.contiguous())[:, :, 36:-36], y[:, :, 36:-36]
        focus = 1.0 + 2 * target[:, 2:].amax(1)
        ce = F.binary_cross_entropy_with_logits(pred[:, :2], target[:, :2], reduction="none")
        boundary = F.binary_cross_entropy_with_logits(
            pred[:, 2:], target[:, 2:], pos_weight=torch.tensor(15.0)
        )
        return (focus * (ce[:, 0] + 0.6 * ce[:, 1])).mean() + 0.45 * boundary

    return optimise(dense.make(), dense.STEPS, 0.0035, objective)


def gaps(records):
    x, y = [np.concatenate([r[k] for r in records if len(r["gy"])]) for k in ("gx", "gy")]
    clf = HistGradientBoostingClassifier(
        max_iter=105,
        max_leaf_nodes=20,
        max_depth=6,
        learning_rate=0.065,
        l2_regularization=2.0,
        max_features=0.80,
        early_stopping=False,
        random_state=SEED,
    ).fit(x, y)
    buf = np.zeros((len(clf._predictors), 39, 5), float)
    for j, holder in enumerate(clf._predictors):
        for i, v in enumerate(holder[0].nodes):
            buf[j, i] = (
                [0, 0, i, i, v["value"]]
                if v["is_leaf"]
                else [v["feature_idx"], v["num_threshold"], v["left"], v["right"], 0]
            )
    return clf._baseline_prediction[0, 0], buf


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pools = training_records()
    records = [r for pool in pools for r in pool]
    counts = {k: sum(len(r[k]) for r in records) for k in ("ey", "windows", "gy")}
    print("Training from scratch", counts, flush=True)
    graphs = trained_graphs(edges(pools), pause(pools), gaps(records), USAGE)
    CANDIDATE.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for key, graph in graphs.items():
        p = CANDIDATE / (key + ".onnx")
        p.write_bytes(graph.SerializeToString())
        hashes[p.name] = digest(p)
    write(
        OUT / "fit.json",
        {
            "id": "local-libri-ami-v1",
            "profile": "commercial",
            "seed": SEED,
            "sources": digest(HERE / "sources.json"),
            "cohort": digest(HERE / "cohort.tsv"),
            "audit": digest(OUT / "audit.json"),
            "shared_vad": worker.VAD_SHA,
            "features": {k: digest(CACHE / (k + ".json")) for k in ("libri", "ami")},
            "training_tracks": len(records),
            "matched_endpoints": counts["ey"],
            "frames_10ms": counts["windows"],
            "gap_examples": counts["gy"],
            "edge_steps": EDGE_STEPS,
            "pause_steps": dense.STEPS,
            "python": platform.python_version(),
            "packages": {
                p: version(p)
                for p in ("numpy", "scipy", "scikit-learn", "torch", "onnx", "onnxruntime", "soundfile")
            },
            "sha256": hashes,
        },
    )


if __name__ == "__main__":
    main()
