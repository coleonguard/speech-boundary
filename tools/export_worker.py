"""Offline conversion of the default local-repair checkpoints to portable CPU graphs.

Run from a checkout. The worker never imports this file, PyTorch or the lab.
"""

import io
import sys
from base64 import b64encode
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper as oh
from onnx import numpy_helper as nh
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab"))
import dense
import model
import pauses
import report

SEED = 1701
OUTPUT = ROOT / "prod"
WORKER = OUTPUT / "speech_boundary.py"


def export_vad():
    model_path = distribution("silero-vad").locate_file("silero_vad/data/silero_vad_16k_sequence.onnx")
    m = onnx.load(model_path)
    w = {t.name: nh.to_array(t) for t in m.graph.initializer}
    steps = []
    const = []

    def node(op, name, *args, **kwargs):
        steps.append(oh.make_node(op, list(args), [name], name=name, **kwargs))
        return name

    def add(name, value):
        const.append(nh.from_array(np.asarray(value), name))
        return name

    def shape(x, name, *dims):
        return node("Reshape", name, x, add(name + "_shape", dims))

    # A real FFT in the worker replaces a convolution with a fixed Fourier basis.
    m.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 516
    spec = "input"
    # For each 576-sample frame there are four STFT magnitudes. Lower
    # every padded three-tap convolution to one batched matrix product.
    h = shape(spec, "spec", -1, 4, 129)
    for i, (width, stride) in enumerate([(4, 1), (4, 2), (2, 2), (1, 1)]):
        prefix = "encoder." + str(i)
        kernel = w[prefix + ".weight"]
        outputs = kernel.shape[0]
        if i < 2:
            ix = np.arange(0, width, stride)[:, None] + np.arange(3)[None, :]
            padded = node("Pad", prefix + ".pad", h, add(prefix + ".pads", [0, 1, 0, 0, 1, 0]))
            h = node("Gather", prefix + ".patches", padded, add(prefix + ".offsets", ix), axis=1)
        else:
            kernel = kernel[:, :, 1 : 1 + width]
        kernel = kernel.transpose(0, 2, 1).reshape(outputs, -1)
        h = shape(h, prefix + ".windows", -1, kernel.shape[1])
        h = node(
            "Gemm",
            prefix + ".out",
            h,
            add(prefix + ".kernel", kernel),
            add(prefix + ".bias", w[prefix + ".bias"]),
            transB=1,
        )
        h = node("Relu", prefix + ".relu", h)
        h = shape(h, prefix + ".encoded", -1, (width + stride - 1) // stride, outputs)
    orig_nodes = list(m.graph.node)
    pos = next(i for i, n in enumerate(orig_nodes) if n.op_type == "LSTM")
    lstm = orig_nodes[pos]
    lstm.input[0] = h
    for name in list(lstm.input[1:4]) + ["output.weight", "output.bias"]:
        add(name, w[name])
    steps += orig_nodes[pos:]
    del m.graph.node[:]
    m.graph.node.extend(steps)
    del m.graph.initializer[:]
    m.graph.initializer.extend(const)
    del m.graph.value_info[:]
    oh.set_model_props(
        m,
        {
            "source": "Silero VAD 6.3, 16 kHz sequence model with batched convolutions",
            "license": (OUTPUT / "SILERO_LICENSE.txt").read_text(),
        },
    )
    onnx.checker.check_model(m)
    return m


def sample(scores, t):
    """Interpolate 32 ms Silero centers in the original sample clock."""
    q = (t - 256).double() / 512
    i = q.floor().long()
    w = (q - i.double()).float()
    last = scores.shape[0] - 1
    return (1 - w) * scores[i.clamp(0, last)] + w * scores[(i + 1).clamp(0, last)]


def features(spec, vad, length, t):
    return (
        sample(vad[0], t),
        sample(vad[1], length - t),
        spec[((t + 40) // 80).clamp(0, spec.shape[0] - 1)],
    )


class Edges(nn.Module):
    """Both directions of EdgeNet, including its inward-facing feature windows."""

    def __init__(self):
        super().__init__()
        self.net = model.load(ROOT / "lab/weights" / f"LR-{SEED}.npz")
        self.register_buffer("offsets", torch.arange(-350, 351, 5))
        self.register_buffer("sign", torch.tensor([1, -1])[:, None])

    def forward(self, spec, vad, length, spans):
        time = spans[:, :, None] + 16 * self.sign * self.offsets
        a, b, z = features(spec, vad, length, time)
        bins = z[:, :, :, :9]
        floor = torch.topk(bins[:, :, 10:48], 10, dim=2, largest=False).values[:, :, 9:10]
        top = torch.topk(bins[:, :, -50:-10], 9, dim=2).values[:, :, 8:9]
        rel = bins - floor
        extra = torch.stack(
            (
                z[:, :, :, 9].clamp(0, 2),
                torch.where(self.sign > 0, a, b),
                torch.where(self.sign > 0, b, a),
                self.sign.expand_as(a).float(),
                (self.offsets.float() / 100).expand_as(a),
            ),
            dim=-1,
        )
        x = torch.cat(
            (
                (bins + 25) / 30,
                (rel / (top - floor).clamp(8, 55)).clamp(-1.5, 2.5),
                (rel / 24).clamp(-2, 3),
                extra,
            ),
            dim=-1,
        )
        p = self.net(x.reshape(-1, 141, 32).transpose(1, 2)).softmax(1)
        # Interpolate the median within its 5 ms bin, then round once to samples.
        c = torch.cumsum(p, 1)
        j = (c < 0.5).long().sum(1, keepdim=True).clamp(max=100)
        frac = ((torch.gather(c, 1, j) - 0.5) / torch.gather(p, 1, j).clamp(min=1e-9)).clamp(0, 1)
        offset = (j * 5 - 250 + (0.5 - frac) * 5).clamp(-250, 250)
        return spans + (offset.reshape(-1, 2) * self.sign.T * 16).round().long()


class Pause(nn.Module):
    """Temporal classifier and the inputs from dense.acoustics on the 10 ms grid."""

    def __init__(self):
        super().__init__()
        self.net = dense.network(SEED)

    def forward(self, spec, tracks, levels):
        bins = spec[:, :9]
        lo, hi = levels[0], levels[1]
        spread = (hi - lo).clamp(8, 70)
        rel = ((bins - lo) / spread).clamp(-1, 2)
        padded = nn.functional.pad(bins.T[None], (30, 30), mode="replicate")
        local = ((bins - nn.functional.avg_pool1d(padded, 61, 1)[0].T) / 20).clamp(-2, 2)
        global_stats = torch.stack((lo[-1] / 60, spread[-1] / 45)).expand_as(tracks.T)
        x = torch.cat(
            (
                ((bins + 28) / 32).clamp(-2, 2),
                rel,
                local,
                tracks.T,
                spec[:, 9:10].clamp(0, 2),
                global_stats,
            ),
            dim=1,
        )
        return self.net(x.T[None])[0].sigmoid()


def avg(x):
    return x.float().mean(1)


def std(x):
    return torch.sqrt(((x - x.mean(1, keepdim=True)) ** 2).mean(1))


class Gaps(nn.Module):
    """The 57 window features and all 105 fixed-depth trees in one batch."""

    def __init__(self):
        super().__init__()
        bias, nodes = pauses.forest(SEED)
        self.register_buffer("bias", torch.tensor(bias))
        self.register_buffer("nodes", torch.from_numpy(nodes))
        self.register_buffer("fraction", torch.from_numpy(np.linspace(0.03, 0.97, 21)))
        self.register_buffer("flank", torch.arange(-1600, 1600, 160))
        self.register_buffer("rect", torch.arange(-3840, 3841, 480))
        self.register_buffer("tree_ids", torch.arange(len(nodes)))

    def forward(self, spec, vad, length, spans, levels):
        left = spans[:-1, 1]
        right = spans[1:, 0]
        duration = right - left
        mid = (left + right) // 2
        fields = [
            torch.log(1 + d.double() / 16)
            for d in (duration, left - spans[:-1, 0], spans[1:, 1] - right)
        ]
        t = (left[:, None] + duration[:, None] * self.fraction).round().long()
        f, r, s = features(spec, vad, length, t)
        for p in (f, r, (f + r) * 0.5):
            fields.extend([p.amin(1), avg(p), p[:, 10], avg(p < 0.2), avg(p < 0.65)])
        floor = s[:, :, :9].mean(1)
        e = s[:, :, 8]
        fields.extend([floor[:, -1], std(e), e.amin(1), e.amax(1)])
        for q in (levels[0], levels[1], levels[2]):
            fields.extend([floor[:, -1] - q[-1], (floor - q).abs().mean(1)])
        lo, hi = levels[0, -1], levels[2, -1]
        fields.extend([v.expand_as(left) for v in (lo, hi, hi - lo)])
        for at in (left - 1600, right + 1600, mid):
            f, r, s = features(spec, vad, length, at[:, None] + self.flank)
            e = s[:, :, 8]
            fields.extend(
                [
                    avg(f),
                    avg(r),
                    avg(abs(f - r)),
                    avg(e) - floor[:, -1],
                    std(e),
                    e.amax(1) - floor[:, -1],
                ]
            )
        for at in (left, right):
            f, r, s = features(spec, vad, length, at[:, None] + self.rect)
            fields.extend([avg((f + r) * 0.5 < p) for p in (0.40, 0.15)])
            fields.extend([avg(s[:, :, 8].double() < lo + v * (hi - lo)) for v in (0.15, 0.32)])
        x = torch.stack([v.float() for v in fields], 1)
        # Leaf links point to themselves. Six gathers also handle shallower trees.
        idx = torch.zeros_like(left)[:, None] + self.tree_ids * 0
        for _ in range(6):
            nodes = self.nodes[self.tree_ids, idx]
            val = torch.gather(x, 1, nodes[:, :, 0].long()).double()
            idx = torch.where(val <= nodes[:, :, 1], nodes[:, :, 2], nodes[:, :, 3]).long()
        score = self.nodes[self.tree_ids, idx][:, :, 4].sum(1) + self.bias
        return torch.sigmoid(score.float())


def export(net, inputs, axes):
    buf = io.BytesIO()
    torch.onnx.export(
        net.eval(),
        tuple(inputs.values()),
        buf,
        opset_version=17,
        dynamo=False,
        input_names=list(inputs),
        output_names=["result"],
        dynamic_axes=axes,
    )
    graph = onnx.load_from_string(buf.getvalue())
    oh.set_model_props(
        graph,
        {
            "seed": str(SEED),
            "model": type(net).__name__,
            "usage": "Noncommercial research weights. See the speech-boundary repository for data credits.",
        },
    )
    onnx.checker.check_model(graph)
    return graph


def main():
    torch.set_num_threads(1)
    if distribution("silero-vad").version != "6.3":
        raise RuntimeError("Use silero-vad 6.3 for this export")
    if report.verify() != "local":
        raise RuntimeError("Unexpected default detector")
    base = {
        "spec": torch.zeros(123, 10),
        "vad": torch.zeros(2, 20),
        "length": torch.tensor(9800),
        "spans": torch.tensor([[160, 1700], [2200, 4800], [5430, 9200]]),
    }
    axes = {"spec": {0: "steps"}, "vad": {1: "frames"}, "spans": {0: "intervals"}}
    gap_inputs = dict(**base, levels=torch.zeros(3, 9, dtype=torch.float64))
    pause = {"spec": torch.zeros(64, 10), "tracks": torch.zeros(2, 64), "levels": torch.zeros(2, 9)}
    graphs = {
        "vad": export_vad(),
        "pause": export(Pause(), pause, {"spec": {0: "steps"}, "tracks": {1: "steps"}}),
        "gaps": export(Gaps(), gap_inputs, axes),
        "edges": export(Edges(), base, axes),
    }
    # The worker is its own source. Regenerate only the four data lines at the end.
    source = WORKER.read_text(encoding="utf-8")
    header, marker, payload = source.partition("\n_VAD = _load(")
    if not marker or "# Generated ONNX data" not in header or len(payload.splitlines()) != 4:
        raise ValueError("Unexpected worker footer")
    lines = [header + "\n"]
    for name, graph in graphs.items():
        blob = b64encode(graph.SerializeToString())
        lines.append(f"_{name.upper()} = _load(b64decode({blob!r}))\n")
    packed = "".join(lines)
    compile(packed, str(WORKER), "exec")
    WORKER.write_text(packed, encoding="utf-8")
    print(f"Exported {len(graphs)} models to {WORKER.name}")


if __name__ == "__main__":
    main()
