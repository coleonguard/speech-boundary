"""Extra validation study. Always use frozen choices for fresh and replay inference."""

from pathlib import Path
from collections import defaultdict
import itertools, sys, gzip, json, os
import numpy as np
import metrics as m
from guard import options, run
from score import validate

BASE = Path(__file__).resolve().parent
P = BASE / "results"
PRE = "153b7dc0e93dacc3d028bea76f983d3f2c65a82061e43daa3af5efa786e5c8d4"
PLAN = "313980e1ad584455c0a95ebdd4ccf6eb5abb25e8b791e6a19ff52eef60161ce1"
DOC = P / "supplement.json"
SEEDS = (1701, 2903, 4709)


def check():
    assert m.sha(P / "selection.json") == PRE and m.sha(BASE / "supplement.md") == PLAN
    z = json.loads((P / "selection.json").read_text())
    for path, h in z["hashes"].items():
        assert m.sha(BASE / path) == h
    assert m.sha(P / "validation.csv") == z["validation"]
    assert m.sha(P / "validation_predictions.jsonl.gz") == z["predictions"]
    assert m.sha(P / "validation_refs.jsonl.gz") == z["refs"]
    return {
        p: m.sha(BASE / p)
        for p in ["supplement.md", "guard.py", "addendum.py", "results/selection.json"]
    }


def select():
    h = check()
    assert not DOC.exists()
    ts = {m.ident(t): t for t in m.lines(P / "validation_refs.jsonl.gz")}
    grid = m.getcsv(P / "validation.csv")
    picks = {r["method"]: r["id"] for r in grid if int(r["family_pick"])}
    levels = {
        r["id"]: json.loads(r["params"])[0] for r in grid if r["method"] == "split"
    }
    buffer = defaultdict(dict)
    for k, s, i, pr in m.lines(P / "validation_predictions.jsonl.gz"):
        if k in levels:
            buffer[s, i][levels[k]] = pr
        if k in [picks["control"], picks["hybrid"]]:
            buffer[s, i][k.split("-")[0]] = pr
    assert len(buffer) == len(ts) * len(SEEDS)
    base = grid[0]
    rows = []
    for method, params in options().items():
        for j, param in enumerate(params):
            acc = defaultdict(list)
            for (s, i), entry in buffer.items():
                pred = run(method, param, entry["control"], entry["hybrid"], entry)
                z = m.score(ts[i], pred)
                acc[s, ts[i]["c"]].append(z)
                acc[s, ""].append(z)
            st = {
                g: m.agg([m.combine(acc[s, g]) for s in SEEDS])
                for g in ("", "R", "L", "A")
            }

            def loss(g):
                return 0.5 * sum(
                    st[g][f] / float(base[(g + "_" if g else "") + f])
                    for f in ["mae", "p95"]
                )

            now = st[""]
            penalty = sum(
                max(0, float(base[z]) - now[z] - lim)
                for z, lim in [("recall", 0.25), ("precision", 0.25), ("durf", 1.0)]
            )
            cost = 0.5 * loss("") + sum(loss(g) for g in "RLA") / 6
            row = dict(
                id=f"{method}-{j}",
                method=method,
                params=json.dumps(param),
                eligible=int(penalty == 0),
                shortfall=penalty,
                objective=cost,
                **{
                    f: now[f]
                    for f in "mae p95 median recall precision segf durf splits merges miss extra gt500".split()
                },
                **{
                    f"{g}_{f}": st[g][f]
                    for g in "RLA"
                    for f in ["mae", "p95", "recall", "precision"]
                },
            )
            rows.append(row)
            if j % 10 == 0:
                print("validated", method, j, flush=True)
    key = lambda r: (float(r["shortfall"]), round(float(r["objective"]), 12))
    winners = {
        g: min([row for row in rows if row["method"] == g], key=key) for g in options()
    }
    winner = min(grid + rows, key=key)
    for r in rows:
        r["family_pick"] = int(r["id"] == winners[r["method"]]["id"])
    m.makecsv(P / "supplement.csv", rows)
    doc = dict(
        choice=winner["method"],
        parameters={g: json.loads(r["params"]) for g, r in winners.items()},
        hashes=h,
        validation=m.sha(P / "supplement.csv"),
    )
    DOC.write_text(json.dumps(doc, sort_keys=True, indent=2) + "\n")
    print(doc["choice"], m.sha(DOC))
    for r in winners.values():
        print(
            *[
                r[k]
                for k in "id params eligible objective mae p95 recall precision durf splits merges".split()
            ]
        )


def infer(stage):
    h = check()
    doc = json.loads(DOC.read_text())
    assert doc["hashes"] == h and doc["validation"] == m.sha(P / "supplement.csv")
    import torch

    torch.set_num_threads(1)
    from cache5 import records, features
    from repair import Evidence, Run

    ms = doc["parameters"]["local"][1]
    ts = {m.ident(t): t for t in records(stage)}
    data = defaultdict(dict)
    for key, s, i, p in m.lines(P / f"{stage}_predictions.jsonl.gz"):
        if key in ["control", "hybrid", "split"]:
            data[s, i][key] = p
    assert len(data) == len(ts) * len(SEEDS)
    with gzip.open(P / f"{stage}_added.jsonl.gz", "wt") as ff:
        for index, (i, t) in enumerate(ts.items()):
            e = Evidence(features(t), t["n"])
            for seed in SEEDS:
                r = Run(e, seed)
                q = data[seed, i]
                assert r.decode("split", [320]) == q["split"]
                fine = {ms: r.decode("split", [ms])}
                for k, param in doc["parameters"].items():
                    a = run(k, param, q["control"], q["hybrid"], fine)
                    validate(a, t["n"])
                    m.writejs(ff, [k, seed, i, a])
                m.writejs(ff, ["support", seed, i, fine[ms]])
                del r
            del e
            if index % 10 == 0:
                print(stage, index, flush=True)
    print(stage, "complete")


if __name__ == "__main__":
    if sys.argv[1] == "val":
        select()
    else:
        assert sys.argv[1] in ["fresh", "test"]
        infer(sys.argv[1])
