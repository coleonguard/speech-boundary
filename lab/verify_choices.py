"""Audit all selected validation rows. No external model or corpus required."""

from collections import defaultdict
from report import SRC, verify, m, read, SEEDS, METHODS
from guard import run
import numpy as np, json


def main():
    print("Validation selection", verify())
    ts = {m.ident(t): t for t in m.lines(SRC / "validation_refs.jsonl.gz")}
    assert len(ts) == 90
    grid = m.getcsv(SRC / "validation.csv") + m.getcsv(SRC / "supplement.csv")
    rows = {r["method"]: r for r in grid if int(r["family_pick"])}
    assert len(rows) == len(METHODS)
    codes = {r["id"]: k for k, r in rows.items()}
    settings = read(SRC / "supplement.json")["parameters"]
    ms = settings["local"][1]
    support = next(
        r["id"]
        for r in grid
        if r["method"] == "split" and json.loads(r["params"]) == [ms]
    )
    pr = defaultdict(dict)
    for k, s, i, p in m.lines(SRC / "validation_predictions.jsonl.gz"):
        if k in codes:
            pr[s, i][codes[k]] = p
        if k == support:
            pr[s, i]["support"] = p
    assert len(pr) == len(SEEDS) * len(ts)
    for (s, i), d in pr.items():
        for k, p in settings.items():
            d[k] = run(k, p, d["control"], d["hybrid"], {ms: d["support"]})
    for name, row in rows.items():
        acc = defaultdict(list)
        for (s, i), d in pr.items():
            r = m.score(ts[i], d[name])
            acc[s, ts[i]["c"]].append(r)
            acc[s, ""].append(r)
        for corpus in ("", "L", "R", "A"):
            stats = m.agg([m.combine(acc[s, corpus]) for s in SEEDS])
            for metric, value in stats.items():
                k = (corpus + "_" if corpus else "") + metric
                if k in row:
                    np.testing.assert_allclose(
                        value, float(row[k]), rtol=1e-10, atol=1e-9
                    )
    print("All 10 validation choices verified against saved predictions.")


if __name__ == "__main__":
    main()
