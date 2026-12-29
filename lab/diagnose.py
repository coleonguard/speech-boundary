"""Measure recoveries, newly damaged references, and large errors. No selection."""

from collections import Counter, defaultdict
import numpy as np
from score import intersect, score_one
from report import m, SRC, DEST, SEEDS, METHODS, read, predictions


def vector(t, p):
    stat, rows = score_one("", t["n"], t["ref"], p)
    _, edges = intersect(t["ref"], p)
    ni = Counter(i for v, i, j in edges)
    nj = Counter(j for v, i, j in edges)
    split = np.array([ni[i] > 1 for i in range(len(rows))], bool)
    merge = np.zeros(len(rows), bool)
    for _, i, j in edges:
        if nj[j] > 1:
            merge[i] = True
    ok = np.array([q["pred_i"] is not None for q in rows], bool)
    err = np.array([[q["on_ms"], q["off_ms"]] for q in rows], float)
    assert sum(split) == stat["splits"]
    return np.column_stack([split, merge, ok, err])


def main():
    out = []
    for stage in ["fresh", "test"]:
        ts = {m.ident(t): t for t in m.lines(SRC / f"{stage}_refs.jsonl.gz")}
        z = {(k, s, i): vector(ts[i], p) for k, s, i, p in predictions(stage)}
        idx = sorted(ts)
        for name, ids in (
            [("fresh", idx)]
            if stage == "fresh"
            else [
                ("replay", idx),
                ("previous_primary", [i for i in idx if ts[i]["c"] == "R"]),
            ]
        ):
            for key in METHODS:
                runs = []
                for seed in SEEDS:
                    base, x = [
                        np.vstack([z[k, seed, i] for i in ids])
                        for k in ["control", key]
                    ]
                    bsplit, bmerge, bok = base[:, :3].T.astype(bool)
                    split, merge, ok = x[:, :3].T.astype(bool)
                    clean = ok & ~(split | merge)
                    start = abs(x[:, 3])
                    stop = abs(x[:, 4])
                    extreme = (np.abs(x[:, 3:]) > 500).sum(axis=1)
                    bclean = bok & ~(bsplit | bmerge)
                    bbad = bsplit | bmerge
                    err = split | merge
                    common = ok & bok
                    d = dict(
                        ref=len(x),
                        split=split.sum(),
                        merge_affected=merge.sum(),
                        either=err.sum(),
                        both=(split & merge).sum(),
                        clean_match=clean.sum(),
                        new_match=(~bok & ok).sum(),
                        lost_match=(bok & ~ok).sum(),
                        was_split_now_clean=(bsplit & clean).sum(),
                        was_merged_now_clean=(bmerge & clean).sum(),
                        was_either_now_clean=(bbad & clean).sum(),
                        was_clean_now_split=(bclean & split).sum(),
                        was_clean_now_merged=(bclean & merge).sum(),
                        was_clean_now_either=(bclean & err).sum(),
                        gt500_endpoints=extreme.sum(),
                        gt500_with_overlap_error=extreme[err].sum(),
                        gt500_from_split=extreme[split].sum(),
                        gt500_from_merge=extreme[merge].sum(),
                        reliable100=(ok & (start <= 100) & (stop <= 100)).sum(),
                        missed_or_over500=((~ok) | (extreme > 0)).sum(),
                        same_per_run=common.sum(),
                        mae_ms_on_common=np.mean(np.abs(x[common, 3:])),
                        p95_ms_on_common=np.percentile(np.abs(x[common, 3:]), 95),
                    )
                    runs.append(d)
                out.append(dict(sample=name, method=key, **m.agg(runs)))
    m.makecsv(DEST / "diagnostics.csv", out)


if __name__ == "__main__":
    main()
