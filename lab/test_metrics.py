"""Small constructed cases and independent resampling by explicit replication."""

from report import boot_values, np, m
from guard import guard, local


def main():
    ref = [[2000, 20000], [22000, 25500], [28000, 30000]]
    p = [[2000, 15100], [16000, 20000], [22000, 29400]]
    t = dict(who="sample", n=32000, ref=ref)
    a, e = m.score(t, p)
    assert (
        a.tolist()[:3] == [3, 3, 1] and list(a[-2:]) == [1, 1] and np.isnan(e[1:]).all()
    )
    assert e[0, 0] == 0 and e[0, 1] == -4900 / 16
    # At exactly 50% IoU, only one of the two predictions is paired.
    b, v = m.score(dict(who="a", n=16000, ref=[[0, 16000]]), [[0, 8000], [8000, 16000]])
    assert b[2] == 1 and b[6] == 1 and v[0, 1] == -500
    assert m.score(t, [])[0][2] == 0 and np.isnan(m.score(t, [])[1]).all()
    assert guard([[0, 23000], [27000, 52000]], [[0, 52000]], 2500, 180) == [
        [0, 23000],
        [27000, 52000],
    ]
    assert local([[0, 23000], [27000, 52000]], [[0, 52000]], 5500, 0) == [[0, 52000]]
    assert local([[0, 23000], [27000, 95000]], [[0, 95000]], 5500, 0) == [
        [0, 23000],
        [27000, 95000],
    ]
    rng = np.random.default_rng(99)
    x = rng.integers(-4000, 4000, (420, 2)) / 16
    x[::7, :] = np.nan
    ix = rng.integers(0, 7, len(x))
    w = np.vstack([np.ones(7), rng.multinomial(7, np.ones(7) / 7, size=180)]).astype(
        "i"
    )
    out = boot_values(None, x, ix, w)
    for j, r in enumerate(w):
        z = np.abs(np.repeat(x, r[ix], axis=0))
        np.testing.assert_allclose(
            [out["mae"][j], out["p95"][j]], [np.nanmean(z), np.nanpercentile(z, 95)]
        )
    print(
        "Matching, errors, empty predictions, duration logic and 181 bootstrap comparisons passed."
    )


if __name__ == "__main__":
    main()
