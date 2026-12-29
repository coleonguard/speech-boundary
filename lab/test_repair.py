from repair import *
from itertools import product
import numpy as np


def check():
    from detect_pause import reduce_rumble

    for n in (0, 9, 10):
        assert len(reduce_rumble(np.zeros(n, dtype=np.int16))) == n
    impulse = np.zeros(16000, dtype=np.int16)
    impulse[8000] = 10000
    filtered = reduce_rumble(impulse)
    assert filtered.dtype == impulse.dtype and filtered.shape == impulse.shape
    assert np.argmax(filtered) == 8000 and impulse[8000] == 10000
    for hz, keep in [(40, False), (500, True)]:
        tone = (10000 * np.sin(2 * np.pi * hz * np.arange(16000) / 16000)).astype("i2")
        ratio = reduce_rumble(tone)[1000:-1000].std() / tone[1000:-1000].std()
        assert (ratio > 0.98) if keep else (ratio < 0.05)

    rng = np.random.default_rng(101)
    for n in range(1, 11):
        allpaths = np.array(list(product([0, 1], repeat=n)))
        for j in range(10):
            g = rng.normal(size=n).astype("f")
            a, b = rng.uniform(0.1, 8, (2, n)).astype("f")
            turns = np.diff(allpaths, axis=1)
            obj = allpaths @ g - (turns == 1) @ a[1:] - (turns == -1) @ b[1:]
            assert np.array_equal(viterbi(g, a, b), allpaths[obj.argmax()])
    assert close([[0, 1600], [4480, 6400]], 180) == [[0, 1600], [4480, 6400]]
    assert close([[0, 1600], [4479, 6400]], 180) == [[0, 6400]]
    assert resplit([[0, 16000]], [[0, 3600], [6800, 16000]], 180) == [
        [0, 3600],
        [6800, 16000],
    ]
    assert regions([1] * 10 + [0] * 18 + [1] * 10, 38 * 160, 180) == [
        [0, 1600],
        [4480, 6080],
    ]
    print(
        "Viterbi path matches exhaustive search on 100 small sequences. Gap tests passed."
    )


if __name__ == "__main__":
    check()
