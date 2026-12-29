"""Additional combinations of already frozen outputs. All durations in milliseconds."""

from itertools import product


def options():
    return {
        "guard": list(
            product((2500, 4000, 6000, 9000, 14000, 20000), (80, 180, 300, 450))
        ),
        "local": list(
            product(
                (2250, 3750, 5500, 9000, 14000), (150, 170, 190, 215, 270, 320), (0, 1)
            )
        ),
    }


def guard(basic, learned, limit, silence):
    cuts = [(b, c) for (_, b), (c, _) in zip(basic, basic[1:]) if c - b >= silence * 16]
    out = []
    i = 0
    for u, v in learned:
        big = v - u > limit * 16
        while i < len(cuts) and cuts[i][0] < v:
            a, b = cuts[i]
            i += 1
            if big and a - u >= 1280 and v - b >= 1280:
                out.append([u, a])
                u = b
        out.append([u, v])
    return out


def local(fine, learned, limit, remove):
    # Form connected components of overlapping hypotheses from the two systems.
    # A learned join is only allowed over a bounded region of disagreement.
    runs = sorted([(a, b, 0) for a, b in fine] + [(a, b, 1) for a, b in learned])
    z = []
    i = 0
    while i < len(runs):
        u, v, k = runs[i]
        parts = [[], []]
        parts[k].append([u, v])
        i += 1
        while i < len(runs) and runs[i][0] < v:
            a, b, k = runs[i]
            v = max(v, b)
            parts[k].append([a, b])
            i += 1
        rule, net = parts
        if not net:
            if not remove:
                z.extend(rule)
        elif not rule or v - u <= 16 * limit:
            z.extend(net)
        else:
            z.extend(rule)
    return z


def run(key, params, baseline, hybrid, split):
    if key == "guard":
        return guard(baseline, hybrid, *params)
    limit, ms, veto = params
    return local(split[ms], hybrid, limit, veto)
