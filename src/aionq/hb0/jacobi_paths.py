"""Exact fixed-shell history counts. Factors are written outermost first."""
from collections import Counter
from itertools import product

from .jacobi import h, shell

ONE, I, J = (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0)


def signatures(norms):
    """Dynamic programming with exact multiplicities for passive observers."""
    counts = Counter({(ONE, ONE): 1})
    for n in norms:
        following = Counter()
        for q in shell(n):
            for (p, r), weight in counts.items():
                following[h(p, q), h(q, r)] += weight
        counts = following
    return counts


def observe(path, probes=(I, J)):
    """Read both endpoint blocks and insert each probe separately at each cut."""
    path = tuple(path)
    probes = tuple(probes)
    suffix = [ONE]
    reverse = ONE
    for q in reversed(path):
        suffix.append(h(q, suffix[-1]))
        reverse = h(reverse, q)
    prefix = ONE
    readings = []
    for q, tail in zip(path, reversed(suffix[1:-1])):
        prefix = h(prefix, q)
        readings.extend(h(h(prefix, u), tail) for u in probes)
    return suffix[-1], reverse, tuple(readings)


def representative(q):
    return next(x for x in q if x) > 0


def histories(norms):
    """One path per sign pattern modulo adjacent double flips."""
    pools = [tuple(shell(n)) for n in norms]
    for i in range(len(pools)-1):
        pools[i] = tuple(filter(representative, pools[i]))
    yield from product(*pools)


if __name__ == "__main__":
    for ns in [(3, 5, 7), (2, 3, 5), (5, 5, 5)]:
        counts = signatures(ns)
        print(ns, sum(counts.values()), len(counts), Counter(counts.values()))
        for probes in [(I,), (I, J)]:
            print(len(probes), len({observe(p, probes) for p in histories(ns)}))
