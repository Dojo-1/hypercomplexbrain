"""Finite exact instruments for two-stage Tendril histories (small shells)."""
from collections import Counter, defaultdict
from itertools import product
from math import isqrt


def radius(n):
    if type(n) is not int or n < 1:
        raise ValueError("expected a positive integer norm")
    return isqrt(n)


def jacobi(n):
    radius(n)
    return 8 * sum(d for d in range(1, n+1) if n % d == 0 and d % 4)


def shell(n):
    r = radius(n)
    for a, b, c in product(range(-r, r+1), repeat=3):
        t = n-a*a-b*b-c*c
        if t >= 0 and isqrt(t)**2 == t:
            d = isqrt(t)
            yield (a, b, c, d)
            if d:
                yield (a, b, c, -d)


def h(p, q):
    a, b, c, d = p
    w, x, y, z = q
    return (a*w-b*x-c*y-d*z, a*x+b*w+c*z-d*y,
            a*y-b*z+c*w+d*x, a*z+b*y-c*x+d*w)


def profile(m, n):
    """Count distinct reverse products per endpoint, including missing endpoints."""
    fibers = defaultdict(set)
    for a, b in product(shell(m), shell(n)):
        fibers[h(a, b)].add(h(b, a))
    return Counter(len(fibers[q]) for q in shell(m*n))


if __name__ == "__main__":
    for pair in [(7, 15), (3, 5), (2, 2), (1, 7)]:
        print(pair, profile(*pair))
