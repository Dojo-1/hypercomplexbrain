import unittest
from collections import Counter
from itertools import product

import numpy as np

from aionq.hb0.jacobi import h, jacobi, profile, shell
from aionq.hb0.living import act


class TestJacobi(unittest.TestCase):
    def test_shells(self):
        for n in range(1, 106):
            points = list(shell(n))
            self.assertEqual(len(set(points)), jacobi(n))
            self.assertEqual(len(points), jacobi(n))
        for bad in (True, 0, -1, 1.1):
            with self.assertRaises(ValueError):
                jacobi(bad)

    def test_fibers(self):
        sizes = Counter(h(a, b) for a, b in product(shell(7), shell(15)))
        self.assertEqual(sizes, {q: 8 for q in shell(105)})
        self.assertEqual(profile(7, 15), {4: 1536})
        self.assertEqual(profile(2, 2), {1: 2, 4: 16, 6: 6})
        self.assertEqual(profile(1, 1), {1: 2, 2: 6})
        self.assertEqual(profile(1, 7), {4: 64})

    def test_coprime_count(self):
        from math import gcd, isqrt
        for m, n in product(range(1, 9), repeat=2):
            if gcd(m, n) != 1:
                continue
            N = m*n
            r2 = sum(c == d == 0 for a, b, c, d in shell(N))
            s = 2 * (isqrt(N)**2 == N)
            total = sum(k*v for k, v in profile(m, n).items())
            self.assertEqual(total, 4*jacobi(N)-6*r2+3*s)

    def test_existing_tendril_action(self):
        # One quaternion input and one complementary input identify both blocks.
        for a, b in product(shell(7), shell(15)):
            frames = [np.pad(q, (0, 4))/np.linalg.norm(q) for q in (b, a)]
            for i, expected in [(0, h(a, b)), (4, h(b, a))]:
                out = act(frames, np.eye(8)[i])
                target = np.zeros(8)
                target[i:i+4] = expected
                if not np.allclose(out*np.sqrt(105), target, atol=1e-12, rtol=0):
                    self.fail((a, b, i, out))
