import unittest
import numpy as np

from aionq.hb0.jacobi_paths import I, J, histories, observe, signatures
from aionq.hb0.living import act


class TestPaths(unittest.TestCase):
    def test_exact_profiles(self):
        for ns, total, passive, single, joint in [
            ((3, 5, 7), 98304, 24576, 24576, 24576),
            ((2, 3, 5), 36864, 8448, 8960, 9216),
            ((5, 5, 5), 110592, 14256, 23488, 27648),
        ]:
            counts = signatures(ns)
            self.assertEqual((sum(counts.values()), len(counts)), (total, passive))
            self.assertEqual({observe(p, ())[:2] for p in histories(ns)}, set(counts))
            self.assertEqual(len({observe(p, (I,)) for p in histories(ns)}), single)
            self.assertEqual(len({observe(p) for p in histories(ns)}), joint)

    def test_hidden_pair(self):
        a = ((0, 0, 1, -1), (0, 1, -1, 1), (0, 0, -2, 1))
        b = ((0, 0, 1, 1), (0, 1, 1, -1), (0, 0, -1, -2))
        self.assertEqual(observe(a, (I,)), observe(b, (I,)))
        np.testing.assert_array_equal(observe(a, (J,))[2], -np.array(observe(b, (J,))[2]))
        for path in (a, b):
            for probe in (I, J):
                for cut, expected in enumerate(observe(path, (probe,))[2], 1):
                    stack = path[:cut] + (probe,) + path[cut:]
                    frames = [np.pad(q, (0, 4))/np.linalg.norm(q) for q in reversed(stack)]
                    np.testing.assert_allclose(act(frames, np.eye(8)[0])*np.sqrt(30),
                                               np.pad(expected, (0, 4)), atol=1e-12, rtol=0)

    def test_long_path_sign_symmetry(self):
        path = next(histories((2, 3, 5, 7)))
        flipped = tuple(tuple(-v for v in q) if i in (1, 2) else q
                        for i, q in enumerate(path))
        self.assertEqual(observe(path), observe(flipped))
        self.assertEqual(len(observe(path)[2]), 6)
