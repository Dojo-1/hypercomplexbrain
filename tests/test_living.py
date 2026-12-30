import unittest
import numpy as np
from aionq.hb0 import build_hb0
from aionq.hb0.living import Living, act, mul
from aionq.hb0.living_probe import probe


class TestLiving(unittest.TestCase):
    def test_grouping(self):
        for n in (4, 8):
            a, b, x = np.eye(n)[[1, 2, n-1]]
            self.assertFalse(np.allclose(mul(a, b), mul(b, a)))
            out = act([b, a], x)
            self.assertEqual(np.linalg.norm(out-mul(mul(a, b), x)), 0 if n == 4 else 2)
            np.testing.assert_allclose(act([b, a], out, True), x)

    def test_history(self):
        for n in (4, 8):
            live, error = probe(n, 0, "live")
            reset, _ = probe(n, 0, "reset")
            self.assertLess(error, 1e-12)
            self.assertGreater(max(live), 1e-9)
            self.assertEqual(max(reset), 0)

    def test_gate_and_clocks(self):
        k = build_hb0()
        s = Living(k)
        k.tendrils["T_01"].woven = False
        initial = s.frames["T_00"].copy()
        self.assertTrue(s.step()[0].accepted)
        np.testing.assert_array_equal(initial, s.frames["T_01"])
        np.testing.assert_array_equal(initial[1:], s.frames["T_00"][1:])
        before = np.stack(list(s.frames.values()))
        self.assertFalse(s.step(absorption=.95)[0].accepted)
        np.testing.assert_array_equal(before, np.stack(list(s.frames.values())))

    def test_dimensions(self):
        with self.assertRaises(ValueError):
            Living(build_hb0(dim=2))
