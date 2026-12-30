"""Opt-in HB-0 relation memory on products of unit quaternion/octonion spheres."""
import numpy as np

from ..cayley_dickson import cd_conjugate as conj, cd_multiply as mul
from .core import RemainderEnvelope


def vector(x, n):
    x = np.asarray(x)
    if x.shape != (n,) or x.dtype.kind not in 'fiu' or not np.isfinite(x).all():
        raise ValueError("invalid real fiber")
    return x.astype(float)


def unit(x):
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm < 1e-13:
        raise ValueError("singular frame")
    return x / norm


def act(frames, x, reverse=False):
    """Keep parentheses explicit. Invert one left action at a time."""
    for q in reversed(frames) if reverse else frames:
        x = mul(conj(q) if reverse else q, x)
    return x


class Living:
    """Reference orthogonal HB-0 charts only. Commit frame proposals on acceptance."""

    def __init__(self, kernel, depth=3):
        if type(depth) is not int or not 1 <= depth <= 16:
            raise ValueError("depth outside 1..16")
        self.kernel = kernel
        self.n = next(iter(kernel.worldlets.values())).dimension
        if self.n not in (4, 8):
            raise ValueError("choose H or O")
        self.frames = {key: np.tile(np.eye(self.n)[0], (depth, 1))
                       for key in kernel.tendrils}

    def step(self, *, mode="live", absorption=0.0):
        if mode not in ("live", "reset", "uncoupled"):
            raise ValueError("unknown control")
        k, n = self.kernel, self.n
        one = np.eye(n)[0]
        delta, proposed, defects = {}, {}, {}
        edges = {i: e for i, e in k.tendrils.items() if e.woven}
        if not edges:
            raise ValueError("no woven correspondence")
        previous = {}
        for i, e in edges.items():
            if e.target in previous:
                raise ValueError("requires at most one incoming Tendril per Worldlet")
            previous[e.target] = i
        for i, e in edges.items():
            a, b = k.worldlets[e.source], k.worldlets[e.target]
            f = e.chart
            if (a.carrier, b.carrier) != (f.source_carrier, f.target_carrier) or f.backward is None:
                raise ValueError("incompatible chart")
            x, y = vector(a.coordinates, n), vector(b.coordinates, n)
            z = vector(f.forward(x.copy()), n)
            drive = mul(y, conj(z))
            drive[0] = 0
            parent = previous.get(e.source)
            neighbor = one if parent is None else self.frames[parent][-1]
            mixed = mul(neighbor, drive)
            if mode != "uncoupled":
                drive = mixed
            stack = []
            for level, old in enumerate(self.frames[i]):
                period = 2 ** level
                candidate = unit(mul(unit(one + .2 * drive / period), old))
                q = candidate if (k.tick + 1) % period == 0 else old
                stack.append(q)
                drive = mul(q, drive)
            proposed[i] = np.array(stack)
            out = act(stack, z)
            back = vector(f.backward(act(stack, y, True)), n)
            returned = vector(f.backward(act(stack, out, True)), n)
            defects[i] = RemainderEnvelope(
                "[R]_transport", "transport", a.carrier, "M",
                f"{i} frozen-stack round trip", instrument="source coordinate L2",
                magnitude=float(np.linalg.norm(returned - x)))
            gain = .02 / (1 + k.base_distance(e.source, e.target))
            for w, change in ((a, back-x), (b, out-y)):
                delta[w.id] = delta.get(w.id, np.zeros(n)) + gain * change
        report = k.step(delta, absorption=absorption)
        if report.accepted:
            if mode == "reset":
                proposed = {i: np.tile(one, (len(q), 1)) for i, q in proposed.items()}
            self.frames.update(proposed)
        return report, defects
