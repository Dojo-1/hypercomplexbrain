"""Paired intervention on relation memory. Run from repository root."""
import numpy as np
from aionq.hb0 import build_hb0
from aionq.hb0.living import Living


def probe(n, seed, mode):
    systems = [Living(build_hb0(dim=n, seed=seed)) for _ in range(2)]
    peak = 0.
    for sign, system in zip((-1, 1), systems):
        k = system.kernel
        edge = k.tendrils["T_00"]
        k.worldlets[edge.source].apply_delta(sign * .08 * np.eye(n)[1])
        for _ in range(4):
            report, errors = system.step(mode=mode)
            if not report.accepted:
                raise RuntimeError(report.governance_reasons)
            peak = max(peak, *(r.magnitude for r in errors.values()))
    outputs = []
    for system in systems:
        # Transplant only the relation state into identical fresh kernels.
        fresh = Living(build_hb0(dim=n, seed=seed))
        fresh.frames = system.frames
        report, _ = fresh.step(mode=mode)
        if not report.accepted:
            raise RuntimeError(report.governance_reasons)
        outputs.append(np.stack([w.coordinates for w in fresh.kernel.worldlets.values()]))
    return np.linalg.norm(outputs[0]-outputs[1], axis=1), peak


if __name__ == "__main__":
    for dim in (4, 8):
        for control in ("live", "uncoupled", "reset"):
            for seed in range(3):
                gaps, error = probe(dim, seed, control)
                print(dim, control, seed, int(sum(gaps > 1e-12)), max(gaps), error)
