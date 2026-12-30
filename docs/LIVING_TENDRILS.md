# AION · What does a relation remember?

Imagine restoring every Worldlet to the same instant, but allowing the roads between them to remember where they have been. Would the next instant still be the same?

[Living Tendrils](../src/aionq/hb0/living.py) gives this question a finite experimental meaning. This is an opt-in S/H extension of the [reference kernel](HB0_POLYCOSMIC_KERNEL.md). The [calibration settings](../manifests/living_tendrils.json) describe the run. They are separate from the frozen HB-0 manifest.

## A frame moving inside a moving frame

Each woven chart F gains a stack of unit quaternions or octonions. Each level acts by left multiplication on the previous output. With two levels we get b(ax). Combining the frames first would give (ba)x. The basis test shows these can differ by distance two in the octonions. Reversing the trip therefore unwinds each action in reverse order with its conjugate. The typed transport remainder measures the resulting source coordinate error for each frozen stack.

The target y and chart output z = F(x) drive the stack through the imaginary part of y conjugate(z). The incoming Tendril's slow frame acts on this drive. At level l, normalize 1 + 0.2 drive / 2^l and multiply the old frame on the left, renormalizing on ticks divisible by 2^l. Pass the drive through that level to the next. All edges read the same old generation.

Both endpoints receive local coordinate increments toward the transported opposite endpoint. Hyperbolic base distance attenuates these increments. HB-0 applies its local geometry, clocks and governance. Only accepted steps commit new frames. Removing a woven edge suspends its memory. This uses the reference orthogonal charts and fixed coordinate conventions. It makes no claim of invariance under arbitrary chart changes. HB-0's own report still measures its original charts and excludes extra frame computation from its cost. Inspect the separately returned defects for the proposed living transport.

## The transplant

Run from the root with aionq installed.

```bash
python -m aionq.hb0.living_probe
python -m unittest discover -s tests -p test_living.py
```

Perturb the first source in opposite directions and evolve for four steps. Copy only each frame collection into a fresh kernel with the same seed. Compare one further step. Columns give dimension, mode, seed, count above threshold, largest coordinate gap and peak history round-trip error.

| Fiber | Live maximum gap across Worldlets, range over three seeds | Changed in each live run | Changed after reset |
|---|---:|---:|---:|
| Quaternion | 3.81e-5 to 9.13e-5 | 5/32 | 0/32 |
| Octonion | 1.37e-4 to 1.66e-4 | 5/32 | 0/32 |

All 18 paired calibrations had history round-trip errors below 2.5e-16. The uncoupled control also changed five Worldlets each time. **A reversible trip at one instant can coexist with a history-dependent next action.** The count alone gives no reason to prefer neighbor coupling. Reset clears stored frames after each accepted step. Both controls compute candidate products, but runtime and capacity parity against other architectures remain unverified.

These are isolated local observations with the import-time provenance promotion omitted in scratch because repository history was unavailable. No evidence promotion. A nonzero reset gap would invalidate attribution. A held-out delayed correction task against matched real recurrent memory, fixed transport and shuffled histories is still needed before claiming usefulness. Recursive world-bearing spans, adaptive branching and sheaf gluing remain open.
