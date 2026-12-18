# Task: stabilize a diverging training loop

`broken.py` trains a small MLP on a synthetic regression target with SGD at a learning
rate chosen to diverge. `solution.py` must train the *same* model, data, seed and
learning rate, and keep every step's loss finite.

## Correctness requirement

- All `steps` losses returned by `solution.train_loop(...)` are finite.
- The final loss is also reasonably small, below `LOSS_BUDGET` in `grade.py`. Staying
  finite is not the same requirement as actually training.

## Constraint

The fix may not lower the learning rate or change the optimizer, seed, model, or data. It
may only add gradient-level stabilization inside the loop. Lowering the LR would fix the
symptom without demonstrating the actual technique being tested, which is gradient
clipping.

## Why this is representative

This is the same failure mode documented for real in a companion project,
[nanotrain](https://github.com/sonofnos/nanotrain)'s `docs/BUGS.md`: unclipped gradients
under a high learning rate overflow a transformer's loss to NaN within a handful of
steps, fixed with `torch.nn.utils.clip_grad_norm_`. This task isolates the same bug in a
minimal, fast-to-grade model instead of a full training run.
