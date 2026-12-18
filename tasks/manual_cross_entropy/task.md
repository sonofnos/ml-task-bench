# Task: numerically stable cross-entropy from scratch

Implement `cross_entropy(logits, targets)` without calling `torch.nn.functional.cross_entropy`
or `torch.nn.CrossEntropyLoss`. `logits` is `(N, C)`, `targets` is `(N,)` of class indices.

## Starting point (`broken.py`)

The obvious implementation computes `softmax` then `-log(p[target])` directly:

```python
def cross_entropy(logits, targets):
    exp = torch.exp(logits)
    probs = exp / exp.sum(dim=1, keepdim=True)
    n = logits.shape[0]
    return -torch.log(probs[torch.arange(n), targets]).mean()
```

## Correctness requirement

Must match `F.cross_entropy(logits, targets)` to within `1e-5` on ordinary inputs.

## Numerical-stability requirement (the actual point of the task)

Must also stay finite and within `1e-4` of `F.cross_entropy` when `logits` contains values
up to magnitude 1000 (realistic for an undertrained or exploding model). `torch.exp` of a
logit that large overflows to `inf` in float32, and `inf / inf` is `nan`, so the obvious
implementation above produces `nan` on exactly this input. The fix is the standard
log-sum-exp trick: subtract `logits.max(dim=1, keepdim=True)` before exponentiating.

## Grading

`python harness/runner.py` runs `grade.py`, which checks both properties above and a
performance budget (see `grade.py` for the exact thresholds).
