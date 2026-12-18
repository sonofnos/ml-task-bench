# ml-task-bench

A small reproducible harness for what creating, solving, and grading ML engineering
tasks actually involves: for each task, a broken or slow starting point, a correct/fast
solution, and a grader that checks both correctness and a measured performance budget.

`python harness/runner.py` discovers every task under `tasks/`, runs its `grade.py`, and
prints a pass/fail report plus a `report.json`. Every task also ships a `test_broken_fails.py`
proving the grader actually discriminates: the broken starting point is shown failing the
exact check the task exists to catch, so the harness isn't just rubber-stamping everything.

```
$ python harness/runner.py
[PASS] correct_topk_sampling
[PASS] fix_nan_training
[PASS] manual_cross_entropy
[PASS] vectorize_attention

4/4 tasks passed
```

## The tasks

| Task | Tests for |
|---|---|
| `manual_cross_entropy` | Numerical stability: a from-scratch cross-entropy that overflows to NaN on large logits unless it uses the log-sum-exp trick. |
| `fix_nan_training` | The same divergence-under-high-LR failure as [nanotrain](https://github.com/sonofnos/nanotrain)'s `docs/BUGS.md`, isolated to a minimal MLP so it grades in milliseconds. |
| `correct_topk_sampling` | A real batching bug: computing one global top-k threshold across a flattened batch instead of per-row, which silently breaks on any batch where rows aren't similarly scaled. |
| `vectorize_attention` | Throughput, not correctness: a Python-loop attention implementation that's provably correct but ~3,000x slower than the batched-matmul version at a realistic shape, graded against a real time budget. |

Each task's `task.md` explains the bug or bottleneck, the exact starting code, and what
the grader checks. `solution.py` is the fix; `broken.py` is kept as the original starting
point specifically so `test_broken_fails.py` can prove the check is real.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python harness/runner.py       # grades every solution.py against its task's requirements
python -m pytest tasks/ -v     # proves every broken.py fails the check it should fail
```

## Layout

```
tasks/<name>/
  task.md               # the problem, the starting bug/bottleneck, the requirement
  broken.py             # the original starting point (buggy or slow)
  solution.py           # the fix
  grade.py              # correctness + performance checks, returns a structured result
  test_broken_fails.py  # proves broken.py actually fails what grade.py checks
harness/
  runner.py             # discovers and runs every task, writes report.json
```
