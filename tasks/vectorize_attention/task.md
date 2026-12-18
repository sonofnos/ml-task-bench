# Task: vectorize a correct-but-unusably-slow attention implementation

`broken.py` computes scaled dot-product attention (no mask, single head) with explicit
Python loops over batch, query position, and key position. It matches the matrix-multiply
formulation exactly, so it is correct, but it does O(B * T * T) individual Python-level
dot products, which does not scale.

## Requirement

`solution.py` must implement the same computation using batched matrix ops
(`torch.matmul`/`@`, `softmax`), matching `broken.py`'s output to within `1e-5`, and must
complete the benchmark shape in `grade.py` within the stated time budget. `broken.py` is
expected to fail only the performance check, not correctness. This task is about
throughput, not about fixing a bug.
