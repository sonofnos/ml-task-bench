import time

import torch

from . import broken
from .grade import B, D, T, TIME_BUDGET_S


def test_broken_fails_the_throughput_budget():
    torch.manual_seed(0)
    q, k, v = torch.randn(B, T, D), torch.randn(B, T, D), torch.randn(B, T, D)
    t0 = time.perf_counter()
    broken.attention(q, k, v)
    elapsed = time.perf_counter() - t0
    assert elapsed > TIME_BUDGET_S, (
        f"expected the unvectorized loop to miss the {TIME_BUDGET_S}s budget, took {elapsed:.3f}s"
    )
