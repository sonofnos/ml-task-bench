import torch

from . import broken


def test_broken_breaks_on_skewed_batch():
    torch.manual_seed(0)
    logits = torch.stack([torch.randn(20) + 100, torch.randn(20)])
    k = 5
    filtered = broken.top_k_filter(logits, k)
    survivors = (filtered != float("-inf")).sum(dim=-1)
    assert not bool((survivors == k).all()), (
        f"expected the global-threshold bug to break per-row k={k}, got survivors {survivors.tolist()}"
    )
