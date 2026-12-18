"""The naive starting point. Correct on ordinary inputs, but overflows to NaN on large
logit magnitudes. Kept here, unfixed, so grade.py can demonstrate the failure it's
meant to catch."""

import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    exp = torch.exp(logits)
    probs = exp / exp.sum(dim=1, keepdim=True)
    n = logits.shape[0]
    return -torch.log(probs[torch.arange(n), targets]).mean()
