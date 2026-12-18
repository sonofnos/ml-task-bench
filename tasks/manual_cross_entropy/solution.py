"""Numerically stable cross-entropy via the log-sum-exp trick: subtract the row max
before exponentiating, so the largest term is exp(0) = 1 instead of exp(1000) = inf."""

import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    n = logits.shape[0]
    shifted = logits - logits.max(dim=1, keepdim=True).values
    log_sum_exp = torch.log(torch.exp(shifted).sum(dim=1))
    log_probs_target = shifted[torch.arange(n), targets] - log_sum_exp
    return -log_probs_target.mean()
