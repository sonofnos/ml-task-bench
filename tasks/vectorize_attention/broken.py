import math

import torch


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q, k, v: (B, T, D). Correct, deliberately unvectorized: a Python-level dot
    product per (batch, query, key) triple."""
    B, T, D = q.shape
    scale = 1.0 / math.sqrt(D)
    out = torch.zeros(B, T, D)
    for b in range(B):
        for i in range(T):
            scores = torch.empty(T)
            for j in range(T):
                scores[j] = (q[b, i] * k[b, j]).sum() * scale
            weights = torch.softmax(scores, dim=0)
            acc = torch.zeros(D)
            for j in range(T):
                acc += weights[j] * v[b, j]
            out[b, i] = acc
    return out
