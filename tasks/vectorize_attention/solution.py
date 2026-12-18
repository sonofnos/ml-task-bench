import math

import torch


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q, k, v: (B, T, D). Same computation as broken.py, done as batched matmuls."""
    D = q.shape[-1]
    scale = 1.0 / math.sqrt(D)
    scores = (q @ k.transpose(-2, -1)) * scale  # (B, T, T)
    weights = torch.softmax(scores, dim=-1)
    return weights @ v  # (B, T, D)
