import torch


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Per-row top-k: threshold is computed independently for each row in the batch."""
    v, _ = torch.topk(logits, k, dim=-1)
    thresholds = v[:, -1:]  # the k-th largest value in each row
    return torch.where(logits < thresholds, torch.full_like(logits, float("-inf")), logits)
