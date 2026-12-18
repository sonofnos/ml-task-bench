import torch


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    flat = logits.flatten()
    threshold = torch.topk(flat, k).values.min()
    return torch.where(logits < threshold, torch.full_like(logits, float("-inf")), logits)
