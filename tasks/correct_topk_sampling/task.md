# Task: fix per-row top-k filtering for batched sampling

`top_k_filter(logits, k)` should mask every logit outside each row's own top-`k`, setting
masked entries to `-inf` (so a later softmax assigns them ~zero probability). `logits` is
`(B, V)`.

## The bug in `broken.py`

```python
def top_k_filter(logits, k):
    flat = logits.flatten()
    threshold = torch.topk(flat, k).values.min()
    return torch.where(logits < threshold, torch.full_like(logits, float("-inf")), logits)
```

This computes one global threshold across the *entire batch* by flattening it first. With
`B > 1`, a row whose logits happen to be uniformly higher than another row's can end up
keeping far more than `k` entries (every one of its logits clears the global threshold),
while the other row can end up keeping fewer than `k`, or none. Top-k sampling is defined
per sequence, not per batch.

## Requirement

For every row independently, exactly the `k` largest logits survive (ties broken
consistently with `torch.topk`), for any `B >= 1` and `1 <= k <= V`.
