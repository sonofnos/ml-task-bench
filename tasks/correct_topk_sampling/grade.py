import torch

from . import solution


def _count_survivors_per_row(filtered: torch.Tensor) -> torch.Tensor:
    return (filtered != float("-inf")).sum(dim=-1)


def grade() -> dict:
    checks = {}

    torch.manual_seed(0)
    # Deliberately skewed batch: row 0 uniformly much larger than row 1, the exact
    # shape of input that breaks the global-flatten bug.
    logits = torch.stack([torch.randn(20) + 100, torch.randn(20)])
    k = 5
    filtered = solution.top_k_filter(logits, k)
    survivors = _count_survivors_per_row(filtered)
    checks["exact_k_per_row_skewed_batch"] = {
        "pass": bool((survivors == k).all()),
        "survivors_per_row": survivors.tolist(),
        "expected_each": k,
    }

    for b, v, k2 in [(1, 10, 3), (4, 50, 1), (8, 30, 30)]:
        logits = torch.randn(b, v)
        filtered = solution.top_k_filter(logits, k2)
        survivors = _count_survivors_per_row(filtered)
        ok = bool((survivors == k2).all())
        checks[f"shape_b{b}_v{v}_k{k2}"] = {"pass": ok, "survivors_per_row": survivors.tolist()}

    return {"task": "correct_topk_sampling", "checks": checks, "passed": all(c["pass"] for c in checks.values())}


if __name__ == "__main__":
    import json

    print(json.dumps(grade(), indent=2))
