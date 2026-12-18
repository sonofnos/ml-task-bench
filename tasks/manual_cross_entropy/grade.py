import time

import torch
import torch.nn.functional as F

from . import solution


def grade() -> dict:
    checks = {}

    torch.manual_seed(0)
    logits = torch.randn(32, 10)
    targets = torch.randint(0, 10, (32,))
    ref = F.cross_entropy(logits, targets)
    got = solution.cross_entropy(logits, targets)
    checks["correctness_ordinary_inputs"] = {
        "pass": torch.allclose(got, ref, atol=1e-5),
        "expected": ref.item(),
        "got": got.item(),
    }

    large_logits = torch.randn(32, 10) * 1000
    ref_large = F.cross_entropy(large_logits, targets)
    got_large = solution.cross_entropy(large_logits, targets)
    checks["numerical_stability_large_logits"] = {
        "pass": torch.isfinite(got_large).item() and torch.allclose(got_large, ref_large, atol=1e-3, rtol=1e-3),
        "expected": ref_large.item(),
        "got": got_large.item() if torch.isfinite(got_large).item() else "nan/inf",
    }

    big_logits = torch.randn(4096, 100)
    big_targets = torch.randint(0, 100, (4096,))
    t0 = time.perf_counter()
    solution.cross_entropy(big_logits, big_targets)
    elapsed = time.perf_counter() - t0
    budget_s = 0.05
    checks["performance_4096x100"] = {"pass": elapsed < budget_s, "elapsed_s": elapsed, "budget_s": budget_s}

    return {"task": "manual_cross_entropy", "checks": checks, "passed": all(c["pass"] for c in checks.values())}


if __name__ == "__main__":
    import json

    print(json.dumps(grade(), indent=2))
