import time

import torch

from . import broken, solution

TIME_BUDGET_S = 0.1
B, T, D = 8, 128, 64


def grade() -> dict:
    torch.manual_seed(0)
    q, k, v = torch.randn(B, T, D), torch.randn(B, T, D), torch.randn(B, T, D)

    ref = broken.attention(q, k, v)
    got = solution.attention(q, k, v)
    correctness = torch.allclose(got, ref, atol=1e-5)

    t0 = time.perf_counter()
    solution.attention(q, k, v)
    elapsed = time.perf_counter() - t0

    checks = {
        "matches_reference": {"pass": bool(correctness)},
        "throughput_b8_t128_d64": {
            "pass": elapsed < TIME_BUDGET_S,
            "elapsed_s": elapsed,
            "budget_s": TIME_BUDGET_S,
        },
    }
    return {"task": "vectorize_attention", "checks": checks, "passed": all(c["pass"] for c in checks.values())}


if __name__ == "__main__":
    import json

    print(json.dumps(grade(), indent=2))
