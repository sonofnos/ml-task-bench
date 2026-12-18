import math

from . import solution

LOSS_BUDGET = 15.0


def grade() -> dict:
    losses = solution.train_loop(seed=0)
    checks = {
        "all_finite": {"pass": all(math.isfinite(loss) for loss in losses), "losses": losses},
        "final_loss_under_budget": {
            "pass": math.isfinite(losses[-1]) and losses[-1] < LOSS_BUDGET,
            "final_loss": losses[-1],
            "budget": LOSS_BUDGET,
        },
    }
    return {"task": "fix_nan_training", "checks": checks, "passed": all(c["pass"] for c in checks.values())}


if __name__ == "__main__":
    import json

    print(json.dumps(grade(), indent=2))
