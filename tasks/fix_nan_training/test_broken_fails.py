import math

from . import broken


def test_broken_diverges():
    losses = broken.train_loop(seed=0)
    assert not all(math.isfinite(loss) for loss in losses), (
        f"expected broken.py to diverge within its step budget, got finite losses {losses}"
    )
