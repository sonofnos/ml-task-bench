"""Proof the grader actually discriminates: broken.py must fail the numerical-stability
check it exists to catch, so a grader that always passes isn't hiding behind this task."""

import torch
import torch.nn.functional as F

from . import broken


def test_broken_overflows_on_large_logits():
    torch.manual_seed(0)
    logits = torch.randn(32, 10) * 1000
    targets = torch.randint(0, 10, (32,))
    got = broken.cross_entropy(logits, targets)
    assert not torch.isfinite(got).item(), f"expected broken.py to overflow to nan/inf, got {got.item()}"


def test_broken_passes_on_ordinary_inputs():
    """broken.py is correct on ordinary inputs. Only the large-magnitude case fails."""
    torch.manual_seed(1)
    logits = torch.randn(16, 5)
    targets = torch.randint(0, 5, (16,))
    ref = F.cross_entropy(logits, targets)
    got = broken.cross_entropy(logits, targets)
    assert torch.allclose(got, ref, atol=1e-5)
