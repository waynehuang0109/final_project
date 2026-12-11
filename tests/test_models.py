"""The three networks behind one interface: sizes as reported, finite logits of the right shape.

ParT and PFN need the official code in external/ (see README, Setup); their tests are skipped without it.
"""
import importlib.util

import pytest
import torch

from ircpart.models import _use_official_code, build_model, count_parameters

_use_official_code()
HAVE_OFFICIAL = importlib.util.find_spec("weaver") is not None and importlib.util.find_spec("example_PFN") is not None
needs_official = pytest.mark.skipif(not HAVE_OFFICIAL, reason="official ParT/PFN code not in external/")

# Trainable parameters as reported (report, Section 4.2; slides).
SIZES = {"irc": 2_140_434, "part": 2_142_166, "pfn": 84_874}


def batch(B=4, N=30):
    torch.manual_seed(0)
    p4 = torch.randn(B, 4, N).abs() * 20
    p4[:, 3] = p4[:, :3].norm(dim=1) + 0.1
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[:, 20:] = False
    return p4 * mask[:, None], mask


@pytest.mark.parametrize("name", ["irc", pytest.param("part", marks=needs_official), pytest.param("pfn", marks=needs_official)])
def test_size_and_output(name):
    m = build_model(name).eval()
    assert count_parameters(m) == SIZES[name]
    with torch.no_grad():
        y = m(*batch())
    assert y.shape == (4, 10) and torch.isfinite(y).all()


def test_irc_part_and_part_have_nearly_equal_size():
    """IRC-ParT keeps ParT's widths and depth, so a difference in accuracy is not one of capacity."""
    assert abs(SIZES["irc"] - SIZES["part"]) / SIZES["part"] < 1e-3
