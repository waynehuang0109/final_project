"""The IRC-safety proposition of the report, checked numerically on toy jets (float64, evaluation mode).

IRC-ParT must be exactly invariant (up to round-off) under permutations, extra padding and collinear splits,
and must change by O(z) when a particle with momentum fraction z is added. The same network with the IRC rules
switched off (irc_safe=False) must fail the collinear test, which shows the test can detect a violation.
"""
import pytest
import torch

from conftest import add_padding, collinear_split, permute, soft_emission
from ircpart.irc_part import IRCParT

ROUND_OFF = 1e-10


def model(irc_safe=True):
    torch.manual_seed(1)
    return IRCParT(irc_safe=irc_safe).double().eval()


def out(m, p4, mask):
    with torch.no_grad():
        return m(*p4, mask)


@pytest.fixture(scope="module")
def irc():
    return model(True)


def test_permutation_invariance(irc, jets):
    p4, mask = jets
    assert (out(irc, *permute(p4, mask)) - out(irc, p4, mask)).abs().max() < ROUND_OFF


def test_extra_padding_changes_nothing(irc, jets):
    p4, mask = jets
    assert (out(irc, *add_padding(p4, mask)) - out(irc, p4, mask)).abs().max() < ROUND_OFF


@pytest.mark.parametrize("alpha", [0.5, 0.1, 0.01])
def test_collinear_split_invariance(irc, jets, alpha):
    p4, mask = jets
    assert (out(irc, *collinear_split(p4, mask, alpha)) - out(irc, p4, mask)).abs().max() < ROUND_OFF


def test_soft_emission_change_is_order_z(irc, jets):
    p4, mask = jets
    y0 = out(irc, p4, mask)
    d = {z: (out(irc, *soft_emission(p4, mask, z)) - y0).abs().max().item() for z in (1e-4, 1e-6, 1e-8)}
    for z_big, z_small in [(1e-4, 1e-6), (1e-6, 1e-8)]:
        ratio = d[z_small] / d[z_big]                     # O(z): a hundred times smaller z, a hundred times smaller change
        assert 0.003 < ratio < 0.03, (z_big, z_small, d)


def test_unsafe_variant_fails_collinear_test(jets):
    p4, mask = jets
    plain = model(False)
    assert (out(plain, *collinear_split(p4, mask, 0.5)) - out(plain, p4, mask)).abs().max() > 1e-3


def test_network_sees_the_jet_scale(irc, jets):
    """Doubling every momentum keeps the jet's shape but doubles its pT and mass: the output must change
    (rule R0; the first design was blind to this)."""
    p4, mask = jets
    assert (out(irc, [2 * t for t in p4], mask) - out(irc, p4, mask)).abs().max() > 1e-3
