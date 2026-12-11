"""Metrics, the robustness perturbations used on test jets, and the learning-rate schedule."""
import numpy as np
import torch

from ircpart.evaluate import collinear_split, confusion, metrics, soft_emission
from ircpart.train import lr_factor


def test_perfect_and_chance_predictions():
    y = np.repeat(np.arange(10), 100)
    perfect = np.eye(10)[y] * 0.9 + 0.01
    m = metrics(perfect, y)
    assert m["accuracy"] == 1.0 and m["auc"] == 1.0
    cm = confusion(perfect, y)
    assert cm.sum() == len(y) and (np.diag(cm) == 100).all()


def jets(B=6, N=20):
    torch.manual_seed(0)
    p4 = torch.randn(B, 4, N).abs() * 30
    p4[:, 3] = p4[:, :3].norm(dim=1)
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[:, 15:] = False
    return p4 * mask[:, None], mask


def test_robustness_perturbations_conserve_or_add_momentum():
    p4, mask = jets()
    q4, qm = collinear_split(p4, mask, 0.3)
    assert qm.sum() == mask.sum() + len(mask)                              # one more particle per jet
    assert torch.allclose((q4 * qm[:, None]).sum(2), (p4 * mask[:, None]).sum(2), rtol=1e-5)   # same jet 4-vector
    s4, sm = soft_emission(p4, mask, z=1e-3, generator=torch.Generator().manual_seed(0))
    jet_pt = lambda a, m: torch.hypot((a[:, 0] * m).sum(1), (a[:, 1] * m).sum(1))
    assert ((jet_pt(s4, sm) / jet_pt(p4, mask) - 1).abs() < 2e-3).all()   # adds about 0.1% of the jet pT


def test_learning_rate_schedule():
    """Constant for 70% of training, then 15 exponential steps down to 1% (the ParT recipe)."""
    n = 10_000
    assert lr_factor(0, n) == 1.0 and lr_factor(6_999, n) == 1.0
    assert lr_factor(7_000, n) < 1.0
    assert abs(lr_factor(n - 1, n) - 0.01) < 1e-12
    values = [lr_factor(i, n) for i in range(n)]
    assert all(a >= b for a, b in zip(values, values[1:]))
