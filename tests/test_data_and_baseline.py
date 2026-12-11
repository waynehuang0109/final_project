"""Data format, cleaning and the baseline's jet features, on small synthetic arrays in the real format."""
import numpy as np
import pytest
import torch

from conftest import collinear_split, toy_jets
from ircpart.jet_features import ALL, IRC_SAFE, jet_features
from ircpart.jetclass_data import CLASSES, JetArrays, audit_split, clean_jets


def synthetic_split(tmp_path, n_per_class=5):
    p4, mask = toy_jets(B=10 * n_per_class, N=30, pad=98)                  # 128 slots, as stored
    arr = torch.stack(p4, 1).float().numpy()
    y = np.repeat(np.arange(len(CLASSES)), n_per_class)
    np.save(tmp_path / "s_p4.npy", arr)
    np.save(tmp_path / "s_y.npy", y)
    return JetArrays(str(tmp_path / "s"))


def test_stored_split_passes_audit_and_batches(tmp_path):
    d = synthetic_split(tmp_path)
    assert audit_split(d)
    p4, mask, y = d.batch(np.arange(len(d)))
    assert p4.shape[1] == 4 and p4.shape[2] == int(mask.sum(1).max())      # all-padding columns dropped
    assert torch.equal(mask, p4[:, 3] > 0)


def test_cleaning_drops_bad_jets_and_moves_padding_to_the_end():
    p4 = np.zeros((3, 4, 6), np.float32)
    p4[:, :, 2] = [1, 0, 0, 1.5]                                           # one real particle, not at the front
    p4[1, 0, 0] = np.nan                                                    # a NaN: jet 1 must be dropped
    p4[2, 3, 2] = -1.0                                                      # E < 0: jet 2 becomes empty, dropped
    out, y, rep = clean_jets(p4, np.array([0, 1, 2]), verbose=False)
    assert rep["dropped_nonfinite"] == 1 and rep["dropped_empty"] == 1 and list(y) == [0]
    assert out[0, 3, 0] > 0 and (out[0, 3, 1:] == 0).all()


def test_audit_refuses_padding_inside_a_jet(tmp_path):
    d = synthetic_split(tmp_path)
    p4 = np.array(d.p4)
    p4[0, :, [0, 1]] = p4[0, :, [1, 0]]
    p4[0, :, 0] = 0                                                         # a hole before a real particle
    np.save(tmp_path / "s_p4.npy", p4)
    with pytest.raises(ValueError):
        audit_split(JetArrays(str(tmp_path / "s")))


def test_baseline_features_are_irc_safe_and_count_is_not():
    p4, mask = toy_jets(B=8)
    x = torch.stack(p4, 1)
    f0 = jet_features(x, mask.bool())
    q4, qm = collinear_split(p4, mask, 0.3)
    f1 = jet_features(torch.stack(q4, 1), qm.bool())
    safe = [ALL.index(k) for k in IRC_SAFE]
    assert torch.isfinite(f0).all() and f0.shape == (8, len(ALL))
    assert torch.allclose(f0[:, safe], f1[:, safe], rtol=1e-9, atol=1e-12)
    n = ALL.index("n_particles")
    assert torch.equal(f1[:, n], f0[:, n] + 1)
