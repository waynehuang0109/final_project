"""
Jet-level physics features for the gradient-boosted-tree baseline, computed from the same padded
particle arrays the networks see (p4: (B, 4, N) = px, py, pz, E; zero padding).

IRC-safe features (functions of the energy flow only):
  pt, abs_eta, mass, mass_over_pt     jet 4-vector = sum of the particles' 4-vectors
  e2_b1, e2_b2                        2-point energy correlators  sum_{i<j} z_i z_j dR_ij^beta
  e3_b1, e3_b2                        3-point energy correlators  sum_{i<j<k} z_i z_j z_k (dR_ij dR_ik dR_jk)^beta
  c2_b1, c2_b2, d2_b1, d2_b2          ratios  C2 = e3 / e2^2,  D2 = e3 / e2^3
  girth                               sum_i z_i dR(i, jet axis)
Not IRC safe (used only in the "+ multiplicity" variant):
  n_particles                         the number of particles (a collinear split adds one)

z_i = pT_i / sum_l pT_l.  The e3 sum is computed exactly as (1/6) sum_ij z_i z_j A_ij (A diag(z) A)_ij with
A_ij = dR_ij^beta (the i = j terms vanish because A_ii = 0), batched with torch.
"""
import math
import numpy as np
import torch

IRC_SAFE = ["pt", "abs_eta", "mass", "mass_over_pt", "e2_b1", "e2_b2", "e3_b1", "e3_b2",
            "c2_b1", "c2_b2", "d2_b1", "d2_b2", "girth"]
UNSAFE = ["n_particles"]
ALL = IRC_SAFE + UNSAFE


@torch.no_grad()
def jet_features(p4, mask=None):
    """p4: torch tensor (B, 4, N), float64 recommended. Returns a (B, len(ALL)) tensor, columns in ALL order."""
    if mask is None:
        mask = p4[:, 3] > 0
    m = mask.to(p4.dtype)
    px, py, pz, e = (p4 * m[:, None]).unbind(1)
    pt = torch.hypot(px, py)
    z = pt / pt.sum(1, keepdim=True).clamp_min(1e-30)

    jpx, jpy, jpz, je = px.sum(1), py.sum(1), pz.sum(1), e.sum(1)
    jpt = torch.hypot(jpx, jpy)
    jeta = torch.asinh(jpz / jpt.clamp_min(1e-30))
    jphi = torch.atan2(jpy, jpx)
    jmass = torch.sqrt((je ** 2 - jpx ** 2 - jpy ** 2 - jpz ** 2).clamp_min(0))

    eta = torch.asinh(pz / pt.clamp_min(1e-30))
    phi = torch.atan2(py, px)
    deta = eta[:, :, None] - eta[:, None, :]
    dphi = torch.remainder(phi[:, :, None] - phi[:, None, :] + math.pi, 2 * math.pi) - math.pi
    dr = torch.sqrt(deta ** 2 + dphi ** 2) * (m[:, :, None] * m[:, None, :])      # 0 for padding

    zz = z[:, :, None] * z[:, None, :]
    out = {"pt": jpt, "abs_eta": jeta.abs(), "mass": jmass, "mass_over_pt": jmass / jpt.clamp_min(1e-30)}
    for b, tag in [(1.0, "b1"), (2.0, "b2")]:
        a = dr ** b
        e2 = 0.5 * (zz * a).sum((1, 2))
        ad = a * z[:, None, :]                              # A diag(z)
        e3 = (zz * a * torch.bmm(ad, a)).sum((1, 2)) / 6.0
        out[f"e2_{tag}"], out[f"e3_{tag}"] = e2, e3
        out[f"c2_{tag}"] = e3 / e2.clamp_min(1e-30) ** 2
        out[f"d2_{tag}"] = e3 / e2.clamp_min(1e-30) ** 3
    dphi_ax = torch.remainder(phi - jphi[:, None] + math.pi, 2 * math.pi) - math.pi
    out["girth"] = (z * torch.sqrt((eta - jeta[:, None]) ** 2 + dphi_ax ** 2) * m).sum(1)
    out["n_particles"] = m.sum(1)
    return torch.stack([out[k] for k in ALL], 1)


def features_for_split(data, batch=2000, device="cpu"):
    """All features for a JetArrays split, as a float32 numpy array (n_jets, len(ALL))."""
    rows = []
    for s in range(0, len(data), batch):
        p4, mask, _ = data.batch(np.arange(s, min(len(data), s + batch)), device)
        rows.append(jet_features(p4.double(), mask).float().cpu().numpy())
    return np.concatenate(rows)


def log_features(X):
    """Log-transform for the logistic-regression baseline (all features are >= 0); importable so models pickle."""
    return np.log(np.clip(X, 1e-9, None))
