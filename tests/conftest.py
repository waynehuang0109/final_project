"""Shared toy jets and perturbations for the tests (float64, CPU, no data needed)."""
import math

import pytest
import torch


def toy_jets(B=16, N=40, pad=8, seed=0):
    """Random jets: N/2..N particles around a random axis, falling pT spectrum, zero padding at the end.
    Returns ([px, py, pz, E] each (B, N + pad), mask (B, N + pad)), float64."""
    g = torch.Generator().manual_seed(seed)
    n_real = torch.randint(N // 2, N + 1, (B,), generator=g)
    mask = (torch.arange(N + pad)[None, :] < n_real[:, None]).double()
    u = torch.rand(B, N + pad, generator=g, dtype=torch.float64)
    pt = 500 * (-torch.log(u)) ** 2 / N + 0.5
    eta0 = torch.randn(B, 1, generator=g, dtype=torch.float64) * 0.8
    phi0 = torch.rand(B, 1, generator=g, dtype=torch.float64) * 2 * math.pi
    eta = eta0 + 0.3 * torch.randn(B, N + pad, generator=g, dtype=torch.float64)
    phi = phi0 + 0.3 * torch.randn(B, N + pad, generator=g, dtype=torch.float64)
    px, py, pz = pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)
    e = torch.sqrt(px ** 2 + py ** 2 + pz ** 2 + 0.14 ** 2)
    return [t * mask for t in (px, py, pz, e)], mask


def permute(p4, mask, seed=1):
    g = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(mask.shape[1], generator=g) for _ in range(mask.shape[0])])
    take = lambda t: torch.gather(t, 1, idx)
    return [take(t) for t in p4], take(mask)


def add_padding(p4, mask, extra=10):
    z = torch.zeros(mask.shape[0], extra, dtype=mask.dtype)
    return [torch.cat([t, z], 1) for t in p4], torch.cat([mask, z], 1)


def collinear_split(p4, mask, alpha):
    """Replace the hardest particle p of each jet by alpha*p and (1-alpha)*p: the same direction."""
    px, py = p4[0], p4[1]
    j = torch.argmax(torch.sqrt(px ** 2 + py ** 2) * mask, dim=1, keepdim=True)

    def split(t):
        hard = torch.gather(t, 1, j)
        return torch.cat([t.scatter(1, j, alpha * hard), (1 - alpha) * hard], 1)
    return [split(t) for t in p4], torch.cat([mask, torch.ones(mask.shape[0], 1, dtype=mask.dtype)], 1)


def soft_emission(p4, mask, z, seed=2):
    """Add one massless particle with pT = z * (jet pT), in a random direction inside the jet."""
    g = torch.Generator().manual_seed(seed)
    px, py, pz, _ = p4
    jpt = torch.sqrt(px.sum(1) ** 2 + py.sum(1) ** 2)
    jeta, jphi = torch.asinh(pz.sum(1) / jpt), torch.atan2(py.sum(1), px.sum(1))
    eta = jeta + 0.4 * (torch.rand(jeta.shape, generator=g, dtype=torch.float64) - 0.5)
    phi = jphi + 0.4 * (torch.rand(jeta.shape, generator=g, dtype=torch.float64) - 0.5)
    pt = z * jpt
    new = [pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta), pt * torch.cosh(eta)]
    return ([torch.cat([t, s[:, None]], 1) for t, s in zip(p4, new)],
            torch.cat([mask, torch.ones(mask.shape[0], 1, dtype=mask.dtype)], 1))


@pytest.fixture(scope="session")
def jets():
    return toy_jets()
