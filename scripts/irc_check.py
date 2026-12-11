"""Numerical checks of the IRC-safety theorem for IRCParT (printed report; tests/ asserts the same checks).

    python scripts/irc_check.py

Each test perturbs a batch of toy jets in a way that IRC safety says must not
matter, and reports max |logits(perturbed) - logits(original)|.
Run in float64 and eval mode (dropout off), so "invariant" means ~1e-12.
"""
import math
import torch
from ircpart.irc_part import IRCParT, count_parameters

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)


def toy_jets(B=16, N=40, pad=8):
    """Random jets: ~N particles spread around a random axis, falling pT spectrum."""
    n_real = torch.randint(N // 2, N + 1, (B,))
    mask = (torch.arange(N + pad)[None, :] < n_real[:, None]).double()
    pt = 500 * torch.distributions.Exponential(1.0).sample((B, N + pad)) ** 2 / N + 0.5
    eta0, phi0 = torch.randn(B, 1) * 0.8, torch.rand(B, 1) * 2 * math.pi
    eta = eta0 + 0.3 * torch.randn(B, N + pad)
    phi = phi0 + 0.3 * torch.randn(B, N + pad)
    m = 0.14
    px, py, pz = pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)
    e = torch.sqrt(px ** 2 + py ** 2 + pz ** 2 + m ** 2)
    return [t * mask for t in (px, py, pz, e)], mask


def run(model, p4, mask):
    with torch.no_grad():
        return model(*p4, mask)


def permute(p4, mask):
    idx = torch.stack([torch.randperm(mask.shape[1]) for _ in range(mask.shape[0])])
    g = lambda t: torch.gather(t, 1, idx)
    return [g(t) for t in p4], g(mask)


def add_padding(p4, mask, extra=10):
    z = torch.zeros(mask.shape[0], extra)
    return [torch.cat([t, z], 1) for t in p4], torch.cat([mask, z], 1)


def collinear_split(p4, mask, alpha=0.3):
    """Replace the hardest particle p of each jet by alpha*p and (1-alpha)*p (same direction).
    For a massive particle this is exact collinearity of the 3-momenta; energy is split in the same ratio."""
    px, py, pz, e = p4
    j = torch.argmax(torch.sqrt(px ** 2 + py ** 2) * mask, dim=1, keepdim=True)
    def split(t):
        hard = torch.gather(t, 1, j)
        t = t.scatter(1, j, alpha * hard)
        return torch.cat([t, (1 - alpha) * hard], 1)
    return [split(t) for t in p4], torch.cat([mask, torch.ones(mask.shape[0], 1)], 1)


def soft_emission(p4, mask, eps):
    """Add one particle with pT = eps * (jet pT) in a random direction inside the jet."""
    px, py, pz, e = p4
    jpt = torch.sqrt(px.sum(1) ** 2 + py.sum(1) ** 2)
    jeta = torch.asinh(pz.sum(1) / jpt)
    jphi = torch.atan2(py.sum(1), px.sum(1))
    eta = jeta + 0.4 * (torch.rand_like(jeta) - 0.5)
    phi = jphi + 0.4 * (torch.rand_like(jeta) - 0.5)
    pt = eps * jpt
    sx, sy, sz = pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)
    se = torch.sqrt(sx ** 2 + sy ** 2 + sz ** 2)
    new = [sx, sy, sz, se]
    return [torch.cat([t, s[:, None]], 1) for t, s in zip(p4, new)], torch.cat([mask, torch.ones(mask.shape[0], 1)], 1)


def boost_to_axis_eta(p4, mask, eta_axis):
    """Shift every particle's rapidity so that the jet axis sits at eta_axis (a longitudinal boost
    for massless particles; exact for the toy jets up to their 0.14 GeV mass)."""
    px, py, pz, e = p4
    pt = torch.sqrt(px ** 2 + py ** 2)
    eta = torch.asinh(pz / pt.clamp_min(1e-30))
    for _ in range(8):                                       # iterate: the axis is a pT-weighted vector sum
        jeta = torch.asinh(pz.sum(1) / torch.sqrt(px.sum(1) ** 2 + py.sum(1) ** 2))
        eta = eta - (jeta - eta_axis)[:, None]
        pz = pt * torch.sinh(eta) * mask
    e = torch.sqrt(px ** 2 + py ** 2 + pz ** 2 + 0.14 ** 2) * mask
    return [px, py, pz, e], mask


def soft_at(p4, mask, eps, d_eta):
    """Soft particle with pT = eps * jet pT at a fixed offset d_eta from the jet axis."""
    px, py, pz, e = p4
    jpt = torch.sqrt(px.sum(1) ** 2 + py.sum(1) ** 2)
    jeta = torch.asinh(pz.sum(1) / jpt)
    jphi = torch.atan2(py.sum(1), px.sum(1))
    pt, eta = eps * jpt, jeta + d_eta
    new = [pt * torch.cos(jphi), pt * torch.sin(jphi), pt * torch.sinh(eta), pt * torch.cosh(eta)]
    return [torch.cat([t, s[:, None]], 1) for t, s in zip(p4, new)], torch.cat([mask, torch.ones(mask.shape[0], 1)], 1)


if __name__ == "__main__":
    p4, mask = toy_jets()
    for safe in (True, False):
        torch.manual_seed(1)
        model = IRCParT(irc_safe=safe).eval()
        name = "IRC-safe ParT" if safe else "plain ParT (ablation)"
        print(f"\n=== {name}: {count_parameters(model):,} trainable parameters ===")
        y0 = run(model, p4, mask)
        scale = y0.abs().max().item()
        print(f"logit scale (max |y|)        : {scale:.3e}")
        print(f"permutation                  : {(run(model, *permute(p4, mask)) - y0).abs().max():.2e}")
        print(f"extra padding                : {(run(model, *add_padding(p4, mask)) - y0).abs().max():.2e}")
        for a in (0.5, 0.1, 0.01):
            print(f"collinear split, alpha={a:<5}: {(run(model, *collinear_split(p4, mask, a)) - y0).abs().max():.2e}")
        for eps in (1e-2, 1e-4, 1e-6, 1e-8):
            print(f"soft emission, z={eps:.0e}     : {(run(model, *soft_emission(p4, mask, eps)) - y0).abs().max():.2e}")

    # --- two further checks of the IRC-safe model ---
    torch.manual_seed(1)
    model = IRCParT(irc_safe=True).eval()
    y0 = run(model, p4, mask)
    print("\n=== IRC-safe ParT: jet scale and the eta = 0 axis ===")
    print(f"all momenta x2 (same shape, twice pT and mass): {(run(model, [2 * t for t in p4], mask) - y0).abs().max():.2e}"
          "   (must be > 0: the network sees the jet scale)")
    for eps in (1e-2, 1e-4, 1e-6):
        q4, qm = boost_to_axis_eta(p4, mask, 0.1 * eps)    # axis just above 0; the soft particle moves it ~ -0.4 z
        s4, sm = soft_at(q4, qm, eps, -0.4)
        ax = lambda t: torch.asinh(t[2].sum(1) / torch.sqrt(t[0].sum(1) ** 2 + t[1].sum(1) ** 2))
        cross = (ax(q4) > 0) & (ax(s4) < 0)                      # jets whose axis really crosses eta = 0
        d = (run(model, s4, sm) - run(model, q4, qm))[cross].abs().max()
        print(f"soft emission z={eps:.0e} moving the jet axis across eta=0 ({int(cross.sum())}/{len(cross)} jets cross): "
              f"{d:.2e}   (must fall like z)")

