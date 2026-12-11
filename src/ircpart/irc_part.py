"""
IRC-safe Particle Transformer (IRC-ParT) for jet tagging.

Idea
----
A jet is treated as an energy-weighted measure on the (eta, phi) plane,

    mu = sum_i z_i * delta(n - n_i),   z_i = pT_i / sum_j pT_j,  n_i = (d_eta_i, d_phi_i).

An observable is infrared and collinear (IRC) safe if it depends on the jet only
through mu: adding a particle with z -> 0 changes nothing (IR safety), and
replacing a particle by two particles with the same direction and z_a + z_b = z
changes nothing (collinear safety).

This network is IRC safe by construction, because of three design rules:

  (R0) The jet as a whole enters through IRC-safe scalars of its summed 4-vector,
       g = (log pT_J, log m_J, |eta_J|), given to every particle: they set the
       scale (a 125 GeV and a 250 GeV jet of the same shape differ only here).
  (R1) Per-particle tokens depend on the direction n_i (and on g), never on z_i.
  (R2) Pairwise features depend on the two directions only (finite at Delta R = 0).
  (R3) Particles interact only through energy-weighted attention,

           A_ij = softmax_j( q_i . k_j / sqrt(d) + U_ij + log z_j ),

       which equals  z_j exp(s_ij) / sum_l z_l exp(s_il): column j enters
       weighted by its energy fraction. All other operations act on one token
       at a time (LayerNorm, MLP, residuals). The read-out is a class token that
       attends to the particles with the same weights (plus a fixed weight for
       itself), as in CaiT / ParT.

Proof sketch (collinear): two collinear daughters a, b of particle j carry the
same direction, so by (R1)-(R2) they have identical tokens, keys, values and
pairwise features in every layer (induction over layers). In every softmax,
z_a e^s + z_b e^s = z_j e^s, so all other rows are unchanged; the daughters'
own rows equal the old row j; g is unchanged because the summed 4-vector is.
(IR): a particle with z -> 0 enters every attention column with a factor z -> 0
(logits are bounded), its own row is never read by anything else, and the jet axis
and g move by O(z) (all input maps are continuous: no sign or other jump). Hence the class-token output, and the logits, are
unchanged / continuous. Setting irc_safe=False switches off (R1)-(R3), keeping (R0), and gives
a plain ParT-style network with identical widths, for ablations.

Reference architecture and hyperparameters: H. Qu, C. Li, S. Qian,
"Particle Transformer for Jet Tagging", ICML 2022 (arXiv:2202.03772).
IRC-safe attention via a log-energy bias: C. Li et al., ML4Jets 2023.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# --------------------------------------------------------------------------
# Kinematics helpers
# --------------------------------------------------------------------------

def jet_inputs(px, py, pz, energy, mask, eps=1e-20):
    """From padded 4-vectors (B, N) and a 0/1 mask (B, N), build
    directions n = (d_eta, d_phi) relative to the jet axis, energy fractions z,
    the jet-level scale g = (log pT_J, log m_J, |eta_J|), and the unsafe extra features
    used only when irc_safe=False.

    The jet axis is the pT-weighted sum of the constituents' 4-vectors, which is
    itself IRC safe (a soft particle shifts it by O(z); collinear splitting
    leaves the summed 4-vector unchanged).
    """
    m = mask.to(px.dtype)
    px, py, pz, energy = px * m, py * m, pz * m, energy * m
    pt = torch.hypot(px, py)                 # exact pT: an eps inside the sqrt would act as a fake IR cutoff
    eta = torch.asinh(pz / pt.clamp_min(eps))
    phi = torch.atan2(py, px)

    jpx, jpy, jpz, je = px.sum(1, keepdim=True), py.sum(1, keepdim=True), pz.sum(1, keepdim=True), energy.sum(1, keepdim=True)
    jpt = torch.sqrt(jpx ** 2 + jpy ** 2 + eps)
    jeta = torch.asinh(jpz / jpt)
    jphi = torch.atan2(jpy, jpx)

    # plain difference: JetClass's convention multiplies by sign(eta_jet), which jumps when the jet axis
    # crosses eta = 0 and so breaks the O(z) bound for soft emissions on jets near eta = 0
    deta = eta - jeta
    dphi = torch.remainder(phi - jphi + math.pi, 2 * math.pi) - math.pi
    deta, dphi = deta * m, dphi * m

    z = (pt * m) / (pt * m).sum(1, keepdim=True).clamp_min(eps)
    # jet-level scale (R0): log pT_J, log m_J, |eta_J| of the summed 4-vector, IRC safe (unchanged by a collinear
    # split, O(z) change from a soft emission). Without them the network sees only the scale-free shape of the jet
    # and cannot tell a 125 GeV jet from a 250 GeV one. Fixed affine maps to about [-1, 1] over the JetClass range
    # 500 < pT_J < 1000 GeV, 10 < m_J < 250 GeV, |eta_J| < 2 (set from the selection, not fitted to data).
    jm = torch.sqrt((je ** 2 - jpx ** 2 - jpy ** 2 - jpz ** 2).clamp_min(1.0))
    g = torch.cat([(torch.log(jpt) - 6.56) / 0.35, (torch.log(jm) - 3.9) / 1.6, jeta.abs() - 1.0], dim=1)   # (B, 3)
    unsafe = torch.stack([torch.log(pt + eps), torch.log(energy + eps),
                          torch.log(pt / jpt + eps), torch.log(energy / je.clamp_min(eps) + eps)], dim=-1) * m.unsqueeze(-1)
    return torch.stack([deta, dphi], dim=-1), z, g, unsafe


def pair_features(n, p4=None, irc_safe=True, eps=1e-8):
    """Pairwise features (B, N, N, C').

    irc_safe=True : smooth functions of the two directions only (R2):
                    Delta R, |d_eta_i - d_eta_j|, |d_phi_i - d_phi_j| -- all finite
                    at Delta R = 0, so collinear daughters get identical rows.
    irc_safe=False: ParT's (ln Delta, ln kT, ln z, ln m^2), which use energies
                    and diverge for soft or collinear pairs.
    """
    d_eta = n[..., 0].unsqueeze(2) - n[..., 0].unsqueeze(1)
    d_phi = n[..., 1].unsqueeze(2) - n[..., 1].unsqueeze(1)
    d_phi = torch.remainder(d_phi + math.pi, 2 * math.pi) - math.pi
    dr = torch.sqrt(d_eta ** 2 + d_phi ** 2 + eps)
    if irc_safe:
        return torch.stack([dr, d_eta.abs(), d_phi.abs()], dim=-1)

    px, py, pz, e = p4.unbind(-1)
    pt = torch.sqrt(px ** 2 + py ** 2 + eps)
    pti, ptj = pt.unsqueeze(2), pt.unsqueeze(1)
    ptmin = torch.minimum(pti, ptj)
    kt = ptmin * dr
    zz = ptmin / (pti + ptj + eps)
    e2 = e.unsqueeze(2) + e.unsqueeze(1)
    p2 = (px.unsqueeze(2) + px.unsqueeze(1)) ** 2 + (py.unsqueeze(2) + py.unsqueeze(1)) ** 2 + (pz.unsqueeze(2) + pz.unsqueeze(1)) ** 2
    m2 = (e2 ** 2 - p2).clamp_min(eps)
    return torch.stack([torch.log(dr), torch.log(kt + eps), torch.log(zz + eps), torch.log(m2)], dim=-1)


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------

class TokenEmbed(nn.Module):
    """Per-particle MLP (128, 512, 128) with LayerNorm in between, as in ParT.
    Directions enter raw (as d_eta, d_phi do in ParT), the jet scalars after a fixed
    affine map; no LayerNorm on the raw inputs (on so few features it would remove
    the information it is meant to scale)."""
    def __init__(self, in_dim, dims=(128, 512, 128)):
        super().__init__()
        layers, d = [], in_dim
        for i, h in enumerate(dims):
            layers += [nn.Linear(d, h)]
            if i < len(dims) - 1:
                layers += [nn.GELU(), nn.LayerNorm(h)]
            d = h
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PairEmbed(nn.Module):
    """Pointwise MLP on pair features -> one bias per head, widths (64, 64, 64, H) as in ParT.
    ParT normalises with BatchNorm; we use LayerNorm, which acts on one pair at a
    time, so the map is the same function of the pair in training and evaluation
    (BatchNorm statistics in training would mix pairs, padding included)."""
    def __init__(self, in_dim, dims=(64, 64, 64), num_heads=8):
        super().__init__()
        layers, d = [], in_dim
        for h in dims:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()]
            d = h
        layers += [nn.Linear(d, num_heads)]
        self.net = nn.Sequential(*layers)

    def forward(self, u):
        """u: (B, N, N, C), symmetric in (i, j) -> (B, H, N, N).
        All pair features used here are symmetric, so the MLP is evaluated on the
        pairs i <= j only and mirrored: the same result for half the cost."""
        B, N = u.shape[:2]
        iu, ju = torch.triu_indices(N, N, device=u.device)
        vals = self.net(u[:, iu, ju]).transpose(1, 2)                  # (B, H, P)
        U = vals.new_zeros(B, vals.shape[1], N, N)
        U[:, :, iu, ju] = vals
        U[:, :, ju, iu] = vals
        return U


class WeightedAttention(nn.Module):
    """Multi-head attention with an additive pair bias U and an optional log-weight bias
    (computed with torch's fused scaled_dot_product_attention).

    logits_ij = q_i . k_j / sqrt(d_head) + U_ij + log w_j
    Passing log w_j = log z_j gives the IRC-safe attention; log w_j = 0 on real
    particles gives ParT's P-MHA. Padded keys get log w_j = -inf.
    """
    def __init__(self, dim, num_heads, attn_dropout=0.0):
        super().__init__()
        self.h, self.dh = num_heads, dim // num_heads
        self.q, self.k, self.v = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.drop = nn.Dropout(attn_dropout)

    def forward(self, x_q, x_kv, log_w, pair_bias=None):
        B, Nq, D = x_q.shape
        Nk = x_kv.shape[1]
        q = self.q(x_q).view(B, Nq, self.h, self.dh).transpose(1, 2)
        k = self.k(x_kv).view(B, Nk, self.h, self.dh).transpose(1, 2)
        v = self.v(x_kv).view(B, Nk, self.h, self.dh).transpose(1, 2)
        # additive bias U_ij + log w_j, then softmax(q.k / sqrt(d) + bias) v, using the fused kernel
        bias = log_w[:, None, None, :].to(q.dtype)
        if pair_bias is not None:
            bias = bias + pair_bias.to(q.dtype)
        bias = bias.expand(B, self.h, Nq, Nk)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                                             dropout_p=self.drop.p if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, Nq, D)
        return self.o(out), None


class Block(nn.Module):
    """NormFormer-style block used by ParT: LN-MHA-LN + residual, then LN-Linear-GELU-LN-Dropout-Linear + residual (v2: dropout after the inner LN, see results/dropout_diagnosis.md)."""
    def __init__(self, dim=128, num_heads=8, ffn_ratio=4, dropout=0.1, attn_dropout=0.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = WeightedAttention(dim, num_heads, attn_dropout)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * ffn_ratio), nn.GELU(),
                                 nn.LayerNorm(dim * ffn_ratio), nn.Dropout(dropout), nn.Linear(dim * ffn_ratio, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, log_w, pair_bias=None, x_cls=None):
        if x_cls is None:                                   # particle attention block
            a, _ = self.attn(self.ln1(x), self.ln1(x), log_w, pair_bias)
            x = x + self.drop(self.ln2(a))
        else:                                               # class attention block
            kv = torch.cat([x_cls, x], dim=1)
            a, _ = self.attn(self.ln1(x_cls), self.ln1(kv), log_w)
            x = x_cls + self.drop(self.ln2(a))
        return x + self.drop(self.ffn(x))


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------

class IRCParT(nn.Module):
    """Particle Transformer with optional built-in IRC safety.

    forward(px, py, pz, energy, mask) -> logits (B, num_classes)
    All inputs are (B, N) tensors; mask is 1 for real particles and 0 for padding.
    """
    def __init__(self, num_classes=10, irc_safe=True, dim=128, num_heads=8, num_layers=8,
                 num_cls_layers=2, embed_dims=(128, 512, 128), pair_dims=(64, 64, 64),
                 dropout=0.1, cls_self_weight=1.0, checkpoint_pairs=True):
        super().__init__()
        self.irc_safe = irc_safe
        # recompute the (B, N, N, 64) pair-MLP activations in the backward pass instead of storing them:
        # identical results, several GB less GPU memory at batch 512
        self.checkpoint_pairs = checkpoint_pairs
        tok_in = 2 + 3 if irc_safe else 2 + 3 + 4 + 1               # directions, jet scale (+ unsafe kinematics, Delta R)
        pair_in = 3 if irc_safe else 4
        self.embed = TokenEmbed(tok_in, embed_dims)
        self.pair_embed = PairEmbed(pair_in, pair_dims, num_heads)
        self.blocks = nn.ModuleList([Block(dim, num_heads, dropout=dropout, attn_dropout=dropout)
                                     for _ in range(num_layers)])
        self.cls_blocks = nn.ModuleList([Block(dim, num_heads, dropout=0.0, attn_dropout=0.0)
                                         for _ in range(num_cls_layers)])
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        # fixed weight of the class token on itself in class attention; constant, so IRC safety is kept
        self.register_buffer("log_cls_w", torch.tensor(math.log(cls_self_weight)))

    def forward(self, px, py, pz, energy, mask):
        mask = mask.bool()
        n, z, g, unsafe = jet_inputs(px, py, pz, energy, mask)
        g = g.unsqueeze(1).expand(-1, n.shape[1], -1)               # the same jet scalars on every particle
        neg_inf = torch.finfo(z.dtype).min

        if self.irc_safe:
            tok = torch.cat([n, g], dim=-1)                           # R1: directions + jet scale, no particle energy
            log_w = torch.where(mask, torch.log(z.clamp_min(1e-30)), torch.full_like(z, neg_inf))
            u = pair_features(n, irc_safe=True)
        else:
            dr = torch.sqrt((n ** 2).sum(-1, keepdim=True) + 1e-8)
            # ParT's fixed standardisation (JetClass_kin.yaml): (x - shift) * scale
            shift = unsafe.new_tensor([1.7, 2.0, -4.7, -4.7])
            unsafe = (unsafe - shift) * 0.7 * mask.unsqueeze(-1)
            tok = torch.cat([n, g, unsafe, (dr - 0.2) * 4.0], dim=-1)
            log_w = torch.where(mask, torch.zeros_like(z), torch.full_like(z, neg_inf))
            u = pair_features(n, torch.stack([px, py, pz, energy], -1), irc_safe=False)

        x = self.embed(tok)
        if self.checkpoint_pairs and self.training and torch.is_grad_enabled():
            U = checkpoint(self.pair_embed, u, use_reentrant=False)
        else:
            U = self.pair_embed(u)                               # (B, H, N, N), shared by all blocks
        for blk in self.blocks:
            x = blk(x, log_w, pair_bias=U)

        x_cls = self.cls_token.expand(x.shape[0], -1, -1)
        log_w_cls = torch.cat([self.log_cls_w.expand(x.shape[0], 1), log_w], dim=1)
        for blk in self.cls_blocks:
            x_cls = blk(x, log_w_cls, x_cls=x_cls)
        return self.head(self.norm(x_cls.squeeze(1)))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
