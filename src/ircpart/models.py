"""
The three models of the project, behind one interface:  model(p4, mask) -> logits.

  p4   : (B, 4, N) float, (px, py, pz, E), zero-padded
  mask : (B, N) bool, True for real particles

  "irc"  : our IRC-safe Particle Transformer (irc_part.py), inputs = directions + energy fractions
  "part" : the official Particle Transformer (weaver-core), paper configuration,
           kinematic inputs only (the 7 features of JetClass_kin.yaml)
  "pfn"  : the official Particle Flow Network example (Deep Sets), same 7 kinematic features

The two baselines get exactly the inputs the official kinematic configuration
gives them; they are computed here from the 4-vectors so that the IRC
perturbation test can modify 4-vectors and recompute every model's inputs
consistently. The jet axis is the sum of the constituents' 4-vectors, which for
anti-kT jets with E-scheme recombination is the jet 4-vector itself.
"""

import math
import os
import sys
import torch
import torch.nn as nn

from .irc_part import IRCParT

# (shift, scale) of JetClass_kin.yaml; transformed value = clip((x - shift) * scale, -5, 5)
KIN_STANDARDISE = {"pt_log": (1.7, 0.7), "e_log": (2.0, 0.7), "logptrel": (-4.7, 0.7),
                   "logerel": (-4.7, 0.7), "deltaR": (0.2, 4.0)}


def kin_features(p4, mask, eps=1e-8):
    """The 7 kinematic particle features of the official config, (B, 7, N):
    log pT, log E, log pT/pT_jet, log E/E_jet, Delta R (standardised and clipped), d_eta, d_phi (raw)."""
    m = mask.to(p4.dtype)
    px, py, pz, e = (p4 * m[:, None]).unbind(1)
    pt = torch.hypot(px, py)
    eta = torch.asinh(pz / pt.clamp_min(eps))
    phi = torch.atan2(py, px)
    jpx, jpy, jpz, je = px.sum(1, True), py.sum(1, True), pz.sum(1, True), e.sum(1, True)
    jpt = torch.hypot(jpx, jpy).clamp_min(eps)
    jeta = torch.asinh(jpz / jpt)
    jphi = torch.atan2(jpy, jpx)
    deta = torch.where(jeta > 0, eta - jeta, -(eta - jeta))
    dphi = torch.remainder(phi - jphi + math.pi, 2 * math.pi) - math.pi
    raw = {"pt_log": torch.log(pt.clamp_min(eps)), "e_log": torch.log(e.clamp_min(eps)),
           "logptrel": torch.log((pt / jpt).clamp_min(eps)), "logerel": torch.log((e / je.clamp_min(eps)).clamp_min(eps)),
           "deltaR": torch.hypot(deta, dphi)}
    feats = [((raw[k] - s) * c).clamp(-5, 5) for k, (s, c) in KIN_STANDARDISE.items()] + [deta, dphi]
    return torch.stack(feats, 1) * m[:, None]


class IRCWrapper(nn.Module):
    def __init__(self, irc_safe=True):
        super().__init__()
        self.net = IRCParT(num_classes=10, irc_safe=irc_safe)

    def forward(self, p4, mask):
        px, py, pz, e = p4.unbind(1)
        return self.net(px, py, pz, e, mask)


class Conv1x1(nn.Conv1d):
    """A kernel-size-1 Conv1d computed as a matrix product: the same function and the same parameters
    (weight (out, in, 1), bias), so state dicts are interchangeable. Needed on Apple GPUs, whose
    conv1d refuses sequences longer than 65,536; ParT's pair embedding runs one over every real
    particle pair of the batch at once (about a million per 256 jets)."""
    def forward(self, x):                                            # x: (B, C_in, L)
        y = torch.matmul(self.weight.squeeze(-1), x)                 # (C_out, C_in) @ (B, C_in, L)
        return y if self.bias is None else y + self.bias[:, None]


def use_matmul_conv1x1(module):
    """Swap every pointwise Conv1d (kernel 1, stride 1, no padding, groups 1) for Conv1x1, in place."""
    for name, child in module.named_children():
        if (type(child) is nn.Conv1d and child.kernel_size == (1,) and child.stride == (1,)
                and child.padding == (0,) and child.dilation == (1,) and child.groups == 1):
            new = Conv1x1(child.in_channels, child.out_channels, 1, bias=child.bias is not None)
            new.load_state_dict(child.state_dict())
            setattr(module, name, new)
        else:
            use_matmul_conv1x1(child)
    return module


def _forward_sparse_cpu_index(self, x, uu=None, mask=None):
    """weaver-core PairEmbed._forward_sparse (pinned commit), unchanged except that the indices of the
    real particle pairs are found on the CPU: torch.nonzero on Apple GPUs returned out-of-range
    indices for ParT's (256, 1, 128, 128) pair mask on macOS 14.3. Same function on every device."""
    if x is not None:
        batch_size, _, seq_len = x.size()
    else:
        batch_size, _, seq_len, _ = uu.size()

    i0, i2, i3 = (Ellipsis,) * 3
    if mask is not None:
        pair_mask = mask.unsqueeze(-1) * mask.unsqueeze(-2)  # (batch_size, 1, seq_len, seq_len)
        pm = pair_mask.detach().to("cpu")
        if self.is_symmetric:
            offset = -1 if self.remove_self_pair else 0
            i0, _, i2, i3 = pm.float().tril(offset).nonzero(as_tuple=True)
        else:
            i0, _, i2, i3 = pm.nonzero(as_tuple=True)
        dev = mask.device
        i0, i2, i3 = i0.to(dev), i2.to(dev), i3.to(dev)

    if x is not None:
        x = self.pairwise_lv_fts(x.unsqueeze(-1), x.unsqueeze(-2))
        x = x.permute(0, 2, 3, 1)[i0, i2, i3, :]  # (num_elements, pairwise_lv_dim)
        x = x.T.unsqueeze(0)  # (1, pairwise_lv_dim, num_elements)
    if uu is not None:
        uu = uu.permute(0, 2, 3, 1)[i0, i2, i3, :]
        uu = uu.T.unsqueeze(0)

    elements = self._embed_pairs(x, uu)
    elements = elements.squeeze(0).T  # (num_elements, out_dim)

    y = torch.zeros(batch_size, seq_len, seq_len, self.out_dim, dtype=elements.dtype, device=elements.device)
    y[i0, i2, i3, :] = elements
    if self.is_symmetric:
        y[i0, i3, i2, :] = elements
    y = y.permute(0, 3, 1, 2).contiguous()
    return y


def _use_official_code():
    """Make the official ParT/PFN code importable: weaver-core and particle_transformer/networks, cloned into
    external/ at the repository root (see README, Setup), or anywhere given by IRCPART_EXTERNAL."""
    root = os.environ.get("IRCPART_EXTERNAL") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "external")
    for d in (os.path.join(root, "weaver-core"), os.path.join(root, "particle_transformer", "networks")):
        if os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)


class OfficialParT(nn.Module):
    """weaver-core ParticleTransformer with the configuration of
    particle_transformer/networks/example_ParticleTransformer.py (paper setup)."""
    def __init__(self):
        super().__init__()
        _use_official_code()
        from weaver.nn.model.ParticleTransformer import ParticleTransformer
        self.net = ParticleTransformer(
            input_dim=7, num_classes=10, pair_input_dim=4, use_pre_activation_pair=False,
            embed_dims=[128, 512, 128], pair_embed_dims=[64, 64, 64], num_heads=8, num_layers=8,
            num_cls_layers=2, block_params=None,
            cls_block_params={"dropout": 0, "attn_dropout": 0, "activation_dropout": 0},
            fc_params=[], activation="gelu", trim=True, for_inference=False)
        use_matmul_conv1x1(self.net)                 # same function; runs on Apple GPUs (see Conv1x1)
        import types
        pe = self.net.pair_embed                     # pair indices on the CPU (see _forward_sparse_cpu_index)
        pe._forward_sparse = types.MethodType(_forward_sparse_cpu_index, pe)

    def forward(self, p4, mask):
        m = mask.to(p4.dtype)
        return self.net(kin_features(p4, mask), v=p4 * m[:, None], mask=m[:, None])


class OfficialPFN(nn.Module):
    """ParticleFlowNetwork of particle_transformer/networks/example_PFN.py:
    Phi = F = (128, 128, 128), no batch norm (the example's default)."""
    def __init__(self):
        super().__init__()
        _use_official_code()
        import example_PFN
        self.net = example_PFN.ParticleFlowNetwork(7, 10, Phi_sizes=(128, 128, 128),
                                                   F_sizes=(128, 128, 128), use_bn=False)

    def forward(self, p4, mask):
        m = mask.to(p4.dtype)
        return self.net(None, kin_features(p4, mask), None, m[:, None])


def build_model(name):
    if name == "irc":
        return IRCWrapper(irc_safe=True)
    if name == "irc_off":                     # ablation: same code with the IRC rules switched off
        return IRCWrapper(irc_safe=False)
    if name == "part":
        return OfficialParT()
    if name == "pfn":
        return OfficialPFN()
    raise ValueError(name)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
