"""
Final evaluation, run once per trained model on the test split.

Metrics (paper Sec. 2):
  accuracy, macro one-vs-one AUC (sklearn roc_auc_score(average='macro', multi_class='ovo'))
  Rej_X = 1 / FPR at TPR = X, for each signal class S against the q/g background B,
          using the two-class score p_S / (p_S + p_B); X = 50% except Hqql (99%) and Tbl (99.5%)
  confusion matrix (rows: true class, columns: predicted class)
Uncertainties: bootstrap over test jets (resampling within each class).

IRC robustness test: perturb real test jets in ways that IRC safety says must not
matter, recompute every model's inputs from the perturbed 4-vectors, and measure
how much the predictions move.
"""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .jetclass_data import CLASSES

TPR_TARGET = {c: 0.5 for c in CLASSES[1:]}
TPR_TARGET.update({"Hqql": 0.99, "Tbl": 0.995})


@torch.no_grad()
def predict(model, data, device, batch_size=256, n=None, amp=True):
    model.eval()
    n = len(data) if n is None else min(n, len(data))
    probs = []
    for s in range(0, n, batch_size):
        p4, mask, _ = data.batch(np.arange(s, min(n, s + batch_size)), device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(p4, mask)
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(probs), data.y[:n]


def rejection(probs, y, signal, background=0, tpr=0.5):
    """1/FPR at the given signal efficiency, score = p_S / (p_S + p_B).
    Returns (rej, n_bkg_passing); rej is a lower bound (n_bkg / 1) if no background passes."""
    score = probs[:, signal] / (probs[:, signal] + probs[:, background] + 1e-12)
    s, b = score[y == signal], score[y == background]
    thr = np.quantile(s, 1.0 - tpr)
    n_pass = int((b >= thr).sum())
    return len(b) / max(n_pass, 1), n_pass


def metrics(probs, y):
    out = {"accuracy": float((probs.argmax(1) == y).mean()),
           "auc": float(roc_auc_score(y, probs, average="macro", multi_class="ovo"))}
    for i, c in enumerate(CLASSES[1:], start=1):
        rej, n_pass = rejection(probs, y, i, tpr=TPR_TARGET[c])
        out[f"rej_{c}"] = rej
        out[f"nbkgpass_{c}"] = n_pass
    return out


def confusion(probs, y):
    k = len(CLASSES)
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y, probs.argmax(1)), 1)
    return cm


def bootstrap(probs, y, n_boot=100, seed=0, with_auc=False):
    """Standard deviation of each metric over bootstrap resamples (stratified by class).
    AUC is slow; it is skipped unless with_auc=True."""
    rng = np.random.default_rng(seed)
    idx_by_class = [np.flatnonzero(y == k) for k in range(len(CLASSES))]
    samples = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in idx_by_class])
        p, t = probs[idx], y[idx]
        m = {"accuracy": float((p.argmax(1) == t).mean())}
        if with_auc:
            m["auc"] = float(roc_auc_score(t, p, average="macro", multi_class="ovo"))
        for i, c in enumerate(CLASSES[1:], start=1):
            m[f"rej_{c}"] = rejection(p, t, i, tpr=TPR_TARGET[c])[0]
        samples.append(m)
    return {k: float(np.std([s[k] for s in samples])) for k in samples[0]}


# --------------------------------------------------------------------------
# IRC robustness test on real jets
# --------------------------------------------------------------------------

def compact(p4, mask):
    """Move real particles to the front (stable), as the official ParT expects padding at the end."""
    order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)
    return torch.gather(p4, 2, order[:, None, :].expand(-1, 4, -1)), torch.gather(mask, 1, order)


def collinear_split(p4, mask, alpha=0.5):
    """Replace the hardest particle p by alpha*p and (1-alpha)*p (exactly collinear 3-momenta)."""
    pt = torch.hypot(p4[:, 0], p4[:, 1]) * mask
    j = pt.argmax(1, keepdim=True)                                  # (B, 1)
    hard = torch.gather(p4, 2, j[:, None, :].expand(-1, 4, -1))     # (B, 4, 1)
    p4 = p4.scatter(2, j[:, None, :].expand(-1, 4, -1), alpha * hard)
    return compact(torch.cat([p4, (1 - alpha) * hard], 2), torch.cat([mask, torch.ones_like(mask[:, :1])], 1))


def soft_emission(p4, mask, z=1e-3, max_dr=0.4, generator=None):
    """Add one massless particle with pT = z * pT_jet at a random direction within Delta R < max_dr of the jet axis."""
    m = mask.to(p4.dtype)
    s = (p4 * m[:, None]).sum(2)
    jpt = torch.hypot(s[:, 0], s[:, 1])
    jeta, jphi = torch.asinh(s[:, 2] / jpt), torch.atan2(s[:, 1], s[:, 0])
    r = max_dr * torch.sqrt(torch.rand(len(jpt), device=p4.device, generator=generator))
    th = 2 * np.pi * torch.rand(len(jpt), device=p4.device, generator=generator)
    eta, phi, pt = jeta + r * torch.cos(th), jphi + r * torch.sin(th), z * jpt
    new = torch.stack([pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta), pt * torch.cosh(eta)], 1)
    return compact(torch.cat([p4, new[:, :, None]], 2), torch.cat([mask, torch.ones_like(mask[:, :1])], 1))


@torch.no_grad()
def robustness(model, data, device, n=20_000, batch_size=200, alphas=(0.5, 0.1), zs=(1e-2, 1e-3, 1e-4), seed=0):
    """For each perturbation: mean and max |delta p| over all classes (in probability),
    fraction of jets whose predicted class flips, and accuracy before/after.
    Run in float32 (no AMP), so that the IRC-safe model's invariance is not hidden by fp16 rounding."""
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    perturb = {f"collinear a={a}": (lambda p, m, a=a: collinear_split(p, m, a)) for a in alphas}
    perturb.update({f"soft z={z:g}": (lambda p, m, z=z: soft_emission(p, m, z, generator=g)) for z in zs})
    acc = {k: {"dp_mean": 0.0, "dp_max": 0.0, "flip": 0, "acc_before": 0, "acc_after": 0} for k in perturb}
    n = min(n, len(data))
    for s in range(0, n, batch_size):
        p4, mask, y = data.batch(np.arange(s, min(n, s + batch_size)), device)
        p0 = torch.softmax(model(p4, mask).float(), 1)
        for k, f in perturb.items():
            p1 = torch.softmax(model(*f(p4, mask)).float(), 1)
            d = (p1 - p0).abs()
            a = acc[k]
            a["dp_mean"] += d.mean(1).sum().item()
            a["dp_max"] = max(a["dp_max"], d.max().item())
            a["flip"] += (p1.argmax(1) != p0.argmax(1)).sum().item()
            a["acc_before"] += (p0.argmax(1) == y).sum().item()
            a["acc_after"] += (p1.argmax(1) == y).sum().item()
    for a in acc.values():
        a["dp_mean"] /= n
        a["flip"] /= n
        a["acc_before"] /= n
        a["acc_after"] /= n
    return acc
