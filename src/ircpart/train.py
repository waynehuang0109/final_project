"""
One training loop for all models, following the paper's recipe (Sec. 5.1):

  loss       : cross-entropy
  optimizer  : Lookahead(k=6, alpha=0.5) around RAdam(lr=1e-3, betas=(0.95, 0.999), eps=1e-5), no weight decay
  batch size : 512, computed as micro-batches of 256 whose gradients are summed
               (gradient accumulation) because a batch of 512 does not fit in a T4's memory;
               the optimizer step is identical to one batch of 512
  schedule   : constant LR for the first 70% of iterations, then exponential decay
               in 15 equal steps down to 1% of the initial LR at the end
               (the paper: every 20k of 1M iterations; here scaled to our budget)
  selection  : evaluate on the validation split at regular intervals and keep the
               checkpoint with the highest validation accuracy

Only the number of iterations is ours to choose, and it is the same for every
model. Training and validation loss are logged at every evaluation, which is how
overfitting is detected (validation loss rising while training loss falls).
Checkpoints and logs go to `outdir`, and an interrupted run resumes from the last
checkpoint (Colab sessions end without warning).
"""

import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .models import build_model, count_parameters


class Lookahead:
    """Lookahead (Zhang et al. 2019): every k inner steps, slow weights move a
    fraction alpha towards the fast weights, and the fast weights are reset to them."""
    def __init__(self, inner, k=6, alpha=0.5):
        self.inner, self.k, self.alpha, self.step_count = inner, k, alpha, 0
        self.slow = [[p.detach().clone() for p in g["params"]] for g in self.param_groups]

    # always delegate: inner.load_state_dict() replaces the inner param_groups list,
    # and a stored reference would then silently stop passing LR changes through
    @property
    def param_groups(self):
        return self.inner.param_groups

    @property
    def state(self):
        return self.inner.state

    @property
    def defaults(self):
        return self.inner.defaults

    @torch.no_grad()
    def step(self, closure=None):
        loss = self.inner.step(closure)
        self.step_count += 1
        if self.step_count % self.k == 0:
            for group, slows in zip(self.param_groups, self.slow):
                for p, s in zip(group["params"], slows):
                    s.add_(p - s, alpha=self.alpha)
                    p.copy_(s)
        return loss

    def zero_grad(self, set_to_none=True):
        self.inner.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"inner": self.inner.state_dict(), "slow": self.slow, "step_count": self.step_count}

    def load_state_dict(self, sd):
        self.inner.load_state_dict(sd["inner"])
        self.step_count = sd["step_count"]
        for slows, saved in zip(self.slow, sd["slow"]):
            for s, v in zip(slows, saved):
                s.copy_(v)


def lr_factor(it, n_iters, n_decay_steps=15, final=0.01):
    start = int(0.7 * n_iters)
    if it < start:
        return 1.0
    step = min(n_decay_steps, 1 + int((it - start) / max(1, (n_iters - start) / n_decay_steps)))
    return final ** (step / n_decay_steps)


@torch.no_grad()
def evaluate_split(model, data, device, batch_size=256, max_jets=None, amp=True):
    """Mean cross-entropy and accuracy on (the first max_jets jets of) a split."""
    model.eval()
    n = len(data) if max_jets is None else min(max_jets, len(data))
    loss_sum, correct = 0.0, 0
    for s in range(0, n, batch_size):
        p4, mask, y = data.batch(np.arange(s, min(n, s + batch_size)), device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(p4, mask)
        logits = logits.float()
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
    model.train()
    return loss_sum / n, correct / n


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def accumulate_grads(model, p4, mask, y, micro_batch_size, scaler, amp, device):
    """Forward/backward one batch as several micro-batches and add up their gradients.
    Each micro-batch loss is weighted by (its size / batch size), so the summed gradient
    equals the gradient of the mean loss over the whole batch: the optimizer step is the
    same as for one batch of the full size, only the GPU memory per pass is smaller."""
    n = len(y)
    total = 0.0
    for s in range(0, n, micro_batch_size):
        sl = slice(s, min(n, s + micro_batch_size))
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(p4[sl], mask[sl])
        loss = F.cross_entropy(logits.float(), y[sl]) * (len(y[sl]) / n)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        scaler.scale(loss).backward()
        total += loss.item()
    return total


def train(model_name, seed, train_data, val_data, outdir, n_iters, batch_size=512, lr=1e-3,
          n_evals=20, val_jets=100_000, amp=True, device=None, log_every=100, micro_batch_size=256,
          deadline=None):
    """Train one (model, seed) run. `deadline` (a time.time() value) stops the run cleanly
    right after the first checkpoint saved past it, so that a time-limited session
    (Kaggle: 12 h) can end with its outputs saved; calling train() again resumes."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(outdir, exist_ok=True)
    seed_everything(seed)
    model = build_model(model_name).to(device)
    inner = torch.optim.RAdam(model.parameters(), lr=lr, betas=(0.95, 0.999), eps=1e-5, weight_decay=0.0)
    opt = Lookahead(inner, k=6, alpha=0.5)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    rng = np.random.default_rng(seed)               # data order depends on the seed only

    log = {"model": model_name, "seed": seed, "n_iters": n_iters, "batch_size": batch_size,
           "micro_batch_size": micro_batch_size, "amp": amp,
           "n_params": count_parameters(model), "n_train": len(train_data), "val_jets": val_jets,
           "history": [], "best": None}
    start_it, best_acc, perm_pos = 0, -1.0, None
    last_ckpt = os.path.join(outdir, "last.pt")
    if os.path.exists(last_ckpt):                   # resume
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())                 # map_location may have moved it to the GPU
        if device.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        start_it, log, best_acc = ck["it"], ck["log"], ck["best_acc"]
        perm_pos = (ck["perm"], ck["pos"])
        print(f"resumed {model_name} seed {seed} at iteration {start_it}")

    eval_at = set(np.linspace(n_iters / n_evals, n_iters, n_evals).astype(int).tolist())
    perm, pos = perm_pos if perm_pos is not None else (rng.permutation(len(train_data)), 0)
    run_loss, run_n, t0 = 0.0, 0, time.time()
    model.train()
    for it in range(start_it, n_iters):
        if pos + batch_size > len(perm):            # new epoch
            perm, pos = rng.permutation(len(train_data)), 0
        p4, mask, y = train_data.batch(perm[pos:pos + batch_size], device)
        pos += batch_size

        for g in opt.param_groups:
            g["lr"] = lr * lr_factor(it, n_iters)
        opt.zero_grad()
        try:
            loss = accumulate_grads(model, p4, mask, y, micro_batch_size, scaler, amp, device)
        except FloatingPointError:
            raise FloatingPointError(f"non-finite loss at iteration {it}")
        scaler.step(opt)
        scaler.update()
        run_loss += loss
        run_n += 1

        if (it + 1) % log_every == 0:
            print(f"[{model_name} s{seed}] it {it + 1}/{n_iters}  train loss {run_loss / run_n:.4f}  "
                  f"lr {opt.param_groups[0]['lr']:.2e}  {(time.time() - t0) / log_every * 1000:.0f} ms/it")
            t0 = time.time()

        if (it + 1) in eval_at:
            vl, va = evaluate_split(model, val_data, device, max_jets=val_jets, amp=amp)
            rec = {"it": it + 1, "train_loss": run_loss / max(run_n, 1), "val_loss": vl, "val_acc": va}
            log["history"].append(rec)
            run_loss, run_n = 0.0, 0
            print(f"  eval it {it + 1}: val loss {vl:.4f}  val acc {va:.4f}")
            if va > best_acc:
                best_acc = va
                log["best"] = rec
                torch.save({"model": model.state_dict(), "it": it + 1, "val_acc": va}, os.path.join(outdir, "best.pt"))
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                        "perm": perm, "pos": pos,
                        "it": it + 1, "log": log, "best_acc": best_acc}, last_ckpt)
            with open(os.path.join(outdir, "log.json"), "w") as f:
                json.dump(log, f, indent=1)
            if deadline is not None and time.time() > deadline and it + 1 < n_iters:
                print(f"  deadline reached: stopping at iteration {it + 1}; the next session resumes from here")
                log["stopped_at_deadline"] = it + 1
                return log
    return log


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def time_per_iteration(model_name, train_data, n=30, batch_size=512, amp=True, device=None, micro_batch_size=256):
    """Average wall time of one training step (after warm-up), to size the budget.
    Prints the peak GPU memory, and frees the GPU before returning."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name).to(device).train()
    opt = torch.optim.RAdam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    rng = np.random.default_rng(0)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    try:
        for i in range(n + 5):
            p4, mask, y = train_data.batch(rng.choice(len(train_data), batch_size, replace=False), device)
            _sync(device)
            t = time.time()
            opt.zero_grad()
            accumulate_grads(model, p4, mask, y, micro_batch_size, scaler, amp, device)
            scaler.step(opt)
            scaler.update()
            _sync(device)
            if i >= 5:
                times.append(time.time() - t)
        if device.type == "cuda":
            print(f"  [{model_name}] peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB "
                  f"(micro-batch {micro_batch_size})")
    finally:
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return float(np.mean(times))
