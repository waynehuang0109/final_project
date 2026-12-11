"""
Run the project on your own computer (Apple-silicon Mac: the GPU is used through PyTorch's "mps" backend;
falls back to CUDA or CPU elsewhere). Same code, data, split and budget as the Colab notebook.

  python scripts/run_local.py bench                 # 1. time per iteration of each model (a few minutes)
  python scripts/run_local.py train                 # 2. train all runs; resumable (Ctrl-C and rerun any time)
  python scripts/run_local.py train --models part --seeds 0      # or only some runs
  python scripts/run_local.py status                # which runs are finished
  python scripts/run_local.py evaluate              # 3. ONCE, when every run is finished: test set + robustness

Paths (change with --data / --out):
  --data : folder with train_p4.npy, train_y.npy, val_*, test_*  (default: data/, built by scripts/build_dataset.py)
  --out  : where checkpoints, logs and results go (default: outputs/, not tracked by git)
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # repository root

import numpy as np
import torch

from ircpart.jetclass_data import JetArrays, CLASSES, audit_split
from ircpart.models import build_model, count_parameters
from ircpart.train import train, time_per_iteration

N_ITERS = 10_000          # the same budget as the Colab plan, for every model
ALL_MODELS = ["part", "irc", "pfn"]
ALL_SEEDS = [0, 1, 2]


def pick_device():
    forced = os.environ.get("IRC_DEVICE")                 # cuda, mps or cpu: overrides the automatic choice
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def finished(out, n_iters):
    f = os.path.join(out, "log.json")
    if not os.path.exists(f):
        return False
    h = json.load(open(f))["history"]
    return bool(h) and h[-1]["it"] >= n_iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bench", "train", "status", "evaluate"])
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs"))
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=ALL_SEEDS)
    ap.add_argument("--n_iters", type=int, default=N_ITERS)
    ap.add_argument("--micro_batch", type=int, default=256)
    args = ap.parse_args()

    dev = pick_device()
    print(f"torch {torch.__version__}, device: {dev}")
    train_data = JetArrays(os.path.join(args.data, "train"))
    val_data = JetArrays(os.path.join(args.data, "val"))
    for name, d in [("train", train_data), ("val", val_data)]:
        audit_split(d)                                  # finite, no empty jets, padding at the end
        print(f"{name}: {len(d)} jets pass the data checks")

    if args.cmd == "bench":
        for name in args.models:
            t = time_per_iteration(name, train_data, n=10, batch_size=512, device=dev, micro_batch_size=args.micro_batch)
            hours = t * args.n_iters / 3600
            print(f"{name:5s}: {count_parameters(build_model(name)):>9,} params  {t * 1000:7.0f} ms/iteration  "
                  f"-> {args.n_iters} iterations = {hours:.1f} h per seed")
        return

    if args.cmd in ("train", "status"):
        for seed in args.seeds:
            for name in args.models:
                out = os.path.join(args.out, "runs", f"{name}_s{seed}")
                if finished(out, args.n_iters):
                    print(f"{name} seed {seed}: done")
                    continue
                if args.cmd == "status":
                    print(f"{name} seed {seed}: not finished")
                    continue
                train(name, seed, train_data, val_data, out, n_iters=args.n_iters, device=dev,
                      log_every=100, micro_batch_size=args.micro_batch)
        return

    if args.cmd == "evaluate":
        from ircpart.evaluate import predict, metrics, bootstrap, confusion, robustness
        runs = [(n, s) for s in args.seeds for n in args.models]
        missing = [f"{n}_s{s}" for n, s in runs if not finished(os.path.join(args.out, "runs", f"{n}_s{s}"), args.n_iters)]
        if missing:
            sys.exit(f"not all runs are finished ({missing}); the test set stays closed")
        res_file = os.path.join(args.out, "test_results.json")
        if os.path.exists(res_file):
            sys.exit("test results already exist; the test set is not re-opened")
        test_data = JetArrays(os.path.join(args.data, "test"))
        audit_split(test_data)
        res, rob = {}, {}
        for n, s in runs:
            m = build_model(n).to(dev)
            m.load_state_dict(torch.load(os.path.join(args.out, "runs", f"{n}_s{s}", "best.pt"),
                                         map_location=dev, weights_only=False)["model"])
            probs, y = predict(m, test_data, dev)
            np.save(os.path.join(args.out, "runs", f"{n}_s{s}", "test_probs.npy"), probs)
            res[f"{n}_s{s}"] = {"metrics": metrics(probs, y), "bootstrap_sd": bootstrap(probs, y, n_boot=100),
                                "confusion": confusion(probs, y).tolist()}
            print(n, s, f"test accuracy {res[f'{n}_s{s}']['metrics']['accuracy']:.4f}")
            if s == args.seeds[0]:
                rob[n] = robustness(m, test_data, dev, n=20_000)
        json.dump(res, open(res_file, "w"), indent=1)
        json.dump(rob, open(os.path.join(args.out, "robustness.json"), "w"), indent=1)
        print("saved", res_file)


if __name__ == "__main__":
    main()
