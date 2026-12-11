"""
JetClass subset: download, convert, load.

Split design (see the project notes for the reasoning):
  train : the first `files_per_class` ROOT files per class from the official
          *training* archive (each file = 100k jets of one class).
  val   : the first `n_val_per_class` jets per class from one file per class of the
          official *validation* archive. Used only for checkpoint selection.
  test  : the first `n_test_per_class` jets per class from one file per class of
          the official *test* archive. Opened once, at the end.
The three official archives are disjoint simulated samples, and every jet comes
from an independent simulated collision, so there is no leakage between splits.
Every model sees exactly the same three arrays.

Stored format, one .npy pair per split:
  {split}_p4.npy : float32 (n_jets, 4, 128)  -- (px, py, pz, E), zero-padded, first 128 particles
  {split}_y.npy  : int64   (n_jets,)         -- class index in CLASSES order
The mask is recovered as E > 0. Splits are cleaned once at build time (clean_jets)
and checked again before training (audit_split).
"""

import os
import re
import numpy as np

ZENODO = "https://zenodo.org/record/6619768/files/"
ARCHIVES = {
    "train": ZENODO + "JetClass_Pythia_train_100M_part0.tar",   # 15.2 GB
    "val": ZENODO + "JetClass_Pythia_val_5M.tar",
    "test": ZENODO + "JetClass_Pythia_test_20M.tar",            # 30.4 GB
}
# Label order of the official loader (particle_transformer/dataloader.py)
CLASSES = ["QCD", "Hbb", "Hcc", "Hgg", "H4q", "Hqql", "Zqq", "Wqq", "Tbqq", "Tbl"]
LABEL_BRANCHES = ["label_" + c for c in CLASSES]
MAX_PARTICLES = 128


# --------------------------------------------------------------------------
# 1. Download: stream the tar and keep only the files we need
# --------------------------------------------------------------------------

def stream_extract(url, outdir, files_per_class=1, n_classes=10, chunk_mb=8, log_every_gb=1.0):
    """Stream a JetClass tar archive over HTTP and write only the first
    `files_per_class` .root files of each class to `outdir`. Stops reading as soon
    as all classes are covered, so disk use stays small even for the 30 GB archive.
    The class of a file is its name without the trailing _NNN.root.

    Note: a partial read cannot be checked against the archive's MD5 sum; the
    conversion step instead checks every file's labels.
    """
    import tarfile
    import requests

    os.makedirs(outdir, exist_ok=True)
    kept, read_bytes, next_log = {}, 0, log_every_gb

    class Counting:
        def __init__(self, raw):
            self.raw = raw
        def read(self, n=-1):
            nonlocal read_bytes, next_log
            b = self.raw.read(n)
            read_bytes += len(b)
            if read_bytes / 1e9 >= next_log:
                print(f"  ... streamed {read_bytes / 1e9:.1f} GB, kept {sum(len(v) for v in kept.values())} files")
                next_log += log_every_gb
            return b

    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        r.raw.decode_content = True
        with tarfile.open(fileobj=Counting(r.raw), mode="r|") as tf:
            for m in tf:
                if not (m.isfile() and m.name.endswith(".root")):
                    continue
                base = os.path.basename(m.name)
                prefix = re.sub(r"_\d+\.root$", "", base)
                if len(kept.get(prefix, [])) >= files_per_class:
                    continue
                dst = os.path.join(outdir, base)
                with tf.extractfile(m) as src, open(dst, "wb") as out:
                    while True:
                        buf = src.read(chunk_mb << 20)
                        if not buf:
                            break
                        out.write(buf)
                kept.setdefault(prefix, []).append(dst)
                print(f"  kept {base} ({m.size / 1e6:.0f} MB)")
                if len(kept) == n_classes and all(len(v) >= files_per_class for v in kept.values()):
                    break
    print(f"done: streamed {read_bytes / 1e9:.1f} GB, kept {sum(len(v) for v in kept.values())} files")
    return kept


# --------------------------------------------------------------------------
# 2. Convert ROOT -> padded numpy arrays
# --------------------------------------------------------------------------

def read_root(path, n_max=None):
    """Return p4 (n, 4, 128) float32 and y (n,) int64 for one JetClass ROOT file."""
    import uproot
    import awkward as ak

    branches = ["part_px", "part_py", "part_pz", "part_energy"] + LABEL_BRANCHES
    t = uproot.open(path)["tree"].arrays(branches, entry_stop=n_max)
    p4 = np.stack([ak.to_numpy(ak.fill_none(ak.pad_none(t[b], MAX_PARTICLES, clip=True), 0.0)).astype("float32")
                   for b in branches[:4]], axis=1)
    onehot = np.stack([ak.to_numpy(t[b]) for b in LABEL_BRANCHES], axis=1).astype("int64")
    if not np.all(onehot.sum(1) == 1):
        raise ValueError(f"{path}: labels are not one-hot")
    return p4, onehot.argmax(1)


def clean_jets(p4, y, verbose=True):
    """Data cleaning, applied once when a split is built, identically for every model.

    Why it is needed: every model reads the mask as E > 0 and zeroes padded slots by
    multiplying with the mask. A NaN or inf survives that (NaN * 0 = NaN, inf * 0 = NaN),
    so a single bad number anywhere in a jet's row makes that jet's logits NaN, and
    with them the loss of the whole batch. A jet with no particle at all leaves every
    attention row with only masked keys, which is 0/0 in the softmax.

    Rules (a jet is dropped, never repaired, because repairing would change the physics):
      1. drop jets with any non-finite px, py, pz or E (padding included);
      2. particles with E <= 0 are not physical: zero them (they become padding);
      3. drop jets left with no particle;
      4. move padding to the end of each row (models and the IRC tests assume it).
    Small negative m^2 = E^2 - |p|^2 from float32 rounding of massless particles is
    expected and is handled where m^2 is used (clamped), so it is not touched here.
    Returns the cleaned (p4, y) and a dict of counts."""
    p4 = np.array(p4, dtype=np.float32, copy=True)
    rep = {"jets_in": int(len(y))}
    finite = np.isfinite(p4).all(axis=(1, 2))
    rep["dropped_nonfinite"] = int((~finite).sum())
    p4, y = p4[finite], y[finite]
    bad = p4[:, 3] <= 0
    padded_before = (p4 == 0).all(axis=1)                  # slots that were already padding
    rep["zeroed_particles_E_le_0"] = int((bad & ~padded_before).sum())
    p4[:, :, :][np.broadcast_to(bad[:, None, :], p4.shape)] = 0.0
    has = (p4[:, 3] > 0).any(axis=1)
    rep["dropped_empty"] = int((~has).sum())
    p4, y = p4[has], y[has]
    real = p4[:, 3] > 0
    order = np.argsort(~real, axis=1, kind="stable")        # real particles first, original order kept
    p4 = np.take_along_axis(p4, order[:, None, :], axis=2)
    real = p4[:, 3] > 0
    assert np.isfinite(p4).all() and real.any(1).all() and (real[:, 1:] <= real[:, :-1]).all()
    rep["jets_out"] = int(len(y))
    rep["per_class_out"] = np.bincount(y, minlength=len(CLASSES)).tolist()
    if verbose:
        print("  cleaning:", {k: v for k, v in rep.items() if k != "per_class_out"})
    return p4, y, rep


def audit_split(data, chunk=20_000):
    """Read-only check of a stored split (JetArrays): every value finite, every jet
    with at least one particle, padding only at the end. Raises if any check fails."""
    n = len(data)
    for s in range(0, n, chunk):
        p4 = np.asarray(data.p4[s:s + chunk])
        real = p4[:, 3] > 0
        if not np.isfinite(p4).all():
            raise ValueError(f"non-finite values in jets {s}..{s + len(p4)}: rebuild the split with clean_jets")
        if not real.any(1).all():
            raise ValueError(f"empty jet in jets {s}..{s + len(p4)}: rebuild the split with clean_jets")
        if not (real[:, 1:] <= real[:, :-1]).all():
            raise ValueError(f"padding inside a jet in jets {s}..{s + len(p4)}: rebuild the split with clean_jets")
    return True


def build_split(root_files, out_prefix, n_per_class=None, seed=0):
    """Convert ROOT files into {out_prefix}_p4.npy / _y.npy, keeping at most
    n_per_class jets of each class, then shuffle the jets (fixed seed) so that
    the classes are interleaved on disk."""
    p4s, ys = [], []
    for f in sorted(root_files):
        p4, y = read_root(f, n_max=n_per_class)
        classes = np.unique(y)
        if len(classes) != 1:
            raise ValueError(f"{f}: expected one class per file, found {classes}")
        print(f"  {os.path.basename(f)}: {len(y)} jets, class {CLASSES[classes[0]]}")
        p4s.append(p4)
        ys.append(y)
    p4, y = np.concatenate(p4s), np.concatenate(ys)
    p4, y, rep = clean_jets(p4, y)
    counts = np.bincount(y, minlength=len(CLASSES))
    if counts.min() != counts.max():
        print(f"  warning: unbalanced classes {counts}")
    perm = np.random.default_rng(seed).permutation(len(y))
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    np.save(out_prefix + "_p4.npy", p4[perm])
    np.save(out_prefix + "_y.npy", y[perm])
    print(f"  wrote {out_prefix}_*.npy: {len(y)} jets, per class {counts.tolist()}")


# --------------------------------------------------------------------------
# 3. Load for training / evaluation
# --------------------------------------------------------------------------

class JetArrays:
    """Memory-mapped split. batch(idx) returns torch tensors (p4 (B,4,N), mask (B,N), y (B,))."""
    def __init__(self, prefix):
        self.p4 = np.load(prefix + "_p4.npy", mmap_mode="r")
        self.y = np.load(prefix + "_y.npy")
        assert len(self.p4) == len(self.y)

    def __len__(self):
        return len(self.y)

    def batch(self, idx, device="cpu"):
        import torch
        idx = np.sort(idx)                       # sorted reads are much faster on a memmap
        p4 = torch.from_numpy(np.ascontiguousarray(self.p4[idx])).to(device, non_blocking=True)
        y = torch.from_numpy(self.y[idx]).to(device, non_blocking=True)
        mask = p4[:, 3] > 0
        n_max = max(int(mask.sum(1).max()), 1)          # drop all-padding columns: exact, and faster for every model
        return p4[:, :, :n_max].contiguous(), mask[:, :n_max].contiguous(), y
