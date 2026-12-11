"""Build the train / validation / test arrays from the official JetClass archives (Zenodo record 6619768).

    python scripts/build_dataset.py            # writes data/{train,val,test}_{p4,y}.npy (about 3.3 GB)

Same steps as notebooks/jetclass-irc-data.ipynb, which produced the arrays used for every reported result:
each subset comes from a different official archive (no jet can be in two subsets); the first ROOT file of
each class is kept, streamed so that no whole archive is stored; train keeps the whole file (100k jets per
class), validation the first 10k and test the first 50k jets per class. The label checksums printed at the end
must match the ones below: they identify the exact arrays of the reported runs, and every later script checks them.
"""
import hashlib
import os
import shutil

import numpy as np

from ircpart.jetclass_data import ARCHIVES, build_split, stream_extract

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # repository root
DATA, RAW = os.path.join(ROOT, "data"), os.path.join(ROOT, "data", "raw")
N_PER_CLASS = {"train": None, "val": 10_000, "test": 50_000}           # None = the whole file (100k jets)
SHA1 = {"train": "3a9d5f5d8701", "val": "90ff25905bd3", "test": "5fff1e67ac13"}

os.makedirs(DATA, exist_ok=True)
for split in ["train", "val", "test"]:
    if os.path.exists(os.path.join(DATA, f"{split}_y.npy")):
        print(split, "already built")
        continue
    kept = stream_extract(ARCHIVES[split], os.path.join(RAW, split), files_per_class=1)
    build_split([v[0] for v in kept.values()], os.path.join(DATA, split), n_per_class=N_PER_CLASS[split])
    shutil.rmtree(os.path.join(RAW, split))
for split in ["train", "val", "test"]:
    y = np.load(os.path.join(DATA, f"{split}_y.npy"))
    h = hashlib.sha1(y.tobytes()).hexdigest()[:12]
    print(f"{split:5s} {len(y):>9,} jets  labels sha1 {h}  " + ("OK" if h == SHA1[split] else "DIFFERENT FROM THE REPORTED RUNS"))
