"""The boosted-tree baseline of baseline_classification.ipynb, as a resumable state machine.

Each call does at most ~BUDGET seconds of work, saves everything it made to outputs/baseline/, and exits;
call it again until it prints DONE. Same steps and settings as the notebook:
  1. the 14 jet features of every split (in 100k-jet parts, then joined into features_<split>.npy,
     the cache file the notebook also uses);
  2. tree-depth sweep {2,3,4,6,8,12} on a fixed 200k training subset, chosen on validation accuracy;
  3. the ladder on all 1M training jets, scored on validation (the test set is not opened).
Boosted trees are grown in pieces with warm_start: with early stopping off and no row or feature
subsampling, growing 300 trees in pieces gives the same trees as growing them in one call.
"""
import os, sys, json, time
import numpy as np

T_START = time.time()
BUDGET = float(os.environ.get("STEP_BUDGET", "140"))
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # repository root
OUT = os.path.join(PROJECT, "outputs", "baseline")
os.makedirs(OUT, exist_ok=True)
STATE = os.path.join(OUT, "state.json")
LOG = os.path.join(OUT, "run.log")

def log(*a):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    open(LOG, "a").write(line + "\n")

def left():
    return BUDGET - (time.time() - T_START)

state = json.load(open(STATE)) if os.path.exists(STATE) else {}
def save():
    json.dump(state, open(STATE + ".tmp", "w"), indent=1); os.replace(STATE + ".tmp", STATE)

from ircpart.jetclass_data import JetArrays, CLASSES, audit_split
from ircpart.jet_features import jet_features, log_features, ALL, IRC_SAFE
import torch
torch.set_num_threads(os.cpu_count())

SPLITS = ["train", "val", "test"]
PART = 100_000
data = {s: JetArrays(os.path.join(PROJECT, "data", s)) for s in SPLITS}
if not state.get("audited"):
    import sklearn
    for s in SPLITS:
        audit_split(data[s])
    state.update(audited=True, sklearn=sklearn.__version__, torch=torch.__version__, python=sys.version.split()[0])
    save(); log("data checks passed; sklearn", sklearn.__version__, "torch", torch.__version__)

# ---------------- 1. features ----------------
for s in SPLITS:
    final = os.path.join(OUT, f"features_{s}.npy")
    if os.path.exists(final):
        continue
    n = len(data[s]); parts = list(range(0, n, PART))
    for p0 in parts:
        fp = os.path.join(OUT, f"features_{s}_part{p0 // PART:02d}.npy")
        if os.path.exists(fp):
            continue
        rows, done = [], p0
        partial = fp + ".partial.npy"
        if os.path.exists(partial):
            rows = [np.load(partial)]; done = p0 + len(rows[0])
        end = min(n, p0 + PART)
        while done < end:
            if left() < 15:
                np.save(partial, np.concatenate(rows)); save()
                log(f"features {s}: {done:,}/{n:,} jets"); sys.exit(0)
            b = min(end, done + 2000)
            p4, mask, _ = data[s].batch(np.arange(done, b))
            rows.append(jet_features(p4.double(), mask).float().numpy()); done = b
        np.save(fp, np.concatenate(rows))
        if os.path.exists(partial):
            os.replace(partial, os.path.join(OUT, ".used_" + os.path.basename(partial)))   # rename: deleting may be forbidden
    X = np.concatenate([np.load(os.path.join(OUT, f"features_{s}_part{p0 // PART:02d}.npy")) for p0 in parts])
    assert X.shape == (n, len(ALL)) and np.isfinite(X).all(), f"bad features for {s}"
    np.save(final, X)
    for p0 in parts:
        os.replace(os.path.join(OUT, f"features_{s}_part{p0 // PART:02d}.npy"), os.path.join(OUT, f".done_part_{s}_{p0 // PART:02d}"))
    log(f"features {s}: done, shape {X.shape}")

feats = {s: np.load(os.path.join(OUT, f"features_{s}.npy")) for s in SPLITS}
y = {s: data[s].y for s in SPLITS}
col = {name: i for i, name in enumerate(ALL)}
SAFE_IDX = [col[k] for k in IRC_SAFE]

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from ircpart.evaluate import metrics

def hgb(depth):
    return HistGradientBoostingClassifier(max_depth=depth, max_leaf_nodes=None, learning_rate=0.1, max_iter=300,
                                          early_stopping=False, random_state=0)

def grow(key, depth, X, yy, step0=10):
    """Grow a 300-tree HGB in pieces; returns the fitted model when complete, else exits after saving."""
    path = os.path.join(OUT, f"_wip_{key}.joblib")
    m = None
    if os.path.exists(path):
        try:
            m = joblib.load(path)
        except Exception as e:                                   # a step killed mid-save: start this model again
            os.replace(path, os.path.join(OUT, f".corrupt_{key}_{int(time.time())}.joblib")); log(f"{key}: unreadable checkpoint set aside ({e})")
    def dump(model):                                             # atomic: write elsewhere, then rename into place
        joblib.dump(model, path + ".tmp"); os.replace(path + ".tmp", path)
    t_per = state.get(f"t_per_iter_{key}")
    while True:
        have = 0 if m is None else m.n_iter_
        if have >= 300:
            if os.path.exists(path):
                os.replace(path, os.path.join(OUT, ".used_" + os.path.basename(path)))
            return m
        k = step0 if not t_per else max(1, min(300 - have, int((left() - 45) / (1.5 * t_per))))
        if left() < 60 or k < 1:
            if m is not None:
                dump(m)
            save(); log(f"{key}: {have}/300 trees"); sys.exit(0)
        if m is None:
            m = hgb(depth); m.set_params(warm_start=True)
        t0 = time.time()
        m.set_params(max_iter=have + k); m.fit(X, yy)
        t_per = (time.time() - t0) / k                          # includes the per-call overhead, so it errs high
        state[f"t_per_iter_{key}"] = t_per

# ---------------- 2. depth sweep ----------------
SWEEP = [2, 3, 4, 6, 8, 12]
sub = np.random.default_rng(0).choice(len(y["train"]), min(200_000, len(y["train"])), replace=False)
Xs, ys = feats["train"][sub][:, SAFE_IDX], y["train"][sub]
sweep = state.setdefault("sweep", {})
for dpt in SWEEP:
    if str(dpt) in sweep:
        continue
    m = grow(f"sweep_d{dpt}", dpt, Xs, ys)
    sweep[str(dpt)] = {"train_acc": float((m.predict(Xs) == ys).mean()),
                       "val_acc": float((m.predict(feats["val"][:, SAFE_IDX]) == y["val"]).mean())}
    save(); log(f"max_depth {dpt:>2}: train acc {sweep[str(dpt)]['train_acc']:.4f}  val acc {sweep[str(dpt)]['val_acc']:.4f}")
if "best_depth" not in state:
    state["best_depth"] = int(max(SWEEP, key=lambda d: sweep[str(d)]["val_acc"]))
    save(); log("chosen max_depth", state["best_depth"])
D = state["best_depth"]

# ---------------- 3. ladder on all 1M training jets ----------------
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
LADDER = [("chance", "dummy", SAFE_IDX), ("jet mass only (trees)", "hgb", [col["mass"]]),
          ("logistic regression (IRC-safe)", "logreg", SAFE_IDX), ("boosted trees (IRC-safe)", "hgb", SAFE_IDX),
          ("boosted trees + particle count", "hgb", SAFE_IDX + [col["n_particles"]])]
val = state.setdefault("validation", {})
for name, kind, idx in LADDER:
    if name in val:
        continue
    X = feats["train"][:, idx]
    t0 = time.time()
    if kind == "dummy":
        m = DummyClassifier(strategy="prior").fit(X, y["train"])
    elif kind == "logreg":
        if left() < 0.8 * BUDGET:
            save(); log("logistic regression: waiting for a fresh step"); sys.exit(0)
        m = make_pipeline(FunctionTransformer(log_features), StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y["train"])
    else:
        m = grow("ladder_" + name.split(" (")[0].replace(" ", "_").replace("+", "plus"), D, X, y["train"])
    r = metrics(m.predict_proba(feats["val"][:, idx]), y["val"])
    val[name] = r
    fname = name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus") + ".joblib"
    joblib.dump((m, idx), os.path.join(OUT, fname))
    save(); log(f"{name:32s} val acc {r['accuracy']:.4f}  AUC {r['auc']:.4f}")

# ---------------- outputs ----------------
import pandas as pd
pd.DataFrame(val).T.to_csv(os.path.join(OUT, "validation.csv"))
pd.DataFrame([{"max_depth": int(d), **v} for d, v in sweep.items()]).to_csv(os.path.join(OUT, "depth_sweep.csv"), index=False)
state["done"] = True; save()
log("DONE (test set not opened)")
print("DONE")
