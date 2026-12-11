"""The boosted-tree baseline, as in baseline_classification.ipynb, run as a script.

Steps (identical to the notebook): 14 jet features for every split (cached as .npy), tree-depth sweep on a
200k training subset (chosen on validation accuracy), then the ladder of models on all 1M training jets,
scored on validation. The test set is NOT opened here (OPEN_TEST stays False, as in the notebook).
Writes to outputs/baseline/: features_*.npy, depth_sweep.csv/.png, validation.csv, *.joblib, features.png.
"""
import os, sys, json, time
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # repository root
from ircpart.jetclass_data import JetArrays, CLASSES, audit_split
from ircpart.jet_features import features_for_split, log_features, ALL, IRC_SAFE, UNSAFE
from ircpart.evaluate import metrics

DATA, OUT = os.path.join(PROJECT, "data"), os.path.join(PROJECT, "outputs", "baseline")
os.makedirs(OUT, exist_ok=True)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

splits = {s: JetArrays(os.path.join(DATA, s)) for s in ["train", "val", "test"]}
for s, d in splits.items():
    audit_split(d)
    log(f"{s:5s}: {len(d):>9,} jets, per class {np.bincount(d.y, minlength=10).tolist()}, checks OK")

feats = {}
for s, d in splits.items():
    f = os.path.join(OUT, f"features_{s}.npy")
    if not os.path.exists(f):
        t0 = time.time(); np.save(f, features_for_split(d)); log(f"{s}: features in {time.time() - t0:.0f} s")
    feats[s] = np.load(f)
    assert np.isfinite(feats[s]).all(), f"non-finite features in {s}"
y = {s: d.y for s, d in splits.items()}
col = {name: i for i, name in enumerate(ALL)}
SAFE_IDX = [col[k] for k in IRC_SAFE]

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for k, c in [(0, "#7D8597"), (1, "#B85028"), (7, "#2E86AB"), (8, "#F4A100")]:
    sel = y["train"] == k
    ax[0].hist(feats["train"][sel, col["mass"]], bins=80, range=(0, 300), histtype="step", color=c, label=CLASSES[k], density=True)
    ax[1].hist(feats["train"][sel, col["d2_b1"]], bins=80, range=(0, 8), histtype="step", color=c, label=CLASSES[k], density=True)
ax[0].set(xlabel="jet mass [GeV]", ylabel="density", title="Jet mass separates W, H, top from QCD")
ax[1].set(xlabel="$D_2^{(1)}$", title="$D_2$ separates two-prong from one-prong jets")
ax[0].legend(frameon=False); plt.tight_layout(); plt.savefig(os.path.join(OUT, "features.png"), dpi=150); plt.close()

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
import joblib

def hgb(depth):
    return HistGradientBoostingClassifier(max_depth=depth, max_leaf_nodes=None, learning_rate=0.1, max_iter=300,
                                          early_stopping=False, random_state=0)

SWEEP = [2, 3, 4, 6, 8, 12]
rng = np.random.default_rng(0); sub = rng.choice(len(y["train"]), 200_000, replace=False)
tr_acc, va_acc = [], []
for dpt in SWEEP:
    t0 = time.time()
    m = hgb(dpt).fit(feats["train"][sub][:, SAFE_IDX], y["train"][sub])
    tr_acc.append((m.predict(feats["train"][sub][:, SAFE_IDX]) == y["train"][sub]).mean())
    va_acc.append((m.predict(feats["val"][:, SAFE_IDX]) == y["val"]).mean())
    log(f"max_depth {dpt:>2}: train acc {tr_acc[-1]:.4f}  val acc {va_acc[-1]:.4f}  ({time.time() - t0:.0f} s)")
BEST_DEPTH = SWEEP[int(np.argmax(va_acc))]
pd.DataFrame({"max_depth": SWEEP, "train_acc": tr_acc, "val_acc": va_acc}).to_csv(os.path.join(OUT, "depth_sweep.csv"), index=False)
plt.figure(figsize=(5, 3.5)); plt.plot(SWEEP, tr_acc, "o--", label="train (200k subset)"); plt.plot(SWEEP, va_acc, "o-", label="validation")
plt.xlabel("max_depth"); plt.ylabel("accuracy"); plt.title(f"chosen: max_depth = {BEST_DEPTH}"); plt.legend(frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "depth_sweep.png"), dpi=150); plt.close()
log("chosen max_depth", BEST_DEPTH)

ladder = {
    "chance":                          (DummyClassifier(strategy="prior"), SAFE_IDX),
    "jet mass only (trees)":           (hgb(BEST_DEPTH), [col["mass"]]),
    "logistic regression (IRC-safe)":  (make_pipeline(FunctionTransformer(log_features), StandardScaler(), LogisticRegression(max_iter=2000)), SAFE_IDX),
    "boosted trees (IRC-safe)":        (hgb(BEST_DEPTH), SAFE_IDX),
    "boosted trees + particle count":  (hgb(BEST_DEPTH), SAFE_IDX + [col["n_particles"]]),
}
rows = {}
for name, (m, idx) in ladder.items():
    t0 = time.time(); m.fit(feats["train"][:, idx], y["train"])
    r = metrics(m.predict_proba(feats["val"][:, idx]), y["val"]); r["fit [s]"] = time.time() - t0; rows[name] = r
    joblib.dump((m, idx), os.path.join(OUT, name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus") + ".joblib"))
    log(f"{name:32s} val acc {r['accuracy']:.4f}  AUC {r['auc']:.4f}  ({r['fit [s]']:.0f} s)")
    pd.DataFrame(rows).T.to_csv(os.path.join(OUT, "validation.csv"))
json.dump({"best_depth": BEST_DEPTH}, open(os.path.join(OUT, "choices.json"), "w"))
log("done; the test set was not opened")
