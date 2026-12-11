"""Baseline (boosted trees and its ladder) on the TEST split: run once.
Order: (1) refuse if results exist; (2) check test labels' sha1 and features; (3) check every saved model
reproduces its recorded validation accuracy and AUC (so these are the models selected on validation);
(4) only then predict on test, with the same metric code as the networks."""
import os, sys, json, hashlib, time
import numpy as np, joblib
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # repository root
from ircpart.evaluate import metrics, bootstrap, confusion
OUT = os.path.join(P, 'outputs', 'baseline'); RES = os.path.join(OUT, 'test_results.json')
# Run 1 was stopped by the session's command time limit after scoring 4 models and before saving anything
# (log: test_eval_run1_stopped_before_saving.log). Each model's result is now saved as soon as it is computed,
# and a model with a saved result is never scored again.
state = json.load(open(os.path.join(OUT, 'state.json')))
yv = np.load(os.path.join(P, 'data', 'val_y.npy')); yt = np.load(os.path.join(P, 'data', 'test_y.npy'))
assert hashlib.sha1(yv.tobytes()).hexdigest()[:12] == '90ff25905bd3'
h = hashlib.sha1(yt.tobytes()).hexdigest()[:12]; print('test labels sha1', h); assert h == '5fff1e67ac13'
Fv = np.load(os.path.join(OUT, 'features_val.npy')); Ft = np.load(os.path.join(OUT, 'features_test.npy'))
assert len(Ft) == len(yt) == 500000 and np.isfinite(Ft).all(); print('test features', Ft.shape, 'finite')
models = {'chance': 'chance', 'jet mass only (trees)': 'jet_mass_only_trees', 'logistic regression (IRC-safe)': 'logistic_regression_IRC-safe',
          'boosted trees (IRC-safe)': 'boosted_trees_IRC-safe', 'boosted trees + particle count': 'boosted_trees_plus_particle_count'}
loaded = {}
for name, f in models.items():
    m, idx = joblib.load(os.path.join(OUT, f + '.joblib'))
    rv = metrics(m.predict_proba(Fv[:, idx]), yv); rec = state['validation'][name]
    print(f'{name:32s} val acc {rv["accuracy"]:.5f} (recorded {rec["accuracy"]:.5f})  auc {rv["auc"]:.4f} (recorded {rec["auc"]:.4f})')
    assert abs(rv['accuracy'] - rec['accuracy']) < 1e-9 and abs(rv['auc'] - rec['auc']) < 1e-9, name
    loaded[name] = (m, idx)
print('all saved models reproduce their validation scores; depth', state['best_depth'], '-> opening the test set', flush=True)
res = json.load(open(RES)) if os.path.exists(RES) else {}
for name, (m, idx) in loaded.items():
    if name in res: print(name, 'already saved: not re-scored'); continue
    t0 = time.time(); p = m.predict_proba(Ft[:, idx])
    res[name] = {'metrics': metrics(p, yt), 'bootstrap_sd': bootstrap(p, yt, n_boot=100), 'confusion': confusion(p, yt).tolist()}
    json.dump(res, open(RES + '.tmp', 'w'), indent=1); os.replace(RES + '.tmp', RES)
    print(f'{name:32s} test acc {res[name]["metrics"]["accuracy"]:.4f}  auc {res[name]["metrics"]["auc"]:.4f}  ({time.time()-t0:.0f} s) saved', flush=True)
print('ALL BASELINE TEST RESULTS SAVED', RES)
