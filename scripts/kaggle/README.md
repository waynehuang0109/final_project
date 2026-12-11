# How the Kaggle runs were made

All network training and the test evaluation ran on Kaggle (GPU T4), as committed notebook versions built from
`notebooks/jetclass-irc-train.ipynb`. That notebook writes the project modules (`irc_part.py`, `models.py`, ...)
from its own cells, so it runs stand-alone; the modules in `src/ircpart/` are the final versions of those cells.

| Step | Notebook | What changed relative to `jetclass-irc-train.ipynb` |
|---|---|---|
| Data | `notebooks/jetclass-irc-data.ipynb` (CPU) | none; output attached to every later notebook |
| Training, 3 models x 3 seeds | `jetclass-irc-train.ipynb`, several resumed versions | none (resumes from the previous version's output) |
| Final test evaluation (once) | `kaggle_final_eval_launcher.py` | `OPEN_TEST = True`; checkpoints copied from named sources, manifest printed before the test set is touched |
| Dropout-0 runs (post hoc) | same notebook, patched | `MODELS = ['irc']` and, in `irc_part.py`, `dropout=0.1, cls_self_weight=1.0` -> `dropout=0.0, cls_self_weight=1.0` |
| Dropout-0 test evaluation | same as the final evaluation, for the three dropout-0 checkpoints | as above |

## The final evaluation launcher

`kaggle_final_eval_launcher.py` is the single cell of the final evaluation notebook. It

The launcher refers to our own Kaggle outputs by name, so it is a record of what ran rather than a script to
rerun; `HOW_TO_RUN.md` at the repository root describes how to run the same steps.

1. copies `jetclass-irc-train.ipynb` and applies three asserted string replacements (each must match exactly once):
   the FFN order of the final IRC-ParT (v2: LayerNorm before Dropout; already applied in `src/ircpart/irc_part.py` and in
   `notebooks/jetclass-irc-train.ipynb` in this repository, so this replacement's assertion would fail here),
   no automatic resume, and `OPEN_TEST = True`;
2. copies every checkpoint from one named Kaggle source, checks it reached iteration 10,000, and writes
   `final_eval_manifest.json` (source, last iteration, best validation accuracy, sha1 of `best.pt`) before the
   test split is opened;
3. executes the notebook, which audits the test labels (sha1 `5fff1e67ac13`) and evaluates all nine networks
   and the robustness tests in one pass.

PFN seed 1 was retrained inside this notebook, because Kaggle can attach only the latest version of a
notebook's output; its validation log is identical at every checkpoint to the original run (best 0.5781).
The manifest is reproduced in `results/final/final_eval_manifest_preview.md`.

## Checkpoints

Checkpoints (`best.pt`) are not in this repository. They live in the Kaggle notebook
outputs listed in `results/final/final_test_results.md` and can be provided on request.
