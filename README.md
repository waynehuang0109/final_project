# What does IRC safety cost a jet transformer?

AI for Physical Sciences (NTHU, Fall 2026), final project. Team Jet: Wayne Huang.

We build an infrared- and collinear-safe Particle Transformer (**IRC-ParT**), prove and test its invariance
under soft and collinear emissions, and measure what this guarantee costs in 10-class jet tagging on JetClass,
against the original Particle Transformer (ParT), a Particle Flow Network (PFN) and a boosted-tree baseline on
IRC-safe jet observables. All models are trained on the same jets with the same budget.
The slides are [`docs/final_slides.pdf`](docs/final_slides.pdf).

- [`HOW_TO_RUN.md`](HOW_TO_RUN.md): how to run the code: every step, command, run time and pitfall in detail.
- [`AI_LOG.md`](AI_LOG.md): how AI tools were used, and the cases where they were wrong.
- [`scripts/kaggle/README.md`](scripts/kaggle/README.md): which notebook versions produced which results.

## Results (test set, 500,000 jets)

| Model | IRC safe | Accuracy | Macro AUC |
|---|---|---|---|
| ParT (official code) | no | 0.7146 ± 0.0018 | 0.9569 |
| **IRC-ParT** (ours), seeds 0, 2 | **yes** | **0.6721 ± 0.0066** | 0.9456 |
| IRC-ParT, all three seeds (seed 1 collapsed) | yes | 0.558 ± 0.20 | 0.890 |
| IRC-ParT without dropout, post hoc, 3 seeds | yes | 0.6840 ± 0.0011 | 0.9480 |
| PFN (official code) | no | 0.5772 ± 0.0006 | 0.9128 |
| Boosted trees on 13 IRC-safe observables (baseline) | yes | 0.4761 | 0.8717 |

Mean ± standard deviation over seeds; the statistical error of each accuracy from the finite test set is
±0.0007. IRC safety costs at most 4.3 points of accuracy against ParT (an upper bound: the clean ablation was
not run), and learning on IRC-safe inputs gains 19.6 points over the hand-made features. On real test jets,
collinear splits change IRC-ParT's predicted class for no jet (ParT: 6.9%, PFN: 16%). Full tables, per-class
rejections and robustness tests: [`results/final/final_test_results.md`](results/final/final_test_results.md).

## Layout

| Path | Contents |
|---|---|
| `src/ircpart/` | the package: `irc_part.py` (IRC-ParT, rules R0–R3), `models.py` (IRC-ParT, ParT, PFN behind one interface), `jetclass_data.py` (download, convert, clean, load), `jet_features.py` (the baseline's 13 IRC-safe observables), `train.py` (one training loop for every network), `evaluate.py` (metrics, bootstrap, IRC robustness tests) |
| `tests/` | pytest suite: the IRC-safety proposition, model sizes, data cleaning, baseline features, metrics, schedule |
| `scripts/` | entry points: `build_dataset.py`, `run_local.py` (train / evaluate the networks), `baseline_step.py` and `baseline_test_eval.py` (boosted trees), `make_figures.py`, `irc_check.py` (printed IRC report) |
| `scripts/kaggle/` | the cell that ran the final test evaluation on Kaggle, and how each Kaggle run was made |
| `scripts/diagnostics/` | snippets used to diagnose the collapsed seed (run inside the training notebook) |
| `notebooks/` | the notebooks that produced the reported runs: data preparation, training and evaluation (Kaggle), baseline |
| `results/` | recorded results of the reported runs: `final/` (networks), `baseline/`, `diagnosis/` |
| `figures/` | the two figures of the report and slides, rebuilt by `scripts/make_figures.py` |
| `HOW_TO_RUN.md` | how to run the code, step by step |
| `docs/` | the slides |
| `data/`, `outputs/`, `external/` | not committed: the data arrays, new runs' outputs, the official ParT/PFN code (see Setup) |

## The data and how it is partitioned

JetClass (Qu, Li, Qian 2022; Zenodo DOI [10.5281/zenodo.6619768](https://doi.org/10.5281/zenodo.6619768),
CC BY 4.0): MadGraph5_aMC@NLO → Pythia → Delphes (CMS); anti-kT jets, R = 0.8, 500 < pT < 1000 GeV, |η| < 2.
One example is one jet, up to 128 particles with four-momenta (px, py, pz, E), and one of 10 labels. Only
four-momenta are used, by every model (no particle identification, no tracks). Each subset comes from a
**different official archive**:

| Subset | Official archive | Our subset | Used for | Labels sha1 |
|---|---|---|---|---|
| train | training (100 M jets) | first file per class: 1,000,000 jets | fitting the weights only | `3a9d5f5d8701` |
| validation | validation (5 M) | first 10k jets of the first file per class: 100,000 | every choice: checkpoint, tree depth, diagnosis | `90ff25905bd3` |
| test | test (20 M) | first 50k jets of the first file per class: 500,000 | the reported numbers; **opened once per model** | `5fff1e67ac13` |

- **No leakage by construction:** separate archives of independent simulated collisions, a split by event.
- **An unbiased test number:** every choice is made on validation; the test set is read once per model.
- **Sizes set by the precision needed:** test ±0.0007 on the accuracy (far below the 4.3-point gap),
  validation ±0.0014 (enough to rank checkpoints).
- **The same jets for every model:** arrays built once with a fixed seed; every job checks the checksums above.
  Classes are balanced (chance 10%), so QCD rejection per class is reported too.

## Setup and tests (clean clone)

Requires Python ≥ 3.10. Dependencies are pinned in `requirements.txt`, which also installs this package.

```bash
git clone https://github.com/waynehuang0109/final_project.git
cd final_project
python3 -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt  # CPU-only machine: first pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

# the official ParT and PFN code (not on PyPI), at the commits used, into external/ (ignored by git)
git clone -q https://github.com/hqucms/weaver-core.git external/weaver-core
git -C external/weaver-core checkout -q 79f43165829a7203ccb21e0b6c5137a0673e5d6e
git clone -q https://github.com/jet-universe/particle_transformer.git external/particle_transformer
git -C external/particle_transformer checkout -q 2925bdb249e8ef78560cc2b9b651eda3615da8c7

python -m pytest
```

Expected result: `19 passed` (about 10 s on a CPU). Without `external/`, the ParT and PFN tests are skipped: `17 passed, 2 skipped`.
`python scripts/make_figures.py` rebuilds `figures/` from `results/final/` in seconds, without data.

## Reproducing the results

Commands run from the repository root; times are for an NVIDIA T4 (networks) or a laptop CPU (the rest).
New runs write to `outputs/`, never to `results/`. Details and the Kaggle route we used: [`HOW_TO_RUN.md`](HOW_TO_RUN.md).

| Step | Command | Output | Time |
|---|---|---|---|
| 1. Data | `python scripts/build_dataset.py` | `data/{train,val,test}_{p4,y}.npy`, checksums printed | ≥ 1 h (download) |
| 2. Networks | `python scripts/run_local.py train` (resumable; `--models`, `--seeds` to select) | `outputs/runs/<model>_s<seed>/` | ≈ 10 GPU h for 9 runs |
| 3. Test set, once | `python scripts/run_local.py evaluate` | `outputs/test_results.json`, `outputs/robustness.json` | ≈ 30 min |
| 4. Baseline | `STEP_BUDGET=1000000 python scripts/baseline_step.py`, then `python scripts/baseline_test_eval.py` (once) | `outputs/baseline/` | 1–2 h |
| 5. Without dropout (post hoc) | set `dropout=0.0` in `IRCParT`, then step 2–3 with `--models irc --out outputs_dropout0` | as steps 2–3 | ≈ 7 GPU h |
| 6. Figures | `python scripts/make_figures.py` | `figures/` | seconds |

The reported networks were trained and evaluated with the notebook `notebooks/jetclass-irc-train.ipynb` on
Colab and Kaggle (T4), which runs the same code; `scripts/run_local.py` is the same procedure as a script.

## Where each reported number comes from

| Number | File |
|---|---|
| Table 1: accuracy, AUC, rejections, per seed, bootstrap errors | `results/final/test_metrics_and_bootstrap.json`, `results/final/table1_with_healthy.csv` |
| Confusion matrices (seed 0, boosted trees) | `results/final/confusion_s0.json` |
| IRC robustness on test jets | `results/final/robustness.json` |
| Training and validation curves | `results/final/training_histories.json` |
| Runs without dropout (post hoc) | `results/final/dropout0_test.json` |
| Baseline, validation and test | `results/baseline/validation.csv`, `results/baseline/test_results.json`, `results/baseline/depth_sweep.csv` |
| Diagnosis of the collapsed seed | `results/diagnosis/dropout_diagnosis.md` |
| Which checkpoint was evaluated | `results/final/final_eval_manifest_preview.md` |

## Protocol

- Every choice (checkpoint, tree depth) was made on validation; the test set was opened once per model, in one
  job for the nine networks and one for the trees.
- IRC-ParT seed 1 collapsed with the paper's dropout of 0.1 (found on validation before the test set was opened);
  it is reported in the all-seeds row, and the "seeds 0, 2" row is a labelled selection.
- The runs without dropout were decided after the test set had been opened: reported separately, as post hoc.
  ParT was not retrained without dropout.
- The ablation with the IRC rules switched off in the same code (`build_model("irc_off")`) is implemented but was
  not run, so 4.3 points is an upper bound on the price of IRC safety.

## Software

Networks: Colab and Kaggle, NVIDIA T4, the platforms' PyTorch. Baseline: Python 3.10.12, scikit-learn 1.7.2,
torch 2.9.1+cpu (`results/baseline/state.json`). The code was developed in notebooks and assembled into this
repository, in its present form, on 2026-12-11; the package gives bit-identical outputs to the modules that
produced the results (checked on the same inputs for all three networks, the features and the metrics).

## License

Code: MIT (`LICENSE`). The JetClass data are CC BY 4.0 and are not included; the official ParT/PFN code is
fetched from its own repositories under its own license.
