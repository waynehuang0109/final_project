# Reproducing the results in detail

The README gives one command per result. This page adds what each step does, how long it takes, how the
reported runs were actually made, and what to expect from a rerun. All commands run from the repository root,
with the environment of the README's "Setup" activated.

**Where things go.** `results/` holds the recorded results of the reported runs and is never written by the
scripts. New runs write to `outputs/` and the data go to `data/`; both are ignored by git.

## 0. Without data or GPU (about a minute)

```bash
python -m pytest                  # 19 passed: the IRC-safety proposition, sizes, data cleaning, metrics, schedule
python scripts/irc_check.py       # the same IRC checks as a printed report, as quoted in the report
python scripts/make_figures.py    # figures/ from results/final/
```

`irc_check.py` prints, for IRC-ParT, deviations of about 1e-15 under permutations, padding and collinear
splits, and soft-emission deviations that fall in proportion to z; for the same network with the IRC rules off,
collinear splits give about 1e-1.

## 1. Data (about 3.3 GB on disk)

```bash
python scripts/build_dataset.py
```

It streams each official archive from Zenodo (record 6619768) and stops as soon as it has one ROOT file per
class, so no archive is stored whole; how much it reads depends on the file order inside the archive (the test
archive is 30.4 GB), so allow an hour or more. The files are converted, cleaned (`clean_jets`: jets with
non-finite values or no particles are dropped; none were in our data) and shuffled with a fixed seed. The label
checksums printed at the end must read OK: they identify the exact arrays of the reported runs.

The reported arrays were built by `notebooks/jetclass-irc-data.ipynb` on Kaggle (CPU, internet on), which runs
the same functions.

## 2. Networks (GPU strongly recommended)

Budget, the same for every network (the ParT paper's recipe, untuned): Lookahead (k = 6, α = 0.5) on RAdam
(lr 1e-3, β = (0.95, 0.999), ε = 1e-5), batch 512 computed as 2 × 256 with summed gradients, 10,000 iterations
(5.1 epochs), constant learning rate for 70% then 15 exponential steps down to 1%, dropout 0.1, mixed
precision on CUDA, seeds 0, 1, 2; validation every 500 iterations on all 100,000 validation jets; the
checkpoint with the best validation accuracy is kept. Measured on a T4: PFN about 40 ms per iteration, ParT
about 310 ms, IRC-ParT about 750 ms, so about 10 GPU hours for all nine runs. On a CPU it would take days.

```bash
python scripts/run_local.py bench                          # time per iteration on this machine
python scripts/run_local.py train                          # all 9 runs; Ctrl-C and rerun to resume
python scripts/run_local.py train --models irc --seeds 0   # or some runs only
python scripts/run_local.py status
```

Options: `--data` (default `data/`), `--out` (default `outputs/`), `--models part irc pfn`, `--seeds 0 1 2`,
`--n_iters 10000`, `--micro_batch 256` (we checked that 2 × 256 gives the same gradient as one batch of 512 to
1e-6 relative for all three models; other sizes change ParT's BatchNorm statistics slightly). Each run writes
`outputs/runs/<model>_s<seed>/` with `log.json`, `last.pt` (to resume) and `best.pt`. `IRC_DEVICE=cuda|mps|cpu`
overrides the device choice. On Apple-silicon Macs, PyTorch 2.15.0 crashed on the macOS 14.3 GPU in our tests;
use 2.14.1 as pinned, or `IRC_DEVICE=cpu`.

**How the reported runs were made.** With `notebooks/jetclass-irc-train.ipynb` on Colab and Kaggle (T4), which
writes the same modules from its own cells and resumes across the 12-hour session limit from the previous
version's output (bit-identical to an uninterrupted run). The notebook here contains the final IRC-ParT
(feed-forward block LayerNorm → Dropout). See `scripts/kaggle/README.md` for which version made which run.

## 3. The test set, once

```bash
python scripts/run_local.py evaluate
```

It refuses to run unless every requested run has finished, and refuses if `outputs/test_results.json` already
exists, so the test set cannot be opened twice by accident. It writes the metrics, bootstrap errors and
confusion matrix of every run (`outputs/test_results.json`) and the robustness tests on 20,000 test jets for
the first seed listed (`outputs/robustness.json`). The reported evaluation is
`scripts/kaggle/kaggle_final_eval_launcher.py`: it names our own Kaggle outputs, so it is a record rather than
a script to rerun.

## 4. The boosted-tree baseline (CPU, 1–2 hours)

```bash
STEP_BUDGET=1000000 python scripts/baseline_step.py    # features, depth sweep, fits, validation; ends with DONE
python scripts/baseline_test_eval.py                   # the test split, once
```

`baseline_step.py` works in steps: by default each call stops after about 140 s (`STEP_BUDGET`), saving its
progress in `outputs/baseline/`, and must be called again until it prints `DONE`; a large budget runs it in one
call. It computes the 14 jet features (13 IRC-safe observables and the particle count), sweeps the tree depth
over {2, 3, 4, 6, 8, 12} on a fixed 200k-jet training subset, chooses it on validation (6 in our run), fits the
models on all 1M training jets (`HistGradientBoostingClassifier`, learning rate 0.1, 300 trees) and scores them
on validation. `baseline_test_eval.py` checks the label checksums and that every saved model reproduces its
recorded validation scores, then scores the test split, saving each model's result as soon as it is computed.
It needs the real data. `baseline_run.py` and `notebooks/baseline_classification.ipynb` are one-go versions of
the same steps.

## 5. The runs without dropout (post hoc)

In `src/ircpart/irc_part.py`, in the `IRCParT` constructor, change `dropout=0.1` to `dropout=0.0` (the line
reads `dropout=0.1, cls_self_weight=1.0, checkpoint_pairs=True`), then:

```bash
python scripts/run_local.py train    --models irc --out outputs_dropout0
python scripts/run_local.py evaluate --models irc --out outputs_dropout0
```

and restore `dropout=0.1`. These runs were decided after the test set had been opened.

## 6. Figures

`python scripts/make_figures.py` draws from `results/final/`; `--results DIR --out DIR` draws from another
folder holding `training_histories.json` and `confusion_s0.json`.

## 7. The diagnostics

`scripts/diagnostics/diag_*.py` investigated the collapsed IRC-ParT seed 1 (`results/diagnosis/dropout_diagnosis.md`).
They are snippets run inside the training notebook after its data cell (they use its `PROJECT`, `val_data`,
`dev`), not stand-alone scripts.

## 8. What to expect from a rerun

- Same code and data on the same kind of GPU: the same numbers up to GPU nondeterminism, i.e. within about the
  seed-to-seed spread (ParT ±0.002 in accuracy).
- Other PyTorch or scikit-learn versions or hardware: individual runs are not bit-identical; means over three
  seeds should agree within the errors in `results/final/final_test_results.md`.
- IRC-ParT seed 1 with dropout 0.1 collapsed in our runs (validation accuracy down to about 0.16 after 2,000
  iterations); whether it does again on other hardware is not known. Without dropout all three seeds trained.
