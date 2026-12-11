# Final test results (test split opened once, 2026-12-09)

Run: Kaggle notebook `notebook2801ab3640`, Version 1 (GPU T4 x2, 1706 s, successful).
Test split: 500,000 jets (50,000 per class), labels sha1 5fff1e67ac13, audited before use.
Every checkpoint was copied from one named source; the manifest (source, last iteration, best validation accuracy, best.pt sha1) was printed before the test split was touched (`final_eval_manifest.json`).
IRC-ParT is v2 (FFN: LN-Linear-GELU-LN-Dropout-Linear) for all three seeds. IRC-ParT v1 was never evaluated on test; it appears only as a validation-set ablation.
PFN seed 1 was retrained inside the evaluation notebook (Kaggle attaches only the latest version of a notebook's output, and the original lives in an older version). The retrained run's validation log is identical at every checkpoint to the original's (best val acc 0.5781 in both).

## Table 1: test metrics, mean ± sample standard deviation over seeds

Statistical error of the finite test set (bootstrap within classes, 100 resamples): accuracy ±0.0007 per model.

| model | seeds | accuracy | AUC (macro OvO) | Rej50 Hbb | Rej50 Tbqq | Rej99.5 Tbl |
|---|---|---|---|---|---|---|
| ParT | 0,1,2 | 0.7146 ± 0.0018 | 0.9569 ± 0.0005 | 347 ± 22 | 398 ± 16 | 14.3 ± 0.5 |
| IRC-ParT v2, all seeds | 0,1,2 | 0.558 ± 0.20 | 0.890 ± 0.097 | 91 ± 66 | 191 ± 150 | 4.3 ± 2.7 |
| IRC-ParT v2, non-collapsed seeds | 0,2 | 0.6721 ± 0.0066 | 0.9456 ± 0.0016 | 129 ± 3 | 275 ± 22 | 5.8 ± 0.3 |
| IRC-ParT v2, seed 1 (collapsed) | 1 | 0.3307 | 0.7778 | 15 | 23 | 1.2 |
| PFN | 0,1,2 | 0.5772 ± 0.0006 | 0.9128 ± 0.0002 | 62 ± 1 | 68 ± 4 | 2.6 ± 0.1 |

Full per-seed metrics, all nine rejections and bootstrap errors: `test_metrics_and_bootstrap.json`; summary with all columns: `table1_with_healthy.csv`.
The "non-collapsed seeds" row is a post hoc selection, reported next to (never instead of) the all-seeds row; the collapse was identified on the validation set before the test split was opened.

Per seed accuracy: ParT 0.7157 / 0.7155 / 0.7126; IRC-ParT v2 0.6674 / 0.3307 / 0.6767; PFN 0.5766 / 0.5777 / 0.5774.

## IRC robustness (seed-0 models, 20,000 test jets; mean |Δp| over classes and jets, flip = fraction whose argmax changes)

| perturbation | ParT mean Δp / flip | IRC-ParT mean Δp / flip | PFN mean Δp / flip |
|---|---|---|---|
| collinear split, a = 0.5 | 0.0125 / 6.9% | 7.7e-7 / 0 | 0.0249 / 16.0% |
| collinear split, a = 0.1 | 0.0107 / 6.2% | 8.5e-7 / 0 | 0.0087 / 5.6% |
| soft emission, z = 1e-2 | 0.0054 / 3.0% | 0.0082 / 5.2% | 0.0085 / 6.3% |
| soft emission, z = 1e-3 | 0.0035 / 2.0% | 0.0034 / 2.2% | 0.0035 / 2.7% |
| soft emission, z = 1e-4 | 0.0101 / 6.2% | 0.00057 / 0.36% | 0.0040 / 3.0% |

Reading: collinear splits leave IRC-ParT unchanged up to half-precision rounding (max |Δp| 4e-4, no flips), while ParT and PFN flip 6–16% of jets (PFN accuracy 0.571 → 0.506 at a = 0.5). For soft emissions IRC-ParT's response falls with z (0.0082 → 0.0034 → 0.00057), as IR safety requires (a limit statement); ParT's does not (it rises again at z = 1e-4), and PFN's levels off. At finite z = 1e-2 IRC-ParT moves slightly more than ParT: IRC safety does not promise smaller sensitivity to finite soft radiation.

## Validation ablation (not test): IRC-ParT v1 vs v2
Best val acc, seeds 0/1/2: v1 0.674 / collapsed (0.334) / 0.677; v2 0.668 / collapsed (0.333) / 0.677. Moving Dropout after the inner LayerNorm did not prevent the seed-1 collapse; see `dropout_diagnosis.md`.

## Boosted-tree baseline on test (separate job, 2026-12-09 ~19:20, Wayne's Mac VM, `scratch/jetclass_irc_local/baseline_test_eval.py`)
Depth 6 fixed on validation beforehand. Before scoring test, every saved model was checked to reproduce its recorded validation accuracy and AUC exactly (all five did). Test labels sha1 5fff1e67ac13; same `evaluate.py` (md5 0ada7f6c...) as the networks.
Run 1 was stopped by the command time limit after scoring 4 models, before saving (log kept: `test_eval_run1_stopped_before_saving.log`); run 2 saved each model as it finished and gave identical numbers for those 4 (deterministic models).

| model | accuracy | AUC | Hbb | Hcc | Hgg | H4q | Hqql | Zqq | Wqq | Tbqq | Tbl |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chance | 0.1000 | 0.500 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| jet mass only (trees) | 0.3315 | 0.7746 | 14.6 | 16.2 | 17.0 | 17.6 | 1.33 | 10.7 | 10.0 | 21.4 | 1.13 |
| logistic regression (IRC-safe) | 0.4117 | 0.8146 | 7.1 | 7.8 | 6.5 | 11.3 | 1.32 | 7.5 | 10.8 | 13.3 | 1.34 |
| **boosted trees (IRC-safe), baseline** | **0.4761** | **0.8717** | 52.5 | 60.3 | 46.0 | 66.7 | 1.88 | 47.3 | 68.9 | 51.7 | 1.59 |
| boosted trees + particle count (not IRC safe) | 0.5450 | 0.9010 | 54.1 | 67.7 | 53.3 | 152.9 | 2.71 | 58.8 | 87.9 | 112.1 | 1.82 |

Bootstrap statistical error of accuracy: 0.0005-0.0007. At least 726 QCD jets pass every baseline cut.

IRC-ParT (seeds 0,2) vs baseline: +19.6 points accuracy (all seeds: +8.2), AUC 0.946 vs 0.872, QCD rejection 1.6-5.3x better in every class (Tbqq 5.3, H4q 4.7, Tbl 3.6, Hqql 3.4, Hbb 2.5, Wqq 2.3, Zqq 2.1, Hcc 2.0, Hgg 1.6). IRC-ParT closes 82% of the 23.9-point baseline-to-ParT gap.

## Post-hoc sensitivity run: IRC-ParT v2 with dropout 0 (decided after the test set had been opened)
Kaggle notebook113f0f7c36 V2 (kernelSessionId 380466028); training runs notebook0af96f95e5 V2 (seeds 1, 0) and notebookc81c136b92 V1 (seed 2). Only change: dropout 0.1 -> 0 in the particle blocks. best.pt sha1 s0 2b6f5d25e151, s1 38f033e5f0c7, s2 9c99e956e531.
- Validation (best): 0.68395 / 0.68368 / 0.68603. Seed 1 trains normally (no collapse).
- Test: accuracy 0.6840 ± 0.0011 (0.6831 / 0.6835 / 0.6852), AUC 0.9480 ± 0.0004.
  Rejection (mean): Hbb 149, Hcc 128, Hgg 82, H4q 351, Hqql 6.7, Zqq 98, Wqq 159, Tbqq 289, Tbl 6.4.
  vs ParT: -3.06 points; vs IRC-ParT dropout 0.1 (seeds 0,2): +1.19; vs boosted trees: +20.8 (closes 87% of the baseline-to-ParT gap).
- Robustness (seed 0): collinear 0 flips (mean |dp| 6.4e-7 / 7.1e-7); soft z=1e-2/1e-3/1e-4: mean |dp| 7.5e-3 / 3.0e-3 / 4.4e-4, flips 4.7% / 1.9% / 0.26%.
- Caveat: ParT was not retrained without dropout, so the 3.1-point gap is not a cleaner estimate of the price of IRC safety; it shows the ParT recipe (dropout) is unfavourable to IRC-ParT and that without dropout IRC-ParT trains reliably.
