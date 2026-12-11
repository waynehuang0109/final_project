# IRC-ParT seed 1: eval-mode collapse (diagnosed 2026-12-08, Colab CPU, fp32, 1,000 val jets, seed-0 RNG)

| weights | dropout on | val loss | val acc |
|---|---|---|---|
| irc_s1 last.pt (step 3500) | none (eval mode) | 5.198 | 0.157 |
| irc_s1 last.pt (step 3500) | all (train mode) | 1.159 | 0.559 |
| irc_s1 last.pt (step 3500) | attention only | 3.646 | 0.210 |
| irc_s1 last.pt (step 3500) | residual + FFN only | 1.157 | 0.583 |
| irc_s0 best.pt (step 10000) | none (eval mode) | 0.862 | 0.686 |
| irc_s0 best.pt (step 10000) | all (train mode) | 0.862 | 0.687 |

Training log of irc_s1 (Colab, T4, AMP): val acc 0.321 (500), 0.334 (1000), 0.326 (1500), then 0.166 (2000), 0.162, 0.150, 0.156 (3500) while train loss fell 1.81 -> 1.20.
Not precision: fp32 on CPU reproduces it. Mechanism hypothesis (untested layer by layer): variance shift from Dropout feeding LayerNorm inside the NormFormer FFN (Linear-GELU-Dropout-LN-Linear).
Decision (Wayne, 12/9): option A — keep the architecture, resume seed 1, report; option B (dropout after LN, retrain all IRC seeds) documented as the fix.
Code: diag_cpu.py, diag_dropout_kinds.py.

## Option B result (2026-12-09, Kaggle T4 x2, AMP): the fix does NOT cure seed 1
Code v2: FFN = LN-Linear-GELU-LN-Dropout-Linear (log confirms the patched line and "IRC-ParT v2 ... models irc").
Eval-mode val acc (100k val jets), from the executed notebooks' printed logs:
- irc v2 s0 (fork-of-fork V3): rises 0.33 -> 0.63 (3000) -> 0.6676 (9500), 0.6670 (10000); train loss 0.920. Healthy.
- irc v2 s2 (notebook4824e08907 V1): 0.6770 at 10000; train loss 0.891, val loss 0.906. Healthy.
- irc v2 s1 (fork-of-fork V3): 0.333 (500), 0.320 (1000), then 0.23, 0.16 ... ends 0.166 (10000); val loss 3.9 while train loss falls 1.81 -> 0.954. Collapsed again, same onset (~1000-1500 it) as v1 s1.
=> The Dropout->LN variance-shift hypothesis is falsified as the sole cause: seed 1 collapses with or without that ordering.
best.pt for v2 s1 is the it-500 checkpoint (0.333), i.e. essentially untrained.

## Dropout-0 sensitivity run (2026-12-09/10, Kaggle T4, notebook0af96f95e5 V2; seed 2 in notebookc81c136b92)
IRC-ParT v2 with dropout = 0 in all particle blocks (class blocks already had 0); everything else unchanged. Decided after the test set was opened (post hoc).
- seed 1: val acc 0.3344 (500), 0.5379 (1000), 0.5931 (1500) ... 0.6837 (10000, best); val loss 0.8916, train loss 0.8829. NO collapse.
- seed 0: 0.3328 (500), 0.3344 (1000), 0.4516 (1500), 0.5731 (2000) ... 0.6839 (10000, best); val loss 0.8911, train loss 0.8824.
- seed 2 (notebookc81c136b92 V1): 0.3436 (500), 0.5801 (1000) ... 0.6860 (10000, best); val loss 0.8846, train loss 0.8676. No collapse.
=> Dropout is necessary for the seed-1 collapse; without it IRC-ParT also reaches ~1.6 points higher validation accuracy than with dropout (0.684 vs 0.668/0.677). ParT was not retrained without dropout, so this does not show that the gap to ParT shrinks by the same amount.
