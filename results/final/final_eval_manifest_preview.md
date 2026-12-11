# Final test evaluation: checkpoint manifest (Kaggle notebook2801ab3640, Version 1, launched 2026-12-09 ~18:35)
Code: jetclass-irc-train.ipynb from dataset jet-model, patched by kaggle_final_eval_launcher.py:
IRC-ParT FFN = v2 (LN before Dropout); automatic run discovery disabled; OPEN_TEST = True.
Each run copied explicitly from one named source (printed by the launcher, before the test set is touched):

| run | source | last it | best val acc | best.pt sha1 |
|---|---|---|---|---|
| part_s0 | dataset jetclass-irc-runs (Colab) | 10000 | 0.71637 | 47daf41b61d5 |
| part_s1 | dataset jetclass-irc-runs (Colab) | 10000 | 0.71613 | a2441582987c |
| part_s2 | fork-of-notebook1...153c6f701 (Kaggle) | 10000 | 0.71257 | dd3bfaffdba1 |
| irc_s0 (v2) | fork-of-fork... Version 3 | 10000 | 0.66761 | 7aa21b60b8d6 |
| irc_s1 (v2) | fork-of-fork... Version 3 | 10000 | 0.33337 (collapsed; best = it 500) | cbe08b854912 |
| irc_s2 (v2) | notebook4824e08907 Version 1 | 10000 | 0.67699 | 1837aea70c7b |
| pfn_s0 | dataset jetclass-irc-runs (Colab) | 10000 | 0.57706 | 4d1c5af8a83c |
| pfn_s1 | retrained inside the eval notebook (same seed, code, budget); original (fork-of-fork Version 1, best val 0.5781) not attachable on Kaggle | | | |
| pfn_s2 | fork-of-notebook1...153c6f701 (Kaggle) | 10000 | 0.57857 | bb011a787313 |

IRC-ParT v1 checkpoints are NOT evaluated on test; v1 appears only as a validation-set ablation.
