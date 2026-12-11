# AI usage log

AI tools were used throughout this project. This log records which tool did what, every case we know of where
the AI was wrong and how it was caught, and the checks that validated its work. Results are in `results/`;
the protocol is in the README.

## Tools

| Tool | Used for |
|---|---|
| Claude (Anthropic), on claude.ai, linked to my Mac through the desktop app | Literature and reference checks; drafting the IRC-safe design and its proof; writing the model, data, training, evaluation and baseline code and the tests; running and monitoring the Colab/Kaggle jobs through its built-in browser; the diagnosis of the collapsed seed; figures; drafting the report and slides in Overleaf, the speaker notes, and this repository |
| Colab and Kaggle (NVIDIA T4) | Training and evaluating the networks |

**My role.** I chose the question (what IRC safety costs a jet transformer) and the direction (an IRC-safe,
energy-weighted attention), set the rules of the protocol (paper hyperparameters without tuning, the same budget
for every model, every choice on validation, the test set opened once, failures reported as they are, post-hoc
work labelled), decided when to open the test set and to run the baseline on it, decided to run the post-hoc
training without dropout, reviewed the results, and decided what the report and slides claim.

## Checks that validated the AI's work

- The IRC-safety proposition is tested numerically (`tests/test_irc_safety.py`): invariance to round-off under
  permutations, padding and collinear splits; O(z) change under soft emissions; and the same network with the
  rules switched off must fail, which shows the test can detect a violation.
- On real test jets (`results/final/robustness.json`): collinear splits change IRC-ParT's predicted class for no
  jet, against 6.9% for ParT and 16% for PFN.
- ParT and PFN are the authors' official code at pinned commits, not reimplementations.
- Resuming a run after an interruption gives bit-identical weights to an uninterrupted run; a PFN run retrained
  for the final evaluation reproduced the original's validation log at every checkpoint.
- Every saved baseline model reproduced its recorded validation scores before the test split was scored.
- This repository's package gives bit-identical outputs to the modules that produced the results.

## Cases where the AI was wrong, and how they were caught

| # | What was wrong | How it was caught | Consequence |
|---|---|---|---|
| 1 | First IRC-ParT design had no jet energy scale: its output was identical when every momentum was doubled, so it could not separate W, Z, H and t of the same shape | design review against the proof, before training | rule R0: the jet's ln pT, ln m and \|η\| given to every particle |
| 2 | Δη multiplied by sign(η_jet), as in ParT: it jumps when a soft particle moves the jet axis across η = 0, so the soft-emission change stayed at 0.12 instead of falling like z | numerical soft-emission test at the η = 0 crossing | plain Δη; test added |
| 3 | An ε inside √(px² + py² + ε) gave every particle a minimum pT, a fake infrared cutoff | the O(z) test flattened below z = 1e-6 | exact pT; linear in z down to 1e-8 |
| 4 | After resuming a run, the learning-rate decay no longer reached the optimiser | comparing an interrupted-and-resumed run with an uninterrupted one | fixed; bit-identical afterwards |
| 5 | Explanation of the collapsed seed 1: dropout placed before a LayerNorm | the fixed model (v2) was retrained and seed 1 collapsed again | explanation withdrawn; training without dropout fixed it (post hoc, reported separately) |
| 6 | The baseline's test job was run in a way that was stopped by a time limit before it saved anything | the run log | rerun saving each model's result as soon as it was computed; identical numbers |
| 7 | Overstatements in the report draft ("6 to 16%", "lose little", "less robust") | rereading against the result tables | reworded to the measured values |
| 8 | A slide said the ablation isolates the IRC rules; the ablation was never run | review of the slides against the record | the 4.3-point gap is stated as an upper bound |
| 9 | The first code package shipped a training notebook with the old feed-forward order, stated library versions the baseline did not use, and let a rerun resume from the recorded results | checking every command from a clean copy before sending | notebook updated; versions corrected from the run's own record; recorded and new results separated |
| 10 | The code was first submitted as a zip uploaded through the GitHub web page | the instructor's feedback | this repository: standard layout, pytest suite, git history |
