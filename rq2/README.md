# RQ2: transfer to unseen kinds of questions

RQ2 asks whether the cost and accuracy trade-off still holds on kinds of questions the router
never saw in training. It was tested in five experiments, all with logistic regression
(C = 0.3 with the simple prompt statistics). Design and dated record: `docs/PROTOCOL.md`
section 8 and log entries 23 to 30. Results and analysis: `docs/RQ2_RESULTS.md`.

## The five experiments

| Experiment | What it does | Script | Output |
|---|---|---|---|
| 1. New kinds of task (the primary result) | Trains one router on the source pool only (SimpleQA, GPQA, MMLU-Pro without math and computer science), freezes its cutoffs, and scores it on LiveCodeBench (the primary result), AIME + LiveMathBench, HLE and the pool's own test questions (the reference). Compares it with the RQ1 router on the same questions, and checks its ranking against a cutoff chosen in hindsight | `run_rq2_transfer.py` | `results/rq2/logistic/` |
| 2. New topics | The same recipe trained without MMLU-Pro law, history and philosophy, then scored on those subjects: new topics in a familiar format, against new kinds of task | `run_rq2_transfer.py` (same run as 1) | `results/rq2/logistic/` |
| 3. A few labelled coding questions | Gives the router from experiment 1 between 10 and 400 labelled LiveCodeBench training questions, over ten random label orders, then either re-tunes only its cutoff or retrains it, and scores 211 LiveCodeBench test questions that are never labelled | `run_rq2_fewshot.py` | `results/rq2/logistic/b_fewshot/` |
| 4. Warning signs without answers | Mixes LiveCodeBench questions into the source test questions at seven shares (0 to 100%), in 1,000 batches of 200 per share, and tracks four signals that need no answers against alarm bounds set on source validation batches | `run_rq2_shift.py` | `results/rq2/logistic/c_shift/` |
| 5. A fall-back rule for unfamiliar questions | Sends questions whose unseen-word rate is above the 95th percentile of source validation questions to GPT-5; everything else follows the router from experiment 1 | `run_rq2_shift.py` (same run as 4) | `results/rq2/logistic/c_shift/` |

Experiment 1 on LiveCodeBench at the 3-point target is the primary RQ2 result; everything
else is secondary. Experiments 3 to 5 reuse the frozen router from experiment 1 (its saved
predictions `results/rq2/logistic/predictions_rq2_transfer__*.csv` and its cutoffs) and only
read its files.

## Commands

Settings (the source-pool development run, which chose C = 0.3 with the prompt statistics):

    python scripts/05_dev_compare.py logistic --source-pool    # results/rq2_dev_selection/logistic/

Experiments 1 and 2 (one run), then the post-hoc check of why coding goes to Flash (reads
prompts only):

    python rq2/run_rq2_transfer.py logistic --plan             # question counts; reads no outcomes
    python rq2/run_rq2_transfer.py logistic --dry-run          # rehearsal on development questions
    python rq2/run_rq2_transfer.py logistic --unlock-final     # the run
    python rq2/report_rq2.py logistic                          # tables and figures
    python rq2/posthoc_prompt_statistics.py logistic

Experiment 3 (the overlap audit reads prompts only and writes the frozen question lists):

    python rq2/audit_rq2_b_overlap.py
    python rq2/run_rq2_fewshot.py logistic --plan
    python rq2/run_rq2_fewshot.py logistic --dry-run
    python rq2/run_rq2_fewshot.py logistic --unlock-final
    python rq2/report_rq2_b.py logistic

Experiments 4 and 5 (one run):

    python rq2/run_rq2_shift.py logistic --plan
    python rq2/run_rq2_shift.py logistic --dry-run
    python rq2/run_rq2_shift.py logistic --unlock-final
    python rq2/report_rq2_c.py logistic

Experiments 3 to 5 read the output files of experiment 1, so it runs first. The rehearsals
(`--dry-run`) use development questions only, with stand-ins for the held-out sets, and write
to `results/rq2_dryrun/`. Each `--unlock-final` run was made once; it refuses to run while
its result file exists, and the runs for experiments 3 to 5 also refuse if this machine's
access log already holds one of their sealed reads. The main README explains how to
reproduce the runs in a fresh clone.

## What each run records

- **Experiments 1 and 2:** the settings, the cutoffs chosen on source validation questions,
  every scored question's predicted gain and decision, and the protocol hash, commit and
  sealed reads of the run (`final_results_rq2.json`).
- **Experiment 3:** the frozen question lists from the overlap audit, the label order of
  every seed, and two cross-checks: with no labels it reproduces experiment 1's published
  result, and a refit on source questions alone reproduces experiment 1's saved gains.
- **Experiments 4 and 5:** everything that needs no answer is written first
  (`label_free_rq2_c.json`, the per-question scores `scores_rq2_c__*.csv` and every batch's
  signals and alarms `batches_rq2_c.csv`); the outcomes are read only afterwards
  (`final_results_rq2_c.json`).
