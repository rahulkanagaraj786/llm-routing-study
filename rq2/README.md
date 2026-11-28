# RQ2: transfer to unseen kinds of questions

RQ2 asks whether the cost and accuracy trade-off still holds on kinds of questions the router
never saw in training. Every RQ2 experiment uses logistic regression (C = 0.3 with the simple
prompt statistics). Design and dated record: `docs/PROTOCOL.md` section 8 and log entries
23 to 30. Results and analysis: `docs/RQ2_RESULTS.md`.

## The five experiments

| | What it does | Script | Output |
|---|---|---|---|
| A | Trains one router on the source pool only (SimpleQA, GPQA, MMLU-Pro without math and computer science), freezes its cutoffs, and scores it on LiveCodeBench (the primary result), AIME + LiveMathBench, HLE and the pool's own test questions (the reference). Compares it with the RQ1 router on the same questions, and checks its ranking against a cutoff chosen in hindsight | `run_rq2_transfer.py` | `results/rq2/logistic/` |
| A2 | The same recipe trained without MMLU-Pro law, history and philosophy: new topics (those subjects) against new kinds of task (coding, math, HLE) | `run_rq2_transfer.py` (same run) | `results/rq2/logistic/` |
| B | Gives A's router `k` = 10 to 400 labelled LiveCodeBench training questions over ten random label orders, then either re-tunes only its cutoff or retrains it, and scores 211 LiveCodeBench test questions that are never labelled | `run_rq2_fewshot.py` | `results/rq2/logistic/b_fewshot/` |
| C | Mixes LiveCodeBench questions into the source test questions at seven shares (0 to 100%), in 1,000 batches of 200 per share, and tracks four signals that need no answers against alarm bounds set on source validation batches | `run_rq2_shift.py` | `results/rq2/logistic/c_shift/` |
| C2 | Sends questions whose unseen-word rate is above the 95th percentile of source validation questions to GPT-5; everything else follows A's router | `run_rq2_shift.py` (same run) | `results/rq2/logistic/c_shift/` |

A's router on LiveCodeBench at the 3-point target is the primary RQ2 result; everything else
is secondary. B, C and C2 reuse A's frozen router (its saved predictions
`results/rq2/logistic/predictions_rq2_transfer__*.csv` and its cutoffs) and only read A's
files.

## Commands

Settings (the source-pool development run, which chose C = 0.3 with the prompt statistics):

    python scripts/05_dev_compare.py logistic --source-pool    # results/rq2_dev_selection/logistic/

A and A2, then the post-hoc check of why coding goes to Flash (reads prompts only):

    python rq2/run_rq2_transfer.py logistic --plan             # question counts; reads no outcomes
    python rq2/run_rq2_transfer.py logistic --dry-run          # rehearsal on development questions
    python rq2/run_rq2_transfer.py logistic --unlock-final     # the run
    python rq2/report_rq2.py logistic                          # tables and figures
    python rq2/posthoc_prompt_statistics.py logistic

B (the overlap audit reads prompts only and writes the frozen question lists):

    python rq2/audit_rq2_b_overlap.py
    python rq2/run_rq2_fewshot.py logistic --plan
    python rq2/run_rq2_fewshot.py logistic --dry-run
    python rq2/run_rq2_fewshot.py logistic --unlock-final
    python rq2/report_rq2_b.py logistic

C and C2:

    python rq2/run_rq2_shift.py logistic --plan
    python rq2/run_rq2_shift.py logistic --dry-run
    python rq2/run_rq2_shift.py logistic --unlock-final
    python rq2/report_rq2_c.py logistic

B, C and C2 read A's output files, so A runs first. The rehearsals (`--dry-run`) use
development questions only, with stand-ins for the held-out sets, and write to
`results/rq2_dryrun/`. Each `--unlock-final` run was made once; it refuses to run while its
result file exists (B and C also refuse if this machine's access log already holds one of
their sealed reads). The main README explains how to reproduce the runs in a fresh clone.

## What each run records

- **A and A2:** the settings, the cutoffs chosen on source validation questions, every
  scored question's predicted gain and decision, and the protocol hash, commit and sealed
  reads of the run (`final_results_rq2.json`).
- **B:** the frozen question lists from the overlap audit, the label order of every seed, and
  two cross-checks: `k` = 0 reproduces A's published result, and a refit on source questions
  alone reproduces A's saved gains.
- **C and C2:** everything that needs no answer is written first (`label_free_rq2_c.json`, the
  per-question scores `scores_rq2_c__*.csv` and every batch's signals and alarms
  `batches_rq2_c.csv`); the outcomes are read only afterwards (`final_results_rq2_c.json`).
