# LLM Routing: Balancing Cost and Answer Accuracy

Course project for STA 221 (Fall 2026).

A router reads a question and decides whether to send it to GPT-5 (stronger, more
expensive) or to Gemini 2.5 Flash (cheaper). It predicts how much more likely GPT-5 is to
answer correctly than Flash, and sends the question to GPT-5 only when that predicted
advantage is above a cutoff. The cutoff is tuned on validation questions to cut cost as
far as possible while losing no more than a set amount of accuracy (the *target*, in
percentage points). Everything is evaluated offline on the recorded answers of the public
LLMRouterBench release: nothing here calls an LLM, and no API key is needed.

## Questions and answers

**RQ1. How much can a router save compared with always using GPT-5, and what does that do
to accuracy?** Some, at a small accuracy cost. Three routers were compared on development
questions, and logistic regression was chosen as the primary model from those development
results; the test results played no part in that choice. On the locked test split (2,060
questions from seven benchmarks):

| Logistic regression, tuned for | Bill saved (95% CI) | Accuracy lost, points (95% CI) | Sent to Flash |
|---|---:|---:|---:|
| 1 point (declared in advance) | 5.7% (4.7 to 6.9) | 1.17 (0.49 to 1.84) | 19.1% |
| 3 points (added after the first test) | 16.1% (13.9 to 18.5) | 3.20 (2.15 to 4.26) | 40.5% |
| Always Flash, for comparison | 75.8% | 15.97 | 100% |

Gradient boosting saved 3.2% and the fine-tuned text encoder (ModernBERT-base) 4.9% at the
1-point target. Details: `docs/RQ1_RESULTS.md`.

**RQ2. Does that trade-off hold on kinds of questions the router never saw?** No. A router
trained only on knowledge questions (SimpleQA, GPQA, MMLU-Pro without math and computer
science) keeps its trade-off on new questions of those kinds, but not on coding, math or
very hard questions (HLE). It was tested in five experiments, all with the logistic
regression router. Details: `docs/RQ2_RESULTS.md`.

1. **New kinds of task (the primary result, declared in advance).** On LiveCodeBench at the
   3-point target the router sent all 1,055 coding questions to Flash and lost 26.45 points
   (23.72 to 29.22). On its own source-pool test questions it saved 28.9% for 2.42 points.
2. **New topics.** Trained without MMLU-Pro law, history and philosophy, a router lost 7.03
   points on those subjects: far less than on new kinds of task.
3. **A few labelled coding questions (10 to 400).** Re-tuning only the cutoff saves 12 to 17%
   but loses 3.7 to 5.1 points; retraining makes the router send coding to GPT-5 (1.4% saved
   or less). No number of labels up to 400 meets the pre-declared success rule.
4. **Warning signs without answers.** The loss passes 3 points once 2.5% of traffic is
   coding, but the best of four label-free signals flag most batches only from 10% coding,
   and three of them nearly all from 25%. Meanwhile the bill falls, so cost alone would read
   the shift as good news.
5. **A fall-back rule for unfamiliar questions.** Sending questions with many unseen words to
   GPT-5 flags only 0.9% of coding questions and does not help.

## Reproducing the study

Everything except the text encoder runs on a laptop CPU in minutes. The encoder needs a GPU
(it was run on a Google Colab Tesla T4 with `notebooks/encoder.ipynb`).

### 1. Set up

```bash
git clone https://github.com/rahulkanagaraj786/llm-routing-study.git
cd llm-routing-study
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Build the data (once per machine)

Follow `data/README.md`: download the LLMRouterBench archive at the pinned revision (about
1.3 GB, checksum given), extract the GPT-5 and Gemini 2.5 Flash files, and run
`python scripts/01_build_paired.py`. It writes `data/processed/paired_v2.jsonl.gz` and stops
with an error if the table differs from the one the study used. The split manifest in
`manifests/` is frozen: do not rerun `scripts/02_make_splits.py`; the loaders refuse to work
if the manifest or the data file changes.

### 3. Check the code

```bash
python tests/test_policy.py && python tests/test_guards.py && python tests/test_models.py
```

### 4. Data audit and exploratory analysis

```bash
python scripts/00_audit.py         # results/audit/data_audit.json      (docs/DATA_AUDIT.md)
python scripts/03_token_audit.py   # results/audit/token_lengths.json   (downloads the ModernBERT tokenizer)
python scripts/10_eda.py           # results/eda/                       (docs/EDA.md)
python scripts/12_report_figures.py  # results/report_figures/        (figures in the final report)
```

### 5. RQ1: development comparison and model choice

```bash
python scripts/05_dev_compare.py logistic    # five rotations on the train + validation questions
python scripts/05_dev_compare.py gbm
python scripts/05_dev_compare.py encoder     # GPU; see notebooks/encoder.ipynb
python scripts/06_select_algorithm.py        # applies the selection rule -> results/dev_selection/selection.json
python scripts/08_plot_dev.py                # results/dev_selection/dev_tradeoff.png
python scripts/11_dev_diagnostics.py         # results/dev_selection/diagnostics.json
```

Results: `results/dev_selection/<model>/`, write-up in `docs/DEV_RESULTS.md`.

### 6. RQ1: final evaluation on the locked test split

```bash
python scripts/07_final_eval.py logistic --plan           # question counts; reads no outcomes
python scripts/07_final_eval.py logistic --dry-run        # rehearsal on development questions
python scripts/07_final_eval.py logistic --unlock-final   # the evaluation
python scripts/09_report_final.py logistic                # tables and figures
```

Repeat for `gbm` and `encoder`. Results: `results/final/<model>/`, write-up in
`docs/RQ1_RESULTS.md`.

### 7. RQ2: transfer to unseen kinds of questions

```bash
python scripts/05_dev_compare.py logistic --source-pool   # settings, from the source pool only

# Experiments 1 and 2: new kinds of task and new topics (one run)
python rq2/run_rq2_transfer.py logistic --unlock-final
python rq2/report_rq2.py logistic
python rq2/posthoc_prompt_statistics.py logistic          # why coding goes to Flash (prompts only)

# Experiment 3: a few labelled coding questions
python rq2/audit_rq2_b_overlap.py                         # frozen question lists (prompts only)
python rq2/run_rq2_fewshot.py logistic --unlock-final
python rq2/report_rq2_b.py logistic

# Experiments 4 and 5: warning signs and the fall-back rule (one run)
python rq2/run_rq2_shift.py logistic --unlock-final
python rq2/report_rq2_c.py logistic
```

Every RQ2 runner also has `--plan` and `--dry-run`. Experiments 3 to 5 reuse the router from
experiment 1 (its saved predictions and cutoffs), so that run comes first. `rq2/README.md`
describes the five experiments; results are in `results/rq2/logistic/`, write-up in
`docs/RQ2_RESULTS.md`.

### Rerunning the one-time evaluations

The committed result files are the record of the original runs, and each final run refuses
to start while its result file exists (the guard made sure the locked questions were scored
only once). To reproduce one in your clone, move its result file aside first, run it, and
compare:

| Run | Result file to move aside |
|---|---|
| RQ1 final evaluation | `results/final/<model>/final_results_rq1.json` |
| RQ2 experiments 1 and 2 | `results/rq2/logistic/final_results_rq2.json` |
| RQ2 experiment 3 | `results/rq2/logistic/b_fewshot/final_results_rq2_b.json` |
| RQ2 experiments 4 and 5 | `results/rq2/logistic/c_shift/final_results_rq2_c.json` |

The runs for experiments 3 to 5 also refuse to start if this machine's access log
(`logs/data_access.log`, not part of the repository) already holds one of their sealed reads;
a fresh clone starts without one.
The development comparison resumes from the rotation files it finds, so move
`results/dev_selection/<model>/` aside to recompute it.

The study is deterministic apart from the encoder: logistic regression has no randomness,
gradient boosting and every bootstrap and random draw use fixed seeds, so the numbers should
come out the same. Logistic regression's RQ1 test was repeated from a clean state and came
out byte-identical (protocol log entry 11). The encoder was trained with one seed on a GPU
and will be close but not bit-identical. Each final result file records the code commit,
the hash of `docs/PROTOCOL.md` and the package versions it was produced with.

Some folders are records of earlier runs, made with earlier code: `results/dev_selection_v1_unfiltered/`,
`results/dev_selection_v2_with_boundary_duplicate/`, `results/dev_selection_archive_forest/`,
`results/_gbm_runtime_pilot/`, and the selection files in `results/rq2_dev_selection/`
(`selection.json`, the figure and the diagnostics), which come from the first, source-pool
selection run. Earlier versions of the development write-up are in `docs/archive/`.

## How the evaluation was kept honest

- **Prompt-only inputs.** Routers see the question text and nothing else. Correctness and
  costs are kept in a separate object that is never passed to a model.
- **Sealed questions.** The locked test split and the held-out benchmarks can only be read
  with `unlock_final=True`, which only the final-evaluation scripts pass. Every data access
  is logged, and each final run copies its sealed reads into its result file.
- **Decisions before results.** Settings and the primary model came from development
  questions only. Every RQ2 experiment was written into `docs/PROTOCOL.md` and committed
  before it read a sealed question. Each final evaluation was run once with settings fixed
  beforehand; the only repeats were of logistic regression's RQ1 test, with identical
  settings, to confirm it reproduces and to add the 3- and 5-point targets (log entries 11
  and 12). Changes made after a result was known are recorded in the protocol's deviation
  log, with the reason.
- **Fixed comparisons.** Every router is compared with always-GPT-5 and always-Flash on the
  same questions. Intervals come from a bootstrap over groups of near-duplicate questions.

## Repository layout

```
src/router/          shared library: data loading, guarded splits, routing policy and metrics,
                     the three models (models.py, gbm.py, encoder.py), registry, final-run step
scripts/             numbered in run order: 00 audit, 01 build data, 02 splits (frozen),
                     03 token audit, 05 development comparison, 06 model choice,
                     07 RQ1 final evaluation, 08 development figure, 09 RQ1 report, 10 EDA,
                     11 development diagnostics, 12 report figures
rq2/                 RQ2 runners, reports and checks (see rq2/README.md)
notebooks/           encoder.ipynb: the encoder's runs on a Colab GPU
tests/               checks for the evaluation code and the data guards
manifests/           the frozen split manifest and its hashes
data/                how to build the data (the data itself is not stored here)
results/             every result file, table and figure
docs/                protocol and log, data audit, EDA, results write-ups
```

## Documents

| File | Contents |
|---|---|
| `docs/PROTOCOL.md` | The evaluation design and the dated log of every decision and change |
| `docs/DATA_AUDIT.md` | What the data is, and its known problems |
| `docs/EDA.md` | Exploratory analysis of the two models' recorded answers |
| `docs/DEV_RESULTS.md` | Development results of the three models, and the choice of logistic regression |
| `docs/RQ1_RESULTS.md` | RQ1: the three models on the locked test split |
| `docs/RQ2_RESULTS.md` | RQ2: all five experiments, with analysis and limits |
