# Evaluation protocol (frozen before any new model fit)

Project: LLM Routing: Balancing Cost and Answer Accuracy (STA 221, Fall 2026).
Written 2026-11-15, after the data audit and before fitting any new model. Every file
under `results/dev_selection/` records the SHA-256 of this document as it stood when the
result was produced (`protocol_sha256`), and `logs/protocol_freeze.log` records the hash
and time at which it was frozen.

Later changes go in the deviation log at the end, with a reason.

> **Status (2026-11-28): the study is complete.** Every router and RQ2 workstream was run
> once (section 10 and the deviation log). Results: `docs/RQ1_RESULTS.md` and
> `docs/RQ2_RESULTS.md`. The dated decisions below are kept as they were recorded; statuses
> such as "on hold" were resolved later in the log.

## 1. Team decisions recorded on 2026-11-15

| Decision | Choice |
|---|---|
| Honest test design | Lock a one-time ~20% test split now; never used for selection or tuning |
| Algorithm selection rule | Primary allowance 1 pp; savings measured on development folds not used to choose the cutoff |
| RQ2 holdouts | Code (LiveCodeBench), math (AIME + LiveMathBench), HLE |
| ModernBERT compute | Try this Mac (Apple MPS) first; remote GPU if a fit is too slow |

### Team decisions recorded on 2026-11-16 (before any sealed data was read)

| Item | Decision |
|---|---|
| HLE zero-cost rows | Main result keeps the pilot rule (1,631 HLE questions). The repaired sample (2,130) is a required sensitivity check; only the cost is copied, the grade stays the main file's |
| Transfer wording | "Transfer to held-out coding and math benchmarks". No claim that training contains no related material |
| Transfer priority | LiveCodeBench is the primary transfer result; math is secondary (175 questions) |
| Parsimony guard | Kept, with a minimum improvement defined (section 6) |
| ARC-AGI / SWE-bench | Not a required check and not called fresh data. ARC-AGI v1 is an optional check after freezing; SWE-bench is not evaluated |
| Source pool (later the same day) | SimpleQA, GPQA and MMLU-Pro without its math and computer-science questions. Used for algorithm selection, training, validation and cutoff tuning of the transfer router |
| Algorithm selection | Rerun from scratch on the source pool: all three candidates refitted, cutoffs retuned, qualification rechecked. The first run is kept as a record |
| Transfer design | One frozen router, trained on the source pool only, evaluated separately on LiveCodeBench, AIME + LiveMathBench, and HLE |
| Additional analyses | On hold until the primary findings are presented |
| ModernBERT (later the same day) | Not refitted on this Mac. Deferred to a GPU run |
| Final selection and evaluation (later the same day) | On hold. The team will wait for the ModernBERT GPU run, then apply the selection rule to all three candidates. The final evaluation is not to be run until the team says so; the design is still under discussion |

### Team decisions recorded on 2026-11-16, review round

| Item | Decision |
|---|---|
| Duplicates at the RQ2 boundary | A source-pool question whose near-duplicate group contains a question from a held-out benchmark is removed from the source pool, and the affected fits are rerun |
| Selection rule | Unchanged: 1 pp cutoff target, 1.5 pp eligibility cap on out-of-fold loss. No safety margin is added to the primary analysis; the 0 pp setting shows a more conservative policy |
| ModernBERT | One comparable run on the source pool, same folds, on a GPU: 1,024 tokens, learning rates 2e-5 and 5e-5, one seed. If GPU time falls through, the comparison is reported as CPU-only and the first ModernBERT run is cited as pilot evidence |
| RQ1 and RQ2 | Kept separate. RQ1 has its own fit on all seven benchmarks. RQ2 uses one source-only router, scored on the locked source test as a reference and on each held-out benchmark |
| Within-benchmark shuffle | Added as a diagnostic (section 9) |
| Workload mix | Added as a sensitivity check on the frozen RQ1 predictions (section 9) |
| Cost-aware routing | Future work |
| GPT-5 label | "LLMRouterBench gpt-5; reasoning effort was not recorded for the study benchmarks." |
| Status wording | "No router from the revised protocol has been evaluated on the locked splits." This acknowledges that the pilot and the corpus audit did touch those questions |

### Team decisions recorded on 2026-11-16, roles

| Item | Decision |
|---|---|
| Model pair | GPT-5 and Gemini 2.5 Flash, unchanged |
| Candidate models | Regularized logistic regression, gradient boosting, and a fine-tuned text encoder (ModernBERT or similar). Random forest is no longer a candidate; its development runs are kept as a record |
| Owners | One owner per model. Each owner writes their own model code against the shared contract (`src/router/base.py`) and runs it through the shared scripts (a team guide, removed on 2026-11-20 once all three models were done; log entry 21) |
| Shared pipeline | Data, splits, cutoff tuning, evaluation and reporting are common to all models and are not changed per model |
| Testing | Every candidate is evaluated on the locked splits, once, with the settings fixed by its own development run |

## 2. Data

Source: `NPULH/LLMRouterBench` at revision `0e5af1b8…`, `bench-release.tar.gz`
(sha256 `b79f8cde…c8f1`, matches the handoff provenance). The paired table is rebuilt from
the raw files by `scripts/01_build_paired.py` into `data/processed/paired_v2.jsonl.gz`.
For the seven corpus benchmarks it reproduces the handoff package's scores, costs and
eligibility for all 10,918 rows.

Model pair: raw `model_name` values `gpt-5` (strong) and `gemini-2.5-flash` (cheap). The
release keeps `gpt-5-chat` in separate directories; none of it is used.

Target: `Y = GPT-5 correct − Flash correct` ∈ {−1, 0, +1}.

Eligibility (same as the pilot): same prompt for both models (whitespace-insensitive),
both scores in {0, 1}, both responses non-empty, both recorded costs > 0.

| Benchmark | Role | Eligible | Train | Val | Locked test |
|---|---|---:|---:|---:|---:|
| SimpleQA | selection pool | 4,315 | 2,585 | 874 | 856 |
| MMLU-Pro | selection pool | 2,993 | 1,797 | 597 | 599 |
| GPQA | selection pool | 198 | 119 | 39 | 40 |
| HLE | reserved holdout | 1,631 | 976 | 336 | 319 |
| LiveCodeBench | reserved holdout (code) | 1,055 | 633 | 211 | 211 |
| AIME | reserved holdout (math) | 58 | 36 | 11 | 11 |
| LiveMathBench | reserved holdout (math) | 117 | 70 | 23 | 24 |
| **Corpus total** | | **10,367** | **6,216** | **2,091** | **2,060** |
| ARC-AGI v1 | unused, sealed; optional check | 396 | | | |
| SWE-bench Verified | unused, sealed; not evaluated | 491 | | | |

Source pool (after removing MMLU-Pro math and computer science, 459 eligible rows):

| Benchmark | Train | Val | Locked test | Removed (train / val / test) |
|---|---:|---:|---:|---|
| SimpleQA | 2,585 | 874 | 856 | none |
| MMLU-Pro, filtered | 1,506 | 517 | 510 | 290 / 80 / 89, plus 1 boundary duplicate (train) |
| GPQA | 119 | 39 | 40 | none |
| **Source pool** | **4,210** | **1,430** | **1,406** | |

Boundary duplicate: one MMLU-Pro chemistry question (train split) is the same question as
an HLE item. It is removed from the source pool because HLE is a held-out target. A check
of every LiveCodeBench, AIME, LiveMathBench and HLE question against the source pool
found no other near-duplicate (the next closest pair has cosine 0.63 and is two different
questions).

ARC-AGI and SWE-bench are paired runs from the same archive that the pilot did not use.
They are not newly collected data. (The manifest and code label them `fresh` /
`fresh_sealed`; that is an internal name kept so that the frozen hashes do not change.)

Predictor inputs: the prompt text only. Scores, costs, token counts, responses, ground
truth and benchmark identity are never predictor inputs. The code enforces this by keeping
outcomes in a separate object that featurizers and `predict_gain` never receive.

## 3. Splits

`scripts/02_make_splits.py` writes `manifests/split_manifest_v1.csv`
(sha256 `0f058161…a69c`); loaders refuse to run if the manifest or data hash changes.

- Near-duplicate groups: questions whose normalized question text has character 4-gram
  TF-IDF cosine ≥ 0.85 are grouped (160 groups, 381 rows, largest 5). A group never
  straddles splits. Grouping uses prompt text only.
- Assignment: within each benchmark, groups are ordered by SHA-256 of a fixed salt and the
  group id; the first 20% are test, the next 20% validation, the rest train. No random
  number generator is involved, and assignment is computed over all rows, so later
  eligibility decisions cannot move a question between splits.
- Five cross-validation folds are assigned the same way to train+val groups.

Sealed data: the locked test split, the three reserved holdout benchmarks, and the two
unused benchmarks (ARC-AGI, SWE-bench). `router.splits.load_rows` raises an error for
these unless called with `unlock_final=True`; every data access is appended to
`logs/data_access.log`.

## 4. Prior exposure (to be stated in the report)

- The handoff pilot fit untuned logistic regression and random forest on three random
  75/25 splits of the whole 10,367-question corpus and reported aggregate validation
  metrics. That pilot was rerun once on this machine before the test split existed.
- So every corpus question, including the locked test split and the holdout benchmarks,
  has contributed to aggregate pilot numbers. No per-question pilot output was inspected,
  and no hyperparameter was tuned on it.
- This audit computed per-benchmark accuracy and cost of the two models (baseline facts,
  not router results) on all rows, including ARC-AGI and SWE-bench.
- The locked test is therefore "held out from all new fitting, selection and tuning", not
  "never seen". ARC-AGI and SWE-bench were never in the pilot corpus.

## 5. Candidates and declared search budget

All three estimate the expected advantage `gain(x) ≈ E[Y | prompt]`.

| Candidate | Features | Head | Grid |
|---|---|---|---|
| Logistic regression | word 1–2 gram TF-IDF (min_df 3, top 12,000 terms, sublinear tf), optional 10 simple statistics | 3-class multinomial, gain = P(+1) − P(−1) | C ∈ {0.1, 0.3, 1, 3, 10} × statistics {off, on} = 10 |
| Random forest | same TF-IDF, optional statistics | squared-error regression on Y (as in the pilot) | pilot setting, plus 300 trees × leaf {5, 20} × max_features {0.1, 0.3} with statistics = 5 |
| ModernBERT-base | tokens (pinned revision `8949b909…`) | 3-class head, cross-entropy, gain = P(class 2) − P(class 0) | learning rate {2e-5, 5e-5}; ≤ 3 epochs with early stopping |

Notes:
- The comparison is between full pipelines (features + model), not classifiers alone.
- TF-IDF vocabulary ties are broken by term, not by an unstable sort. The pilot's
  `max_features` cut filled 388–497 of 12,000 slots arbitrarily, which is the most likely
  reason its numbers do not reproduce exactly across machines.
- ModernBERT local settings (measured to fit this 16 GB Mac under a 0.5 MPS memory
  watermark): prompts truncated to 512 tokens, ≤ 8 prompts and ≤ 2,048 padded tokens per
  batch, AdamW, weight decay 0.01, 10% warm-up, linear decay, fp32, seed 221. In the
  selection pool 512 tokens truncates 0% of SimpleQA, 3.3% of MMLU-Pro, 3.5% of GPQA.
- Seeds: 221 for the forest and ModernBERT. One seed each; seed variance is not estimated.

Candidates from 2026-11-16 (this replaces the table above):

| Candidate (`name`) | Search grid | Status |
|---|---|---|
| Regularized logistic regression (`logistic`) | C ∈ {0.1, 0.3, 1, 3, 10} × statistics {off, on} = 10 | development run and RQ1 test done (log entry 10) |
| Gradient boosting (`gbm`) | max_depth ∈ {3, 5} × learning_rate ∈ {0.05, 0.1} × statistics {off, on} = 8; fixed n_estimators=200, min_samples_leaf=20, subsample=0.8, max_features="sqrt", seed 221 | development run and RQ1 test done (log entry 18) |
| Fine-tuned text encoder (`encoder`) | learning rate ∈ {2e-5, 5e-5} = 2, chosen in rotation 0 and reused (see below) | development run and RQ1 test done (log entries 16 and 17) |

Each grid was written into this table before the model's first full development run and
was not changed afterwards.

Settings of the text encoder as used in its development run and RQ1 test
(`src/router/encoder.py`, `ENCODER_GRID` and constructor defaults). This paragraph replaces
an earlier version written before those runs; see log entry 16 for what changed and when.
`answerdotai/ModernBERT-base` at revision `8949b909ec900327062f0ebf497f51aef5e6f0c8`, encoder
and three-class head fine-tuned together with cross-entropy, gain = P(+1) − P(−1). Prompts
truncated to 1,024 tokens. Batches of 16 prompts grouped by length (shuffled, cut into
chunks of 50 batches, sorted by length within a chunk, batch order shuffled), each computed
in micro-batches of at most 4,096 padded tokens with gradients accumulated, so the update is
that of the full batch (a micro-batch that still runs out of GPU memory is split in half and
retried). AdamW, weight decay 0.01 (none on biases and norms), 10% linear warm-up then linear
decay, gradient clipping at 1.0. Up to 3 epochs; the calibration fold is scored four times
per epoch, the best snapshot is kept, and training stops after three checks in a row without
improvement. Mixed precision on CUDA (bf16 where native, fp16 with loss scaling otherwise),
fp32 elsewhere. Seed 221, one seed. Both runs used a Google Colab Tesla T4 in fp16. GPU
kernels are not bit-for-bit deterministic, so a rerun can differ slightly in the last digits.

## 6. Development comparison and algorithm selection

> **Changed on 2026-11-16 (amendment 9).** RQ1 now has its own development run on the
> train+validation questions of **all seven benchmarks** (8,307 questions), so that each
> model's settings and the choice of final model reflect the mix RQ1 is about. The
> procedure below (five rotations, the selection rule) is unchanged; only the questions
> it runs on differ. The earlier source-pool development run described in the "Data" and
> "History" paragraphs is kept as RQ2's development run (`results/rq2_dev_selection/`).
> Test questions are never used in either.

> **Wording note added 2026-11-20.** Gradient boosting replaced random forest as the middle
> candidate on 2026-11-16 (section 5), so the parsimony order below reads: logistic
> regression, gradient boosting, ModernBERT. For RQ1 the pooled out-of-fold questions are
> the 8,307 development questions, not the 5,640 of the source-pool run. The rule itself is
> unchanged; this note only brings the wording in line with what was applied (log entry 19).

Data: the train+val rows of the source pool, 5,640 questions (SimpleQA 3,459, filtered
MMLU-Pro 2,023, GPQA 158), in the 5 folds already recorded in the manifest. The 370
MMLU-Pro math and computer-science development rows and the one boundary duplicate are
removed before any preprocessing or model is fitted.

History: the selection was first run on 2026-11-15 with those 370 rows included (6,011
questions) and chose logistic regression. That run is kept in
`results/dev_selection_v1_unfiltered/` and `docs/archive/`. By team decision it is
superseded by a full rerun on the source pool with the same grids, rule and settings.
The rerun happens after the first run's results were seen; the reason for it is the
design of the transfer study, not those results.

For rotation k = 0..4: evaluation fold k, calibration fold (k+1) mod 5, fit on the other
three folds.

1. Fit every grid configuration on the fit folds.
2. Choose the configuration with the lowest calibration-fold squared error between gain
   and Y ("advantage MSE", a proper score for E[Y | x]). Cost is not used here.
3. With that configuration, choose cutoffs for 0, 1 and 2 pp (and 3 and 5 pp, log entry 12) on the calibration fold
   (minimum recorded cost subject to accuracy ≥ always-GPT-5 accuracy − allowance; ties
   → higher accuracy → higher cutoff). Cutoffs are midpoints between adjacent gains.
4. Apply the frozen cutoffs to the evaluation fold.

ModernBERT compute bound: both learning rates are fit in rotation 0 only; the one with
the lower calibration MSE is reused in rotations 1–4 (6 fine-tunes instead of 10). This
lets one binary choice depend on fold 1, which is the evaluation fold of rotation 1;
disclosed as a small leak. Early stopping uses the calibration fold.

Pooling the five evaluation folds gives, per candidate, out-of-fold gross savings `S` and
accuracy loss `L` at each allowance, over 5,640 questions that the deciding policy never
used for fitting, configuration choice, or cutoff choice.

Selection rule (1 pp allowance):
1. A candidate qualifies if `L ≤ 1.5 pp` (allowance plus a 0.5 pp tolerance for
   out-of-sample noise). If none qualifies, report that, and take the smallest `L`.
2. Among qualified candidates the winner is the highest `S`.
3. Parsimony guard (kept by team decision on 2026-11-16). Order the routers from
   simplest to most complex: logistic regression, random forest, ModernBERT. Among
   qualified routers the simpler one is kept unless the more complex router's
   out-of-fold savings are higher by at least 1.0 percentage point and the 90%
   paired-bootstrap interval for that difference excludes zero. The comparison uses
   development questions that were not used to fit the router or tune its cutoff; the
   test split plays no part. "Simpler" and "more complex" describe the routing
   algorithm, not GPT-5 versus Flash. The strict "highest S" winner is reported alongside.

   The comparison was run on 2026-11-15 with the interval condition only. The 1.0-point
   minimum was written down the next day, after the results were known. It could not
   have changed the outcome: both more complex routers saved less than logistic
   regression. It applies to any later rerun of the selection.

Pending candidates. A model that has no development results yet is passed to
`scripts/06_select_algorithm.py` with `--defer`; the result is then provisional. The
selection becomes final when every candidate in `src/router/registry.py` has development
results, or the team records with `--drop` that one will not be run. The first ModernBERT
run on the unfiltered pool (archived) is pilot evidence only.

The selected family's configuration for all later fits is the one with the lowest mean
calibration MSE across rotations (for ModernBERT, the rotation-0 choice). Nothing is
retuned afterwards.

## 7. Main study, RQ1 (run once per model: log entries 10, 17 and 18)

Fit the selected algorithm and frozen configuration on the train split of all seven
benchmarks (6,216), choose cutoffs for 0, 1, 2, 3, 5 pp on the validation split (2,091), freeze,
then evaluate once on the locked test split (2,060) with `scripts/07_final_eval.py
<model> --unlock-final`. Baselines: always GPT-5 and always Flash on the same questions.

Every candidate is evaluated this way, once, using the settings chosen in
its own development run. A model's development results must be committed before its
final evaluation, and nothing about the model may change afterwards. The selection rule
of section 6 names the primary model from development results only; test results play no
part in that choice. The report leads with the primary model and shows the others
alongside.

HLE cost sensitivity (required): the same fitted router and the same frozen cutoffs are
scored a second time on the locked test split with the 499 repaired HLE rows admitted
(those that fall in the test split). Nothing is refitted or re-tuned for it.

Also reported for RQ1, from the same frozen decisions: the within-benchmark shuffle
diagnostic and the workload-mix sensitivity check (both defined in section 9).

## 8. Transfer to held-out benchmarks, RQ2 (A and A2 run 2026-11-26; B, C and C2 run 2026-11-28: log entries 23–29)

> **Settled for workstreams A and A2 on 2026-11-26 (log entry 23).** This replaces the
> on-hold note of 2026-11-16. It was written and committed before any RQ2 router was
> scored on a sealed row. RQ2 evaluates logistic regression only. Workstreams B (a small
> labelled sample of the new kind of question), C (shifting workloads, and warning signs
> that need no labels) and C2 (a fall-back rule) were added to this section before they ran
> (log entries 25, 26 and 28). They reuse A's frozen router and do not change it.

> **Workstream B designed on 2026-11-27 (log entry 25) and amended on review on 2026-11-28
> (log entry 26), both before any B sealed read; run once on 2026-11-28 (log entry 27).**
> B's own outputs go under `results/rq2/logistic/b_fewshot/`; A's files are only read.

> **Workstreams C and C2 designed on 2026-11-28 (log entry 28), before any C sealed read;
> run once on 2026-11-28 (log entry 29).** Their outputs go under
> `results/rq2/logistic/c_shift/`; A's files are only read.

Claim being tested: transfer to held-out coding and math benchmarks, and to HLE. The claim
is about benchmarks the router never saw, not about training data free of related
material.

### What was known before RQ2

- The four target benchmarks are not new to the team. RQ1's development run (amendment 9)
  used their train and validation questions, RQ1's tests scored their test questions, and
  `docs/DEV_RESULTS.md` and `docs/RQ1_RESULTS.md` report results for each of them. The
  earlier note that they "stay out of model development" stopped being true with
  amendment 9.
- No RQ2 router has been scored on them. The RQ2 router never trains on them, and none of
  its settings, training questions or cutoffs is chosen with their outcomes.
- The algorithm is logistic regression. RQ1's selection (log entry 19, on development
  questions of all seven benchmarks, so including the targets' train and validation
  questions) and the source-pool selection of 2026-11-16
  (`results/rq2_dev_selection/selection.json`, the other two models deferred) both chose
  it. Its settings, C = 0.3 with the simple prompt statistics, come from the source-pool
  development run only (`results/rq2_dev_selection/logistic/summary.json`).
- The 3-point primary target level was chosen after RQ1's test results were known, because
  the 1-point level saved little there (5.7% on the RQ1 test). No RQ2 output existed then.
- The EDA (`docs/EDA.md`, section 5) showed GPT-5's average advantage by MMLU-Pro subject on
  the train split; philosophy was among the highest, law and history in the middle. A2's
  subjects are chosen by topic, not from those numbers.

### Workstream A: one transfer router

Router: logistic regression, C = 0.3 with the statistics, trained on the source pool's
train split (4,210 questions). Cutoffs for 0, 1, 2, 3 and 5 pp are chosen on the source
pool's validation split (1,430) by the rule of section 6, step 3, written to disk, and
frozen before any target is scored. No question from LiveCodeBench, AIME, LiveMathBench or
HLE is used for training, validation, settings or cutoffs. The frozen router is scored
separately on each set below, using every eligible question of each held-out benchmark.

| Role | Target | Questions |
|---|---|---:|
| Reference | Source pool, locked test (same types as training) | 1,406 |
| Primary | Coding: LiveCodeBench | 1,055 |
| Secondary | Math: AIME (58) + LiveMathBench (117) | 175 |
| Secondary | HLE | 1,631 |
| Sensitivity (required) | HLE with repaired costs | 2,130 |

**Primary RQ2 result:** the frozen router on LiveCodeBench at the 3-point target level:
gross savings and accuracy loss with their 95% intervals, and the bootstrap probability that
the loss is within 3 points, next to the same router's result on the source-pool reference
at 3 points. Every other number in RQ2 is secondary. The reference is not a second RQ1; it
shows what changes when the router meets questions of a new kind.

How a result is read (fixed now; applied to every set and target level, with LiveCodeBench
at 3 points as the headline):
- Accuracy: *within the target* if the loss is at most the target level; *clearly
  exceeded* if the whole 95% interval is above it; otherwise *exceeded, not clearly*.
- Savings: *clear savings* if the 95% interval is above zero.
- The trade-off is said to hold on a set only if the loss is within the target and the
  savings are clear. A router that meets the target by sending almost nothing to Flash
  does not count as holding.

Secondary analyses of A, all from the same frozen decisions:
1. Every target level on every set, by benchmark (AIME and LiveMathBench also separately),
   the within-benchmark shuffle (section 9), and LiveCodeBench at list prices (open
   item 1).
2. The router that saw the benchmark. On the target benchmarks' test-split questions
   (LiveCodeBench 211, math 35, HLE 319), the RQ2 router's decisions are compared with the
   RQ1 router's frozen decisions from its RQ1 test
   (`results/final/logistic/predictions_rq1__locked_test.csv`) at each target level, with
   a paired bootstrap over duplicate groups for the differences in savings and loss. The
   RQ1 router was trained on these benchmarks' train questions and tuned on all seven
   benchmarks' validation questions, so the difference is what not seeing the benchmark
   costs. No RQ1 result is recomputed or changed.
3. Ranking versus cutoff (diagnostic). For each set and target level: the share sent to
   Flash on the set against the share on the source validation questions; how well the
   predicted gain orders the set's questions (correlation with Y, and the AUC for picking
   out the questions only GPT-5 gets right); the ceiling (GPT-5 only where only GPT-5 is
   right); and the *hindsight cutoff*, the one the section 6 rule would choose on the set's
   own outcomes, with its savings and loss. The hindsight cutoff uses the outcomes being
   scored, so it is never reported as the router's result. It shows whether a miss comes
   from the cutoff (the order is useful but the cutoff is in the wrong place) or from the
   order itself, and it bounds what re-tuning only the cutoff could gain (workstream B).

### Workstream A2: new topics versus new kinds of task

A2 asks whether the router fails on any unfamiliar topic (near transfer) or only on a new
kind of task (far transfer).

- Held-out subjects: MMLU-Pro law, history and philosophy, its three humanities subjects.
  They are the furthest in topic from the remaining subjects (science, engineering, health,
  business, economics, psychology, "other") and from GPQA, and they keep MMLU-Pro's
  multiple-choice format. SimpleQA includes general-knowledge questions on similar topics,
  so the claim is "MMLU-Pro subjects the router never saw", not "no related material".
- A2 router: the same algorithm and settings, not re-chosen. Those settings were chosen on
  development questions that include these subjects' train and validation questions;
  reusing them keeps A and A2 comparable. It is trained on the source pool's train split
  without the three subjects (3,888 questions), with cutoffs on the validation split without
  them (1,345). Any source-pool question whose near-duplicate group contains a question of
  the three subjects is also removed from A2's training, validation and reference questions
  (none at present).
- Scored on: the reference, the source pool's locked test without the three subjects
  (1,315); near transfer, every eligible question of the three subjects from all splits
  (498: law 288, history 85, philosophy 125); and far transfer, LiveCodeBench, math and HLE
  (the same questions as in A).
- A2's main comparison (secondary to RQ2's primary): at 3 points, the A2 router's loss and
  savings on the held-out subjects and on LiveCodeBench, each next to its reference, with
  independent bootstrap intervals for the differences (subjects minus reference,
  LiveCodeBench minus reference, subjects minus LiveCodeBench). The three subjects are also
  reported separately, as descriptive results (history has 85 questions; one question is
  1.18 pp).
- Seen versus unseen subjects (descriptive): on the 91 locked-test questions of the three
  subjects, A's router (trained with them) against A2's router (trained without them),
  paired bootstrap.
- A's reading rule applies.

### Common to A and A2

- Math is secondary because of its size: one question is 0.57 pp, so two net additional
  errors already exceed a 1 pp loss. It is reported with its interval and read as
  descriptive.
- Target levels are defined on the source pool's validation questions. On a held-out set
  the loss is measured against always-GPT-5 on that set.
- MMLU-Pro subjects are read from the prompt template ("Answer the following law
  question…"). HLE's `category` and `raw_subject` fields are not needed because all of HLE
  is held out.
- HLE cost sensitivity (required): the same frozen router and cutoffs are scored again on
  all 2,130 HLE questions with repaired costs.
- Both routers are fitted and scored in one run of `python rq2/run_rq2_transfer.py logistic
  --unlock-final`, from a committed state, once; the script refuses a second run. Before
  it, `--plan` prints question counts, and `--dry-run` rehearses everything on source-pool
  development questions only: GPQA plays the far target, MMLU-Pro biology and health play
  the held-out subjects, and law, history and philosophy are left out entirely, so no
  sealed question and no question of the three real subjects is scored. The result file
  records the hashes of this document and of the development summary, and copies the
  record of sealed reads. `rq2/report_rq2.py` writes the tables and figures from the saved
  results only.

Optional check after freezing: the RQ1 router may be applied once to ARC-AGI v1
(`--with-arc-agi`), reported as an unused benchmark from the same archive. It is off by
default. SWE-bench Verified is not evaluated.

### Workstream B: simulated few-shot adaptation on coding (designed 2026-11-27, amended 2026-11-28; run once 2026-11-28, log entry 27)

B asks: given that A's frozen router fails on LiveCodeBench, how many labelled LiveCodeBench
**train** questions (`k`) are needed to improve the cost–accuracy trade-off on a held-out
LiveCodeBench **test** set? This is **simulated** few-shot adaptation (splits are
hash-stratified by near-duplicate cluster, not chronological). It is not another zero-shot
transfer test; that is A. Primary RQ2 result remains A's LiveCodeBench result at 3 pp.

Algorithm and settings stay logistic regression, C = 0.3 with the simple prompt
statistics (same as A). Hyperparameters are not re-chosen.

**What was known before B.** B was designed after A's run (log entry 24). A had read every
LiveCodeBench outcome (all three splits), and its published files give A's predicted gain for
all 1,055 LiveCodeBench questions, A's results by set and level, and the cutoff chosen with
hindsight on all LiveCodeBench questions (at most 12.8% saved at 3 points). A's result on the
same 211 test questions that B scores is also published (all sent to Flash; 87.98% saved,
27.49 points lost at 3 points): it is B's `k=0` arm. The post-hoc check (log entry 24) showed
that the prompt-length and code statistics push coding gains below every cutoff.
LiveCodeBench train and validation outcomes were also used in RQ1's development run and its
final training. The amendments of log entry 26 were made with all of this known, and before
any B sealed read.

**Overlap audit (done before this design was locked, label-blind).** Script:
`rq2/audit_rq2_b_overlap.py`. Near-duplicates use the project rule (character 4-gram TF-IDF
cosine ≥ 0.85 on normalized question text; `router.splits.near_duplicate_clusters`). Only
prompt/query text was read; no outcomes or costs. Source side for the audit: selection-pool
train+val without MMLU-Pro math/CS, **including** rows that `boundary_duplicate_qids()`
would drop from A's training (so known holdout near-dups are not hidden). Result: zero
contaminated clusters. Frozen sets (unchanged from the raw LCB splits):

| Set | n | Role |
|---|---:|---|
| Label pool (LCB train) | 633 | Only place `k` labels are drawn from |
| LCB val | 211 | Unused (keeps the labelling budget equal to `k`) |
| Eval (LCB test) | 211 | Never labelled; fixed exam set |

Artifacts: `results/rq2/logistic/b_fewshot/overlap_audit.json`, `label_pool_qids.json`,
`eval_qids.json`. A's saved coding predictions cover all 211 eval qids. A's published
files under `results/rq2/logistic/` are not modified.

**Sampling.** Seeds 0…9. For each seed, shuffle the 633 label-pool qids without looking at
labels; for each `k` take the nested prefix of length `k`.
`k ∈ {0, 10, 25, 50, 100, 200, 400}`. If the success rule is never met, report “not within
the tested range,” not “never.”

**Arms** (same LCB label budget `k`, different spend). Documented separately so cutoffs are
not confused with predictions:

- **`k=0`:** Reuse A's saved predictions and A's **original saved cutoffs**, filtered by qid
  to the B eval set. Do not re-run A inference. Do not re-select cutoffs.
- **Retune-only:** Reuse A's saved predictions without re-running inference, but **select a
  new cutoff** using only the `k` labelled LCB-train questions (and A's saved gains on those
  qids).
- **Retrain:** Fit a **separate** B logistic model on source-pool training data plus the `k`
  labelled LCB-train examples (**no sample reweighting**). Select its cutoff using
  source-pool validation only (source-domain labels, not extra LCB budget).

| Arm | Predictions | Cutoff |
|---|---|---|
| `k=0` | A's saved (qid-filtered) | A's original saved cutoffs |
| Retune-only | A's saved (qid-filtered) | Newly selected on the `k` LCB-train labels |
| Retrain | New B model | Selected on source-pool validation |

Cutoff selection (retune-only and retrain) uses `policy.select_cutoff` for each allowance in
{0, 1, 2, 3, 5} pp: minimize recorded cost subject to accuracy loss ≤ allowance on the
permitted cutoff data; ties as implemented (higher accuracy, then higher cutoff);
always-GPT-5 is always feasible. Primary headline level: **3 pp**. None of these arms edit
A's artifacts; retune cutoffs and retrain fits are written only under
`results/rq2/logistic/b_fewshot/`.

**Metrics on the fixed B eval set.** Accuracy loss (pp) = always-GPT-5 accuracy − router
accuracy. Gross savings % = 100 × (1 − router cost / always-GPT-5 cost). Share sent to Flash
is reported separately. Learning curves: mean over the 10 seeds with seed-based t-intervals
(label-sample variability only; conditional on the fixed eval set). For `k=0` there is no
seed variability (A's artifact is deterministic).

**Success rule (pre-declared; savings condition added 2026-11-28, log entry 26).** For each
tested `k` > 0, two one-sided t bounds across the ten seeds, each at α = 0.05/7 (the
Bonferroni share set for the seven grid points; six values of `k` > 0 are tested, so this is
slightly conservative): an upper bound on mean retrain test loss and a lower bound on mean
retrain test savings. The smallest `k` whose loss bound is ≤ 3 pp **and** whose savings bound
is above 0 is reported; if none, “not within tested range.” The savings condition follows the
reading rule of this section: a router that sends every coding question to GPT-5 loses
nothing but saves nothing, and does not count as a success. Always also plot loss and
savings versus `k` for both arms.

**Reading (added 2026-11-28).** For each arm, `k` and target level, each seed's router is also
read with the reading rule of this section, using its own bootstrap over eval duplicate
groups; the tables report how many of the ten seeds hold (loss within the target and clear
savings). `k=0` is read the same way.

**Cross-checks (added 2026-11-28; recorded, never gating).** (a) `k=0` must reproduce A's
published result on the same 211 test questions (`analyses.transfer_router_vs_rq1_router` in
A's result file) at every level. (b) A refit on source training questions alone must
reproduce A's saved gains on the label pool and the eval set (to 1e-9), which shows the
retrain arm starts from A's router. Both are written to the result file with their
differences; a mismatch is reported, not hidden, and does not stop the run.

**Test-cluster bootstrap (headline `k=0` and the success-selected `k`, if any).** Resample
eval near-duplicate clusters with replacement; apply the same resample to all ten
seed-specific routers and always-GPT-5; average the ten seed losses each replicate. This
is uncertainty for the reported ten-seed mean, kept separate from seed intervals. The table
shows the point estimate (A's observed loss at `k=0`, the ten-seed mean at the selected `k`)
with the bootstrap interval.

**Running B.** Design must be in this section before any unlock (this paragraph). Scripts
(added with this design; only the label-blind audit had been run): `rq2/run_rq2_fewshot.py`
and `rq2/report_rq2_b.py`, with `--plan`, `--dry-run` and `--unlock-final`. Dry-run must not
read sealed LiveCodeBench test outcomes (it reads no LiveCodeBench rows at all). The unlock
runs once and refuses if
`results/rq2/logistic/b_fewshot/final_results_rq2_b.json` already exists or if
`logs/data_access.log` already holds a B sealed read (purpose `final:rq2_b:<model>:`), so a
crashed run cannot be quietly repeated. Everything that needs no outcome is loaded and
checked before the two sealed reads, and the run copies its sealed-read lines into the
result file, as A does. Output: `results/rq2/logistic/b_fewshot/` (dry-run twin under
`results/rq2_dryrun/logistic/b_fewshot/`). Results write-up: `docs/RQ2_RESULTS.md`
(Workstream B section).

Out of scope for this run: retrain+retune as a third arm; math/HLE few-shot curves; other
model families; changing A's published results.

### Workstreams C and C2: shifting workloads, warning signs that need no labels, and a fall-back rule (designed 2026-11-28; run once 2026-11-28, log entry 29)

Designed on 2026-11-28 (log entry 28). Both use A's frozen router as it stands: its saved predicted gains
(`results/rq2/logistic/predictions_rq2_transfer__*.csv`) and its saved cutoffs
(`cutoffs_rq2_transfer.json`). Nothing is refitted for scoring and no cutoff is re-chosen
(that is B). The primary RQ2 result remains A's.

**What was known before C and C2.**
- *Planned before A's run* (team plan, 2026-11-26): mixes of the source test questions with
  10%, 25% and 50% coding questions over several random draws; four signals that need no
  labels (average predicted gain, share sent to Flash, unseen-word rate, prompt length);
  C2's score (the unseen-word rate) and threshold (the most unusual 5% of source validation
  questions).
- *Known when this design was written:* A's and B's results. The average predicted gain and
  the share sent to Flash are functions of A's published gains and cutoffs, so their values
  and alarm rates on any mix can be computed without outcomes (they had not been). The
  length of coding prompts is known to be far above the training range (A's post-hoc check).
  The expected batch loss at a coding share `s` follows from A's set-level results,
  (1 − `s`) × 2.42 + `s` × 26.45 points at 3 points, which crosses 3 points near
  `s` = 2.4%. The unseen-word rate had not been computed on any target set.
- *Added now, with that knowledge:* batches of 200, 1,000 batches per share, 2,000
  calibration batches, two-sided alarm bounds, the shares 2.5%, 5% and 100% (the low shares
  because of the 2.4% crossing), math and HLE as C2 sets, the C headline and C2's success
  rule below, and computing everything that needs no outcome before the sealed reads.

**Scored sets** (the same questions A scored; A's saved gains cover all of them): source
test (1,406), LiveCodeBench (1,055, all splits), math (AIME and LiveMathBench, 175), HLE
(1,631).

**Unseen-word rate (per question).** The prompt is lowercased and split into words by the
router's own tokenizer (runs of two or more word characters, as in `TextFeatures`). The rate
is the share of those words that are not single-word entries of the router's 12,000-term
vocabulary; a prompt with no words has rate 0. The vocabulary comes from a refit of A's
router on the source training questions, which must reproduce A's saved gains on all four
sets (checked and recorded, to 1e-9).

**C: workloads that shift.**
- Batches of 200 questions: a share `s` of LiveCodeBench questions and 1 − `s` of source test
  questions, drawn without replacement within a batch, for `s` in {0, 2.5%, 5%, 10%, 25%,
  50%, 100%}; 1,000 batches per share; seed 221. `s` = 0 is the unshifted baseline.
- Four signals per batch, none of which uses an answer: (1) the average predicted gain;
  (2) the share sent to Flash at A's 3-point cutoff; (3) the average unseen-word rate;
  (4) the average log word count, `log(1 + words)`, the router's own length statistic.
- Alarm bounds, from source data only: 2,000 batches of 200 drawn from the 1,430 source
  validation questions (seed 221), and for each signal the 0.5th and 99.5th percentiles of
  those batches. A batch raises a signal's alarm if it falls outside them (about 1% false
  alarms per signal); the combined alarm is raised if any of the four is.
- Reported for each share: the mean and the middle 95% of batch loss and savings at the
  3-point target (A's cutoff); the share of batches above 3 points; each signal's mean and
  alarm rate; the combined alarm rate. At `s` = 0 the alarm rate is the false-alarm rate on
  familiar batches that were not used for calibration, and the share above 3 points is what
  sampling alone gives.
- C headline (declared now): at the smallest tested share whose mean batch loss exceeds 3
  points (2.5% is expected from A's numbers), the share of batches each signal flags, and
  the combined alarm rate. Also, for each signal, the smallest tested share at which it flags
  at least 90% of batches.

**C2: send unfamiliar questions to GPT-5.**
- A question is unfamiliar if its unseen-word rate is strictly above the 95th percentile of
  the rate on the 1,430 source validation questions (the share actually flagged there is
  reported; ties can push it below 5%). Unfamiliar questions go to GPT-5; all others follow
  A's decision at the given target level.
- Scored on the four sets at every target level, with the reading rule of this section
  (bootstrap over duplicate groups, 2,000 draws, seed 221) and paired intervals for guarded
  minus unguarded (savings given up, loss avoided); and on the C batches at the 3-point
  target.
- C2 counts as working (declared now) if all three hold at the 3-point target: (a) on
  LiveCodeBench, the guarded loss is within the target; (b) on the source test, the guarded
  router holds under the reading rule (within the target, clear savings); (c) on the
  25%-coding batches, the guarded mean loss is within the target and the mean savings are
  above zero. If the rule flags (nearly) every coding question, (a) reads "within the
  target, no clear savings": that counts as protection, not as savings.

**Running C and C2.** `rq2/run_rq2_shift.py` with `--plan`, `--dry-run` and
`--unlock-final`; tables and figures from `rq2/report_rq2_c.py`. The run records its
environment before loading any data. Phase 1 needs no outcome: it loads the source training
and validation questions (not sealed), refits A's router, reads the prompts of the four
scored sets as text only (one access-log line), checks the refit against A's saved gains,
computes the scores, the threshold, the alarm bounds, the batches and their signals and
alarms, and writes them to `label_free_rq2_c.json`, `scores_rq2_c__<set>.csv` and
`batches_rq2_c.csv` before any outcome is read. Phase 2 makes the four sealed reads (the
outcomes of the four sets; purpose `final:rq2_c:<model>:`) and scores loss and savings. The
unlock refuses if its result file exists or a C sealed read is already on record, and it
copies its sealed-read lines into the result file. The rehearsal uses source-pool
development questions only (folds 0–2 to fit, fold 3 as validation, fold 4 as the familiar
set, GPQA as the new kind, batches of 80) and reads no sealed row. Output:
`results/rq2/logistic/c_shift/` (rehearsal: `results/rq2_dryrun/logistic/c_shift/`).
Results write-up: `docs/RQ2_RESULTS.md`.

Out of scope: other signals or thresholds, a batch-level fall-back (sending a whole batch to
GPT-5 when it raises an alarm), mixes with math or HLE, and refitting or re-tuning the router.

## 9. Metrics and uncertainty

- Accuracy = mean selected correctness. Cost = sum of selected recorded costs.
- Gross savings % = 100 × (1 − router cost / always-GPT-5 cost).
- Accuracy loss (pp) = 100 × (always-GPT-5 accuracy − router accuracy); negative = gain.
- Pooled, per benchmark, and the equal-benchmark average.
- 95% paired percentile bootstrap over duplicate groups, 2,000 resamples, seed 221,
  decisions fixed. It does not include refitting, cutoff re-selection or model selection.
- Test loss is reported even when it exceeds the allowance.
- Within-benchmark shuffle (diagnostic, not a baseline). Take the router's frozen
  decisions on an evaluation set. Inside each benchmark, shuffle which questions go to
  Flash, keeping the number sent to Flash in that benchmark unchanged. Repeat 2,000
  times (seed 221) and report the shuffled policies' mean accuracy and cost with 95%
  ranges, next to the router's own. A router that only learned benchmark-level routing
  rates looks like its shuffles; a router that picks better individual questions has
  higher accuracy than its shuffles at a similar cost.
- Workload-mix sensitivity (RQ1 only). Reweight the locked-test questions so that
  LiveCodeBench makes up 10%, 25% and 50% of the questions, keeping the other benchmarks
  in their observed proportions to each other, and recompute accuracy, cost, savings and
  loss for the frozen router and both baselines. No refitting and no new cutoff.
- Overhead: fit time, prediction time per question, hardware. Savings are labelled gross.
  Net savings need a stated serving-cost assumption and are reported separately.

## 10. Status of open items

Resolved on 2026-11-16: HLE costs, transfer wording and priority, parsimony guard,
ARC-AGI / SWE-bench (see the decisions table in section 1).

HLE details behind that decision:

| Eligibility rule | Pilot rule | With repaired costs |
|---|---:|---:|
| Positive cost for both models, same question | 1,631 | 2,130 |
| Requiring byte-identical prompts | 1,630 | 2,129 |

- The one-row difference is HLE index 1494. Flash's prompt contains four U+2028 line
  separator characters; with those removed it equals GPT-5's prompt exactly, and the
  ground truth is the same. It is the same question and stays in.
- 507 GPT-5 rows have cost 0.0; 499 have a positive recorded cost in `hle/subset_500`
  for the same prompt, response text and token counts. One of them (index 185) has a
  different grade in the two files; the main file's grade is used and only the cost is
  copied.

Still open:
1. LiveCodeBench Flash costs are 20–100% of the price schedule every other file follows
   (total $6.16 recorded vs $8.46 at $0.30/$2.50 per million tokens). Default: recorded
   costs are primary and a list-price sensitivity figure is reported.
2. ~~Who runs ModernBERT on a GPU, and by when.~~ Resolved 2026-11-18: the text encoder
   was run on a Google Colab Tesla T4 (log entries 16 and 17).
3. ~~The team's go-ahead to run `scripts/07_final_eval.py --unlock-final`.~~ Closed
   2026-11-20: all three final evaluations have been run (log entries 10, 17 and 18).

Status (2026-11-28): each of the three routers has been evaluated once on the locked test
split (log entries 10, 17 and 18), and logistic regression is the primary model (log
entry 19). RQ2 workstreams A and A2 were designed (section 8, log entry 23) and run once
(log entry 24). Workstream B was designed (log entries 25 and 26) and run once (log entry
27). Workstreams C and C2 were designed (log entry 28) and run once (log entry 29). Every
planned RQ2 workstream has now been run; entry 30 records a wording clean-up afterwards.

## Deviation log

1. 2026-11-15, ModernBERT local batch settings. The first ModernBERT run (rotation 0,
   learning rate 2e-5) ran out of MPS memory early in epoch 2 and produced no
   predictions. The per-batch limit was lowered from 2,048 to 1,536 padded tokens, cached
   MPS memory is released every 25 steps and after prediction, and a batch that still
   runs out of memory is split in half. Nothing about the data, grid, selection rule or
   other candidates changed. The only number seen from the failed run was one
   calibration-fold value (epoch-1 advantage MSE 0.2408), which is not a selection
   statistic. The logistic and forest results were produced under the previous hash of
   this file (`8e5a3fa8…`); the only difference is this entry.

2. 2026-11-16, amendments from team decisions, made before any sealed data was read
   (`logs/data_access.log` has no unlocked access). (a) HLE cost repair becomes a
   required sensitivity check scored with frozen routers and cutoffs, replacing the
   earlier all-or-nothing switch. (b) Transfer study reworded and prioritised: coding
   primary, math and HLE secondary. (c) Parsimony guard reworded and given a 1.0-point
   minimum, after the comparison; outcome unaffected. (d) ARC-AGI becomes optional and
   SWE-bench is dropped; neither is described as fresh data. No fitted model, split,
   grid or cutoff rule changed.

3. 2026-11-16, second set of team decisions, made before any sealed data was read and
   before any model was refitted. (a) The source pool drops MMLU-Pro math and
   computer-science questions (370 development rows, 89 test rows). (b) Algorithm
   selection is rerun in full on the source pool; grids, rotation scheme, selection rule
   and ModernBERT settings are unchanged, and the first run is archived. (c) The transfer
   study uses one router trained on the source pool only, replacing the three
   separately trained instances of amendment 2. (d) The three additional analyses
   proposed on 2026-11-16 are not part of the protocol.

4. 2026-11-16, ModernBERT deferred. The refit of ModernBERT on the source pool was
   stopped at the team's request (one epoch of the first fit completed, no predictions
   written; the only number seen was one calibration-fold value, 0.2532). The selection
   is made among the two CPU candidates and records ModernBERT as deferred. The GPU
   settings for the later run are fixed in section 6.

5. 2026-11-16, final selection and evaluation on hold. The team chose to wait for the
   ModernBERT GPU run before fixing the algorithm, and not to run the final evaluation
   yet. The two-candidate result is provisional. No sealed data has been read.

6. 2026-11-16, review round, before any refit and with no router from the revised
   protocol evaluated on the locked splits. (a) One boundary duplicate removed from the
   source pool (5,641 to 5,640 development questions); the two CPU candidates are
   refitted and the earlier filtered run is archived. (b) RQ2 gains the locked source
   test as a reference target. (c) Within-benchmark shuffle diagnostic and workload-mix
   sensitivity added, both computed from frozen decisions. (d) ModernBERT budget and the
   CPU-only fallback fixed. (e) Selection rule confirmed unchanged; no safety margin.

7. 2026-11-16, roles and candidates. (a) Random forest dropped as a candidate and
   replaced by gradient boosting; the encoder candidate may be ModernBERT or a similar
   model. (b) Each model has one owner who writes its code against a shared contract.
   (c) Every candidate, not only the selected one, is evaluated on the locked splits,
   once, with settings fixed by its development run; the choice of primary model still
   uses development results only. (d) The shared scripts now take the model name as an
   argument and write to per-model folders. The logistic regression development results
   were regenerated with the reorganised code and are identical to the previous ones.
   No router from the revised protocol has been evaluated on the locked splits.

8. 2026-11-16, RQ2 on hold. The team is focusing on RQ1 and will decide the RQ2
   experiments later. The final-evaluation script now covers RQ1 only; RQ2 has a separate
   pipeline in `rq2/` that is disabled until the design is agreed. HLE, LiveCodeBench, AIME and LiveMathBench remain excluded from the
   development comparison in the meantime. No router from the revised protocol has been
   evaluated on the locked splits.

9. 2026-11-16, RQ1 development run on all seven benchmarks. Until now the development
   comparison ran on the source pool (three benchmarks) for both research questions, to
   keep the held-out benchmarks out of model choice. With RQ1 and RQ2 now separate
   pipelines, RQ1's development run uses the train+validation questions of all seven
   benchmarks, and RQ2 keeps the source-pool run as its own. Reason: the final model for
   RQ1 should be chosen on the kinds of questions RQ1 covers, including coding, math and
   HLE. Decided before any model was evaluated on the locked splits, and before the other
   two models were written. Logistic regression's development run is redone on the new
   set; its source-pool results are moved, not discarded.

10. 2026-11-16, first final evaluation. Logistic regression's RQ1 test was run once, at
    the team's instruction, from commit `7bd7a49` with the settings fixed by its
    development run. Results are in `results/final/logistic/` and `docs/RQ1_RESULTS.md`.
    From this point nothing about logistic regression, the splits, the cutoff rule or the
    measurements may change. The other two models have not been tested.

11. 2026-11-16, reproducibility check. Logistic regression's RQ1 test was repeated from a
    clean state with identical settings (results removed, caches cleared). Cutoffs and
    per-question predictions were byte-identical to the first run, and every reported
    value matched. At the team's request the latest clean-state run is kept as the result
    of record; it differs from the first only in run metadata (timings, timestamp, the
    hash of this document). No setting was changed, so these are repeats of the same
    evaluation, not new ones.

12. 2026-11-16, two more accuracy limits. Limits of 3 and 5 points were added to the
    original 0, 1 and 2, to show how the trade-off continues for a company willing to give
    up more accuracy. They were added AFTER logistic regression's RQ1 test result at 0, 1
    and 2 points had been seen, so for logistic regression they are not pre-declared: they
    are reported and labelled as added afterwards. They are tuned and scored exactly like
    the others (cutoff chosen on validation, frozen, scored on the test). For gradient
    boosting and the text encoder, which have not been tested, all five limits are declared
    in advance. The 1-point limit remains the primary one and the selection rule is
    unchanged. Logistic regression's development run and test are regenerated so that all
    five limits come from the same code; its 0, 1 and 2 results must come out unchanged.
    Done the same day: after the rerun, the development gains and decisions, and the test
    cutoffs and results at 0, 1 and 2 points, were identical to the previous record.

13. 2026-11-17, test reads for logistic regression. `logs/data_access.log` shows four reads
    of the locked test split for logistic regression, all with the same model settings:
    (1) the first run (entry 10); (2) a repeat from a clean state (entry 11); (3) a second
    clean-state repeat, kept at the team's request as the record (entry 11); (4) the rerun
    that added the 3 and 5 point limits (entry 12), which is the current record. Runs 1 to 3
    were byte-identical, and run 4 reproduced their 0, 1 and 2 point results exactly. No
    further test reads are planned for logistic regression.

14. 2026-11-17, robustness fix with no effect on results. `runlog.protocol_sha256()` now
    returns nothing instead of failing when `docs/PROTOCOL.md` is absent, so the shared
    scripts run on a copy of the repository that does not include this document. Where the
    file exists the behaviour is unchanged. No result was recomputed.

15. 2026-11-17, recording of test reads. From now on `scripts/07_final_eval.py` names the
    model in every logged read and copies the record of test reads into the result file
    (`test_reads`), so that it is committed with the results. The team guide adds rules for
    recording results, including never deleting results to rerun a test. No result was
    recomputed; logistic regression's existing result file predates this and its reads are
    recorded in entry 13.

16. 2026-11-18, text encoder development run (log times 2026-11-19, UTC). The encoder is
    ModernBERT-base, as planned on 2026-11-16 (section 1): 1,024 tokens, learning rates
    2e-5 and 5e-5, one seed, on a GPU. Differences from that plan and how they arose:
    (a) It ran on Google Colab (Tesla T4, fp16) instead of the course server: the server's
    GPU driver was too old for the pinned torch build, and most of its GPU nodes were down.
    (b) Section 5's settings paragraph was first written before any run, but the settings
    then changed during wiring checks (`--smoke`, a one-in-eight sample that prints one
    calibration value and writes nothing), which ran out of GPU memory and were slow: the
    batching became length-grouped batches computed in micro-batches of at most 4,096
    tokens, fp16 was used on the T4, and the calibration fold is scored four times per epoch
    with a patience of three checks instead of once per epoch with a patience of one. The
    paragraph was not updated at the time and is corrected now, after the results. Only
    smoke-check values on the sample had been seen when these changes were made; no
    full-run result existed. The learning-rate grid did not change. (c) The full run was
    interrupted twice and resumed from the saved rotation files; the rotation in progress
    each time (rotations 3 and 4) was refitted from the start with the same settings, and
    its partial fits were discarded. Learning rate 2e-5 was chosen in rotation 0
    (calibration error 0.2295 against 0.2305 for 5e-5). Mean calibration error 0.2215.
    Results: `results/dev_selection/encoder/`, `docs/DEV_RESULTS.md`. The selection rule
    (section 6) has not yet been applied to these results.

17. 2026-11-18, text encoder RQ1 final evaluation (log time 2026-11-19 04:42 UTC). Run once
    from commit `6442d62` with the settings fixed by its development run
    (learning rate 2e-5), after a dry run on development questions. Its result file records
    two reads of the locked test split, both in this one run (the main test and the HLE
    repaired-cost check), and no earlier encoder reads on that machine. All five accuracy
    limits (0, 1, 2, 3 and 5 points) were declared before this test. Results:
    `results/final/encoder/` and `docs/RQ1_RESULTS.md`. From this point nothing about the
    text encoder may change. Gradient boosting has not been tested.

18. 2026-11-19, gradient boosting RQ1 final evaluation. Run once from commit
    `42f0a8a` with the settings fixed by its development run (max_depth = 3,
    learning_rate = 0.05, without the simple prompt statistics), after a dry run on
    development questions and with the team's go-ahead to unlock. Its result file records
    two reads of the locked test split, both in this one run (the main test and the HLE
    repaired-cost check), and no earlier gradient-boosting reads of the test on that
    machine. All five accuracy limits (0, 1, 2, 3 and 5 points) were declared before this
    test. Results: `results/final/gbm/` and `docs/RQ1_RESULTS.md`. From this point nothing
    about gradient boosting may change.

19. 2026-11-20, selection with all three models. `scripts/06_select_algorithm.py` was run on
    the development results of all three models, with no candidate deferred or dropped,
    using the rule of section 6 as it has stood since 2026-11-16. All three qualify at the
    1-point target (out-of-fold loss 1.08, 1.12 and 1.23 points; cap 1.5). Logistic
    regression is kept: gradient boosting saves 1.69 points less (90% interval −2.26 to
    −1.15), and the text encoder saves 0.27 points more (−0.36 to 0.88), short of the
    1.0-point minimum and with an interval that includes zero. **Selected: logistic
    regression** (C = 0.3, with the prompt statistics). The highest savings without the
    parsimony guard are the text encoder's (6.69% against 6.42%); it is reported alongside,
    as section 6 requires. The selection was applied after all three test results were
    known. It uses development results only: each test result records a hash of its model's
    development summary taken when the test ran, and all three match the summaries used
    here. The outcome is the same as the provisional selection with the encoder deferred.
    `results/dev_selection/selection.json` and `dev_tradeoff.png` were regenerated, so the
    selection hash recorded in gradient boosting's test result (`b7af5afe…`, the provisional
    two-model file, kept in the repository history) no longer matches the current file. The
    new file marks the working tree as modified only because `logs/data_access.log`, which
    is tracked, gains a line when the script reads the development rows; no code had been
    modified. Section 6 received a wording note (gradient boosting in place of random
    forest, 8,307 questions); the rule is unchanged. The development figure no longer prints
    labels at the line ends, which were cut off with three models; no number changed.

20. 2026-11-20, recording gaps found when checking the teammates' runs, noted after the
    fact. (a) Text encoder: its development results were committed at 22:20 Pacific time on
    2026-11-18, about 1.5 hours after its RQ1 test ran (20:42), not before as section 7
    requires. The test's result file holds a hash of the development summary taken when the
    test ran, and it matches the committed summary, so the development results and settings
    were not changed after the test. Entry 17 does not record the team's go-ahead.
    (b) Gradient boosting's development run (2026-11-18, `results/dev_selection/gbm/`) had
    no entry of its own. Its grid was committed in the code (`GBM_GRID`) at 16:04 Pacific,
    before the run, and has not changed since; the run's summary records all eight settings.
    The grid was written into section 5 only after the run. A one-setting timing pilot (max_depth 5, learning_rate 0.1, statistics on;
    `results/_gbm_runtime_pilot/`) ran on development rows at 16:06, before the real run at
    16:12. That is not the setting that was chosen, and the real run picks its setting by
    the rule (lowest calibration error), so the pilot could not change the choice. Neither
    gap touches the test split, and no result changes.

21. 2026-11-20, team guide removed. `docs/TEAM_GUIDE.md`, the step-by-step guide for adding
    and running a model, was removed now that all three models have been run and the
    primary model selected. How to run a model is in `README.md`; the rules for running and
    recording one are in section 7, and the rules for model code are in
    `src/router/template_model.py`. The guide remains in the repository history.

22. 2026-11-20, development diagnostics saved as a script. The within-benchmark shuffle,
    correlation, variance explained, per-rotation results and equal-loss view reported in
    `docs/DEV_RESULTS.md` had been computed outside the repository (logistic regression's in
    an earlier working session, gradient boosting's in its own). They are now written by
    `scripts/11_dev_diagnostics.py` for all three models, from the committed out-of-fold
    predictions and the development rows only. Logistic regression's figures are reproduced
    exactly. Gradient boosting's shuffle, correlation and per-rotation figures are
    reproduced; under the definitions used for the other models its variance explained is
    2.1% (was 2.2%) and its equal-loss savings at 0.5, 1.5 and 2 points are 2.3%, 6.6% and
    9.0% (were 2.2%, 6.3% and 8.5%). The text encoder's figures are added. These figures are
    descriptive and play no part in any choice. The script also records the outcome mix and
    each benchmark's share of the GPT-5 bill, which explain why the savings are small.

23. 2026-11-26, RQ2 design for workstreams A and A2 (section 8), written and committed
    before any RQ2 router was scored on a sealed question (`logs/data_access.log` has no
    RQ2 read). Changes from the candidate design of 2026-11-16: (a) cutoffs for all five
    target levels, with 3 points as RQ2's primary level, chosen after RQ1's test results
    were known; (b) a declared primary result (LiveCodeBench at 3 points) and a rule for
    reading every result; (c) added: the same-question comparison with the RQ1 router, the
    ranking-versus-cutoff diagnostic, and workstream A2 (MMLU-Pro law, history and
    philosophy held out); (d) the statement that the target benchmarks stay out of model
    development, out of date since amendment 9, replaced by an account of what was known;
    (e) RQ2 evaluates logistic regression only; the text encoder and gradient boosting are
    not run for RQ2. The router's settings (C = 0.3 with the statistics) are those of the
    source-pool development run of 2026-11-16, unchanged. `rq2/run_rq2_transfer.py` was
    rewritten to match and enabled.

24. 2026-11-26, RQ2 workstreams A and A2 run. `python rq2/run_rq2_transfer.py logistic
    --unlock-final` was run once, from commit `0f26701` with no uncommitted changes, after
    `--plan` and a `--dry-run` on development questions. The result file records the hash of
    this document as committed there, and five sealed reads, all made in this run: the
    source-pool test, LiveCodeBench, math, HLE, and HLE with repaired costs. There were no
    earlier RQ2 reads. Results: `results/rq2/logistic/` and `docs/RQ2_RESULTS.md`. Primary
    result: on LiveCodeBench at 3 points, all 1,055 questions went to Flash and the loss was
    26.45 points (23.72 to 29.22), clearly exceeded. Added after the results were known, and
    labelled as such: (a) `rq2/posthoc_prompt_statistics.py`, which refits A's router,
    reproducing every recorded gain, then recomputes the gains with the prompt statistics held
    at their training averages, reading only prompt text for the target sets; it also reports
    GPT-5's edge and prompt length by source benchmark on the train split; (b) label fixes
    in two figures of `rq2/report_rq2.py`, which change no number; (c) the docstring of
    `scripts/07_final_eval.py`, which said RQ2's design was still being decided, now points
    to `rq2/` (no code changed). Nothing about either router, its cutoffs or the scored
    questions changed after the run.

25. 2026-11-27, RQ2 workstream B design. Written into section 8 before any B unlock.
    Simulated few-shot adaptation on LiveCodeBench only: nested `k` labels from LCB train,
    eval on LCB test, LCB val unused; arms retune-only (A's saved predictions) and retrain
    (new fit; cutoffs on source-pool validation); `k=0` reuses A's saved predictions and
    original saved cutoffs by qid; retune-only reuses A's saved predictions but selects a
    new cutoff on the `k` labels. Label-blind overlap audit (`rq2/audit_rq2_b_overlap.py`)
    found zero contaminated clusters; frozen qid lists are in
    `results/rq2/logistic/b_fewshot/`. A's artifacts are not modified. B is not yet run.

26. 2026-11-28, RQ2 workstream B design amended on review, before any B sealed read
    (`logs/data_access.log` has no `final:rq2_b:` line). (a) The success rule also requires
    savings: a one-sided lower bound on mean retrain savings above 0, at the same α as the
    loss bound, so that a router sending every coding question to GPT-5 cannot count as a
    success; α stays 0.05/7 with six values of `k` > 0 tested. (b) Each seed's router is also
    read with the section 8 reading rule. (c) Two recorded, non-gating cross-checks: `k=0`
    against A's published 211-question result, and a source-only refit against A's saved
    gains. (d) The unlock refuses if a B sealed read is already on record, checks everything
    that needs no outcome before its two sealed reads, and copies its sealed-read lines into
    the result file. (e) The overlap audit now writes an access-log line (prompts only); it
    was rerun and reproduced the three frozen files byte for byte. (f) A's settled note at
    the top of section 8, reworded in the design commit, is restored word for word, with B's
    note below it. (g) A "what was known before B" paragraph is added. Smaller fixes: the
    bootstrap table shows point estimates, report labels come from the result file, missing
    questions stop the run with a message instead of an `assert`, and the rehearsal builds
    its question set once. The question sets, `k` grid, seeds, arms and model settings are
    unchanged.

27. 2026-11-28, RQ2 workstream B run. `python rq2/run_rq2_fewshot.py logistic --unlock-final`
    was run once, from local commit `941513b`, which holds the same protocol and scripts as
    the public merge of pull request 4 (`7f37e5d`; the recorded protocol hash `680bda24ad3a`
    matches both), with no uncommitted changes at the start. `--plan` was run from that
    commit; the `--dry-run` was made earlier the same day with the same runner code, before it
    was committed. The run made two sealed reads (LiveCodeBench train, 633 rows, and test,
    211 rows), both copied into the result file; there were none before. The result file
    says `git_dirty: true` only because the runner records its environment after loading
    data, and loading appends to `logs/data_access.log`, which is tracked in the local copy;
    no other file had changed. Both cross-checks matched exactly. Result: no `k` up to 400
    meets the success rule. From `k` = 100 the loss bound is met, but the savings bound is
    below zero at every `k`: the retrained router sends almost every coding question to
    GPT-5. Nothing about the design, the question sets or the code changed after the run.

28. 2026-11-28, RQ2 workstreams C and C2 design. Written into section 8, and committed with
    its scripts after a rehearsal, before any C sealed read. C: 200-question
    batches of source test and LiveCodeBench questions at seven coding shares, four signals
    that need no labels, two-sided alarm bounds from source validation batches, and a
    headline at the smallest share whose mean batch loss exceeds 3 points. C2: questions
    whose unseen-word rate is above the 95th percentile of source validation go to GPT-5,
    with a success rule declared in advance. Everything that needs no outcome is computed
    and written before the four sealed reads. Which parts were planned before A's run and
    which were added after A's and B's results is listed in the section ("What was known
    before C and C2").

29. 2026-11-28, RQ2 workstreams C and C2 run. `python rq2/run_rq2_shift.py logistic
    --unlock-final` was run once, from commit `f1f68e7` (the design and scripts of log entry
    28) with no uncommitted changes, after `--plan` from that commit and a `--dry-run` made
    earlier with the same runner code. The run recorded its environment before loading any
    data (`git_dirty: false`). Phase 1 wrote the C2 threshold (33.3%), the alarm bounds, the
    per-question scores and every batch's alarms before the four sealed reads (source test
    1,406 rows, LiveCodeBench 1,055, math 175, HLE 1,631), which are copied into the result
    file; there were none before. The refit reproduced A's saved gains exactly. Results: the
    mean batch loss passes 3 points at a 2.5% coding share, where the signals flag 1.8 to
    4.8% of batches; C2 flags 0.9% of coding questions and fails its success rule (criteria
    a and c). Added after the results were known: a check that recomputed the unseen-word
    rate of two prompts (text only; both matched); the explanation in `docs/RQ2_RESULTS.md`
    of why the rate misses coding, from the saved per-question scores; and a table of each
    signal's mean by share in `rq2/report_rq2_c.py`, which the design listed but the first
    report left out (it reads numbers already in the result file; none changed).
    Nothing about the design, the thresholds or the code changed after the run.

30. 2026-11-28, wording clean-up after all runs. Personal names and notes on who does what
    were removed from the documents and the code: the owner columns in section 5,
    `docs/DEV_RESULTS.md` and `docs/RQ1_RESULTS.md`; the owner lines of workstreams B and C;
    entries 17, 18, 22, 26 and 28; and the `owner` field of `src/router/registry.py`. A's
    note at the top of section 8 now says that B, C and C2 were added before they ran; the
    note as pre-registered is in the history, in the version whose hash A recorded. A status
    line was added at the top of this file. `src/router/template_model.py`, a template for
    adding a model, was removed, and the encoder notebook now clones `main`. The README was
    rewritten as a guide to reproducing the study, and `rq2/README.md` as a description of
    the five experiments. No design, rule, question set, setting, cutoff, number or result
    changed: the tests and every report script were rerun afterwards and their tables came
    out unchanged. The runs cite commits of the working repository. Their twins on GitHub,
    each holding the protocol version whose hash the run recorded: `0f26701` is `cbc3274`
    (A and A2), `941513b` is `7f37e5d` (B; the merge of pull request 4) and `f1f68e7` is
    `2c0b909` (C and C2).
