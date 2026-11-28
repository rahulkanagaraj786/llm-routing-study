# RQ2 results: transfer to unseen kinds of questions

RQ2: does the cost and accuracy trade-off still hold on kinds of questions the router never
saw in training?

The design (workstreams A and A2) is in `docs/PROTOCOL.md` section 8. It was written and
committed before the run (log entry 23). The run was made once, on 2026-11-26, from commit
`0f26701` with no uncommitted changes. It made five sealed reads and there were none before
(log entry 24). RQ2 evaluates logistic regression only, with C = 0.3 and the simple prompt
statistics, settings chosen in the source-pool development run. The full tables are in
`results/rq2/logistic/report/tables.md`.

Workstream B (Pravalhika's design, log entry 25, amended on review before its run, log entry
26) was run once on 2026-11-28 from commit `941513b`, with two sealed reads and none before
(log entry 27). Its tables are in `results/rq2/logistic/b_fewshot/report/tables.md`.

## In brief

- **No.** A router trained only on knowledge questions (SimpleQA, GPQA, MMLU-Pro without
  math and computer science) keeps its trade-off on new questions of those kinds. It does
  not keep it on coding, math or HLE.
- **Primary result (declared in advance): LiveCodeBench at the 3-point target.**
  - The frozen router sent all 1,055 coding questions to Flash. It lost 26.45 points of
    accuracy (95% interval 23.72 to 29.22) against a 3-point target, and its 88.8% saving
    is simply always-Flash. Reading: *clearly exceeded*.
  - On the source pool's own test questions, the same router saved 28.9% (25.5 to 32.4) for
    2.42 points (1.21 to 3.64). Reading: *within the target, clear savings*.
- **The failure does not depend on the target level.** Coding goes entirely to Flash at
  every level from 0 to 5 points. Math goes to Flash from 1 point up (13.7 points lost), and
  HLE loses 13.7 to 16.8 points from 1 point up.
- **Two things go wrong at once.**
  - *Level:* the router believes GPT-5 has no edge on coding. Its average predicted gain is
    −0.03, while GPT-5's real edge on LiveCodeBench is 26 points, the largest of any set. So
    every coding question falls below even the 0-point cutoff.
  - *Order:* within each new set, the predicted gains do not pick out the questions only
    GPT-5 gets right. The AUC is about 0.5, which is chance (0.49 coding, 0.53 math,
    0.49 HLE). On HLE, 96% of within-benchmark shuffles were at least as accurate as the
    router; on the source test at 3 points, only 0.2% were. So even a cutoff re-tuned in
    hindsight on the coding questions' own answers would save only 12.8% at the 3-point
    target.
- **A router that had seen the benchmark does not fail this way.** On the same 211 coding
  test questions, the RQ1 router (trained with LiveCodeBench) sent none to Flash and lost
  nothing. The transfer router lost 27.49 points more (21.33 to 33.65).
- **New topics (A2) hurt too, but far less than new kinds of task.**
  - A router trained without MMLU-Pro law, history and philosophy lost 7.03 points (3.61 to
    10.59) on those subjects at the 3-point target. That is 4.44 points more than on its
    reference (0.76 to 8.22), and 19.42 fewer than on coding (14.95 to 23.71).
  - Part of that loss may come from the mix rather than from the topics being new. GPT-5's
    edge on these subjects is small, so a cutoff tuned on the source mix sends most of
    them to Flash. A 91-question check against a router trained with them is too small to
    separate the two explanations.
- **Why coding goes to Flash** (a post-hoc check that reads prompts only):
  - In training, long prompts were mostly MMLU-Pro, where GPT-5's edge is small (6 points;
    median 127 words). SimpleQA's one-sentence questions carry an 18-point edge.
  - The router learned "longer prompt, smaller edge". Coding prompts are longer and have more
    lines than almost anything it saw, and they contain code, which it almost never saw.
  - With the prompt statistics held at their training averages, the average predicted gain
    on coding would be 0.16 instead of −0.03.
- **A few labelled coding questions do not fix it (B).** With 10 to 400 labelled coding
  questions, scored on 211 held-out coding questions at the 3-point target:
  - Re-tuning only the cutoff saves 12 to 17% from 50 labels on, but loses 3.7 to 5.1
    points on average, above the target. The router's ranking of coding questions is close
    to chance, so a new cutoff changes how many go to Flash, not which ones.
  - Retraining with the labels teaches the router that coding needs GPT-5. From 100 labels
    on, it sends almost nothing to Flash: under 1 point lost, but 1.4% saved or less.
  - No `k` meets the pre-declared success rule (loss within the target *and* savings above
    zero).

## Workstream A: one router, trained on the source pool only

Trained on 4,210 source-pool questions; cutoffs chosen on 1,430 source-pool validation
questions, then frozen and scored on each set.

### Primary result

| Set | n | GPT-5 accuracy | Flash accuracy | Sent to Flash | Bill saved (95% CI) | Accuracy lost, pp (95% CI) | Chance of staying within 3 pp | Reading |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **LiveCodeBench (primary)** | 1,055 | 86.4% | 60.0% | 100% | 88.8% (87.3 to 90.2) | 26.45 (23.72 to 29.22) | 0.00 | clearly exceeded |
| Source-pool test (reference) | 1,406 | 64.3% | 49.7% | 39.9% | 28.9% (25.5 to 32.4) | 2.42 (1.21 to 3.64) | 0.83 | within the target, clear savings |

The protocol fixed the reading rule before the run. The trade-off "holds" on a set only if
the loss is within the target and the savings are clearly above zero. On LiveCodeBench the
savings are clear, but the loss is clearly over the target, so it does not hold. Always-Flash
would give the same numbers: 88.8% saved, 26.45 points lost.

![RQ2 at the 3-point target](../results/rq2/logistic/report/fig1_rq2_transfer.png)

### Every set and target level

| Set | 0 pp | 1 pp | 2 pp | 3 pp | 5 pp | Always Flash |
|---|---|---|---|---|---|---|
| Source-pool test (1,406) | 0.6% / 0.07 | 18.6% / 1.85 | 25.8% / 2.28 | 28.9% / 2.42 | 46.0% / 4.98 | 87.7% / 14.58 |
| LiveCodeBench (1,055) | 88.8% / 26.45 | 88.8% / 26.45 | 88.8% / 26.45 | 88.8% / 26.45 | 88.8% / 26.45 | 88.8% / 26.45 |
| Math (175) | 1.7% / 0.57 | 54.9% / 13.71 | 54.9% / 13.71 | 54.9% / 13.71 | 54.9% / 13.71 | 54.9% / 13.71 |
| HLE (1,631) | 13.0% / 2.88 | 41.3% / 13.73 | 44.4% / 14.90 | 46.3% / 15.14 | 52.7% / 16.80 | 55.5% / 18.27 |

Each cell is bill saved / accuracy lost in points. Intervals and readings for every cell
are in `tables.md`.

- **Source-pool test.** At 1 and 2 points the loss ran a little over the target (1.85 and
  2.28), as RQ1's test did at 1 point (1.17). At 3 and 5 points it held.
- **Math** (secondary; 175 questions, one question = 0.57 pp). From 1 point up the router
  is always-Flash. AIME lost 25.9 points and LiveMathBench 7.7.
- **HLE** (secondary). Both models do poorly here (GPT-5 26.4%, Flash 8.1%). Even at
  0 points the router sent 17.8% to Flash and lost 2.88 points (1.91 to 3.81). With repaired
  HLE costs (2,130 questions, the required check), the savings are up to 4 points higher and
  the losses within about half a point.
- **List prices for LiveCodeBench** (open item 1): 84.6% saved instead of 88.8%, with the
  same loss.

### The router that had seen the benchmark

These are the target benchmarks' test-split questions only. The RQ1 router was trained on
these benchmarks' train questions, and its frozen decisions come from its RQ1 test. The
difference is the transfer router minus the RQ1 router, from a paired bootstrap.

| Set (test split) | n | Transfer router at 3 pp: saved / lost | RQ1 router at 3 pp: saved / lost | Loss difference, pp (95% CI) |
|---|---:|---:|---:|---:|
| LiveCodeBench | 211 | 88.0% / 27.49 (100% to Flash) | 0.0% / 0.00 (none to Flash) | +27.49 (21.33 to 33.65) |
| HLE | 319 | 54.2% / 15.36 | 9.8% / 3.76 | +11.60 (7.19 to 16.26) |
| Math | 35 | 50.4% / 17.14 | −7.1% / 8.57 | +8.57 (−2.86 to 20.59) |

- Having seen coding questions in training is the whole difference on LiveCodeBench. The
  RQ1 router knew to keep coding on GPT-5; the transfer router did not.
- Math has only 35 test questions, so it is not read.

### Ranking versus cutoff (diagnostic)

The *hindsight* cutoff is the one the protocol's rule would pick using the set's own
outcomes. It is not achievable without those labels and is never the router's result. It
shows whether a miss comes from where the cutoff sits or from how the router orders the
questions.

| Set | Mean predicted gain | Real mean advantage | AUC, only-GPT-5-right questions (0.5 = chance) | Frozen cutoff at 3 pp: sent / saved / lost | Hindsight cutoff at 3 pp: sent / saved / lost |
|---|---:|---:|---:|---:|---:|
| Source-pool test | 0.138 | 0.146 | 0.643 | 39.9% / 28.9% / 2.42 | 46.2% / 35.2% / 2.99 |
| LiveCodeBench | −0.034 | 0.264 | 0.493 | 100% / 88.8% / 26.45 | 10.4% / 12.8% / 2.94 |
| Math | 0.038 | 0.137 | 0.528 | 100% / 54.9% / 13.71 | 38.9% / 14.4% / 2.86 |
| HLE | 0.060 | 0.183 | 0.491 | 79.5% / 46.3% / 15.14 | 18.5% / 13.1% / 2.94 |

![Ranking versus cutoff](../results/rq2/logistic/report/fig2_rq2_ranking_vs_cutoff.png)

- **The level is wrong.** On coding the predicted gains lie between −0.047 and −0.014
  (5th to 95th percentile). All of that is below the 0-point cutoff of 0.011, so nothing
  stays on GPT-5. On math and HLE the predicted gains are also far below the real advantage.
- **The order is uninformative.** An AUC of about 0.5 is what a random order gives, so
  within coding, math or HLE the router cannot tell which questions need GPT-5.
  - The like-for-like check is the within-benchmark shuffle. On HLE at 1 point, 96% of
    within-benchmark shuffles were at least as accurate as the router; on the source test
    at 3 points, only 0.2% were.
  - On coding and math the shuffle says nothing, because everything went to Flash.
  - The source test's AUC of 0.64 is pooled over three benchmarks, so part of it comes from
    telling the benchmarks apart. It is not a like-for-like comparison with the
    single-benchmark sets.
- **Re-tuning the cutoff alone would not rescue it.** Even with hindsight, the best cutoff
  at 3 points saves 12.8% on coding, 14.4% on math and 13.1% on HLE, against 35.2% on the
  source test. Those hindsight figures are optimistic, because the cutoff is fitted to the
  same questions. This bounds the "re-tune only the cutoff" arm of workstream B.

### Why coding goes to Flash (post hoc, prompts only)

`rq2/posthoc_prompt_statistics.py` refits A's router exactly as the run did and checks that
it reproduces every recorded gain. It then recomputes each set's predicted gains with the
ten prompt statistics held at their training averages. It reads only prompt text for the
target sets. This check was written after the results were known; it explains a result and
chooses nothing.

| Set | Mean predicted gain | With the statistics at their training average |
|---|---:|---:|
| Source-pool test | 0.138 | 0.127 |
| LiveCodeBench | −0.034 | 0.163 |
| Math | 0.038 | 0.142 |
| HLE | 0.060 | 0.134 |

- **What the router learned in training.** On the source pool's train split, SimpleQA
  questions are a single sentence (median 15 words) and GPT-5's edge on them is 18.3
  points. MMLU-Pro questions are long (median 127 words, ten options) and its edge is 6.4
  points. So the router learned "longer prompt, smaller edge": the weights on character
  count and line count are negative.
- **How coding prompts differ.** On average they sit 1.9 training standard deviations
  above the training mean in character count and 2.5 in line count (both on a log scale).
  Their code indicator sits 9.5 standard deviations above it: about 1% of training prompts
  matched it. Together these push the predicted gain below zero.
- **Interpretation.** A linear model is extrapolating a pattern that held between two
  training benchmarks to a kind of question it never saw. It is not evidence that a router
  without the statistics would transfer. The order would still be uninformative, and that
  model was not chosen in advance, so it is not evaluated here.
- **For workstream C:** these statistics are label-free warning signs. The code indicator
  alone separates coding prompts from everything in training.

### Sensitivity checks

| Check | Result |
|---|---|
| HLE with repaired costs (2,130) | At 3 pp: 50.0% saved, 14.65 points lost (main HLE file: 46.3%, 15.14) |
| LiveCodeBench at list prices | 84.6% saved at every level (recorded costs: 88.8%); loss unchanged |

## Workstream A2: new topics versus new kinds of task

A second router used the same settings and was trained without MMLU-Pro law, history and
philosophy (3,888 training questions and 1,345 validation questions; no near-duplicates
needed removing). It was scored on those subjects (all 498 questions), on coding, math and
HLE, and on the rest of the source pool's test questions.

| Set (A2 router, 3 pp) | n | GPT-5 / Flash accuracy | Sent to Flash | Bill saved (95% CI) | Accuracy lost, pp (95% CI) | Reading |
|---|---:|---:|---:|---:|---:|---|
| Source-pool test, other subjects (reference) | 1,315 | 63.4% / 48.2% | 40.5% | 29.8% (26.0 to 33.4) | 2.59 (1.29 to 3.88) | within the target, clear savings |
| Held-out subjects | 498 | 78.5% / 70.5% | 89.0% | 70.2% (66.7 to 73.7) | 7.03 (3.61 to 10.59) | clearly exceeded |
| LiveCodeBench | 1,055 | 86.4% / 60.0% | 100% | 88.8% (87.3 to 90.2) | 26.45 (23.72 to 29.22) | clearly exceeded |
| Math | 175 | 84.6% / 70.9% | 100% | 54.9% (43.5 to 65.3) | 13.71 (7.51 to 19.89) | clearly exceeded |
| HLE | 1,631 | 26.4% / 8.1% | 82.0% | 48.1% (44.9 to 51.3) | 15.45 (13.30 to 17.50) | clearly exceeded |

Differences at 3 points (independent bootstrap, each set resampled on its own):

| Comparison | Loss difference, pp (95% CI) |
|---|---:|
| Held-out subjects minus reference | +4.44 (0.76 to 8.22) |
| LiveCodeBench minus reference | +23.86 (20.93 to 27.09) |
| Held-out subjects minus LiveCodeBench | −19.42 (−23.71 to −14.95) |

![A2: new topics versus new kinds of task](../results/rq2/logistic/report/fig3_rq2_near_far.png)

- **New kinds of task fail far worse than new topics.** That difference, about 19 points,
  is the clearest A2 result.
- **The held-out subjects lose 4.44 points more than the reference (0.76 to 8.22).** This is
  the declared comparison, and its interval excludes zero. New topics do cost accuracy,
  though far less than new kinds of task.
  - Part of the loss may come from the mix rather than from the topics being new. The
    router's average predicted gain on these subjects (0.073) is close to their real
    average advantage (0.080), so its level is about right. But GPT-5's edge on them is
    small (8 points, against 15 on the reference), so most fall below a cutoff tuned on the
    source mix. 89% went to Flash, and with a weak order (AUC 0.54) that costs about
    7 points.
  - The descriptive check on the subjects' 91 test questions cannot separate the two
    explanations. A router trained with these subjects also sent most of them to Flash
    (82%, against 91% for the A2 router), and both lost 3.30 points. But the interval for
    the difference (−4.44 to 4.44) is too wide to tell anything.
- **By subject** (descriptive; history has 85 questions), at 3 points:
  - law: 7.29 points lost (2.09 to 12.54);
  - history: 4.71 (−3.61 to 13.95);
  - philosophy: 8.00 (3.10 to 13.64).

## Workstream B: a few labelled coding questions

B asks how many labelled coding questions it takes to repair A's router on coding. It
draws `k` labelled questions from LiveCodeBench's train split (633) and scores on its test
split (211), which is never labelled; the validation split is not used. Ten random label
orders (seeds) give nested samples of `k` = 10, 25, 50, 100, 200 and 400. Two ways to use
the labels, both at the 3-point target:

- **Re-tune only the cutoff:** keep A's router and its predicted gains, and choose a new
  cutoff on the `k` labelled questions.
- **Retrain:** fit a new router on the source training questions plus the `k` labelled ones,
  with the cutoff chosen on source validation questions, as A's was.

`k` = 0 is A's router on the same 211 questions: everything to Flash, 88.0% saved, 27.49
points lost. The run reproduced A's published result exactly, and a refit on source
questions alone reproduced A's saved gains exactly, so both arms start from A's router.

Means over the ten seeds at the 3-point target (in brackets, the 95% interval across seeds,
which measures only which questions were labelled; "seeds holding" counts seeds whose router
meets section 8's reading rule on the 211 questions):

| `k` | Re-tune: to Flash | Re-tune: saved | Re-tune: lost (pp) | Holding | Retrain: to Flash | Retrain: saved | Retrain: lost (pp) | Holding |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 41.9% | 37.1% | 11.80 (3.82 to 19.78) | 0 of 10 | 39.6% | 35.8% | 11.56 (2.54 to 20.58) | 2 of 10 |
| 25 | 5.5% | 6.7% | 2.09 (0.45 to 3.72) | 4 of 10 | 4.2% | 4.4% | 2.18 (0.60 to 3.76) | 1 of 10 |
| 50 | 9.8% | 11.7% | 3.65 (1.88 to 5.41) | 6 of 10 | 3.6% | 3.9% | 1.94 (0.43 to 3.45) | 3 of 10 |
| 100 | 13.5% | 16.5% | 5.12 (3.85 to 6.39) | 1 of 10 | 1.4% | 1.4% | 0.76 (−0.27 to 1.78) | 1 of 10 |
| 200 | 10.8% | 14.2% | 4.60 (3.81 to 5.38) | 2 of 10 | 0.7% | 0.4% | 0.28 (−0.04 to 0.61) | 1 of 10 |
| 400 | 11.0% | 14.7% | 4.60 (3.88 to 5.31) | 1 of 10 | 0.1% | 0.1% | 0.05 (−0.06 to 0.15) | 0 of 10 |

![Loss and savings against the number of labelled coding questions, for both arms](../results/rq2/logistic/b_fewshot/report/fig1_rq2_b_learning_curves.png)

**The success rule.** Declared before the run: the smallest `k` at which, across the ten
seeds, the retrained router's loss is shown to be at most 3 points *and* its savings are
shown to be above zero (one-sided bounds at α = 0.05/7 each). No `k` up to 400 qualifies:
from 100 labels on, the loss bound is met (2.13 points at `k` = 100), but the savings bound
is below zero at every `k`. The savings condition was added on review before the run (log
entry 26). Under the original loss-only rule, `k` = 100 would have been reported as a
success, for a router that saves 1.4% on coding.

**What the two arms show.**
- *Re-tuning keeps A's ranking, and the ranking is the problem.* With 50 or more labels, the
  new cutoff sends 10 to 14% of coding questions to Flash and saves 12 to 17%, but those are
  not the right questions: it loses 3.7 to 5.1 points, above the target, and the loss does
  not shrink with more labels. This matches A's diagnostic: even a cutoff chosen in hindsight
  on all coding questions saves at most 12.8% within 3 points.
- *Retraining fixes the level, not the order.* With coding questions in its training data,
  the router learns that coding needs GPT-5, so nearly every coding question clears the
  cutoff. That is safe, but on coding it amounts to always using GPT-5.
- *Ten labels are not enough for either arm.* Results depend on which ten questions were
  labelled: across seeds, losses run from 0 to 27.5 points, some seeds sending everything to
  GPT-5 and others everything to Flash.

## What this means

- **For RQ2:** a prompt-only router's savings do not carry over to kinds of questions it
  never saw. On coding, the primary test, it fails in the worst way: it sends everything to
  the cheap model where the expensive one matters most. The accuracy target set on familiar
  questions gives no protection there.
- **For a company:** a router has to be trained on, or at least checked against, the kinds
  of questions it will serve. When the workload changes, the cutoff alone cannot be trusted.
- **What labels buy (B):** a few hundred labelled coding questions make the router safe on
  coding, by retraining it to send coding to GPT-5, but not cheaper. Re-tuning only the
  cutoff saves a little and still misses the target. For a company, labelling a sample of a
  new kind of question is a good way to find out that the router needs GPT-5 there; it is
  not, with these prompt features, a way to keep saving money on it.
- **For C and C2** (label-free signals and a fall-back rule): the prompt statistics of
  coding questions sit far outside the training range (code indicator 9.5 standard
  deviations above the training mean), so a fall-back rule has a strong, label-free signal
  to work with.

## Limits

- **Not new to the team.** The target benchmarks were seen in RQ1 (development and test).
  The 3-point primary level was chosen after RQ1's results. The A2 router reuses settings
  chosen on development questions that include the held-out subjects. None of this touches
  the transfer router's training questions or its cutoffs (protocol section 8, "What was
  known").
- **The 3-point choice does not drive the coding result.** The primary level was chosen
  after RQ1's results. But on LiveCodeBench the router's decisions are identical at every
  level from 0 to 5 points (all to Flash), so any level would have given the same
  conclusion.
- **One router family.** Only logistic regression was evaluated. The text encoder, which
  reads text differently, was not tested for transfer.
- **Small samples.** Math (175 questions) and the single subjects are small; their results
  are descriptive.
- **The per-set target is demanding.** A cutoff tuned on one mix of questions keeps its
  target only on that mix. Any subset, familiar or not, can exceed it, as the source test
  does slightly at 1 and 2 points.
- **Gross savings only.** As in RQ1, recorded costs are used and the router's own running
  cost is not subtracted.
- **B is a best case for labels.** Its labelled and scored questions come from hash-based
  splits of the same benchmark, not from earlier and later traffic, and B was designed after
  A's result on the same 211 questions was published. Its seed intervals cover only which
  questions were labelled; the 211 scored questions are fixed. The retrained router keeps a
  cutoff chosen on source questions, by design; re-tuning that cutoff on the labels as well
  was not tested.
