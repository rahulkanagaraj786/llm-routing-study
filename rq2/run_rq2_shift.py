"""RQ2 workstreams C and C2: shifting workloads, warning signs that need no labels, and a
fall-back rule (docs/PROTOCOL.md section 8, log entry 28).

  python rq2/run_rq2_shift.py <model> --plan
  python rq2/run_rq2_shift.py <model> --dry-run        # rehearsal on source-pool development questions
  python rq2/run_rq2_shift.py <model> --unlock-final   # ONCE; refuses if a C sealed read is on record

Uses A's frozen router as it stands: its saved gains and its saved cutoffs.
Phase 1 needs no outcome. It refits A's router on the source training questions (for its
vocabulary and its gains on source validation questions) and checks the refit against A's
saved gains; computes each question's unseen-word rate; sets the C2 threshold and the alarm
bounds on source validation questions; draws the mixed batches and computes their signals and
alarms; and writes all of it to files.
Phase 2 reads the outcomes (four sealed reads in the real run) and scores loss and savings with
and without the fall-back rule.

Output: results/rq2/<model>/c_shift/ (rehearsal: results/rq2_dryrun/<model>/c_shift/).
"""
import sys, csv, json, hashlib
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from router import data as D, splits as S, policy as P, registry, runlog

DESIGN_SETTLED = True
SHARES = (0.0, 0.025, 0.05, 0.10, 0.25, 0.50, 1.0)   # share of coding questions in a batch
N_BATCHES, N_CALIB, SEED = 1000, 2000, 221
ALARM_PCT = (0.5, 99.5)          # two-sided alarm bounds: about 1% false alarms per signal
C2_PCT = 95.0                    # C2: unfamiliar if above the 95th percentile on source validation
PRIMARY = "3"
C2_SHARE = 0.25                  # the mixed share named in C2's success rule
DETECT_FRAC = 0.90               # "flags at least 90% of batches"
REFIT_ATOL = 1e-9
SIGNALS = ("mean_gain", "flash_share", "unseen_word_rate", "mean_log_words")
N_SEALED_LOADS = 4

args = sys.argv[1:]
pos = [a for a in args if not a.startswith("--")]
if len(pos) != 1:
    sys.exit(__doc__)
family = pos[0]
registry.check(family)
DRY, UNLOCK, PLAN = "--dry-run" in args, "--unlock-final" in args, "--plan" in args
if DRY + UNLOCK + PLAN != 1:
    sys.exit("choose exactly one of --plan, --dry-run or --unlock-final")
if not DESIGN_SETTLED:
    sys.exit("RQ2 C/C2 design not settled. See docs/PROTOCOL.md section 8.")
BATCH = 80 if DRY else 200

POOL = tuple(D.SELECTION_POOL)
ALL_SPLITS = ("train", "val", "test")
A_DIR = D.ROOT / "results" / "rq2" / family
A_CUT = A_DIR / "cutoffs_rq2_transfer.json"
# scored set -> (A's prediction file, benchmarks, splits), exactly as A loaded them
SETS = {"source_test": ("source_pool_locked_test", POOL, ("test",)),
        "code": ("code", ("livecodebench",), ALL_SPLITS),
        "math": ("math", ("aime", "livemathbench"), ALL_SPLITS),
        "hle": ("hle", ("hle",), ALL_SPLITS)}
FAMILIAR, NEW = "source_test", "code"          # C mixes NEW into FAMILIAR
OUT = D.ROOT / "results" / ("rq2_dryrun" if DRY else "rq2") / family / "c_shift"
RESULT_FILE = OUT / "final_results_rq2_c.json"
LABEL_FREE_FILE = OUT / "label_free_rq2_c.json"
BATCH_FILE = OUT / "batches_rq2_c.csv"
READ_TAG = f"final:rq2_c:{family}:"
dev_path = D.ROOT / "results" / "rq2_dev_selection" / family / "summary.json"
out_pool = lambda r: not S.in_source_pool(r)


def load_json(path):
    return json.loads(Path(path).read_text())


def a_pred_file(name):
    return A_DIR / f"predictions_rq2_transfer__{name}.csv"


def read_a(name):
    """A's saved qids and gains for one scored set, in the file's order."""
    with open(a_pred_file(name)) as f:
        rec = list(csv.DictReader(f))
    return [r["qid"] for r in rec], np.array([float(r["gain"]) for r in rec])


def c_sealed_reads():
    """All sealed reads in this machine's access log, and those made for C and C2."""
    lines = S.ACCESS_LOG.read_text().splitlines() if S.ACCESS_LOG.exists() else []
    sealed = [ln for ln in lines if "unlock_final=True" in ln]
    return sealed, [ln for ln in sealed if ln.split("\t")[1].startswith(READ_TAG)]


def unseen_word_rate(prompts, cv) -> np.ndarray:
    """Share of a prompt's words (the router's own tokenizer, lowercased) that are not
    single-word entries of the router's vocabulary; 0 for a prompt with no words."""
    tok, pre = cv.build_tokenizer(), cv.build_preprocessor()
    words = {t for t in cv.vocabulary if " " not in t}
    out = np.zeros(len(prompts))
    for i, p in enumerate(prompts):
        toks = tok(pre(p))
        out[i] = float(np.mean([t not in words for t in toks])) if toks else 0.0
    return out


def log_words(prompts) -> np.ndarray:
    return np.array([np.log1p(len(p.split())) for p in prompts])


def draw(n_fam: int, n_new: int, share: float, n: int, rng) -> np.ndarray:
    """n batches of BATCH questions: indices into [familiar..., new...]."""
    k = int(round(share * BATCH))
    fam = np.array([rng.choice(n_fam, BATCH - k, replace=False) for _ in range(n)]).reshape(n, BATCH - k)
    new = np.array([rng.choice(n_new, k, replace=False) for _ in range(n)]).reshape(n, k)
    return np.hstack([fam, n_fam + new]).astype(int)


def batch_signals(idx, gain, flash3, rate, lw) -> dict:
    return dict(mean_gain=gain[idx].mean(1), flash_share=flash3[idx].mean(1),
                unseen_word_rate=rate[idx].mean(1), mean_log_words=lw[idx].mean(1))


def summary(v) -> dict:
    return dict(mean=float(np.mean(v)), middle95=[float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))])


def reading(m: dict, b: dict, a: float) -> dict:
    """The reading rule of PROTOCOL section 8 (as in A)."""
    loss, lo, slo = m["accuracy_loss_pp"], b["accuracy_loss_pp_ci95"][0], b["gross_savings_pct_ci95"][0]
    within = loss <= a + 1e-9
    acc = "within the target" if within else ("clearly exceeded" if lo > a + 1e-9 else "exceeded, not clearly")
    return dict(accuracy=acc, savings="clear savings" if slo > 0 else "no clear savings", holds=bool(within and slo > 0))


def brief(m: dict, b: dict, a: float) -> dict:
    return dict(gross_savings_pct=m["gross_savings_pct"], accuracy_loss_pp=m["accuracy_loss_pp"],
                sent_to_flash=m["cheap_fraction"], gross_savings_pct_ci95=b["gross_savings_pct_ci95"],
                accuracy_loss_pp_ci95=b["accuracy_loss_pp_ci95"], reading=reading(m, b, a))


def sha_of(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(rows)


# ---------------------------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------------------------
if PLAN:
    a_cut = load_json(A_CUT)
    man = S.read_manifest()
    _, prior = c_sealed_reads()
    print("RQ2 workstreams C and C2 preflight (reads no outcome)")
    paired = D.read_paired()
    for name, (fname, bench, splits) in SETS.items():
        qids, _ = read_a(fname)
        excl = out_pool if name == FAMILIAR else None
        planned = {r["qid"] for r in S._select(paired, man, splits, bench, False, excl)}
        print(f"  {name:12s} A's saved gains: {len(qids):5d}   rows the loader will return: {len(planned):5d}   "
              f"same questions: {set(qids) == planned}")
    print(f"  A's 3-point cutoff: {a_cut[PRIMARY]['cutoff']:.4f}")
    print(f"  shares: {list(SHARES)}  batches of {BATCH}, {N_BATCHES} per share; calibration {N_CALIB}")
    print(f"  C sealed reads already on record: {len(prior)}")
    print(f"  output: {OUT.relative_to(D.ROOT)}")
    sys.exit(0)

if UNLOCK and RESULT_FILE.exists():
    sys.exit(f"{RESULT_FILE.relative_to(D.ROOT)} already exists: C/C2 unlock runs once. Do not delete to rerun.")
if UNLOCK and c_sealed_reads()[1]:
    sys.exit(f"logs/data_access.log already holds a C sealed read ({READ_TAG}...): the unlock runs once, "
             "including after a crash. Do not rerun without a protocol deviation entry.")

# The environment is recorded before any data is loaded (loading appends to the access log).
env, protocol_sha = runlog.env_info(), runlog.protocol_sha256()
config = load_json(dev_path)["final_config"]
man = S.read_manifest()
print(f"model: {family}  study: RQ2-C/C2  settings: {config}  mode: {'DRY RUN' if DRY else 'FINAL'}", flush=True)
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------------------------
# Phase 1: everything that needs no outcome
# ---------------------------------------------------------------------------------------------
if DRY:
    # Source-pool development questions only. GPQA stands in for coding; no sealed row is read.
    tab, folds = S.load_selection_dev(f"rq2_c_dry_run:{family}")
    keep = set(tab.qid)
    rows_by = {r["qid"]: r for r in D.read_paired() if r["qid"] in keep}
    is_gpqa = np.array([rows_by[q]["benchmark"] == "gpqa" for q in tab.qid])
    pick = lambda m: tab.take(np.flatnonzero(m))
    tr, va = pick((folds <= 2) & ~is_gpqa), pick((folds == 3) & ~is_gpqa)
    stand_in = {FAMILIAR: pick((folds == 4) & ~is_gpqa), NEW: pick(is_gpqa)}
    a_router = registry.make(family, config).fit(tr.prompts, tr.outcomes.y, va.prompts, va.outcomes.y)
    a_cut = {f"{a:g}": P.select_cutoff(a_router.predict_gain(va.prompts), va.outcomes, a) for a in P.ALLOWANCES_PP}
    sets = {n: dict(qids=list(t.qid), gain=a_router.predict_gain(t.prompts), prompts=list(t.prompts))
            for n, t in stand_in.items()}
    a_router.release()
else:
    a_cut = load_json(A_CUT)
    paired = D.read_paired()
    by_qid = {r["qid"]: r for r in paired}
    sets, problems = {}, []
    for name, (fname, bench, splits) in SETS.items():
        qids, gain = read_a(fname)
        excl = out_pool if name == FAMILIAR else None
        if {r["qid"] for r in S._select(paired, man, splits, bench, False, excl)} != set(qids):
            problems.append(f"{name}: the loader would not return exactly A's scored questions")
        sets[name] = dict(qids=qids, gain=gain, prompts=[by_qid[q]["prompt"] for q in qids])
    if problems:
        sys.exit("stopped before any sealed read: " + "; ".join(problems))
    S._log_access(f"rq2_c:{family}:prompts_only", "prompt text only, no outcomes; " + ",".join(SETS),
                  sum(len(s["qids"]) for s in sets.values()))
    tr, _ = S.load_rows(f"{READ_TAG}source_train", splits=("train",), benchmarks=POOL, exclude=out_pool)
    va, _ = S.load_rows(f"{READ_TAG}source_val", splits=("val",), benchmarks=POOL, exclude=out_pool)

# A refit of A's router: its vocabulary, and its gains on source validation questions.
refit = registry.make(family, config).fit(tr.prompts, tr.outcomes.y, va.prompts, va.outcomes.y)
cv = refit.features._cv
check = {n: float(np.max(np.abs(refit.predict_gain(s["prompts"]) - s["gain"]))) for n, s in sets.items()}
cross_check = dict(max_abs_diff_by_set=check, atol=REFIT_ATOL, match=bool(max(check.values()) <= REFIT_ATOL))
val_gain = refit.predict_gain(va.prompts)
refit.release()
print(f"[phase 1] refit reproduces A's saved gains: {cross_check['match']} (max diff {max(check.values()):.1e})", flush=True)

cut3 = float(a_cut[PRIMARY]["cutoff"])
val_rate, val_lw = unseen_word_rate(list(va.prompts), cv), log_words(list(va.prompts))
threshold = float(np.percentile(val_rate, C2_PCT))
for s in sets.values():
    s["rate"], s["log_words"] = unseen_word_rate(s["prompts"], cv), log_words(s["prompts"])
    s["unfamiliar"] = s["rate"] > threshold
    s["flash3"] = ~P.route_strong(s["gain"], cut3)

# alarm bounds from source validation batches only
rng_cal = np.random.default_rng(SEED)
cal_idx = draw(len(va), 0, 0.0, N_CALIB, rng_cal)
cal = batch_signals(cal_idx, val_gain, ~P.route_strong(val_gain, cut3), val_rate, val_lw)
bounds = {k: [float(np.percentile(v, ALARM_PCT[0])), float(np.percentile(v, ALARM_PCT[1]))] for k, v in cal.items()}
alarm = lambda k, v: (v < bounds[k][0]) | (v > bounds[k][1])

# the mixed batches, their signals and their alarms
fam, new = sets[FAMILIAR], sets[NEW]
pool = {k: np.concatenate([fam[k], new[k]]) for k in ("gain", "flash3", "rate", "log_words", "unfamiliar")}
rng = np.random.default_rng(SEED)
batches = {s: draw(len(fam["qids"]), len(new["qids"]), s, N_BATCHES, rng) for s in SHARES}
sig = {s: batch_signals(idx, pool["gain"], pool["flash3"], pool["rate"], pool["log_words"]) for s, idx in batches.items()}
alarms = {s: {k: alarm(k, v) for k, v in sig[s].items()} for s in SHARES}
for s in SHARES:
    alarms[s]["any"] = np.any([alarms[s][k] for k in SIGNALS], axis=0)

label_free = dict(
    note="Computed before any outcome was read (phase 1).",
    mode="dry_run" if DRY else "final", batch_size=BATCH, n_batches=N_BATCHES, n_calibration=N_CALIB, seed=SEED,
    shares=list(SHARES), a_cutoff_3pp=cut3, refit_cross_check=cross_check,
    c2=dict(score="unseen_word_rate", percentile=C2_PCT, threshold=threshold,
            share_flagged_on_source_validation=float(np.mean(val_rate > threshold)), n_source_validation=len(va)),
    alarm_bounds=dict(percentiles=list(ALARM_PCT), bounds=bounds,
                      calibration_alarm_rate={k: float(np.mean(alarm(k, v))) for k, v in cal.items()}),
    sets={n: dict(n=len(s["qids"]), share_unfamiliar=float(np.mean(s["unfamiliar"])),
                  share_sent_to_flash_3pp=float(np.mean(s["flash3"])), mean_gain=float(np.mean(s["gain"])),
                  mean_unseen_word_rate=float(np.mean(s["rate"])), mean_log_words=float(np.mean(s["log_words"])))
          for n, s in sets.items()},
    source_validation=dict(mean_gain=float(np.mean(val_gain)), mean_unseen_word_rate=float(np.mean(val_rate)),
                           mean_log_words=float(np.mean(val_lw))),
    by_share={f"{s:g}": dict(n_new_per_batch=int(round(s * BATCH)),
                             signals={k: summary(v) for k, v in sig[s].items()},
                             alarm_rate={k: float(np.mean(v)) for k, v in alarms[s].items()})
              for s in SHARES},
    batches_sha256=sha_of(*[batches[s] for s in SHARES]),
)
label_free["first_share_flagging_90pct"] = {
    k: next((s for s in SHARES if s > 0 and np.mean(alarms[s][k]) >= DETECT_FRAC), None) for k in (*SIGNALS, "any")}
LABEL_FREE_FILE.write_text(json.dumps(label_free, indent=2) + "\n")
for n, s in sets.items():
    write_csv(OUT / f"scores_rq2_c__{n}.csv", ["qid", "gain", "unseen_word_rate", "log_words", "unfamiliar"],
              [[q, repr(float(g)), f"{r:.6f}", f"{w:.6f}", int(u)]
               for q, g, r, w, u in zip(s["qids"], s["gain"], s["rate"], s["log_words"], s["unfamiliar"])])
write_csv(BATCH_FILE, ["share", "batch", *SIGNALS, *[f"alarm_{k}" for k in (*SIGNALS, "any")]],
          [[f"{s:g}", b, *[f"{sig[s][k][b]:.6f}" for k in SIGNALS], *[int(alarms[s][k][b]) for k in (*SIGNALS, "any")]]
           for s in SHARES for b in range(N_BATCHES)])
print(f"[phase 1] C2 threshold {threshold:.4f} (flags {100 * label_free['c2']['share_flagged_on_source_validation']:.1f}% "
      f"of source validation); wrote {LABEL_FREE_FILE.relative_to(D.ROOT)} and the batch and score files", flush=True)

# ---------------------------------------------------------------------------------------------
# Phase 2: outcomes
# ---------------------------------------------------------------------------------------------
if DRY:
    outcomes = {n: t.outcomes for n, t in stand_in.items()}
else:
    outcomes = {}
    for name, (fname, bench, splits) in SETS.items():
        tab_n, _ = S.load_rows(f"{READ_TAG}{name}", splits=splits, benchmarks=bench, unlock_final=True,
                               exclude=out_pool if name == FAMILIAR else None)
        pos_n = {q: i for i, q in enumerate(tab_n.qid)}
        outcomes[name] = tab_n.outcomes.take(np.array([pos_n[q] for q in sets[name]["qids"]]))

# C2 and A on the pure sets, at every target level
pure = {}
for n, s in sets.items():
    out = outcomes[n]
    groups = np.array([man[q]["cluster_id"] for q in s["qids"]])
    by_a = {}
    for a in P.KEYS:
        d_a = P.route_strong(s["gain"], float(a_cut[a]["cutoff"]))
        d_g = d_a | s["unfamiliar"]
        m_a, m_g = P.evaluate(d_a, out), P.evaluate(d_g, out)
        b_a = P.bootstrap(d_a, out, groups=groups)
        b_g = P.bootstrap(d_g, out, groups=groups, other=d_a)
        by_a[a] = dict(a_router=brief(m_a, b_a, float(a)), guarded=brief(m_g, b_g, float(a)),
                       guarded_minus_a=dict(savings_pct=m_g["gross_savings_pct"] - m_a["gross_savings_pct"],
                                            loss_pp=m_g["accuracy_loss_pp"] - m_a["accuracy_loss_pp"],
                                            savings_pct_ci95=b_g["diff_savings_pct_ci95"],
                                            loss_pp_ci95=b_g["diff_loss_pp_ci95"]),
                       always_gpt5_accuracy=m_a["always_strong_accuracy"],
                       always_flash_accuracy=m_a["always_cheap_accuracy"])
    pure[n] = dict(n=len(s["qids"]), n_groups=int(len(set(groups.tolist()))),
                   share_unfamiliar=float(np.mean(s["unfamiliar"])), by_allowance=by_a)

# C and C2 on the mixed batches, at the 3-point target
o_fam, o_new = outcomes[FAMILIAR], outcomes[NEW]
sc, cc = (np.concatenate([o_fam.strong_correct, o_new.strong_correct]).astype(float),
          np.concatenate([o_fam.cheap_correct, o_new.cheap_correct]).astype(float))
sk, ck = np.concatenate([o_fam.strong_cost, o_new.strong_cost]), np.concatenate([o_fam.cheap_cost, o_new.cheap_cost])
d_a3 = ~pool["flash3"]
d_g3 = d_a3 | pool["unfamiliar"]


def batch_scores(d, idx):
    corr, cost = np.where(d, sc, cc)[idx], np.where(d, sk, ck)[idx]
    loss = 100.0 * (sc[idx].mean(1) - corr.mean(1))
    sav = 100.0 * (1.0 - cost.sum(1) / sk[idx].sum(1))
    return loss, sav


mixed = {}
for s in SHARES:
    row = {}
    for name, d in (("a_router", d_a3), ("guarded", d_g3)):
        loss, sav = batch_scores(d, batches[s])
        row[name] = dict(loss_pp=summary(loss), savings_pct=summary(sav),
                         share_of_batches_above_target=float(np.mean(loss > float(PRIMARY) + 1e-9)),
                         sent_to_flash=float(np.mean(~d[batches[s]])))
    row["alarm_rate"] = label_free["by_share"][f"{s:g}"]["alarm_rate"]
    mixed[f"{s:g}"] = row

crossing = next((s for s in SHARES if s > 0 and mixed[f"{s:g}"]["a_router"]["loss_pp"]["mean"] > float(PRIMARY)), None)
c_headline = dict(
    rule="smallest tested share > 0 whose mean batch loss (A's router, 3 points) exceeds 3 points",
    share=crossing,
    alarm_rate_at_share=(mixed[f"{crossing:g}"]["alarm_rate"] if crossing is not None else None),
    false_alarm_rate_at_share_0=mixed["0"]["alarm_rate"],
    share_of_batches_above_target_at_share_0=mixed["0"]["a_router"]["share_of_batches_above_target"],
    first_share_flagging_90pct=label_free["first_share_flagging_90pct"],
)
g_code = pure[NEW]["by_allowance"][PRIMARY]["guarded"]
g_src = pure[FAMILIAR]["by_allowance"][PRIMARY]["guarded"]
g_mix = mixed[f"{C2_SHARE:g}"]["guarded"]
crit = dict(a_new_set_loss_within_target=bool(g_code["accuracy_loss_pp"] <= float(PRIMARY) + 1e-9),
            b_familiar_set_holds=bool(g_src["reading"]["holds"]),
            c_mixed_batches_within_target_with_savings=bool(g_mix["loss_pp"]["mean"] <= float(PRIMARY) + 1e-9
                                                            and g_mix["savings_pct"]["mean"] > 0))
c2_success = dict(criteria=crit, works=bool(all(crit.values())), named_share=C2_SHARE,
                  note="(a) reading 'within the target, no clear savings' counts as protection, not savings")

results = dict(
    mode="dry_run" if DRY else "final", study="rq2_c", family=family, label=registry.label(family), config=config,
    protocol_sha256=protocol_sha, env=env,
    design=dict(protocol="docs/PROTOCOL.md section 8, log entry 28", rehearsal=DRY, shares=list(SHARES),
                batch_size=BATCH, n_batches=N_BATCHES, primary_allowance_pp=float(PRIMARY), familiar=FAMILIAR,
                new_kind=NEW, c2_named_share=C2_SHARE, detect_fraction=DETECT_FRAC),
    label_free_file=dict(path=str(LABEL_FREE_FILE.relative_to(D.ROOT)), sha256=D.sha256_file(LABEL_FREE_FILE),
                         batches_csv_sha256=D.sha256_file(BATCH_FILE)),
    label_free=label_free, pure_sets=pure, mixed_batches=mixed, c_headline=c_headline, c2_success=c2_success,
)
if not DRY:
    results["a_files"] = dict(cutoffs_sha256=D.sha256_file(A_CUT),
                              predictions_sha256={n: D.sha256_file(a_pred_file(f)) for n, (f, _, _) in SETS.items()})
sealed, mine = c_sealed_reads()
this_run = mine[-N_SEALED_LOADS:] if UNLOCK else []
results["sealed_reads"] = dict(this_run=this_run, earlier_rq2_c_reads_on_this_machine=mine[:len(mine) - len(this_run)],
                               other_sealed_reads_on_this_machine=len(sealed) - len(mine))
RESULT_FILE.write_text(json.dumps(results, indent=2) + "\n")
print(f"wrote {RESULT_FILE.relative_to(D.ROOT)}")
print(f"C headline: share {crossing}; alarm rates there {c_headline['alarm_rate_at_share']}")
print(f"C2: works {c2_success['works']}  {crit}")
for n in sets:
    a_, g_ = pure[n]["by_allowance"][PRIMARY]["a_router"], pure[n]["by_allowance"][PRIMARY]["guarded"]
    print(f"  {n:12s} unfamiliar {100 * pure[n]['share_unfamiliar']:5.1f}%  A: saved {a_['gross_savings_pct']:5.1f}% "
          f"lost {a_['accuracy_loss_pp']:5.2f}  guarded: saved {g_['gross_savings_pct']:5.1f}% lost {g_['accuracy_loss_pp']:5.2f}")
