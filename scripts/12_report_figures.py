"""Figures for the final report: section 4.2 (exploratory data analysis) and Appendix B.

Every figure is drawn at the width it is printed in the report (5.5 in, the NeurIPS text
width), so its text matches the report's small type instead of being shrunk, and is saved
as a vector PDF for LaTeX plus a PNG preview. The font is STIX, a Times-like face that
ships with matplotlib, to match the report's body text.

Data, read the same way as scripts/10_eda.py:
- per-benchmark views (outcomes, bill and accuracy lead, prompt length, cost per question)
  use all 10,367 eligible corpus questions. They are baseline facts about the two models,
  the same ones the data audit and Table 2 of the report give;
- views that relate a feature of the prompt to the outcome (MMLU-Pro subject, prompt-length
  quarter) use the knowledge pool's training questions only (4,210). That read is written
  to logs/data_access.log.
No model is called. Before anything is drawn, every plotted number is checked against
results/audit/data_audit.json and results/eda/eda_summary.json.

  .venv/bin/python scripts/12_report_figures.py

Writes results/report_figures/*.pdf, *.png and numbers.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from router import data as D, splits as S

OUT = D.ROOT / "results" / "report_figures"
OUT.mkdir(parents=True, exist_ok=True)

# Colours of the repo's other figures: GPT-5 blue, Flash orange, a third series green
# (validated together for colour-blind readers). Greys mark questions where the two
# models get the same result; a dark neutral marks quantities that belong to neither model.
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
BOTH_RIGHT, BOTH_WRONG, NEUTRAL = "#8a8984", "#cfcec8", "#55544f"
INK, INK2, GRID, AXIS = "#191919", "#4d4d4d", "#e7e7e7", "#b8b8b8"
WIDTH = 5.5  # report text width, inches

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

ORDER = ["simpleqa", "mmlupro", "gpqa", "hle", "livecodebench", "aime", "livemathbench"]  # as in Tables 1 and 2
NAMES = {"simpleqa": "SimpleQA", "mmlupro": "MMLU-Pro", "gpqa": "GPQA", "hle": "HLE",
         "livecodebench": "LiveCodeBench", "aime": "AIME", "livemathbench": "LiveMathBench"}
MINUS = "−"


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def mean_ci(v):
    m = float(v.mean())
    se = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0
    return m, m - 1.96 * se, m + 1.96 * se


def style(ax, grid="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=3)


def panel_title(ax, letter, text, y=1.0, x=0.0, dy=0):
    ax.annotate(f"$\\bf{{({letter})}}$ {text}", xy=(x, y), xycoords="axes fraction", xytext=(0, dy),
                textcoords="offset points", ha="left", va="bottom", fontsize=8.5, color=INK)


def save(fig, name):
    for ext, kw in (("pdf", {"metadata": {"CreationDate": None}}), ("png", {"dpi": 220})):  # no timestamp: reruns give identical PDFs
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)


def pct(k, n):
    p = 100 * k / n
    return "<0.1%" if 0 < p < 0.1 else f"{p:.1f}%"


# ===================================================================== data: all questions
rows = [r for r in D.read_paired() if r["eligible"] and r["role"] != "fresh"]
bench = np.array([r["benchmark"] for r in rows])
g = np.array([int(r["strong_score"]) for r in rows])
f = np.array([int(r["cheap_score"]) for r in rows])
gc = np.array([r["strong_cost"] for r in rows], dtype=float)
fc = np.array([r["cheap_cost"] for r in rows], dtype=float)
words = np.array([len(r["prompt"].split()) for r in rows])
y_all = g - f
assert len(rows) == 10367 and set(bench) == set(ORDER)

audit = json.loads((D.ROOT / "results" / "audit" / "data_audit.json").read_text())
eda = json.loads((D.ROOT / "results" / "eda" / "eda_summary.json").read_text())

num = {"n": len(rows), "benchmarks": {}}
masks = {"all": np.ones(len(rows), bool), **{b: bench == b for b in ORDER}}
for key, m in masks.items():
    s = dict(n=int(m.sum()),
             both_right=float(((g == 1) & (f == 1))[m].mean()), only_gpt5=float(((g == 1) & (f == 0))[m].mean()),
             only_flash=float(((g == 0) & (f == 1))[m].mean()), both_wrong=float(((g == 0) & (f == 0))[m].mean()),
             gpt5_cost=float(gc[m].sum()), flash_cost=float(fc[m].sum()),
             bill_share=float(gc[m].sum() / gc.sum()), lead=int(y_all[m].sum()),
             lead_share=float(y_all[m].sum() / y_all.sum()),
             saving_per_answer_given_up=float((gc[m].sum() - fc[m].sum()) / y_all[m].sum()),
             words_p10=float(np.quantile(words[m], .1)), words_median=float(np.median(words[m])),
             words_p90=float(np.quantile(words[m], .9)),
             flash_costlier=int((fc[m] > gc[m]).sum()))
    ratio = gc[m] / fc[m]
    s["cost_ratio_q"] = {str(q): float(np.quantile(ratio, q / 100)) for q in (5, 25, 50, 75, 95)}
    if key == "all":
        num["all"] = s
    else:
        num["benchmarks"][key] = s

# Cross-checks against the audit and the EDA summary (the numbers behind Table 2 and docs/EDA.md).
for b in ORDER:
    s, e, a = num["benchmarks"][b], eda["benchmarks"][b], audit["per_benchmark"][b]
    assert s["n"] == e["n"]
    for k in ("both_right", "only_gpt5", "only_flash", "both_wrong", "words_median", "words_p10", "words_p90"):
        assert close(s[k], e[k]), (b, k)
    assert close(s["gpt5_cost"], a["gpt5_cost"]) and close(s["flash_cost"], a["flash_cost"]), b
    assert s["flash_costlier"] == a["flash_costlier_rows"], b
assert close(num["all"]["gpt5_cost"], audit["corpus"]["gpt5_cost"])
assert num["all"]["flash_costlier"] == audit["corpus"]["flash_costlier_rows"]
for k in ("both_right", "only_gpt5", "only_flash", "both_wrong"):
    assert close(num["all"][k], eda["all"][k]), k

# ======================================================= data: knowledge-pool training only
tab, trows = S.load_rows("report_figures:features_vs_outcome", splits=("train",),
                         benchmarks=tuple(D.SELECTION_POOL), exclude=lambda r: not S.in_source_pool(r))
yv = tab.outcomes.y.astype(float)
tb = tab.benchmark
subj = np.array([r["subject"] or "" for r in trows])
tw = np.array([len(p.split()) for p in tab.prompts])
assert len(tab) == eda["train_source_pool"]["n"] == 4210

mm = tb == "mmlupro"
subjects = sorted(((s_, *mean_ci(yv[mm & (subj == s_)]), int((mm & (subj == s_)).sum())) for s_ in sorted(set(subj[mm]))),
                  key=lambda t: t[1])
ref = {d["subject"]: d for d in eda["mmlupro_subjects_train"]}
for s_, a_, lo, hi, n_ in subjects:
    assert n_ == ref[s_]["n"] and close(a_, ref[s_]["advantage"]) and close(lo, ref[s_]["lo"]), s_
mmlu_mean = float(yv[mm].mean())
num["mmlupro_subjects_train"] = [dict(subject=s_, advantage=a_, lo=lo, hi=hi, n=n_) for s_, a_, lo, hi, n_ in subjects]
num["mmlupro_train_mean_advantage"] = mmlu_mean

quarters = {}
for b in ("simpleqa", "mmlupro"):
    mb = tb == b
    cuts = np.quantile(tw[mb], [0.25, 0.5, 0.75])
    grp = np.digitize(tw[mb], cuts)
    pts = [mean_ci(yv[mb][grp == k]) for k in range(4)]
    ns = [int((grp == k).sum()) for k in range(4)]
    ranges = [(int(tw[mb][grp == k].min()), int(tw[mb][grp == k].max())) for k in range(4)]
    r_ = eda["advantage_by_length_train"][b]
    assert ns == r_["n"] and all(close(p[0], x) for p, x in zip(pts, r_["advantage"])), b
    quarters[b] = dict(cuts=[float(c) for c in cuts], points=pts, n=ns, n_total=int(mb.sum()), mean=float(yv[mb].mean()),
                       word_ranges=ranges)
num["advantage_by_length_train"] = {b: dict(quartile_cuts_words=q["cuts"], word_ranges=q["word_ranges"],
                                            advantage=[p[0] for p in q["points"]], lo=[p[1] for p in q["points"]],
                                            hi=[p[2] for p in q["points"]], n=q["n"], mean=q["mean"])
                                    for b, q in quarters.items()}

# ============================================ Figure 4.2a: outcomes, and where bill and lead sit
fig = plt.figure(figsize=(WIDTH, 2.8))
axA = fig.add_axes([0.155, 0.15, 0.49, 0.62])
axB = fig.add_axes([0.705, 0.15, 0.275, 0.62], sharey=axA)
ypos = {"all": 0.0, **{b: 1.3 + i for i, b in enumerate(ORDER)}}
H = 0.62
parts = [("both_right", "Both right", BOTH_RIGHT, INK), ("only_gpt5", "Only GPT-5 right", BLUE, "white"),
         ("only_flash", "Only Flash right", ORANGE, INK), ("both_wrong", "Both wrong", BOTH_WRONG, INK)]
seg_labels = []
for key in ["all"] + ORDER:
    s = num["all"] if key == "all" else num["benchmarks"][key]
    left = 0.0
    for part, _, col, tcol in parts:
        v = 100 * s[part]
        axA.barh(ypos[key], v, left=left, height=H, color=col, edgecolor="white", linewidth=0.9, zorder=3)
        t = axA.text(left + v / 2, ypos[key], f"{v:.0f}%", ha="center", va="center", fontsize=7, color=tcol, zorder=4)
        seg_labels.append((t, left, left + v, ypos[key]))
        left += v
axA.set_xlim(0, 100)
axA.set_xticks([0, 25, 50, 75, 100])
axA.set_xlabel("Share of questions (%)")
axA.set_yticks([ypos[k] for k in ["all"] + ORDER])
axA.set_yticklabels(["All questions"] + [NAMES[b] for b in ORDER])
axA.get_yticklabels()[0].set_fontweight("bold")
axA.set_ylim(ypos[ORDER[-1]] + 0.55, -0.55)
style(axA, grid=None)
axA.spines["bottom"].set_visible(False)

# measure first: an in-segment label stays only if it fits with padding
fig.canvas.draw()
rend = fig.canvas.get_renderer()
for t, x0, x1, yy in seg_labels:
    px0 = axA.transData.transform((x0, yy))[0]
    px1 = axA.transData.transform((x1, yy))[0]
    if t.get_window_extent(rend).width + 6 > (px1 - px0):
        t.remove()

for b in ORDER:
    s = num["benchmarks"][b]
    for off, v, col in ((-0.17, 100 * s["bill_share"], GREEN), (0.17, 100 * s["lead_share"], BLUE)):
        axB.barh(ypos[b] + off, v, height=0.30, color=col, edgecolor="white", linewidth=0.6, zorder=3)
        if b in ("simpleqa", "hle"):  # label the two rows the text discusses; the axis carries the rest
            axB.text(v + 1.2, ypos[b] + off, f"{v:.0f}%", ha="left", va="center", fontsize=7, color=INK)
axB.set_xlim(0, 60)
axB.set_xticks([0, 20, 40, 60])
axB.set_xlabel("Share of the total (%)")
axB.tick_params(axis="y", labelleft=False)
style(axB, grid="x")
axB.spines["bottom"].set_visible(False)

panel_title(axA, "a", "Which model answers each question correctly", x=-0.29, dy=17)
panel_title(axB, "b", "GPT-5's bill and lead", x=0.0, dy=17)
axA.legend([Patch(color=c) for _, _, c, _ in parts], [n for _, n, _, _ in parts], loc="lower left",
           bbox_to_anchor=(-0.29, 1.025), ncol=4, frameon=False, handlelength=1.0, handleheight=0.9,
           handletextpad=0.4, columnspacing=1.1, borderaxespad=0)
axB.legend([Patch(color=GREEN), Patch(color=BLUE)], ["Bill", "Accuracy lead"], loc="lower left",
           bbox_to_anchor=(0.0, 1.025), ncol=2, frameon=False, handlelength=1.0, handleheight=0.9,
           handletextpad=0.4, columnspacing=1.1, borderaxespad=0)
save(fig, "fig_eda_outcomes")

# ============================================ Figure 4.2b: prompt length; MMLU-Pro subjects
fig = plt.figure(figsize=(WIDTH, 2.6))
axL = fig.add_axes([0.155, 0.17, 0.30, 0.70])
axR = fig.add_axes([0.635, 0.17, 0.345, 0.70])
yb = np.arange(len(ORDER))
for i, b in enumerate(ORDER):
    s = num["benchmarks"][b]
    axL.plot([s["words_p10"], s["words_p90"]], [i, i], color=NEUTRAL, lw=1.6, solid_capstyle="round", zorder=3)
    axL.plot(s["words_median"], i, "o", ms=5.5, color=NEUTRAL, mec="white", mew=1.2, zorder=4)
    if b in ("simpleqa", "livecodebench"):
        axL.text(s["words_p90"] * 1.18, i, f"median {s['words_median']:.0f}", va="center", ha="left", fontsize=7, color=INK2)
axL.set_xscale("log")
axL.set_xlim(5, 2500)
axL.set_xticks([10, 30, 100, 300, 1000])
axL.set_xticklabels(["10", "30", "100", "300", "1,000"])
axL.minorticks_off()
axL.set_yticks(yb)
axL.set_yticklabels([NAMES[b] for b in ORDER])
axL.set_ylim(len(ORDER) - 0.5, -0.5)
axL.set_xlabel("Words in the prompt (log scale)")
style(axL, grid="x")
axL.spines["bottom"].set_visible(False)

ys = np.arange(len(subjects))
axR.axvline(0, color=AXIS, lw=0.8, zorder=1)
axR.axvline(100 * mmlu_mean, color=INK2, lw=0.8, zorder=2)
axR.text(100 * mmlu_mean + 0.4, len(subjects) - 0.1, f"MMLU-Pro average {100 * mmlu_mean:.1f}",
         fontsize=7, color=INK2, va="center", ha="left")
for i, (s_, a_, lo, hi, n_) in enumerate(subjects):
    axR.plot([100 * lo, 100 * hi], [i, i], color=BLUE, lw=1.4, solid_capstyle="round", zorder=3)
    axR.plot(100 * a_, i, "o", ms=5, color=BLUE, mec="white", mew=1.1, zorder=4)
axR.set_yticks(ys)
axR.set_yticklabels([s_.capitalize() for s_, *_ in subjects])
axR.set_ylim(-0.6, len(subjects) + 0.25)
axR.set_xlim(-8, 19)
axR.set_xticks([-5, 0, 5, 10, 15])
axR.set_xticklabels([f"{MINUS}5", "0", "5", "10", "15"])
axR.set_xlabel("Extra correct answers per 100 questions")
style(axR, grid="x")
axR.spines["bottom"].set_visible(False)
panel_title(axL, "a", "Prompt length by benchmark", y=1.03, x=-0.47)
panel_title(axR, "b", "GPT-5's advantage by MMLU-Pro subject", y=1.03, x=-0.27)
save(fig, "fig_eda_prompts")

# ============================================ Appendix: advantage by prompt-length quarter
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1), sharey=True)
fig.subplots_adjust(left=0.1, right=0.985, top=0.84, bottom=0.2, wspace=0.08)
for ax, b, letter in zip(axes, ("simpleqa", "mmlupro"), "ab"):
    q = quarters[b]
    ax.axhline(100 * q["mean"], color=INK2, lw=0.8, zorder=1)
    for k, (a_, lo, hi) in enumerate(q["points"]):
        ax.plot([k, k], [100 * lo, 100 * hi], color=BLUE, lw=1.4, solid_capstyle="round", zorder=3)
        ax.plot(k, 100 * a_, "o", ms=5, color=BLUE, mec="white", mew=1.1, zorder=4)
    rng = [f"{lo}–{hi}" for lo, hi in q["word_ranges"]]
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"shortest quarter\n{rng[0]} words", f"second\n{rng[1]}", f"third\n{rng[2]}",
                        f"longest quarter\n{rng[3]}"], fontsize=7)
    ax.set_xlim(-0.5, 3.5)
    style(ax, grid="y")
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    panel_title(ax, letter, f"{NAMES[b]} (n = {q['n_total']:,})", y=1.03)
axes[0].set_ylim(0, 28)
axes[0].set_ylabel("Extra correct answers\nper 100 questions")
save(fig, "fig_appendix_length_quarters")

# ============================================ Appendix: cost per question, GPT-5 / Flash
fig = plt.figure(figsize=(WIDTH, 2.35))
ax = fig.add_axes([0.155, 0.19, 0.60, 0.78])
for i, b in enumerate(ORDER):
    q = num["benchmarks"][b]["cost_ratio_q"]
    ax.plot([q["5"], q["95"]], [i, i], color=BOTH_RIGHT, lw=1.0, zorder=2, solid_capstyle="butt")
    ax.barh(i, q["75"] - q["25"], left=q["25"], height=0.5, color=BOTH_WRONG, edgecolor="none", zorder=3)
    ax.plot([q["50"], q["50"]], [i - 0.25, i + 0.25], color=INK, lw=1.4, zorder=4)
ax.axvline(1, color=INK2, lw=0.8, zorder=1)
ax.text(1.08, -0.62, "equal cost", fontsize=7, color=INK2, ha="left", va="center")
ax.set_xscale("log")
ax.set_xlim(0.1, 1000)
ax.set_xticks([0.1, 1, 10, 100, 1000])
ax.set_xticklabels(["0.1", "1", "10", "100", "1,000"])
ax.minorticks_off()
ax.set_yticks(range(len(ORDER)))
ax.set_yticklabels([NAMES[b] for b in ORDER])
ax.set_ylim(len(ORDER) - 0.5, -0.9)
ax.set_xlabel("GPT-5's cost divided by Flash's, per question (log scale)")
style(ax, grid="x")
ax.spines["bottom"].set_visible(False)
ax2 = fig.add_axes([0.77, 0.19, 0.215, 0.78], sharey=ax)
ax2.axis("off")
ax2.text(0.0, -0.62, "Flash costlier", fontsize=7, color=INK2, ha="left", va="center", fontweight="bold")
for i, b in enumerate(ORDER):
    s = num["benchmarks"][b]
    ax2.text(0.0, i, f"{s['flash_costlier']:,} ({pct(s['flash_costlier'], s['n'])})",
             fontsize=7.5, color=INK, ha="left", va="center")
save(fig, "fig_appendix_cost_ratio")

(OUT / "numbers.json").write_text(json.dumps(num, indent=2))
a = num["all"]
print(f"all: same result {100 * (a['both_right'] + a['both_wrong']):.1f}%  only GPT-5 {100 * a['only_gpt5']:.1f}%  "
      f"only Flash {100 * a['only_flash']:.1f}%  lead {a['lead']} questions")
for b in ORDER:
    s = num["benchmarks"][b]
    print(f"{NAMES[b]:14} bill {100 * s['bill_share']:5.1f}%  lead {100 * s['lead_share']:5.1f}%  "
          f"$ per answer given up {s['saving_per_answer_given_up']:.3f}  median ratio {s['cost_ratio_q']['50']:.1f}  "
          f"Flash costlier {s['flash_costlier']}")
print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
