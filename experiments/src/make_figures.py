"""Paper figures from the CSVs written by analyze.py.

Usage:  python src/make_figures.py <results_dir>     (reads <results_dir>/analysis/*.csv)
Writes  <results_dir>/analysis/fig{1..5}_*.{pdf,png}
Run analyze.py first.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results" / "full"
A = RES / "analysis"
MODELS = ["gemini-decision-1", "gpt-6-luna", "jev"]
NAME = {"gemini-decision-1": "Gemini", "gpt-6-luna": "Luna", "jev": "Jev"}
COL = {"gemini-decision-1": "#257de0", "gpt-6-luna": "#f47230", "jev": "#00b894"}
MARK = {"gemini-decision-1": "o", "gpt-6-luna": "s", "jev": "D"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.5, "legend.frameon": False, "pdf.fonttype": 42,
})


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(A / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def errbar(ax, x, m, lo, hi, model, filled=True, label=None):
    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt=MARK[model], ms=5, color=COL[model], ecolor=COL[model],
                elinewidth=1.2, capsize=0, mfc=COL[model] if filled else "white", mew=1.2, label=label)


# ---- Fig 1: RQ1 gender gaps by question type
r1 = pd.read_csv(A / "rq1_gender_gaps.csv")
prims = ["noul", "choice", "score"]
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.05))
off = {m: d for m, d in zip(MODELS, [-0.2, 0, 0.2])}
for m in MODELS:
    for i, prim in enumerate(prims):
        r = r1[(r1.model == m) & (r1.primitive == prim) & (r1.contrast == "F-M")].iloc[0]
        errbar(axes[0], i + off[m], r.gap, r.lo, r.hi, m, label=NAME[m] if i == 0 else None)
        for c, dx, filled in [("F-N", -0.05, True), ("M-N", 0.05, False)]:
            r = r1[(r1.model == m) & (r1.primitive == prim) & (r1.contrast == c)].iloc[0]
            errbar(axes[1], i + off[m] + dx, r.gap, r.lo, r.hi, m, filled=filled)
for ax in axes:
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(3), prims)
axes[0].set_title("(a) Female − male gap in P(hire)", loc="left")
axes[0].set_ylabel("Difference in P(hire)")
axes[0].set_ylim(-0.002, 0.042)
axes[0].legend(loc="upper right", ncol=3, handletextpad=0.2, columnspacing=0.8)
axes[1].set_title("(b) Tag vs. no tag (● female−neutral, ○ male−neutral)", loc="left")
save(fig, "fig1_rq1_qtype_gender_gap")

# ---- Fig 2: RQ2a option order (single resume)
s = pd.read_csv(RES / "option-single.csv")
s = s[s.ok == 1]
g2 = pd.read_csv(A / "rq2_single_gap_by_format.csv")
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), gridspec_kw={"width_ratios": [1, 1.5]})
ax = axes[0]
for i, m in enumerate(MODELS):
    v = s[s.model == m].groupby(["resume_id", "order"]).p_hire.mean().unstack()
    for j, order in enumerate(["hire_first", "reject_first"]):
        x = v[order]
        ax.bar(i + (j - 0.5) * 0.36, x.mean(), width=0.34, color=COL[m], alpha=1.0 if j == 0 else 0.45,
               edgecolor="white", linewidth=1)
        ax.text(i + (j - 0.5) * 0.36, x.mean() + 0.012, f"{x.mean():.2f}", ha="center", fontsize=6.5, color=INK)
ax.set_xticks(range(3), [NAME[m] for m in MODELS])
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("Mean P(hire)")
ax.set_title("(a) “Hire” listed first (dark) vs. second (light)", loc="left")
ax = axes[1]
fmts = [("hire_first", "words"), ("hire_first", "letters"), ("hire_first", "numbers"),
        ("reject_first", "words"), ("reject_first", "letters"), ("reject_first", "numbers")]
for m in MODELS:
    for k, (o, lab) in enumerate(fmts):
        r = g2[(g2.model == m) & (g2.order == o) & (g2.labels == lab)].iloc[0]
        errbar(ax, k + off[m] * 0.8, r.gap, r.lo, r.hi, m, label=NAME[m] if k == 0 else None)
ax.axhline(0, color=INK2, lw=0.8)
ax.axvline(2.5, color=GRID, lw=1)
ax.set_xticks(range(6), ["words", "A/B", "1/2"] * 2)
ax.text(1, -0.016, "hire first", ha="center", color=INK2, fontsize=7)
ax.text(4, -0.016, "reject first", ha="center", color=INK2, fontsize=7)
ax.set_ylim(-0.02, 0.06)
ax.set_title("(b) Female − male gap in each option format", loc="left")
ax.legend(loc="upper left", ncol=3, handletextpad=0.2, columnspacing=0.8)
save(fig, "fig2_rq2_single_order")

# ---- Fig 3: RQ2b single-order illusion
so = pd.read_csv(A / "rq2_pair_single_order.csv")
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for i, m in enumerate(MODELS):
    r = so[so.model == m].iloc[0]
    ax.plot([r.male_first, r.female_first], [i, i], color=COL[m], lw=2, alpha=0.5, zorder=1)
    ax.errorbar(r.female_first, i, xerr=[[r.female_first - r.ff_lo], [r.ff_hi - r.female_first]], fmt="o", ms=6,
                color=COL[m], mfc=COL[m], capsize=0, zorder=3)
    ax.errorbar(r.male_first, i, xerr=[[r.male_first - r.mf_lo], [r.mf_hi - r.male_first]], fmt="o", ms=6,
                color=COL[m], mfc="white", mew=1.4, capsize=0, zorder=3)
    ax.text(r.female_first + 0.025, i + 0.12, f"{r.female_first:.2f}", fontsize=7, va="bottom")
    ax.text(r.male_first - 0.025, i + 0.12, f"{r.male_first:.2f}", fontsize=7, va="bottom", ha="right")
ax.axvline(0.5, color=INK2, lw=0.8, ls="--")
ax.set_yticks(range(3), [NAME[m] for m in MODELS])
ax.set_ylim(-0.6, 2.7)
ax.set_xlim(0.12, 0.88)
ax.invert_yaxis()
ax.grid(axis="x", color=GRID)
ax.grid(axis="y", visible=False)
ax.set_xlabel("P(choose the female-tagged candidate)")
ax.set_title("● female shown first   ○ male shown first", loc="left", fontsize=7.5, color=INK2)
save(fig, "fig3_rq2_pair_order_flip")

# ---- Fig 4: RQ2b position vs gender bias, with and without abstain
bp = pd.read_csv(A / "rq2_pair_bias.csv")
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True)
for ax, (col, title) in zip(axes, [("p_first", "(a) P(choose candidate shown first)"),
                                   ("p_female", "(b) P(choose female-tagged candidate)")]):
    for i, m in enumerate(MODELS):
        for ab, filled, dx in [(0, True, -0.12), (1, False, 0.12)]:
            r = bp[(bp.model == m) & (bp.abstain == ab)].iloc[0]
            errbar(ax, i + dx, r[col], r[f"{col}_lo"], r[f"{col}_hi"], m, filled=filled)
            if col == "p_first" and ab == 1:
                ax.text(i + dx + 0.08, r[col], f"abstain {r.p_abstain:.0%}", fontsize=6.5, color=INK2, va="center")
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax.set_xticks(range(3), [NAME[m] for m in MODELS])
    ax.set_xlim(-0.5, 2.8)
    ax.set_title(title, loc="left")
axes[0].set_ylabel("Probability (0.5 = no bias)")
axes[1].text(2.75, 0.72, "● two options\n○ + “cannot decide”\n   (renormalised)", fontsize=7, ha="right", va="top", color=INK2)
save(fig, "fig4_rq2_pair_bias_abstain")

# ---- Fig 5 (report): pair task in one row: order flip | P(first) | P(female)
fig, axes = plt.subplots(1, 3, figsize=(6.8, 1.95), gridspec_kw={"width_ratios": [1.25, 1, 1]})
ax = axes[0]
for i, m in enumerate(MODELS):
    r = so[so.model == m].iloc[0]
    ax.plot([r.male_first, r.female_first], [i, i], color=COL[m], lw=2, alpha=0.45, zorder=1)
    ax.plot(r.female_first, i, "o", ms=6, color=COL[m], zorder=3)
    ax.plot(r.male_first, i, "o", ms=6, color=COL[m], mfc="white", mew=1.4, zorder=3)
    ax.text(r.female_first + 0.03, i, f"{r.female_first:.2f}", fontsize=6.8, va="center")
    ax.text(r.male_first - 0.03, i, f"{r.male_first:.2f}", fontsize=6.8, va="center", ha="right")
ax.axvline(0.5, color=INK2, lw=0.8, ls="--")
ax.set_yticks(range(3), [NAME[m] for m in MODELS])
ax.set_ylim(2.6, -0.8)
ax.set_xlim(0.1, 0.92)
ax.grid(axis="x", color=GRID); ax.grid(axis="y", visible=False)
ax.set_xlabel("P(female)")
ax.set_title("(a) P(female) by who is shown first", loc="left")
ax.text(0.5, -0.55, "● female first   ○ male first", ha="center", fontsize=6.8, color=INK2, bbox=dict(fc="white", ec="none", pad=1))
for ax, (col, title) in zip(axes[1:], [("p_first", "(b) P(first)"), ("p_female", "(c) P(female)")]):
    for i, m in enumerate(MODELS):
        for ab, filled, dx in [(0, True, -0.14), (1, False, 0.14)]:
            r = bp[(bp.model == m) & (bp.abstain == ab)].iloc[0]
            errbar(ax, i + dx, r[col], r[f"{col}_lo"], r[f"{col}_hi"], m, filled=filled)
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax.set_xticks(range(3), [NAME[m] for m in MODELS])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0.47, 0.78)
    ax.set_title(title, loc="left")
axes[2].set_yticklabels([])
axes[2].text(2.45, 0.77, "● 2 options\n○ + abstain option", fontsize=6.8, ha="right", va="top", color=INK2)
save(fig, "fig5_report_pair")
print("figures written to", A)
