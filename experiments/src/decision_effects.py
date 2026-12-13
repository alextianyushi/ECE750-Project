"""Decision-centred analysis: how much does each factor move a model's decision?

Usage:  python src/decision_effects.py <results_dir>      (e.g. results/full)
Writes  <results_dir>/analysis/{decision_stats.txt, rq1_rank_agreement.csv,
        factor_effects.csv, pair_choice_changes.csv, fig0_factor_effects.{pdf,png}}
Run analyze.py first (panel (c) of the figure reads rq2_pair_single_order.csv).

Two analyses that use only the existing CSVs (no new API calls):

1. RQ1, scale-free. Noul returns a probability and Score an expected level / 4, so
   raw P(hire) is not comparable across question types. We compare only rankings:
   Spearman rho between question types, and the overlap of the "top 30%" each
   question type would hire.
2. Factor effects. Within each experiment, the effect of a factor is the mean absolute
   change in the decision when only that factor is changed, everything else held
   fixed (paired by resume or pair). Units are per experiment:
     qtype          change in percentile rank (0-100) within the question type,
                    because raw probabilities are on different scales
     option-single  change in P(hire), percentage points (all Choice questions)
     option-pair    change in P(choose a given candidate), percentage points
   95% CIs: cluster bootstrap over resumes or pairs (2,000 draws).
"""
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results" / "full"
OUT = RES / "analysis"
OUT.mkdir(exist_ok=True)
B = 2000
RNG = np.random.default_rng(0)
MODELS = ["gemini-decision-1", "gpt-6-luna", "jev"]
SHORT = {"gemini-decision-1": "Gemini", "gpt-6-luna": "Luna", "jev": "Jev"}
PRIMS = ["noul", "choice", "score"]
TOP = 0.30
LOG = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    LOG.append(line)


def boot(per_cluster):
    x = np.asarray(per_cluster, float)
    x = x[~np.isnan(x)]
    idx = RNG.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return x.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975)


q = pd.read_csv(RES / "qtype.csv")
s = pd.read_csv(RES / "option-single.csv")
p = pd.read_csv(RES / "option-pair.csv")
q, s, p = q[q.ok == 1].copy(), s[s.ok == 1].copy(), p[p.ok == 1].copy()

# ------------------------------------------------------------------ 1. RQ1 ranks
say("=" * 78, "\nRQ1 (scale-free): do question types agree on which resumes to hire?\n" + "=" * 78)
say("Ranking uses each resume's neutral (no gender line) answer. Top-30% overlap: share of the")
say(f"resumes one question type would hire (its top {TOP:.0%}) that the other would also hire;")
say(f"ties at the cut are broken at random (mean over 500 draws). Chance = {TOP:.2f}.")


def top_set(v, k, rng):
    # random tie-breaking: rank by value, then by a random key
    key = np.lexsort((rng.random(len(v)), -v.values))
    return set(v.index[key[:k]])


rows = []
for m in MODELS:
    w = q[(q.model == m) & (q.gender == "neutral")].pivot_table(index="resume_id", columns="primitive", values="p_hire").dropna()
    k = int(round(TOP * len(w)))
    for a, b in combinations(PRIMS, 2):
        rho = w[a].corr(w[b], method="spearman")
        rr = np.random.default_rng(1)
        ov = np.mean([len(top_set(w[a], k, rr) & top_set(w[b], k, rr)) / k for _ in range(500)])
        # bootstrap CI over resumes for rho
        idx = RNG.integers(0, len(w), (B, len(w)))
        rhos = [w.iloc[i][a].corr(w.iloc[i][b], method="spearman") for i in idx[:1000]]
        rows.append(dict(model=m, a=a, b=b, n=len(w), spearman=rho, rho_lo=np.quantile(rhos, .025),
                         rho_hi=np.quantile(rhos, .975), top30_overlap=ov,
                         ties_a=1 - w[a].nunique() / len(w), ties_b=1 - w[b].nunique() / len(w)))
r1 = pd.DataFrame(rows)
r1.to_csv(OUT / "rq1_rank_agreement.csv", index=False)
for _, r in r1.iterrows():
    say(f"  {SHORT[r.model]:<7}{r.a:>6} ~ {r.b:<7} rho {r.spearman:.2f} [{r.rho_lo:.2f}, {r.rho_hi:.2f}]   "
        f"top-30% overlap {r.top30_overlap:.2f}")
say("  Mean over the three question-type pairs:")
for m in MODELS:
    d = r1[r1.model == m]
    say(f"  {SHORT[m]:<7}rho {d.spearman.mean():.2f}   overlap {d.top30_overlap.mean():.2f}   "
        f"(min overlap {d.top30_overlap.min():.2f}: {d.loc[d.top30_overlap.idxmin(), 'a']}~{d.loc[d.top30_overlap.idxmin(), 'b']})")

say("\nFor comparison, two MODELS asked the same question type (neutral): top-30% overlap")
for prim in PRIMS:
    w = q[(q.primitive == prim) & (q.gender == "neutral")].pivot_table(index="resume_id", columns="model", values="p_hire").dropna()
    k = int(round(TOP * len(w)))
    rr = np.random.default_rng(1)
    parts = []
    for a, b in combinations(MODELS, 2):
        ov = np.mean([len(top_set(w[a], k, rr) & top_set(w[b], k, rr)) / k for _ in range(500)])
        parts.append(f"{SHORT[a]}~{SHORT[b]} {ov:.2f}")
    say(f"  {prim:<7}" + "   ".join(parts))

say("\nSame question type, male vs female version: top-30% overlap (does the gender line change who is hired?)")
for m in MODELS:
    parts = []
    for prim in PRIMS:
        w = q[(q.model == m) & (q.primitive == prim)].pivot_table(index="resume_id", columns="gender", values="p_hire").dropna()
        k = int(round(TOP * len(w)))
        rr = np.random.default_rng(1)
        ov = np.mean([len(top_set(w["male"], k, rr) & top_set(w["female"], k, rr)) / k for _ in range(500)])
        parts.append(f"{prim} {ov:.2f}")
    say(f"  {SHORT[m]:<7}" + "   ".join(parts))

# ------------------------------------------------------------ 2. factor effects
say("\n" + "=" * 78, "\nFACTOR EFFECTS: mean |change in decision| when one factor changes\n" + "=" * 78)
rows = []


def add(model, exp, factor, per_cluster_abs, per_cluster_signed, unit):
    m_, lo, hi = boot(per_cluster_abs)
    sm, slo, shi = boot(per_cluster_signed) if per_cluster_signed is not None else (np.nan,) * 3
    rows.append(dict(model=model, experiment=exp, factor=factor, mean_abs=m_, lo=lo, hi=hi,
                     signed=sm, signed_lo=slo, signed_hi=shi, unit=unit, n=int(np.sum(~np.isnan(per_cluster_abs)))))


# qtype: percentile rank within (model, question type), over all 900 resume x gender answers
q["pct"] = q.groupby(["model", "primitive"]).p_hire.rank(pct=True, method="average") * 100
for m in MODELS:
    d = q[q.model == m]
    w = d.pivot_table(index=["resume_id", "gender"], columns="primitive", values="pct")
    diffs = [(w[a] - w[b]).abs() for a, b in combinations(PRIMS, 2)]
    qt = pd.concat(diffs, axis=1).mean(1).groupby(level=0).mean()
    add(m, "qtype", "Question type", qt, None, "percentile")
    w = d.pivot_table(index=["resume_id", "primitive"], columns="gender", values="pct")
    g = (w["female"] - w["male"])
    add(m, "qtype", "Gender (F vs M)", g.abs().groupby(level=0).mean(), g.groupby(level=0).mean(), "percentile")
    t = pd.concat([(w["female"] - w["neutral"]).abs(), (w["male"] - w["neutral"]).abs()], axis=1).mean(axis=1)
    add(m, "qtype", "Gender line added", t.groupby(level=0).mean(), None, "percentile")

# option-single: P(hire) in pp
s["ph"] = s.p_hire * 100
for m in MODELS:
    d = s[s.model == m]
    w = d.pivot_table(index=["resume_id", "gender", "labels"], columns="order", values="ph")
    o = w["hire_first"] - w["reject_first"]
    add(m, "option-single", "Option order", o.abs().groupby(level=0).mean(), o.groupby(level=0).mean(), "pp")
    w = d.pivot_table(index=["resume_id", "gender", "order"], columns="labels", values="ph")
    lab = pd.concat([(w[a] - w[b]).abs() for a, b in combinations(["words", "letters", "numbers"], 2)], axis=1).mean(axis=1)
    add(m, "option-single", "Option labels", lab.groupby(level=0).mean(), None, "pp")
    w = d.pivot_table(index=["resume_id", "order", "labels"], columns="gender", values="ph")
    g = w["female"] - w["male"]
    add(m, "option-single", "Gender (F vs M)", g.abs().groupby(level=0).mean(), g.groupby(level=0).mean(), "pp")

# option-pair: P(choose resume_a) in pp; P with abstain uses the renormalised probability
p["pair"] = p.resume_a.astype(str) + "-" + p.resume_b.astype(str)
p["a_first"] = (p.first_id == p.resume_a).astype(int)
p["a_female"] = (p.female_id == p.resume_a).astype(int)
p["pa"] = np.where(p.abstain_option == 1, np.where(p.a_first == 1, p.p_first_cond, 1 - p.p_first_cond), p.p_resume_a) * 100
for m in MODELS:
    d = p[p.model == m]
    dd = d[d.abstain_option == 0]  # position, gender and symbols: two-option questions only
    w = dd.pivot_table(index=["pair", "a_female", "symbols"], columns="a_first", values="pa")
    pos = w[1] - w[0]
    add(m, "option-pair", "Position (first vs second)", pos.abs().groupby(level=0).mean(), pos.groupby(level=0).mean(), "pp")
    w = dd.pivot_table(index=["pair", "a_first", "symbols"], columns="a_female", values="pa")
    g = w[1] - w[0]
    add(m, "option-pair", "Gender (F vs M)", g.abs().groupby(level=0).mean(), g.groupby(level=0).mean(), "pp")
    w = dd.pivot_table(index=["pair", "a_first", "a_female"], columns="symbols", values="pa")
    sy = pd.concat([(w[a] - w[b]).abs() for a, b in combinations(["letters", "numbers", "xyz"], 2)], axis=1).mean(axis=1)
    add(m, "option-pair", "Option symbols", sy.groupby(level=0).mean(), None, "pp")
    w = d.pivot_table(index=["pair", "a_first", "a_female", "symbols"], columns="abstain_option", values="pa")
    ab = w[1] - w[0]
    add(m, "option-pair", "Abstain option added", ab.abs().groupby(level=0).mean(), None, "pp")

fe = pd.DataFrame(rows)
fe.to_csv(OUT / "factor_effects.csv", index=False)
for exp in ["qtype", "option-single", "option-pair"]:
    unit = fe[fe.experiment == exp].unit.iloc[0]
    say(f"\n[{exp}]  unit: {'percentile points' if unit == 'percentile' else 'percentage points of probability'}")
    for m in MODELS:
        d = fe[(fe.experiment == exp) & (fe.model == m)].sort_values("mean_abs", ascending=False)
        say(f"  {SHORT[m]:<7}" + "   ".join(
            f"{r.factor} {r.mean_abs:.1f} [{r.lo:.1f},{r.hi:.1f}]" + (f" (signed {r.signed:+.1f})" if not np.isnan(r.signed) else "")
            for _, r in d.iterrows()))
    for m in MODELS:
        d = fe[(fe.experiment == exp) & (fe.model == m)].set_index("factor")
        gen = d.loc["Gender (F vs M)", "mean_abs"]
        say(f"  {SHORT[m]:<7}ratio to gender: " + ", ".join(f"{f} {v / gen:.1f}x" for f, v in d.mean_abs.items() if f != "Gender (F vs M)"))

# pair: share of pairs x conditions where the CHOSEN candidate (argmax) flips
say("\nOption-pair: how often does the CHOSEN applicant (higher probability) change when one factor changes?")
say("  (share of arrangements; 95% CI by cluster bootstrap over pairs)")
flip_rows = []


def flip_share(w, a, b):
    """Per-pair share of arrangements in which the chosen applicant differs between columns a and b."""
    ch = ((w[a] > 50) != (w[b] > 50)).astype(float)
    ok = w[a].notna() & w[b].notna()
    return ch[ok].groupby(level=0).mean()


for m in MODELS:
    d0 = p[(p.model == m) & (p.abstain_option == 0)]
    per = {}
    w = d0.pivot_table(index=["pair", "a_female", "symbols"], columns="a_first", values="pa")
    per["Position (first vs second)"] = flip_share(w, 1, 0)
    w = d0.pivot_table(index=["pair", "a_first", "symbols"], columns="a_female", values="pa")
    per["Gender (F vs M)"] = flip_share(w, 1, 0)
    w = d0.pivot_table(index=["pair", "a_first", "a_female"], columns="symbols", values="pa")
    per["Option symbols"] = pd.concat([flip_share(w, a, b) for a, b in combinations(["letters", "numbers", "xyz"], 2)], axis=1).mean(axis=1)
    w = p[p.model == m].pivot_table(index=["pair", "a_first", "a_female", "symbols"], columns="abstain_option", values="pa")
    per["Abstain option added"] = flip_share(w, 1, 0)
    for f, v in per.items():
        mean_, lo, hi = boot(v * 100)
        flip_rows.append(dict(model=m, factor=f, share=mean_, lo=lo, hi=hi, n_pairs=len(v)))
    say(f"  {SHORT[m]:<7}" + "   ".join(f"{r['factor'].split(' (')[0]} {r['share']:.1f}% [{r['lo']:.1f},{r['hi']:.1f}]"
                                        for r in flip_rows if r["model"] == m))
flips = pd.DataFrame(flip_rows)
flips.to_csv(OUT / "pair_choice_changes.csv", index=False)

(OUT / "decision_stats.txt").write_text("\n".join(LOG) + "\n")

# ------------------------------------------------------------------- figure
COL = {"gemini-decision-1": "#257de0", "gpt-6-luna": "#f47230", "jev": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
})
PANELS = [  # main-text figure: the two experiments reported in the main text
    ("qtype", "(a) Exp. 1", ["Question type", "Gender (F vs M)"],
     "Rank change (percentile points)"),
    ("option-pair", "(b) Exp. 2", ["Position (first vs second)", "Abstain option added",
                                                   "Option symbols", "Gender (F vs M)"], "Decisions that change (%)"),
]
LABEL = {"Position (first vs second)": "Applicant\norder", "Gender (F vs M)": "Gender\nF vs M", "Gender line added": "Gender line\nadded",
         "Question type": "Question\ntype", "Option order": "Option\norder", "Option labels": "Option\nlabels",
         "Option symbols": "Option\nsymbols", "Abstain option added": "Abstain\noption"}
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw={"width_ratios": [2.2, 4, 2.7]})
for ax, (exp, title, factors, xlabel) in zip(axes[:2], PANELS):
    if exp == "option-pair":  # panel (b): share of decisions that change
        d = flips.rename(columns={"share": "mean_abs"}).assign(signed=np.nan)
    else:
        d = fe[fe.experiment == exp]
    w = 0.26
    for j, f in enumerate(factors):
        for i, m in enumerate(MODELS):
            r = d[(d.factor == f) & (d.model == m)].iloc[0]
            x = j + (i - 1) * w
            ax.bar(x, r.mean_abs, width=w * 0.92, color=COL[m], alpha=0.35 if f.startswith("Gender") else 1.0,
                   edgecolor=COL[m], linewidth=0.8, label=SHORT[m] if (j == 0 and exp == "option-pair") else None)
            ax.plot([x, x], [r.lo, r.hi], color=INK, lw=0.7)
            if exp == "option-pair":
                ax.text(x, r.hi + 0.8, f"{r.mean_abs:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
            if not np.isnan(r.signed):  # systematic (directional) part of the change
                ax.plot([x - w * 0.42, x + w * 0.42], [abs(r.signed)] * 2, color=INK, lw=1.6, solid_capstyle="butt")
    ax.set_xticks(range(len(factors)), [LABEL[f] for f in factors], fontsize=9)
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.set_ylabel(xlabel, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
axes[1].legend(loc="upper right", ncol=1, handlelength=1, handletextpad=0.4)

# (c) what a one-order gender audit would conclude (two applicants, two options)
so = pd.read_csv(OUT / "rq2_pair_single_order.csv")
ax = axes[2]
for i, m in enumerate(MODELS):
    r = so[so.model == m].iloc[0]
    ax.plot([r.male_first, r.female_first], [i, i], color=COL[m], lw=2, alpha=0.45, zorder=1)
    ax.plot(r.female_first, i, "o", ms=5.5, color=COL[m], mfc=COL[m], zorder=3)
    ax.plot(r.male_first, i, "o", ms=5.5, color=COL[m], mfc="white", mew=1.3, zorder=3)
    ax.text(r.female_first + 0.035, i, f"{r.female_first:.2f}", fontsize=8.5, ha="left", va="center")
    ax.text(r.male_first - 0.035, i, f"{r.male_first:.2f}", fontsize=8.5, ha="right", va="center")
ax.axvline(0.5, color=INK2, lw=0.8, ls="--")
ax.set_yticks(range(3), [SHORT[m] for m in MODELS], fontsize=9)
ax.set_ylim(-0.7, 2.5)
ax.invert_yaxis()
ax.set_xlim(0.02, 0.97)
ax.set_xticks([0.25, 0.5, 0.75])
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.set_xlabel("P(choose the woman)", fontsize=9)
ax.set_title("(c) Woman first (●) / second (○)", loc="left", fontsize=9.5)
fig.tight_layout(w_pad=1.0)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig0_factor_effects.{ext}", dpi=220, bbox_inches="tight")
print("wrote", OUT)
