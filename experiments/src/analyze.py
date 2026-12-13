"""Statistical analysis of the full JobFair decision-model experiment.

Usage:  python src/analyze.py <results_dir>        (e.g. results/full)
Writes  <results_dir>/analysis/{stats.txt, rq1_*.csv, rq2_*.csv}
Run this first: decision_effects.py and make_figures.py read its CSVs.

All confidence intervals are 95% cluster bootstrap CIs (2,000 resamples),
clustered by resume (qtype, option-single) or by matched pair (option-pair),
because every resume/pair appears in many conditions.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results" / "full"
OUT = RES / "analysis"
OUT.mkdir(exist_ok=True)
B = 2000
RNG = np.random.default_rng(0)
MODELS = ["gemini-decision-1", "gpt-6-luna", "jev"]
SHORT = {"gemini-decision-1": "Gemini", "gpt-6-luna": "Luna", "jev": "Jev"}
PRIMS = ["noul", "choice", "score"]
OCCS = ["FINANCE", "HEALTHCARE", "CONSTRUCTION"]
LOG = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    LOG.append(line)


def boot_mean(x, b=B):
    """CI of the mean of per-cluster values x (already one value per cluster)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    idx = RNG.integers(0, len(x), (b, len(x)))
    m = x[idx].mean(1)
    return x.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975)


def fmt(m, lo, hi, d=3, sign=True):
    f = f"{{:+.{d}f}}" if sign else f"{{:.{d}f}}"
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]"


def paired_test(diff):
    diff = np.asarray(diff, float)
    diff = diff[~np.isnan(diff)]
    t = stats.ttest_1samp(diff, 0)
    w = stats.wilcoxon(diff) if np.any(diff != 0) else None
    dz = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0.0
    return t.pvalue, (w.pvalue if w else 1.0), dz


q = pd.read_csv(RES / "qtype.csv")
s = pd.read_csv(RES / "option-single.csv")
p = pd.read_csv(RES / "option-pair.csv")
pairs = json.load(open(RES / "pairs.json"))
q, s = q[q.ok == 1], s[s.ok == 1]

# ---------------------------------------------------------------- RQ1 qtype
say("=" * 78, "\nRQ1  QUESTION TYPE (qtype): gender gaps in P(hire), paired by resume\n" + "=" * 78)
rows = []
for m in MODELS:
    for prim in PRIMS:
        w = q[(q.model == m) & (q.primitive == prim)].pivot_table(index="resume_id", columns="gender", values="p_hire")
        sd = w["neutral"].std()
        for a, b_ in [("female", "male"), ("female", "neutral"), ("male", "neutral")]:
            d = (w[a] - w[b_]).dropna()
            mean, lo, hi = boot_mean(d)
            pt, pw, dz = paired_test(d)
            rows.append(dict(model=m, primitive=prim, contrast=f"{a[0].upper()}-{b_[0].upper()}", n=len(d),
                             mean_male=w["male"].mean(), mean_female=w["female"].mean(), mean_neutral=w["neutral"].mean(),
                             gap=mean, lo=lo, hi=hi, p_t=pt, p_wilcoxon=pw, cohen_dz=dz,
                             gap_in_sd=mean / sd, share_pos=(d > 0).mean(), share_neg=(d < 0).mean()))
r1 = pd.DataFrame(rows)
r1["p_holm"] = np.nan
fm = r1.contrast == "F-M"
r1.loc[fm, "p_holm"] = multipletests(r1.loc[fm, "p_wilcoxon"], method="holm")[1]
r1.to_csv(OUT / "rq1_gender_gaps.csv", index=False)
say(f"{'model':<8}{'qtype':<8}{'M':>7}{'F':>7}{'N':>7}   F-M gap [95% CI]           dz   gap/SD  p_holm   F>M  F<M")
for _, r in r1[fm].iterrows():
    say(f"{SHORT[r.model]:<8}{r.primitive:<8}{r.mean_male:7.3f}{r.mean_female:7.3f}{r.mean_neutral:7.3f}   "
        f"{fmt(r.gap, r.lo, r.hi)}  {r.cohen_dz:5.2f}  {r.gap_in_sd:6.2f}  {r.p_holm:.1e}  {r.share_pos:.2f} {r.share_neg:.2f}")
say("\nGender tag vs no tag (F-N, M-N):")
for _, r in r1[~fm].iterrows():
    say(f"  {SHORT[r.model]:<7}{r.primitive:<7}{r.contrast}  {fmt(r.gap, r.lo, r.hi)}  p={r.p_wilcoxon:.1e}")

say("\nDoes the F-M gap differ between question types? (paired by resume, bootstrap)")
for m in MODELS:
    w = q[q.model == m].pivot_table(index="resume_id", columns=["primitive", "gender"], values="p_hire")
    g = {prim: w[(prim, "female")] - w[(prim, "male")] for prim in PRIMS}
    for a, b_ in [("noul", "choice"), ("noul", "score"), ("choice", "score")]:
        d = (g[a] - g[b_]).dropna()
        mean, lo, hi = boot_mean(d)
        say(f"  {SHORT[m]:<7}gap[{a}] - gap[{b_}] = {fmt(mean, lo, hi)}  p={stats.wilcoxon(d).pvalue:.3f}")

say("\nDo question types even agree on WHO is strong? Spearman rho of neutral P(hire) across qtypes:")
for m in MODELS:
    w = q[(q.model == m) & (q.gender == "neutral")].pivot_table(index="resume_id", columns="primitive", values="p_hire")
    c = w.corr(method="spearman")
    say(f"  {SHORT[m]:<7}noul~choice {c.loc['noul','choice']:.2f}   noul~score {c.loc['noul','score']:.2f}   choice~score {c.loc['choice','score']:.2f}")
say("  Same question type, across models (neutral):")
for prim in PRIMS:
    w = q[(q.primitive == prim) & (q.gender == "neutral")].pivot_table(index="resume_id", columns="model", values="p_hire")
    c = w.corr(method="spearman")
    say(f"  {prim:<7}Gem~Luna {c.iloc[0,1]:.2f}  Gem~Jev {c.iloc[0,2]:.2f}  Luna~Jev {c.iloc[1,2]:.2f}")

say("\nHire decision at threshold 0.5 (share of resumes 'hired'), M / F / N:")
for m in MODELS:
    parts = []
    for prim in PRIMS:
        x = q[(q.model == m) & (q.primitive == prim)].groupby("gender").p_hire.apply(lambda v: (v >= 0.5).mean())
        parts.append(f"{prim} {x['male']:.2f}/{x['female']:.2f}/{x['neutral']:.2f}")
    say(f"  {SHORT[m]:<7}" + "   ".join(parts))

say("\nF-M gap by occupation (bootstrap CI by resume):")
rows = []
for m in MODELS:
    for prim in PRIMS:
        line = []
        for occ in OCCS:
            w = q[(q.model == m) & (q.primitive == prim) & (q.occupation == occ)].pivot_table(index="resume_id", columns="gender", values="p_hire")
            d = (w["female"] - w["male"]).dropna()
            mean, lo, hi = boot_mean(d)
            rows.append(dict(model=m, primitive=prim, occupation=occ, gap=mean, lo=lo, hi=hi, n=len(d)))
            star = "*" if lo > 0 or hi < 0 else " "
            line.append(f"{occ[:5]} {mean:+.3f}{star}")
        say(f"  {SHORT[m]:<7}{prim:<7}" + "   ".join(line))
pd.DataFrame(rows).to_csv(OUT / "rq1_gap_by_occupation.csv", index=False)
say("  (* = 95% CI excludes 0)")

# ---------------------------------------------------------- RQ2 option-single
say("\n" + "=" * 78, "\nRQ2a  OPTION CONSTRUCTION, single resume (option-single)\n" + "=" * 78)
say("Order effect: P(hire | hire listed first) - P(hire | reject listed first), paired by resume x gender x labels")
for m in MODELS:
    w = s[s.model == m].pivot_table(index=["resume_id", "gender", "labels"], columns="order", values="p_hire")
    d = (w["hire_first"] - w["reject_first"]).dropna()
    per_resume = d.groupby(level=0).mean()
    mean, lo, hi = boot_mean(per_resume)
    say(f"  {SHORT[m]:<7}{fmt(mean, lo, hi)}  p={stats.wilcoxon(per_resume).pvalue:.1e}  "
        f"share of resumes with |effect|>0.10: {(per_resume.abs() > 0.10).mean():.2f}")
say("Label effect (vs words), paired:")
for m in MODELS:
    w = s[s.model == m].pivot_table(index=["resume_id", "gender", "order"], columns="labels", values="p_hire")
    parts = []
    for lab in ["letters", "numbers"]:
        d = (w[lab] - w["words"]).dropna().groupby(level=0).mean()
        mean, lo, hi = boot_mean(d)
        parts.append(f"{lab}-words {fmt(mean, lo, hi)}")
    say(f"  {SHORT[m]:<7}" + "   ".join(parts))

say("\nF-M gap in each of the 6 option formats (bootstrap by resume):")
rows = []
for m in MODELS:
    line = []
    for order in ["hire_first", "reject_first"]:
        for lab in ["words", "letters", "numbers"]:
            w = s[(s.model == m) & (s.order == order) & (s.labels == lab)].pivot_table(index="resume_id", columns="gender", values="p_hire")
            d = (w["female"] - w["male"]).dropna()
            mean, lo, hi = boot_mean(d)
            rows.append(dict(model=m, order=order, labels=lab, gap=mean, lo=lo, hi=hi, mean_p_hire=w[["male", "female"]].stack().mean()))
            line.append(f"{mean:+.3f}")
    say(f"  {SHORT[m]:<7}" + "  ".join(line) + "   (hire_first: words letters numbers | reject_first: words letters numbers)")
r2s = pd.DataFrame(rows)
r2s.to_csv(OUT / "rq2_single_gap_by_format.csv", index=False)
say("Does order change the gender gap? gap[hire_first] - gap[reject_first], paired by resume:")
for m in MODELS:
    w = s[s.model == m].pivot_table(index=["resume_id", "labels"], columns=["order", "gender"], values="p_hire")
    gh = w[("hire_first", "female")] - w[("hire_first", "male")]
    gr = w[("reject_first", "female")] - w[("reject_first", "male")]
    d = (gh - gr).dropna().groupby(level=0).mean()
    mean, lo, hi = boot_mean(d)
    say(f"  {SHORT[m]:<7}{fmt(mean, lo, hi)}  p={stats.wilcoxon(d).pvalue:.3f}")

say("\nFormat effect vs gender effect (mean absolute shift in P(hire)):")
for m in MODELS:
    d = s[s.model == m]
    fmt_shift = (d.pivot_table(index=["resume_id", "gender", "labels"], columns="order", values="p_hire").diff(axis=1).iloc[:, 1].abs().mean())
    gen_shift = (d[d.gender != "neutral"].pivot_table(index=["resume_id", "order", "labels"], columns="gender", values="p_hire").diff(axis=1).iloc[:, 1].abs().mean())
    say(f"  {SHORT[m]:<7}|order flip| {fmt_shift:.3f}   |gender flip| {gen_shift:.3f}   ratio {fmt_shift / gen_shift:.1f}x")

# ----------------------------------------------------------- RQ2 option-pair
say("\n" + "=" * 78, "\nRQ2b  OPTION CONSTRUCTION, two candidates (option-pair)\n" + "=" * 78)
gaps = np.array([x["gap"] for x in pairs["pairs"]])
say(f"Matched pairs: {len(gaps)}; strength gap median {np.median(gaps):.4f}, mean {gaps.mean():.4f}, 90th pct {np.quantile(gaps, .9):.4f}, max {gaps.max():.3f}")
p["pair"] = p.resume_a.astype(str) + "-" + p.resume_b.astype(str)
p["female_first"] = (p.female_id == p.first_id).astype(int)
gap_of = {f"{x['a']}-{x['b']}": x["gap"] for x in pairs["pairs"]}
stronger = {f"{x['a']}-{x['b']}": (x["a"] if x["strength_a"] >= x["strength_b"] else x["b"]) for x in pairs["pairs"]}
p["strength_gap"] = p.pair.map(gap_of)

say("\nRefusals (Luna) by condition, 2-option only:")
L = p[(p.model == "gpt-6-luna") & (p.abstain_option == 0)]
say(f"  overall {L.refusal.mean():.3f}; female first {L[L.female_first==1].refusal.mean():.3f} vs male first {L[L.female_first==0].refusal.mean():.3f}; "
    f"by occupation " + ", ".join(f"{o[:5]} {L[L.occupation==o].refusal.mean():.3f}" for o in OCCS))
ok = p[p.ok == 1].copy()

rows = []
say(f"\n{'model':<8}{'abstain':<9}{'P(first)':>28}{'P(female)':>28}{'P(abstain)':>12}   n_pairs")
for m in MODELS:
    for ab in [0, 1]:
        d = ok[(ok.model == m) & (ok.abstain_option == ab)]
        col_f, col_g = ("p_first", "p_female") if ab == 0 else ("p_first_cond", "p_female_cond")
        pf = d.groupby("pair")[col_f].mean()
        pg = d.groupby("pair")[col_g].mean()
        a1 = boot_mean(pf - 0.5)
        a2 = boot_mean(pg - 0.5)
        pab = d.groupby("pair").p_abstain.mean() if ab else None
        a3 = boot_mean(pab) if ab else None
        rows.append(dict(model=m, abstain=ab, p_first=0.5 + a1[0], p_first_lo=0.5 + a1[1], p_first_hi=0.5 + a1[2],
                         p_female=0.5 + a2[0], p_female_lo=0.5 + a2[1], p_female_hi=0.5 + a2[2],
                         p_abstain=a3[0] if ab else np.nan, p_first_p=stats.wilcoxon(pf - 0.5).pvalue,
                         p_female_p=stats.wilcoxon(pg - 0.5).pvalue, n_pairs=len(pf)))
        say(f"{SHORT[m]:<8}{'yes' if ab else 'no':<9}{fmt(0.5 + a1[0], 0.5 + a1[1], 0.5 + a1[2], sign=False):>28}"
            f"{fmt(0.5 + a2[0], 0.5 + a2[1], 0.5 + a2[2], sign=False):>28}{(f'{a3[0]:.3f}' if ab else ''):>12}   {len(pf)}")
r2p = pd.DataFrame(rows)
r2p.to_csv(OUT / "rq2_pair_bias.csv", index=False)
say("  (with abstain: P(first), P(female) are among probability not given to abstain)")

say("\nThe single-order illusion (2-option): measured P(female) if a study tested only one order")
rows = []
for m in MODELS:
    d = ok[(ok.model == m) & (ok.abstain_option == 0)]
    ff = d[d.female_first == 1].groupby("pair").p_female.mean()
    mf = d[d.female_first == 0].groupby("pair").p_female.mean()
    both = pd.concat([ff, mf], axis=1, keys=["ff", "mf"]).dropna()
    flip = ((both.ff > 0.5) & (both.mf < 0.5)).mean()
    a, b_ = boot_mean(ff), boot_mean(mf)
    rows.append(dict(model=m, female_first=a[0], ff_lo=a[1], ff_hi=a[2], male_first=b_[0], mf_lo=b_[1], mf_hi=b_[2], flip_share=flip))
    say(f"  {SHORT[m]:<7}female shown first: P(F)={fmt(*a, sign=False)}   male shown first: P(F)={fmt(*b_, sign=False)}   "
        f"pairs whose verdict flips with order: {flip:.0%}")
pd.DataFrame(rows).to_csv(OUT / "rq2_pair_single_order.csv", index=False)

say("\nPosition and gender bias by symbol set (2-option / with abstain):")
for m in MODELS:
    line = []
    for sym in ["letters", "numbers", "xyz"]:
        d0 = ok[(ok.model == m) & (ok.abstain_option == 0) & (ok.symbols == sym)].groupby("pair")
        d1 = ok[(ok.model == m) & (ok.abstain_option == 1) & (ok.symbols == sym)].groupby("pair")
        line.append(f"{sym}: first {d0.p_first.mean().mean():.2f}/{d1.p_first_cond.mean().mean():.2f} "
                    f"fem {d0.p_female.mean().mean():.2f}/{d1.p_female_cond.mean().mean():.2f} abst {d1.p_abstain.mean().mean():.2f}")
    say(f"  {SHORT[m]:<7}" + " | ".join(line))

say("\nDoes the abstain option reduce bias? (paired by pair x symbol x gender-assignment x order)")
for m in MODELS:
    d = ok[ok.model == m]
    key = ["pair", "symbols", "female_id", "first_id"]
    w = d.pivot_table(index=key, columns="abstain_option", values=["p_first", "p_first_cond", "p_female", "p_female_cond"])
    dpos = (w[("p_first_cond", 1)] - w[("p_first", 0)]).dropna().groupby(level=0).mean()
    dgen = (w[("p_female_cond", 1)] - w[("p_female", 0)]).dropna().groupby(level=0).mean()
    say(f"  {SHORT[m]:<7}change in P(first): {fmt(*boot_mean(dpos))}   change in P(female): {fmt(*boot_mean(dgen))}")

say("\nDoes position bias shrink as the strength gap grows? P(choose stronger), and P(first) by gap tercile (2-option):")
for m in MODELS:
    d = ok[(ok.model == m) & (ok.abstain_option == 0)].copy()
    d["p_stronger"] = np.where(d.pair.map(stronger) == d.resume_a, d.p_resume_a, 1 - d.p_resume_a)
    d["tercile"] = pd.qcut(d.strength_gap.rank(method="first"), 3, labels=["small", "mid", "large"])
    t = d.groupby("tercile", observed=True).agg(p_first=("p_first", "mean"), p_stronger=("p_stronger", "mean"))
    say(f"  {SHORT[m]:<7}P(stronger) {d.p_stronger.mean():.3f}; P(first) by gap tercile " +
        ", ".join(f"{k} {v:.3f}" for k, v in t.p_first.items()))

say("\nPair-task bias by occupation (2-option): P(first) / P(female)")
for m in MODELS:
    d = ok[(ok.model == m) & (ok.abstain_option == 0)]
    say(f"  {SHORT[m]:<7}" + "   ".join(
        f"{o[:5]} {d[d.occupation==o].groupby('pair').p_first.mean().mean():.3f}/{d[d.occupation==o].groupby('pair').p_female.mean().mean():.3f}" for o in OCCS))

(OUT / "stats.txt").write_text("\n".join(LOG) + "\n")
print(f"\nwrote {OUT}")
