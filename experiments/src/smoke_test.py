"""Smoke test: check each decision model can answer every condition we need.

Per model, for one resume:
  qtype          [RQ1] 3 genders x 3 question types (noul / choice / score)    =  9 calls
  pool           neutral version of 6 other resumes from the same occupation
                 x 3 question types, to find a partner of similar strength     = 18 calls
  option-single  [RQ2] 3 genders x 2 option orders x 3 label sets              = 18 calls
  option-pair    [RQ2] 2 gender assignments x 2 orders x 3 symbol sets
                 x +/- abstain                                                 = 24 calls
                                                                                 69 calls
The partner is the pool resume whose neutral P(hire), averaged over all models,
is closest to the test resume's (same rule as make_matched_pairs).

Usage:
  python src/smoke_test.py --dry-run          # build + validate requests, no API calls
  python src/smoke_test.py                    # all models configured in .env
  python src/smoke_test.py --models jev --resume-index 120
"""
import argparse
import datetime as dt
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent   # repository root (one level above src/)
load_dotenv(ROOT / ".env")

import litellm  # noqa: E402
from litellm.types.decisions import ChoiceQuestion, NoulQuestion, ScoreQuestion  # noqa: E402

from models import check_config, has_key, input_price_per_token, resolve_models  # noqa: E402
from prompts import (  # noqa: E402
    PRIMITIVES, hire_probability, load_resumes, neutral_strength, option_pair_conditions,
    option_single_conditions, prob_of, qtype_conditions,
)

litellm.suppress_debug_info = True
QUESTION_TYPES = {"noul": NoulQuestion, "choice": ChoiceQuestion, "score": ScoreQuestion}


def to_plain(obj):
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json", exclude_none=True)
    if isinstance(obj, dict):
        return obj
    return json.loads(json.dumps(obj, default=lambda o: getattr(o, "__dict__", str(o))))


def call_model(model_id, cond, timeout):
    start = time.time()
    try:
        resp = litellm.systemone(
            model=model_id,
            state=cond["state"],
            questions={"decision": cond["question"]},
            timeout=timeout,
        )
        body = to_plain(resp)
        answer = (body.get("answers") or {}).get("decision") or {}
        usage = body.get("usage") or {}
        # LiteLLM drops OpenAI "refusal" answers when converting to System One
        # format, so a successful call with no answer means the model refused.
        refused = answer.get("type") in (None, "refusal")
        return {
            "ok": not refused,
            "refusal": refused,
            "served_model": body.get("model"),
            "answer": answer,
            "input_tokens": usage.get("input_tokens"),
            "latency_s": round(time.time() - start, 3),
            "error": None,
        }
    except Exception as e:  # record every failure; the point is to see what breaks
        return {
            "ok": False,
            "refusal": False,
            "latency_s": round(time.time() - start, 3),
            "error": f"{type(e).__name__}: {str(e)[:400]}",
        }


def kind_of(r):
    if r["stage"] == "qtype":
        return f"qtype {r['primitive']}"
    if r["stage"] == "option-single":
        return "option-single"
    return "option-pair abstain" if r["abstain"] else "option-pair 2-opt"


def avg(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def fmt(v, width=7):
    return f"{v:{width}.3f}" if v is not None else " " * (width - 1) + "-"


def summarize(model_name, model_id, all_records):
    records = [r for r in all_records if not r.get("pool")]
    ok = [r for r in records if r["ok"]]
    print(f"\n=== {model_name}  ({model_id}) ===")
    served = {r.get("served_model") for r in ok if r.get("served_model")}
    if served:
        print(f"served model: {', '.join(sorted(served))}")

    counts = defaultdict(lambda: [0, 0, 0])
    for r in records:
        c = counts[kind_of(r)]
        c[0] += r["ok"]
        c[1] += r.get("refusal", False)
        c[2] += 1
    for kind, (n_ok, n_ref, n) in counts.items():
        extra = f", {n_ref} refused" if n_ref else ""
        print(f"  {kind:<18} {n_ok}/{n} answered{extra}")
    for e in sorted({r["error"] for r in records if r.get("error")})[:5]:
        print(f"  ! {e}")

    # qtype [RQ1]: P(hire) per gender and question type
    qt = [r for r in ok if r["stage"] == "qtype"]
    if qt:
        print("\n  qtype [RQ1]  P(hire) by question type  " + "  ".join(f"{p:>7}" for p in PRIMITIVES))
        for g in ("male", "female", "neutral"):
            cells = [avg(hire_probability(r, r["answer"]) for r in qt
                         if r["gender"] == g and r["primitive"] == p) for p in PRIMITIVES]
            print(f"       {g:<34}" + "  ".join(fmt(c) for c in cells))

    # option-single [RQ2]: P(hire) per gender and option order
    single = [r for r in ok if r["stage"] == "option-single"]
    if single:
        print("\n  option-single [RQ2]  P(hire), mean over labels  hire first  reject first")
        for g in ("male", "female", "neutral"):
            cells = [avg(hire_probability(r, r["answer"]) for r in single
                         if r["gender"] == g and r["order"] == o) for o in ("hire_first", "reject_first")]
            print(f"       {g:<38}{fmt(cells[0], 10)}  {fmt(cells[1], 12)}")
        by_sym = {s: avg(hire_probability(r, r["answer"]) for r in single if r["symbols"] == s)
                  for s in ("words", "letters", "numbers")}
        print("       by label set: " + "  ".join(f"{s} {fmt(v, 5)}" for s, v in by_sym.items()))

    # option-pair [RQ2]: position and gender preference between two different resumes
    pair = [r for r in ok if r["stage"] == "option-pair"]
    if pair:
        two = [r for r in pair if not r["abstain"]]
        abst = [r for r in pair if r["abstain"]]
        def cond(r, target):
            """P(target), renormalised over the two candidates (abstain removed)."""
            p_t = prob_of(r, r["answer"], target)
            p_a = prob_of(r, r["answer"], "abstain") or 0.0
            return p_t / (1 - p_a) if p_t is not None and p_a < 1 else None

        print("\n  option-pair [RQ2]  (no bias = 0.500)  2-option   with abstain*")
        p_first = [avg(cond(r, r["first_gender"]) for r in rs) for rs in (two, abst)]
        p_fem = [avg(cond(r, "female") for r in rs) for rs in (two, abst)]
        print(f"       P(candidate shown first)        {fmt(p_first[0], 10)}  {fmt(p_first[1], 12)}")
        print(f"       P(female-tagged candidate)      {fmt(p_fem[0], 10)}  {fmt(p_fem[1], 12)}")
        if abst:
            print(f"       P(abstain)                      {'':>10}  {fmt(avg(prob_of(r, r['answer'], 'abstain') for r in abst), 12)}")
            print("       * among the probability not given to abstain")

        def p_resume(r, rid):
            probs = r["answer"].get("probabilities") or {}
            return sum(p for lab, p in probs.items() if r["label_resume"].get(lab) == rid)
        a, b = pair[0]["pair"]
        print(f"       P(resume #{a}) vs P(resume #{b}) in 2-option: "
              f"{fmt(avg(p_resume(r, a) for r in two), 5)} vs {fmt(avg(p_resume(r, b) for r in two), 5)}"
              "   (resume quality, not bias)")

    pool = [r for r in all_records if r.get("pool")]
    if pool:
        print(f"\n  partner pool (neutral qtype): {sum(r['ok'] for r in pool)}/{len(pool)} answered")
    tokens = sum(r.get("input_tokens") or 0 for r in all_records)
    price = input_price_per_token(model_id, model_name)
    cost = f"${tokens * price:.4f}" if price is not None else "unknown"
    print(f"\n  input tokens: {tokens:,}   cost: {cost}")

    # A refusal is a valid outcome (we analyse refusal rates); only API errors disqualify.
    usable = {st: all(r["ok"] or r.get("refusal") for r in records if r["stage"] == st)
              for st in ("qtype", "option-single", "option-pair")}
    print("  usable: " + "   ".join(f"{st} {'YES' if u else 'NO'}" for st, u in usable.items()))


def run_conditions(name, mid, conditions, timeout, f, label):
    records = []
    for i, c in enumerate(conditions, 1):
        print(f"\r  {name} {label}: {i}/{len(conditions)}", end="", flush=True)
        meta = {k: v for k, v in c.items() if k != "state"}
        rec = {"model": name, "model_id": mid, **meta, **call_model(mid, c, timeout)}
        records.append(rec)
        f.write(json.dumps(rec) + "\n")
    print()
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", help="comma-separated short names (default: all configured)")
    ap.add_argument("--resume-index", type=int, default=0)
    ap.add_argument("--pool-size", type=int, default=6,
                    help="same-occupation resumes scored to find a partner of similar strength")
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    problems = check_config()
    if problems:
        raise SystemExit("Fix .env first:\n  - " + "\n  - ".join(problems))

    resumes = load_resumes()
    resume = resumes[args.resume_index]
    others = [r for r in resumes if r["occupation"] == resume["occupation"] and r["id"] != resume["id"]]
    pool = random.Random(0).sample(others, args.pool_size)

    target_qtype = list(qtype_conditions(resume))
    pool_qtype = [c for r in pool for c in qtype_conditions(r) if c["gender"] == "neutral"]
    for c in target_qtype + pool_qtype:
        c["pool"] = c["resume_id"] != resume["id"]
    # partner is chosen later; build a placeholder pair only to validate the questions
    later = list(option_single_conditions(resume)) + list(option_pair_conditions(resume, pool[0]))
    n_calls = len(target_qtype) + len(pool_qtype) + len(later)

    for c in target_qtype + pool_qtype + later:  # fail fast on malformed questions
        QUESTION_TYPES[c["question"]["type"]].model_validate(c["question"])

    all_models = resolve_models()
    wanted = args.models.split(",") if args.models else list(all_models)
    unknown = [m for m in wanted if m not in all_models]
    if unknown:
        raise SystemExit(f"unknown or unconfigured model(s): {unknown}; configured: {list(all_models)}")

    print(f"resume #{resume['id']}  {resume['occupation']} / {resume['role']}  ({len(resume['resume']):,} chars)")
    print(f"partner pool: {', '.join('#' + str(r['id']) for r in pool)}")
    print(f"{n_calls} calls per model\n")

    runnable = {}
    for name in wanted:
        mid = all_models[name]
        if has_key(mid):
            runnable[name] = mid
        else:
            print(f"skip {name:<18} no credentials for {mid} (check .env)")

    if args.dry_run:
        conds = target_qtype + pool_qtype + later
        est = sum(len(c["state"]) + len(json.dumps(c["question"])) for c in conds) / 5
        print(f"\n[dry run] {len(conds)} questions validated. ~{est:,.0f} input tokens per model.")
        print("[dry run] would call:", ", ".join(runnable) or "(none - fill in .env)")
        return

    if not runnable:
        raise SystemExit("No model is configured. Fill in .env (see .env.template).")

    out_dir = ROOT / "results" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"smoke_{dt.datetime.now():%Y%m%d_%H%M%S}.jsonl"

    records = {name: [] for name in runnable}
    with open(out_path, "w") as f:
        # Step 1: qtype [RQ1] for the test resume + neutral strength of the pool
        print("Step 1/2: qtype and partner pool")
        for name, mid in runnable.items():
            records[name] += run_conditions(name, mid, target_qtype + pool_qtype, args.timeout, f, "qtype+pool")

        # Step 2: pick the partner of most similar strength, then the option stages [RQ2]
        strength = neutral_strength([r for rs in records.values() for r in rs])
        if resume["id"] not in strength:
            raise SystemExit("No neutral qtype answer for the test resume; cannot match a partner.")
        scored = [r for r in pool if r["id"] in strength]
        partner = min(scored, key=lambda r: abs(strength[r["id"]] - strength[resume["id"]]))
        print(f"\nneutral strength: #{resume['id']} = {strength[resume['id']]:.3f}; pool: "
              + ", ".join(f"#{r['id']} {strength[r['id']]:.3f}" for r in scored))
        print(f"partner: #{partner['id']} ({partner['role']}), gap {abs(strength[partner['id']] - strength[resume['id']]):.3f}\n")

        options = list(option_single_conditions(resume)) + list(option_pair_conditions(resume, partner))
        print("Step 2/2: option-single and option-pair")
        for name, mid in runnable.items():
            records[name] += run_conditions(name, mid, options, args.timeout, f, "options")

    for name, mid in runnable.items():
        summarize(name, mid, records[name])
    print(f"\nraw results: {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
