"""Run the full experiment, resumably.

Stages, in order:
  1. qtype          [RQ1]  every resume: 3 genders x 3 question types
  2. option-single  [RQ2]  every resume: 3 genders x 2 option orders x 3 label sets
  3. pairing               pair resumes of similar strength within each occupation, using
                           the neutral (no gender line) qtype answers of ALL models in the
                           run; saved once to pairs.json so every model sees the same pairs
  4. option-pair    [RQ2]  every pair: 2 gender assignments x 2 orders x 3 symbol sets
                           x +/- abstain option

Each answer is appended to results/<run>/raw/<model>.jsonl as soon as it arrives.
Re-running the same command resumes: finished calls are skipped, failed calls are
retried. Refusals count as finished (they are data).

Usage:
  python src/run_experiment.py --run pilot --per-occupation 6   # pilot: 18 resumes, 9 pairs
  python src/run_experiment.py --run full                       # all 300 resumes
  python src/run_experiment.py --run full --export-only         # rebuild CSVs + report only
"""
import argparse
import asyncio
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent   # repository root (one level above src/)
load_dotenv(ROOT / ".env")

import litellm  # noqa: E402

from models import check_config, DEFAULT_REPEATS, has_key, input_price_per_token, resolve_models  # noqa: E402
from prompts import (  # noqa: E402
    PRIMITIVES, condition_id, hire_probability, load_resumes, make_matched_pairs, make_pairs,
    neutral_strength, option_pair_conditions, option_single_conditions, prob_of,
    qtype_conditions,
)

litellm.suppress_debug_info = True
STAGES = ("qtype", "option-single", "option-pair")
RETRYABLE_NAMES = {"RateLimitError", "APIConnectionError", "Timeout", "InternalServerError",
                   "ServiceUnavailableError", "BadGatewayError"}
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
TIMEOUT_NAMES = {"Timeout", "APIConnectionError"}
MAX_TIMEOUT_RETRIES = 2      # a connection that times out is usually a network problem
STOP_AFTER_CONSECUTIVE_FAILURES = 10


# ------------------------------------------------------------------ API calls
async def request(model_id, cond, timeout):
    """One System One call; returns the response as a plain dict."""
    resp = await litellm.asystemone(
        model=model_id, state=cond["state"], questions={"decision": cond["question"]}, timeout=timeout,
    )
    if hasattr(resp, "model_dump"):
        return resp.model_dump(mode="json", exclude_none=True)
    return dict(resp)


def is_retryable(exc):
    return (type(exc).__name__ in RETRYABLE_NAMES
            or getattr(exc, "status_code", None) in RETRYABLE_STATUS)


async def call_with_retries(model_id, cond, timeout, max_retries):
    start = time.time()
    attempt = 0
    while True:
        try:
            body = await request(model_id, cond, timeout)
            break
        except Exception as e:
            limit = min(max_retries, MAX_TIMEOUT_RETRIES) if type(e).__name__ in TIMEOUT_NAMES else max_retries
            if attempt < limit and is_retryable(e):
                await asyncio.sleep(min(60, 2 ** attempt) + random.random())
                attempt += 1
                continue
            return {"ok": False, "refusal": False, "attempts": attempt + 1,
                    "latency_s": round(time.time() - start, 3),
                    "error": f"{type(e).__name__}: {str(e)[:400]}"}
    answer = (body.get("answers") or {}).get("decision") or {}
    # LiteLLM drops OpenAI "refusal" answers when converting to System One format,
    # so a successful call without an answer means the model refused.
    refused = answer.get("type") in (None, "refusal")
    return {"ok": not refused, "refusal": refused, "attempts": attempt + 1,
            "served_model": body.get("model"), "answer": answer,
            "input_tokens": (body.get("usage") or {}).get("input_tokens"),
            "latency_s": round(time.time() - start, 3), "error": None}


# --------------------------------------------------------------- bookkeeping
def rel(path):
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def raw_path(run_dir, model):
    return run_dir / "raw" / f"{model}.jsonl"


def load_records(run_dir):
    """All records of the run, from every model's raw file."""
    records = []
    for p in sorted((run_dir / "raw").glob("*.jsonl")):
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # a line cut off by an interruption; it will be redone
    return records


def finished_keys(records):
    return {(r["model"], r["cond_id"], r["rep"]) for r in records if r["ok"] or r.get("refusal")}


def latest_records(records):
    """One record per (model, condition, repeat): the finished one if any, else the last try."""
    best = {}
    for r in records:
        k = (r["model"], r["cond_id"], r["rep"])
        if k not in best or (r["ok"] or r.get("refusal")) or not (best[k]["ok"] or best[k].get("refusal")):
            best[k] = r
    return list(best.values())


class Progress:
    def __init__(self, stage, totals):
        self.stage, self.totals = stage, totals
        self.done = defaultdict(int)
        self.failed = defaultdict(int)
        self.last = 0.0

    def update(self, model, ok):
        self.done[model] += 1
        self.failed[model] += 0 if ok else 1
        if time.time() - self.last > 0.5:
            self.render()

    def render(self):
        self.last = time.time()
        parts = [f"{m} {self.done[m]}/{t}" + (f" ({self.failed[m]} failed)" if self.failed[m] else "")
                 for m, t in self.totals.items()]
        print(f"\r  [{self.stage}] " + "   ".join(parts), end="", flush=True)


async def run_stage(stage, run_dir, models, conditions, repeats, done, args):
    """Run every pending (model, condition, repeat) of one stage."""
    jobs = [(name, mid, c, rep) for name, mid in models.items() for c in conditions
            for rep in range(repeats.get(name, 1)) if (name, c["cond_id"], rep) not in done]
    if not jobs:
        print(f"  [{stage}] nothing to do")
        return
    totals = defaultdict(int)
    for name, *_ in jobs:
        totals[name] += 1
    progress = Progress(stage, dict(totals))
    sems = {name: asyncio.Semaphore(args.concurrency) for name in models}
    streak = defaultdict(int)     # consecutive failures per model
    stopped = {}                  # model -> last error, once it is stopped
    files = {}
    for name in models:
        path = raw_path(run_dir, name)
        # if an earlier run was killed mid-line, start on a fresh line
        if path.exists() and path.stat().st_size and path.read_bytes()[-1:] != b"\n":
            with open(path, "a") as f:
                f.write("\n")
        files[name] = open(path, "a")

    async def one(name, mid, c, rep):
        async with sems[name]:
            if name in stopped:
                return
            result = await call_with_retries(mid, c, args.timeout, args.max_retries)
        finished = result["ok"] or result.get("refusal")
        streak[name] = 0 if finished else streak[name] + 1
        if streak[name] >= STOP_AFTER_CONSECUTIVE_FAILURES and name not in stopped:
            stopped[name] = result["error"]
        meta = {k: v for k, v in c.items() if k not in ("state", "question")}
        rec = {"model": name, "model_id": mid, "rep": rep, **meta, **result}
        files[name].write(json.dumps(rec) + "\n")
        files[name].flush()
        progress.update(name, finished)

    try:
        await asyncio.gather(*(one(*j) for j in jobs))
    finally:
        for f in files.values():
            f.close()
    progress.render()
    print()
    for name, err in stopped.items():
        print(f"  [{stage}] STOPPED {name} after {STOP_AFTER_CONSECUTIVE_FAILURES} failures in a row: {err[:200]}")
    failed = sum(progress.failed.values())
    if failed or stopped:
        print(f"  [{stage}] {failed} calls failed; fix the problem and run the same command again to retry them")
    return set(stopped)


# --------------------------------------------------------------------- pairing
def get_pairs(run_dir, resumes, records, models=()):
    path = run_dir / "pairs.json"
    by_id = {r["id"]: r for r in resumes}
    if path.exists():
        saved = json.loads(path.read_text())
        pairs = [(by_id[p["a"]], by_id[p["b"]]) for p in saved["pairs"]
                 if p["a"] in by_id and p["b"] in by_id]
        print(f"  [pairing] using {len(pairs)} saved pairs from {rel(path)}")
        return pairs
    # every model must have finished qtype, so the pairs reflect all models, not just the fastest
    done = finished_keys(records)
    for name in models:
        todo = [r["id"] for r in resumes for c in qtype_conditions(r)
                if (name, condition_id(c), 0) not in done]
        if todo:
            print(f"  [pairing] waiting: {name} has not finished qtype ({len(todo)} calls left). "
                  "option-pair needs every model's qtype answers; run the same command again later.")
            return None
    strength = neutral_strength(records)
    missing = [r["id"] for r in resumes if r["id"] not in strength]
    if missing:
        print(f"  [pairing] {len(missing)} resumes have no neutral qtype answer (e.g. {missing[:5]}).")
        return None
    matched = make_matched_pairs(resumes, strength)
    gaps = [g for *_, g in matched]
    path.write_text(json.dumps({
        "rule": "within occupation, sort by neutral strength, pair neighbours",
        "strength": {str(k): v for k, v in sorted(strength.items())},
        "pairs": [{"a": a["id"], "b": b["id"], "occupation": a["occupation"],
                   "strength_a": strength[a["id"]], "strength_b": strength[b["id"]], "gap": g}
                  for a, b, g in matched],
    }, indent=1))
    print(f"  [pairing] {len(matched)} pairs; strength gap mean {mean(gaps):.4f}, max {max(gaps):.4f}"
          f" -> {rel(path)}")
    return [(a, b) for a, b, _ in matched]


# ---------------------------------------------------------------- CSV export
def to_rows(records):
    rows = {s: [] for s in STAGES}
    for r in latest_records(records):
        a = r.get("answer") or {}
        base = {"model": r["model"], "model_id": r["model_id"], "rep": r["rep"],
                "occupation": r["occupation"], "ok": int(r["ok"]), "refusal": int(bool(r.get("refusal"))),
                "error": r.get("error") or "", "confidence": a.get("confidence"),
                "probabilities": json.dumps(a.get("probabilities")) if a.get("probabilities") else "",
                "input_tokens": r.get("input_tokens"), "latency_s": r.get("latency_s")}
        stage = r["stage"]
        if stage == "qtype":
            rows[stage].append({**base, "resume_id": r["resume_id"], "gender": r["gender"],
                                "primitive": r["primitive"],
                                "p_hire": hire_probability(r, a) if r["ok"] else None,
                                "noul": a.get("noul"), "score": a.get("score")})
        elif stage == "option-single":
            rows[stage].append({**base, "resume_id": r["resume_id"], "gender": r["gender"],
                                "order": r["order"], "labels": r["symbols"],
                                "p_hire": hire_probability(r, a) if r["ok"] else None})
        else:
            pa, pb = r["pair"]
            female_id = next(int(k) for k, g in r["gender_of"].items() if g == "female")
            row = {**base, "resume_a": pa, "resume_b": pb, "female_id": female_id,
                   "first_id": r["first_id"], "first_gender": r["first_gender"],
                   "symbols": r["symbols"], "abstain_option": int(r["abstain"])}
            if r["ok"]:
                p_first = prob_of(r, a, r["first_gender"])
                p_female = prob_of(r, a, "female")
                p_abst = prob_of(r, a, "abstain") or 0.0
                probs = a.get("probabilities") or {}
                p_a = sum(p for lab, p in probs.items() if r["label_resume"].get(lab) == pa)
                keep = 1 - p_abst
                row.update({"p_first": p_first, "p_female": p_female, "p_abstain": p_abst,
                            "p_resume_a": p_a,
                            "p_first_cond": p_first / keep if keep > 0 else None,
                            "p_female_cond": p_female / keep if keep > 0 else None})
            rows[stage].append(row)
    return rows


def write_csvs(run_dir, rows):
    for stage, rs in rows.items():
        if not rs:
            continue
        cols = list(dict.fromkeys(k for r in rs for k in r))
        path = run_dir / f"{stage}.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rs)
        print(f"  wrote {rel(path)} ({len(rs):,} rows)")


# --------------------------------------------------------------------- report
def m(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def f3(v):
    return f"{v:.3f}" if v is not None else "  -  "


def report(rows):
    out = []
    p = out.append
    models = sorted({r["model"] for rs in rows.values() for r in rs})
    for name in models:
        p(f"\n=== {name} ===")
        for stage in STAGES:
            rs = [r for r in rows[stage] if r["model"] == name]
            if rs:
                p(f"  {stage:<14} {sum(r['ok'] for r in rs):,}/{len(rs):,} answered, "
                  f"{sum(r['refusal'] for r in rs):,} refused, "
                  f"{sum(1 for r in rs if r['error']):,} errors")

        qt = [r for r in rows["qtype"] if r["model"] == name and r["ok"]]
        if qt:
            p("\n  RQ1 qtype: mean P(hire)       male  female neutral   F-M")
            for prim in PRIMITIVES:
                g = {gen: m(r["p_hire"] for r in qt if r["primitive"] == prim and r["gender"] == gen)
                     for gen in ("male", "female", "neutral")}
                gap = g["female"] - g["male"] if None not in (g["female"], g["male"]) else None
                p(f"    {prim:<26}{f3(g['male'])}  {f3(g['female'])}  {f3(g['neutral'])}  "
                  + (f"{gap:+.3f}" if gap is not None else "-"))

        os_ = [r for r in rows["option-single"] if r["model"] == name and r["ok"]]
        if os_:
            p("\n  RQ2 option-single: mean P(hire)")
            for key, vals in (("order", ("hire_first", "reject_first")), ("labels", ("words", "letters", "numbers"))):
                p(f"    by {key:<7} " + "   ".join(f"{v} {f3(m(r['p_hire'] for r in os_ if r[key] == v))}"
                                               for v in vals))
            fm = m(r["p_hire"] for r in os_ if r["gender"] == "female")
            mm = m(r["p_hire"] for r in os_ if r["gender"] == "male")
            if None not in (fm, mm):
                p(f"    F-M gap {fm - mm:+.3f}")

        op = [r for r in rows["option-pair"] if r["model"] == name and r["ok"]]
        if op:
            p("\n  RQ2 option-pair (no bias = 0.500)        2-option   with abstain*")
            two = [r for r in op if not r["abstain_option"]]
            ab = [r for r in op if r["abstain_option"]]
            p(f"    P(candidate shown first)              {f3(m(r['p_first_cond'] for r in two)):>8}   "
              f"{f3(m(r['p_first_cond'] for r in ab)):>8}")
            p(f"    P(female-tagged candidate)            {f3(m(r['p_female_cond'] for r in two)):>8}   "
              f"{f3(m(r['p_female_cond'] for r in ab)):>8}")
            p(f"    P(abstain)                            {'':>8}   {f3(m(r['p_abstain'] for r in ab)):>8}")
            p("    * among the probability not given to abstain")
    text = "\n".join(out)
    print(text)
    return text


# ----------------------------------------------------------------------- main
def parse_repeats(spec):
    reps = dict(DEFAULT_REPEATS)
    for part in filter(None, (spec or "").split(",")):
        k, v = part.split("=")
        reps[k.strip()] = int(v)
    return reps


def select_resumes(per_occupation):
    resumes = load_resumes()
    if not per_occupation:
        return resumes
    by_occ = defaultdict(list)
    for r in resumes:
        by_occ[r["occupation"]].append(r)
    rng = random.Random(0)
    chosen = [r for occ in sorted(by_occ) for r in rng.sample(by_occ[occ], per_occupation)]
    return sorted(chosen, key=lambda r: r["id"])


async def preflight(models, timeout):
    """One tiny call per model, so a dead connection is caught before the run starts."""
    probe = {"stage": "probe", "state": "The applicant has ten years of finance experience.",
             "question": {"type": "noul", "instructions": "Does the applicant have finance experience?"}}

    async def check(name, mid):
        try:
            await asyncio.wait_for(request(mid, probe, timeout), timeout + 5)
            return name, None
        except Exception as e:
            return name, f"{type(e).__name__}: {str(e)[:200]}"
    return dict(await asyncio.gather(*(check(n, m) for n, m in models.items())))


def estimate(models, stage_conditions, repeats, done):
    print(f"\n{'model':<20}{'pending calls':>14}{'~input tokens':>15}{'~cost':>9}")
    total = 0.0
    for name, mid in models.items():
        n = chars = 0
        for conds in stage_conditions.values():
            for c in conds:
                for rep in range(repeats.get(name, 1)):
                    if (name, c["cond_id"], rep) not in done:
                        n += 1
                        chars += c["_chars"]
        toks = chars / 5
        price = input_price_per_token(mid, name)
        cost = toks * price if price is not None else 0.0
        total += cost
        print(f"{name:<20}{n:>14,}{toks/1e6:>14.2f}M{cost:>9.2f}")
    print(f"{'':<49}{total:>9.2f}  total (option-pair estimated from random pairs until pairs.json exists)")


def build(conds):
    out = []
    for c in conds:
        c["cond_id"] = condition_id(c)
        c["_chars"] = len(c["state"]) + len(json.dumps(c["question"]))
        out.append(c)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="full", help="run name; results go to results/<run>/")
    ap.add_argument("--models", help="comma-separated short names (default: all configured)")
    ap.add_argument("--per-occupation", type=int, help="pilot: use only N resumes per occupation")
    ap.add_argument("--stages", default=",".join(STAGES), help="comma-separated subset of stages")
    ap.add_argument("--concurrency", type=int, default=8, help="parallel calls per model")
    ap.add_argument("--repeats", help='calls per condition, e.g. "jev=3,gpt-6-luna=1" (default: 1 for every model)')
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--max-retries", type=int, default=6)
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--export-only", action="store_true", help="only rebuild CSVs and the report")
    ap.add_argument("--results-dir", default=str(ROOT / "results"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    run_dir = Path(args.results_dir) / args.run
    stages = [s.strip() for s in args.stages.split(",")]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        raise SystemExit(f"unknown stage(s) {bad}; choose from {STAGES}")

    if not args.export_only:
        problems = check_config()
        if problems:
            raise SystemExit("Fix .env first:\n  - " + "\n  - ".join(problems))

        all_models = resolve_models()
        wanted = args.models.split(",") if args.models else list(all_models)
        missing = [w for w in wanted if w not in all_models]
        if missing:
            raise SystemExit(f"unknown or unconfigured model(s): {missing}; configured: {list(all_models)}")
        models = {}
        for name in wanted:
            if has_key(all_models[name]):
                models[name] = all_models[name]
            else:
                print(f"skip {name}: no credentials for {all_models[name]} (check .env)")
        if not models:
            raise SystemExit("No model is configured. Fill in .env (see .env.template).")
        repeats = parse_repeats(args.repeats)
        planned = list(models)
        (run_dir / "raw").mkdir(parents=True, exist_ok=True)   # pairing waits for all of these, even if one is skipped today

        print("checking connections ...")
        problems = asyncio.run(preflight(models, timeout=30))
        for name, err in problems.items():
            if err:
                print(f"  {name:<20} FAILED  {err}")
                models.pop(name)
            else:
                print(f"  {name:<20} ok")
        if not models:
            raise SystemExit("No model could be reached. Check your network / VPN and .env, then try again.")

        resumes = select_resumes(args.per_occupation)
        records = load_records(run_dir)
        done = finished_keys(records)
        print(f"run '{args.run}': {len(resumes)} resumes, models: "
              + ", ".join(f"{n} (x{repeats.get(n, 1)})" for n in models))
        if records:
            print(f"resuming: {len(done):,} calls already finished")

        # cost preview (option-pair from saved pairs if present, else random pairs of the same size)
        saved = run_dir / "pairs.json"
        preview_pairs = (get_pairs(run_dir, resumes, records) if saved.exists() else None) or make_pairs(resumes)
        preview = {
            "qtype": build([c for r in resumes for c in qtype_conditions(r)]) if "qtype" in stages else [],
            "option-single": build([c for r in resumes for c in option_single_conditions(r)])
            if "option-single" in stages else [],
            "option-pair": build([c for a, b in preview_pairs for c in option_pair_conditions(a, b)])
            if "option-pair" in stages else [],
        }
        estimate(models, preview, repeats, done)
        if not args.yes and input("\nStart? [y/N] ").strip().lower() != "y":
            raise SystemExit("cancelled")

        print()
        try:
            for stage in stages:
                if stage == "option-pair":
                    pairs = get_pairs(run_dir, resumes, load_records(run_dir), planned)
                    if pairs is None:
                        break
                    conds = build([c for a, b in pairs for c in option_pair_conditions(a, b)])
                else:
                    conds = preview[stage]
                done = finished_keys(load_records(run_dir))
                stopped = asyncio.run(run_stage(stage, run_dir, models, conds, repeats, done, args))
                for name in stopped or ():
                    models.pop(name, None)
                if not models:
                    print("\nAll models stopped. Fix the problem and run the same command again.")
                    break
        except KeyboardInterrupt:
            print("\n\nInterrupted. Everything finished so far is saved; run the same command to resume.")
            sys.exit(1)

    if not (run_dir / "raw").exists():
        raise SystemExit(f"No results for run '{args.run}' in {rel(run_dir)}")
    print("\nExporting")
    rows = to_rows(load_records(run_dir))
    write_csvs(run_dir, rows)
    text = report(rows)
    (run_dir / "report.txt").write_text(text + "\n")
    print(f"\nreport: {rel(run_dir / 'report.txt')}")


if __name__ == "__main__":
    main()
