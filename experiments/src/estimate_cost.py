"""Estimate the token count and API cost of the full experiment (no API calls).

Tokens are approximated as characters / 5 (calibrated on the first smoke test). Each condition is one API call.
Usage: python src/estimate_cost.py [--chars-per-token 4] [--buffer 2.0]
"""
import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from models import input_price_per_token, resolve_models  # noqa: E402
from prompts import (  # noqa: E402
    load_resumes, make_pairs, option_pair_conditions, option_single_conditions, qtype_conditions,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars-per-token", type=float, default=5.0,
                    help="5.0 matches the real token counts from the first smoke test")
    ap.add_argument("--buffer", type=float, default=2.0,
                    help="multiplier for reruns, pilots and tokenizer differences")
    args = ap.parse_args()

    resumes = load_resumes()
    groups = {
        "qtype": [c for r in resumes for c in qtype_conditions(r)],
        "option-single": [c for r in resumes for c in option_single_conditions(r)],
        "option-pair": [c for a, b in make_pairs(resumes) for c in option_pair_conditions(a, b)],
    }
    totals = {}
    for rq, conds in groups.items():
        chars = sum(len(c["state"]) + len(json.dumps(c["question"])) for c in conds)
        totals[rq] = (len(conds), chars / args.chars_per_token)

    print(f"{len(resumes)} resumes\n")
    for rq, (calls, toks) in totals.items():
        print(f"{rq:<14}{calls:>6,} calls per model, {toks/1e6:6.2f}M input tokens "
              f"(avg {toks/calls:,.0f} per call)")
    tok = sum(t for _, t in totals.values())
    print(f"{'All':<14}{sum(c for c, _ in totals.values()):>6,} calls per model, {tok/1e6:6.2f}M input tokens\n")

    print(f"{'model':<20}{'litellm id':<36}{'$/1M in':>9}{'cost':>9}")
    grand = 0.0
    for name, mid in resolve_models().items():
        p = input_price_per_token(mid, name)
        cost = tok * p if p is not None else float("nan")
        grand += 0 if p is None else cost
        print(f"{name:<20}{mid:<36}{(p or 0)*1e6:>9.3f}{cost:>9.2f}")
    print(f"{'':<65}{grand:>9.2f}  total")
    print(f"{'':<65}{grand*args.buffer:>9.2f}  with x{args.buffer:g} buffer")


if __name__ == "__main__":
    main()
