"""Step 3 for the UB-04: extract claims and compare them with the answer key, value by value.

Run from the repo root:
    python -m intake.step3_extract_one_ub04 claim_0053                    # default model, view and effort
    python -m intake.step3_extract_one_ub04 claim_0053 claim_0211 --mismatches-only

Cost: two API calls per claim (header boxes, service lines), side by side.

It prints, per claim:
  - tokens, time and cost of each call, and why the LLM model stopped
  - any values the conversion code could not convert ("problems")
  - every value: answer key | extracted | what was printed, as read | ok?
and saves to outputs/step3_ub04/<claim_id>/:
  raw.json                 what the LLM model read, exactly as printed (both replies)
  claim.json               after conversion (the final output)
  problems.json            values that could not be converted
  response_<call>.json     the full API response of each call
"""

import argparse
import json
import sys
from dataclasses import asdict

from intake.config import DEFAULT_EFFORT, DEFAULT_VIEW, MODEL, MODELS, OUTPUT_DIR, check_is_dev_claim
from intake.evaluate import score_claim
from intake.extractor_ub04 import Ub04ExtractionResult, extract_ub04_claim
from intake.llm import get_client
from intake.normalize_ub04 import printed_as, raw_flat_of
from intake.pdf_views import VIEWS
from intake.schema_ub04 import load_ub04_answer_key
from intake.step3_extract_one import short

OUT_DIR = OUTPUT_DIR / "step3_ub04"

# =============================================================================
# 1. Printing and saving
# =============================================================================


def print_report(result: Ub04ExtractionResult, values, mismatches_only: bool) -> None:
    print(f"\n{result.claim_id} | {result.model} | view {result.view} | stop_reason {result.stop_reason} | "
          f"{result.input_tokens:,} in / {result.output_tokens:,} out tokens | "
          f"{result.seconds:.1f} s (side by side) | ${result.cost:.4f}")
    for call, c in result.calls.items():
        print(f"    {call:<7} {c.stop_reason} | {c.input_tokens:,} in / {c.output_tokens:,} out | "
              f"{c.seconds:.1f} s | ${c.cost:.4f}")

    if result.problems:
        print(f"\nValues the conversion code could not convert ({len(result.problems)}):")
        for p in result.problems:
            print(f"    {p.path}: printed {p.raw!r} -> {p.message}")
    else:
        print("\nEvery printed value converted cleanly (no problems).")

    print(f"\n    {'field':<40} {'answer key':<24} {'extracted':<24} {'read as':<22} ok?")
    for v in values:
        if mismatches_only and v.correct:
            continue
        mark = "ok" if v.correct else "WRONG"
        print(f"    {short(v.path, 40):<40} {short(v.expected, 24):<24} {short(v.got, 24):<24} "
              f"{short(v.printed_as, 22):<22} {mark}")

    correct = sum(v.correct for v in values)
    print(f"\n{correct} of {len(values)} values match the answer key ({correct / len(values):.1%}).")


def save_outputs(result: Ub04ExtractionResult) -> None:
    out_dir = OUT_DIR / result.claim_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if result.raw is not None:
        (out_dir / "raw.json").write_text(result.raw.model_dump_json(indent=2), encoding="utf-8")
    if result.claim is not None:
        (out_dir / "claim.json").write_text(result.claim.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "problems.json").write_text(json.dumps([asdict(p) for p in result.problems], indent=2),
                                           encoding="utf-8")
    for call, c in result.calls.items():
        (out_dir / f"response_{call}.json").write_text(c.response.to_json(), encoding="utf-8")
    print(f"Saved to {out_dir}")


# =============================================================================
# 2. Entry point
# =============================================================================


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Extract UB-04 claims and compare them with the answer key.")
    parser.add_argument("claims", nargs="+", help="dev UB-04 claim ids")
    parser.add_argument("--model", default=MODEL, choices=MODELS)
    parser.add_argument("--view", default=DEFAULT_VIEW, choices=VIEWS)
    parser.add_argument("--effort", default=DEFAULT_EFFORT, choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--mismatches-only", action="store_true", help="hide the matching rows")
    args = parser.parse_args()

    for claim_id in args.claims:  # fail early, before any call, on an eval claim or a CMS-1500
        check_is_dev_claim(claim_id)
        load_ub04_answer_key(claim_id)

    client = get_client()
    total = 0.0
    for claim_id in args.claims:
        result = extract_ub04_claim(client, claim_id, view=args.view, effort=args.effort, model=args.model)
        total += result.cost
        if not result.ok:
            print(f"\nExtraction FAILED for {claim_id}: {result.error}")
        else:
            truth = load_ub04_answer_key(claim_id).model_dump(mode="json")
            score = score_claim(claim_id, truth, result.claim.model_dump(mode="json"))
            raw_flat = raw_flat_of(result.raw)
            for v in score.values:
                v.printed_as = printed_as(raw_flat, v.path)
            print_report(result, score.values, args.mismatches_only)
        save_outputs(result)
    print(f"\nTotal cost: ${total:.4f}")


if __name__ == "__main__":
    main()
