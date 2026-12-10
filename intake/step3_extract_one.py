"""Step 3: extract ONE claim and compare it with the answer key, value by value.

Run from the repo root:
    python -m intake.step3_extract_one                       # claim_0006, PDF view
    python -m intake.step3_extract_one claim_0038            # the 2-page claim
    python -m intake.step3_extract_one claim_0038 --effort high --mismatches-only

Cost: one API call, roughly $0.05-0.15 depending on the claim and effort.

It prints:
  - tokens, time and cost of the call, and why the LLM model stopped
  - any values the conversion code could not convert ("problems")
  - every value: answer key | extracted | ok?
and saves to outputs/step3/<claim_id>/:
  raw.json        what the LLM model read, exactly as printed
  claim.json      after conversion (the final output)
  problems.json   values that could not be converted
  response.json   the full API response
"""

import argparse
import json
import sys
from dataclasses import asdict

from intake.config import OUTPUT_DIR, check_is_dev_claim
from intake.extractor import extract_claim
from intake.llm import get_client
from intake.pdf_views import VIEWS
from intake.schema import load_answer_key
from intake.step2_schema import flatten

MISSING = "<missing>"  # a path present on one side only

# =============================================================================
# 1. Comparing the extraction with the answer key
# =============================================================================


def compare(claim_id: str, extracted) -> list[tuple[str, object, object, bool]]:
    """Rows of (path, answer key value, extracted value, match?).

    Both sides are flattened into path -> value pairs (Step 2). We walk the
    union of their paths, so a value the extractor missed AND a value it
    invented both show up.
    """
    truth = flatten(load_answer_key(claim_id).model_dump())
    ours = flatten(extracted.model_dump())
    paths = list(truth) + [p for p in ours if p not in truth]  # answer-key order first
    rows = []
    for path in paths:
        expected, got = truth.get(path, MISSING), ours.get(path, MISSING)
        rows.append((path, expected, got, expected == got))
    return rows


def short(value, width: int) -> str:
    """A value as table text: None shows as "-", long text is cut and ends in ".."."""
    text = "-" if value is None else str(value)
    return text if len(text) <= width else text[: width - 2] + ".."


# =============================================================================
# 2. Printing and saving
# =============================================================================


def print_report(result, rows, mismatches_only: bool) -> None:
    print(f"\n{result.claim_id} | view {result.view} | stop_reason {result.stop_reason} | "
          f"{result.input_tokens:,} in / {result.output_tokens:,} out tokens | "
          f"{result.seconds:.1f} s | ${result.cost:.4f}")

    if result.problems:
        print(f"\nValues the conversion code could not convert ({len(result.problems)}):")
        for p in result.problems:
            print(f"    {p.path}: printed {p.raw!r} -> {p.message}")
    else:
        print("\nEvery printed value converted cleanly (no problems).")

    print(f"\n    {'field':<42} {'answer key':<28} {'extracted':<28} ok?")
    for path, expected, got, match in rows:
        if mismatches_only and match:
            continue
        mark = "ok" if match else "WRONG"
        print(f"    {short(path, 42):<42} {short(expected, 28):<28} {short(got, 28):<28} {mark}")

    correct = sum(match for *_, match in rows)
    print(f"\n{correct} of {len(rows)} values match the answer key ({correct / len(rows):.1%}).")


def save_outputs(result) -> None:
    out_dir = OUTPUT_DIR / "step3" / result.claim_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if result.raw is not None:
        (out_dir / "raw.json").write_text(result.raw.model_dump_json(indent=2), encoding="utf-8")
    if result.claim is not None:
        (out_dir / "claim.json").write_text(result.claim.model_dump_json(indent=2), encoding="utf-8")
    problems = [asdict(p) for p in result.problems]
    (out_dir / "problems.json").write_text(json.dumps(problems, indent=2), encoding="utf-8")
    if result.response is not None:
        (out_dir / "response.json").write_text(result.response.to_json(), encoding="utf-8")
    print(f"Saved raw.json, claim.json, problems.json and response.json to {out_dir}")


# =============================================================================
# 3. Entry point
# =============================================================================


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Extract one CMS-1500 claim and compare it.")
    parser.add_argument("claim", nargs="?", default="claim_0006", help="a dev CMS-1500 claim id")
    parser.add_argument("--view", default="pdf", choices=VIEWS)
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--mismatches-only", action="store_true", help="hide the matching rows")
    args = parser.parse_args()

    check_is_dev_claim(args.claim)
    load_answer_key(args.claim)  # fails early if this is not a CMS-1500 claim

    result = extract_claim(get_client(), args.claim, view=args.view, effort=args.effort)
    if not result.ok:
        print(f"\nExtraction FAILED for {args.claim}: {result.error}")
        save_outputs(result)
        return

    print_report(result, compare(args.claim, result.claim), args.mismatches_only)
    save_outputs(result)


if __name__ == "__main__":
    main()
