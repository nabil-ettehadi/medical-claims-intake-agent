"""Model selection for the UB-04: run the extractor on every dev UB-04 claim and score it.

The same harness as model_selection.py (the CMS-1500's), for the UB-04
extractor, which reads each claim in two calls (extractor_ub04.py). Its runs
are saved apart, in outputs/model_selection_ub04/, and its summary in
results/model_selection_ub04_dev.md and .csv: each form gets its own choice of
model, view and effort.

    python -m evals.model_selection_ub04 run opus_pdf_low --model claude-opus-5-5 --view pdf --effort low
    python -m evals.model_selection_ub04 score opus_pdf_low                  # free, repeat any time
    python -m evals.model_selection_ub04 compare opus_pdf_low haiku_pdf_low  # free
    python -m evals.model_selection_ub04 summary                             # free: every run

run      extracts every dev UB-04 claim and saves EVERYTHING to outputs/model_selection_ub04/<run>/:
           settings.json        model, view, effort, prompt and request fingerprints
                                (both calls), git commit, date
           claims/<id>.json     raw values, final claim, problems, tokens, cost and
                                time, in all and for each call
           responses/<id>.json  the full API response of each call
           api_errors.jsonl     claims where a call failed on the API side (network,
                                overload). They are NOT scored: running the same
                                command again retries the claim, both calls. The
                                other call may have finished: its cost is logged.
         Claims already saved are skipped, so an interrupted run resumes without
         paying twice. --limit 3 runs only the first 3 claims (a cheap first check).
score    compares the saved results with the answer keys, prints the report, and
         writes report.txt and wrong_values.csv (opens in Excel).
compare  compares two runs value by value on the same claims.
summary  one row per run (accuracy, cost, latency) on scanned, digital and all
         claims, and the configuration the selection rule chooses.

Only the pdf and image views are run: they read scanned claims too, so every
run is scored on all 40 dev UB-04 claims.

Every command first checks that a saved run still describes today's code: the
same prompts and requests, and the same conversion of the saved readings
(check_run). A run that fails the check is refused, never reported.
"""

import argparse
import csv
import hashlib
import json
import statistics
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import anthropic

from evals.evaluate import (
    UB04_FIELD_GROUPS, UB04_GROUP_ORDER, ClaimScore, Tally, blank_reader_baseline, breakdown, compare_runs,
    field_group, field_type, score_claim,
)
from evals.model_selection import (
    EFFORTS, MODEL_NAMES, RESULTS_DIR, SUBSETS, _complete, _incomplete_note, _order, _rate, _short, _table,
    capture, check_comparable, check_setup, choose, git_commit, pooled_by_model,
)
from intake.config import (
    DEFAULT_EFFORT, DEFAULT_VIEW, MODEL, MODELS, OUTPUT_DIR, PRICES_PER_MTOK, dev_ub04_claim_ids, has_text_layer,
    manifest,
)
from intake.extractor_ub04 import (
    CALLS, RAW_JSON_SCHEMAS, STOPPING_ERRORS, SYSTEM_PROMPT, extract_ub04_claim, extraction_requests,
)
from intake.llm import get_client, request_fingerprint
from intake.normalize_ub04 import printed_as, raw_flat_of, to_ub04_claim
from intake.raw_schema_ub04 import RawUb04Claim
from intake.schema_ub04 import load_ub04_answer_key

MODEL_SELECTION_UB04_DIR = OUTPUT_DIR / "model_selection_ub04"
VIEWS = ["pdf", "image"]  # the views that read scanned claims too
FORM = "UB-04"

# =============================================================================
# 1. Run settings: what a number means
# =============================================================================
# As in model_selection.py, every run stores its setup, and a run is resumed or
# reported only while today's code would send the same requests.


def prompt_fingerprint() -> str:
    """A short hash of everything the LLM is told, in both calls: the
    system prompt, and each call's instruction and schema (field descriptions
    are instructions too). Change one word and the fingerprint changes."""
    calls = {call: [instruction, RAW_JSON_SCHEMAS[call]] for call, (_, instruction) in CALLS.items()}
    text = SYSTEM_PROMPT + json.dumps(calls, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


# The request fingerprint covers everything else both requests carry
# (max_tokens, the fallback setting, the view: the PDF, or the page pictures
# with their size and pixels), on a digital claim and on a faxed one.
FINGERPRINT_CLAIM = "claim_0055"  # a digital dev UB-04 claim of 2 pages
FINGERPRINT_SCAN = "claim_0216"   # a faxed dev UB-04 claim of 2 pages


def run_setup(view: str, effort: str, model: str = MODEL) -> dict:
    """The setup of a run. "form" keeps a UB-04 run and a CMS-1500 run from being taken for each other."""
    requests = [request for claim_id in (FINGERPRINT_CLAIM, FINGERPRINT_SCAN)
                for request in extraction_requests(claim_id, view=view, effort=effort, model=model).values()]
    return {"form": FORM, "model": model, "view": view, "effort": effort,
            "prompt_fingerprint": prompt_fingerprint(), "request_fingerprint": request_fingerprint(requests)}


# =============================================================================
# 2. RUN: extract every claim and save everything
# =============================================================================

_print_lock = threading.Lock()  # several threads print progress and log errors; one at a time


def _log_api_error(run_dir: Path, claim_id: str, error: anthropic.APIError) -> float:
    """Log an API error to api_errors.jsonl. Returns what the claim's finished call cost (0 if none finished)."""
    partial = getattr(error, "partial_result", None)  # set by extract_ub04_claim
    finished = sorted(partial.calls) if partial else []
    spent = partial.cost if partial else 0.0
    with _print_lock, (run_dir / "api_errors.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"claim_id": claim_id, "time": datetime.now().isoformat(timespec="seconds"),
                            "error": type(error).__name__, "message": str(error),
                            "finished_calls": finished, "cost": spent}) + "\n")
    return spent


def run_one(client, claim_id: str, setup: dict, run_dir: Path) -> str:
    """Extract one claim (two calls) and save the result. Returns a one-line progress message.

    Three outcomes, as in model_selection.run_one:
      ok         a claim came back: saved and scored later
      failed     a reply was unusable (cut off, refused, invalid): saved and
                 counted as a failure, with the cost of both calls
      API error  a call itself failed (network, overload, rate limit after the
                 SDK's own retries): logged with the cost of the other call if
                 it finished, NOT saved, so the next run retries the claim.
                 An error in our request or key stops the run instead.
    """
    try:
        result = extract_ub04_claim(client, claim_id, view=setup["view"], effort=setup["effort"],
                                    model=setup["model"])
    except anthropic.APIError as error:
        spent = _log_api_error(run_dir, claim_id, error)
        if isinstance(error, STOPPING_ERRORS):
            raise  # our request or key is wrong: every claim would fail the same way, so stop
        return (f"{claim_id}  API ERROR, not scored, will be retried: {type(error).__name__}"
                + (f" (${spent:.4f} spent on the call that finished)" if spent else ""))

    record = {
        "claim_id": claim_id,
        "status": "ok" if result.ok else "failed",
        "error": result.error,
        "stop_reason": result.stop_reason,
        # With fallbacks on, another model may have answered a call: then the
        # claim does not measure this setup, so we record who answered each call.
        "served_models": {call: getattr(c.response, "model", None) for call, c in result.calls.items()},
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost": result.cost,
        "seconds": round(result.seconds, 2),              # the two API calls, side by side
        "total_seconds": round(result.total_seconds, 2),  # the whole claim, end to end (latency)
        "calls": {
            call: {"stop_reason": c.stop_reason, "input_tokens": c.input_tokens, "output_tokens": c.output_tokens,
                   "cost": c.cost, "seconds": round(c.seconds, 2),
                   "thinking": any(block.type == "thinking" for block in c.response.content)}
            for call, c in result.calls.items()
        },
        "raw": result.raw.model_dump(mode="json") if result.raw else None,
        "claim": result.claim.model_dump(mode="json") if result.claim else None,
        "problems": [asdict(p) for p in result.problems],
    }
    (run_dir / "claims" / f"{claim_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if result.calls:
        responses = {call: json.loads(c.response.to_json()) for call, c in result.calls.items()}
        (run_dir / "responses" / f"{claim_id}.json").write_text(json.dumps(responses, indent=2), encoding="utf-8")
    return (f"{claim_id}  {record['status']:<6} {result.input_tokens:>6,} in / {result.output_tokens:>5,} out"
            f"  ${result.cost:.4f}  {result.total_seconds:5.1f} s"
            + (f"  ERROR: {result.error}" if result.error else ""))


def estimated_cost(model: str) -> float:
    """A rough cost per claim before running: ~15,300 tokens in and ~2,700 out for the two calls
    (the averages of the two trial claims of extract_one_ub04.py)."""
    price_input, price_output = PRICES_PER_MTOK[model]
    return (15_300 * price_input + 2_700 * price_output) / 1_000_000


def cmd_run(args) -> None:
    run_dir = MODEL_SELECTION_UB04_DIR / args.run
    setup = run_setup(args.view, args.effort, args.model)

    # Resuming? Then the setup must be the same as when the run started.
    settings_path = run_dir / "settings.json"
    if settings_path.exists():
        saved = json.loads(settings_path.read_text(encoding="utf-8"))
        check_setup(f"Run '{args.run}'", saved["setup"], setup,
                    "Use a new run name instead of mixing two setups in one run.")
        check_run(run_dir)  # and today's code still converts its saved readings the same way
    elif any((run_dir / "claims").glob("*.json")):
        raise SystemExit(f"Run '{args.run}' has saved claims but no settings.json: nobody can tell which setup "
                         "made them. Use a new run name.")
    else:
        (run_dir / "claims").mkdir(parents=True, exist_ok=True)
        (run_dir / "responses").mkdir(exist_ok=True)
        settings_path.write_text(json.dumps({
            "setup": setup,
            "git_commit": git_commit(),
            "started": datetime.now().isoformat(timespec="seconds"),
        }, indent=2), encoding="utf-8")

    claim_ids = dev_ub04_claim_ids()[: args.limit]  # [:None] = all of them
    todo = [c for c in claim_ids if not (run_dir / "claims" / f"{c}.json").exists()]
    print(f"Run '{args.run}': {setup}")
    print(f"{len(claim_ids) - len(todo)} claims already done, {len(todo)} to run "
          f"with {args.workers} at a time, two calls each (roughly ${estimated_cost(args.model) * len(todo):.2f}).\n")

    # The SDK waits and retries on rate limits and overloads by itself; with
    # several calls at once we may hit the rate limit, so allow more retries.
    client = get_client().with_options(max_retries=6)
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, client, c, setup, run_dir) for c in todo]
        try:
            for future in as_completed(futures):
                done += 1
                message = future.result()
                with _print_lock:
                    print(f"[{done:>2}/{len(todo)}] {message}", flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)  # stop the claims not started yet
            raise

    print(f"\nNext: python -m evals.model_selection_ub04 score {args.run}")


# =============================================================================
# 3. SCORE: compare the saved results with the answer keys
# =============================================================================


def check_run(run_dir: Path) -> tuple[dict, dict[str, dict]]:
    """(settings, saved records by claim id) of a UB-04 run that still describes today's code.

    The two free checks of model_selection.check_run: the run's setup (prompts
    and requests) must be the one today's code uses, and today's
    normalize_ub04.py must convert every saved reading into exactly the final
    claim and problems that were saved.
    """
    if not (run_dir / "settings.json").exists():
        raise SystemExit(f"No run found at {run_dir}")
    settings = json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
    saved = settings["setup"]
    if saved.get("form") != FORM:
        raise SystemExit(f"{run_dir} is not a UB-04 run (its setup: {saved}).")
    check_setup(f"Run '{run_dir.name}'", saved, run_setup(saved["view"], saved["effort"], saved["model"]),
                "Its results no longer describe this code: run it again under a new name, "
                "or go back to the code that made it.")
    records = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "claims").glob("*.json"))}
    converted_otherwise = []
    for claim_id, record in records.items():
        if record["raw"] is not None:
            claim, problems = to_ub04_claim(RawUb04Claim.model_validate(record["raw"]))
            if claim.model_dump(mode="json") != record["claim"] or [asdict(p) for p in problems] != record["problems"]:
                converted_otherwise.append(claim_id)
    if converted_otherwise:
        raise SystemExit(f"Run '{run_dir.name}': today's normalize_ub04.py converts {len(converted_otherwise)} of "
                         f"its saved readings differently ({', '.join(converted_otherwise[:5])}). "
                         "Its results no longer describe this code.")
    return settings, records


def score_record(claim_id: str, record: dict) -> ClaimScore:
    """Score one saved claim, each value with the raw text it was read as."""
    score = score_claim(claim_id, load_ub04_answer_key(claim_id).model_dump(mode="json"), record["claim"])
    raw_flat = raw_flat_of(RawUb04Claim.model_validate(record["raw"]))
    for value in score.values:
        value.printed_as = printed_as(raw_flat, value.path)
    return score


def load_run(run_dir: Path) -> tuple[dict, dict[str, dict], dict[str, ClaimScore]]:
    """(settings, saved records by claim id, scores of the claims that came back), once check_run passes."""
    settings, records = check_run(run_dir)
    scores = {claim_id: score_record(claim_id, r) for claim_id, r in records.items() if r["status"] == "ok"}
    return settings, records, scores


def api_errors(run_dir: Path) -> list[dict]:
    """The API errors logged by a run (retried claims included): each with the cost of its finished call."""
    path = run_dir / "api_errors.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def answered_by_other_model(record: dict, model: str) -> bool:
    """Did a fallback model answer one of the claim's calls?"""
    return any(served not in (None, model) for served in record["served_models"].values())


def build_report(run_name: str, settings: dict, records: dict, scores: dict[str, ClaimScore],
                 errors: list[dict]) -> list[str]:
    info = manifest()
    setup = settings["setup"]
    claim_ids = dev_ub04_claim_ids()
    values = [v for s in scores.values() for v in s.values]
    failed = {c: r for c, r in records.items() if r["status"] != "ok"}
    other_model = {c: r["served_models"] for c, r in records.items() if answered_by_other_model(r, setup["model"])}
    not_run = [c for c in claim_ids if c not in records]
    out = []
    say = out.append

    say(f"=== Model selection run, UB-04: {run_name} ===")
    say(f"Setup: {setup['model']} | view {setup['view']} | effort {setup['effort']} | "
        f"prompt {setup['prompt_fingerprint']} | request {setup['request_fingerprint']} | "
        f"code {settings['git_commit']} | started {settings['started']}")
    n_scanned = sum(not has_text_layer(c) for c in claim_ids)
    say(f"Claims: {len(claim_ids)} dev UB-04 ({len(claim_ids) - n_scanned} digital, {n_scanned} scanned or faxed), "
        f"two calls each | {len(scores)} extracted | {len(failed)} failed | {len(not_run)} not run yet")
    for c, r in failed.items():
        say(f"  FAILED {c}: {r['error']}")
    if other_model:
        say(f"  WARNING: answered by another model (fallback): {other_model}")

    # --- Headline ------------------------------------------------------------
    total = breakdown(values, lambda v: "all")["all"] if values else None
    if total is None:
        say("\nNothing to score yet.")
        return out
    baseline = blank_reader_baseline([load_ub04_answer_key(c).model_dump(mode="json") for c in scores])
    perfect = sum(s.perfect for s in scores.values())
    line_count_wrong = [s for s in scores.values() if not s.lines_match]
    problems = [(c, p) for c, r in records.items() for p in r["problems"]]
    say("\nHEADLINE")
    say(f"  Printed values correct    {str(total.printed):<22} boxes with something printed: THE main number")
    say(f"  All values correct        {str(total.all_values):<22} also counts blank boxes left blank")
    say(f"  Blank-box baseline        {str(baseline):<22} an extractor that leaves EVERY box blank")
    say(f"  Hallucinated values       {total.invented:<22} a value written where the form is blank, or for a line "
        "that does not exist")
    say(f"  Perfect claims            {f'{perfect}/{len(claim_ids)}':<22} every value right "
        "(failed or not run = not perfect)")
    say(f"  Service-line count wrong  {len(line_count_wrong):<22} claims (a wrong count shifts every later line)")
    say(f"  Conversion problems       {len(problems):<22} values normalize_ub04.py could not convert")

    # --- Breakdowns ------------------------------------------------------------
    out += _table("BY FIELD GROUP", breakdown(values, lambda v: field_group(v.path, UB04_FIELD_GROUPS)),
                  UB04_GROUP_ORDER)
    out += _table("BY CAPTURE", breakdown(values, lambda v: info[v.claim_id]["source"]),
                  ["digital", "scan", "fax"])
    out += _table("BY CAPTURE AND SEVERITY", breakdown(values, lambda v: capture(info[v.claim_id])),
                  ["digital"] + [f"{s} {d}" for s in ("scan", "fax") for d in ("mild", "moderate", "heavy")])
    out += _table("BY DIFFICULTY", breakdown(values, lambda v: info[v.claim_id]["difficulty"]),
                  ["easy", "moderate", "hard"])
    out += _table("BY PAGE COUNT", breakdown(values, lambda v: f"{info[v.claim_id]['page_count']} page(s)"))
    out += _table("CLAIM HAS KNOWN PRINTED ERRORS",
                  breakdown(values, lambda v: "yes" if info[v.claim_id]["has_planted_issues"] == "True" else "no"),
                  ["yes", "no"])
    by_type = breakdown(values, lambda v: field_type(v.path))
    weak = {k: r for k, r in by_type.items() if r.all_values.right < r.all_values.total}
    out += _table("FIELD TYPES WITH AT LEAST ONE ERROR", weak) if weak else ["\nFIELD TYPES WITH ERRORS: none"]

    # --- Claims with errors -------------------------------------------------------
    bad = [s for s in scores.values() if not s.perfect]
    say(f"\nCLAIMS WITH ERRORS ({len(bad)})")
    if bad:
        say(f"  {'claim':<12} {'capture':<14} {'difficulty':<10} {'pages':<6} {'lines key/got':<14} {'wrong':<6} kinds")
        for s in bad:
            kinds = ", ".join(f"{n} {k}" for k, n in sorted(Counter(v.kind for v in s.wrong).items()))
            say(f"  {s.claim_id:<12} {capture(info[s.claim_id]):<14} {info[s.claim_id]['difficulty']:<10} "
                f"{info[s.claim_id]['page_count']:<6} "
                f"{s.lines_expected}/{s.lines_got:<12} {len(s.wrong):<6} {kinds}"
                + ("   <- LINE COUNT WRONG" if not s.lines_match else ""))

    # --- Cost and time ---------------------------------------------------------------
    rec = list(records.values())
    costs, secs = [r["cost"] for r in rec], [r["total_seconds"] for r in rec]
    error_cost = sum(e["cost"] for e in errors)
    say(f"\nCOST AND TIME ({len(rec)} claims, two calls each)")
    say(f"  total ${sum(costs):.2f} | per claim: average ${statistics.mean(costs):.3f}, max ${max(costs):.3f}")
    say(f"  tokens per claim: input {statistics.mean(r['input_tokens'] for r in rec):,.0f} average, "
        f"output {statistics.mean(r['output_tokens'] for r in rec):,.0f} average / "
        f"{max(r['output_tokens'] for r in rec):,} max")
    say(f"  seconds per claim (latency, the two calls side by side): average {statistics.mean(secs):.1f}, "
        f"max {max(secs):.1f}")
    for call in CALLS:
        made = [r["calls"][call] for r in rec if call in r["calls"]]
        if made:
            say(f"  {call:<7} call: input {statistics.mean(c['input_tokens'] for c in made):,.0f} average, "
                f"output {statistics.mean(c['output_tokens'] for c in made):,.0f} average / "
                f"{max(c['output_tokens'] for c in made):,} max, {statistics.mean(c['seconds'] for c in made):.1f} s "
                f"average, thinking in {sum(c['thinking'] for c in made)}/{len(made)}")
    if errors:
        say(f"  API errors: {len(errors)} logged (claims retried, not scored), ${error_cost:.4f} spent on "
            "their calls that finished")

    # --- Problems and wrong values -----------------------------------------------------
    if problems:
        say("\nCONVERSION PROBLEMS")
        for c, p in problems:
            say(f"  {c} {p['path']}: printed {p['raw']!r} -> {p['message']}")
    wrong = [v for s in scores.values() for v in s.wrong]
    say(f"\nWRONG VALUES ({len(wrong)}, also in wrong_values.csv)")
    if wrong:
        say(f"  {'claim':<12} {'field':<38} {'answer key':<22} {'extracted':<22} {'kind':<9} read on the form")
        for v in wrong:
            say(f"  {v.claim_id:<12} {_short(v.path, 38):<38} {_short(v.expected, 22):<22} "
                f"{_short(v.got, 22):<22} {v.kind:<9} {v.printed_as!r}")
    return out


def write_wrong_values(path: Path, scores: dict[str, ClaimScore]) -> None:
    """One row per wrong value, for error analysis in Excel; the empty 'cause' column is filled in by hand."""
    info = manifest()
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: Excel reads it correctly
        writer = csv.writer(f)
        writer.writerow(["claim_id", "capture", "difficulty", "pages", "field_group", "field", "answer_key",
                         "extracted", "kind", "read_on_form", "cause"])
        for s in scores.values():
            for v in s.wrong:
                writer.writerow([v.claim_id, capture(info[v.claim_id]), info[v.claim_id]["difficulty"],
                                 info[v.claim_id]["page_count"], field_group(v.path, UB04_FIELD_GROUPS), v.path,
                                 v.expected, v.got, v.kind, v.printed_as, ""])


def cmd_score(args) -> None:
    run_dir = MODEL_SELECTION_UB04_DIR / args.run
    settings, records, scores = load_run(run_dir)
    report = build_report(args.run, settings, records, scores, api_errors(run_dir))
    print("\n".join(report))
    (run_dir / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_wrong_values(run_dir / "wrong_values.csv", scores)
    print(f"\nSaved report.txt and wrong_values.csv to {run_dir}")


# =============================================================================
# 4. COMPARE: two runs, value by value
# =============================================================================


def cmd_compare(args) -> None:
    settings_a, records_a, a = load_run(MODEL_SELECTION_UB04_DIR / args.run_a)
    settings_b, records_b, b = load_run(MODEL_SELECTION_UB04_DIR / args.run_b)
    both = sorted(a.keys() & b.keys())
    if not both:
        raise SystemExit(f"Runs '{args.run_a}' and '{args.run_b}' have no extracted claim in common: "
                         "nothing to compare.")
    counts, differences = compare_runs(a, b)
    n = sum(counts.values())

    print(f"Comparing {args.run_a} and {args.run_b} on the {len(both)} claims both extracted ({n:,} values)\n")
    for name, settings, records, scores in ((args.run_a, settings_a, records_a, a),
                                            (args.run_b, settings_b, records_b, b)):
        values = [v for c in both for v in scores[c].values]
        row = breakdown(values, lambda v: "all")["all"]
        cost = sum(records[c]["cost"] for c in both)
        s = settings["setup"]
        print(f"  {name:<16} {s['model']:<18} view {s['view']:<6} effort {s['effort']:<7} "
              f"printed {str(row.printed):<20} all {str(row.all_values):<20} cost ${cost:.2f}")
    print(f"\n  right in both: {counts[(True, True)]:,} | wrong in both: {counts[(False, False)]:,} | "
          f"right only in {args.run_a}: {counts[(True, False)]} | right only in {args.run_b}: {counts[(False, True)]}")

    if differences:
        print(f"\n  {'claim':<12} {'field':<38} {'answer key':<20} {args.run_a[:20]:<20} {args.run_b[:20]}")
        for va, vb in differences:
            print(f"  {va.claim_id:<12} {_short(va.path, 38):<38} {_short(va.expected, 20):<20} "
                  f"{_short(va.got, 20):<20} {_short(vb.got if vb else None, 20)}")


# =============================================================================
# 5. SUMMARY: every run, on scanned, digital and all claims (results/)
# =============================================================================


def subset_claims(subset: str) -> list[str]:
    """The dev UB-04 claims in a subset: 'scanned' (scanned or faxed), 'digital' or 'all'."""
    claim_ids = dev_ub04_claim_ids()
    if subset == "all":
        return claim_ids
    return [c for c in claim_ids if has_text_layer(c) == (subset == "digital")]


def run_summary(run_dir: Path) -> list[dict]:
    """The averages for one run: one row per claim subset (scanned, digital, all).
    The rows have the keys of model_selection.run_summary, so its selection rule applies as it is."""
    settings, records, scores = load_run(run_dir)
    setup = settings["setup"]
    errors = api_errors(run_dir)

    def claim_accuracy(score: ClaimScore) -> float:  # printed values of one claim
        printed_values = [v for v in score.values if v.printed]
        return sum(v.correct for v in printed_values) / len(printed_values)

    rows = []
    for subset in SUBSETS:
        claim_ids = subset_claims(subset)
        rec = [records[c] for c in claim_ids if c in records]
        sub_scores = {c: scores[c] for c in claim_ids if c in scores}
        values = [v for s in sub_scores.values() for v in s.values]
        printed = breakdown(values, lambda v: "all")["all"].printed if values else Tally()
        calls = [c for r in rec for c in r["calls"].values()]
        nan = float("nan")
        rows.append({
            "run": run_dir.name,
            "model": setup["model"],
            "view": setup["view"],
            "effort": setup["effort"],
            "prompt": setup["prompt_fingerprint"],
            "claims": subset,
            "claims_expected": len(claim_ids),
            "claims_extracted": len(sub_scores),
            "claims_failed": sum(r["status"] != "ok" for r in rec),
            # with fallbacks on, another model may have answered: then the run is not this setup
            "answers_from_other_model": sum(answered_by_other_model(r, setup["model"]) for r in rec),
            "printed_values_right": printed.right,
            "printed_values_total": printed.total,
            "value_accuracy": printed.rate,  # pooled over all printed values (micro average)
            "avg_claim_accuracy": statistics.mean(map(claim_accuracy, sub_scores.values())) if sub_scores else nan,
            "perfect_claims": sum(s.perfect for s in sub_scores.values()),
            "hallucinated_values": sum(v.invented for v in values),
            "line_count_wrong": sum(not s.lines_match for s in sub_scores.values()),
            "avg_cost": statistics.mean(r["cost"] for r in rec) if rec else nan,
            "total_cost": sum(r["cost"] for r in rec),
            # the finished calls of claims that hit an API error, paid for but not scored
            "api_error_cost": sum(e["cost"] for e in errors if e["claim_id"] in claim_ids),
            "avg_latency_s": statistics.mean(r["total_seconds"] for r in rec) if rec else nan,
            "max_latency_s": max(r["total_seconds"] for r in rec) if rec else nan,
            "avg_input_tokens": statistics.mean(r["input_tokens"] for r in rec) if rec else nan,
            "avg_output_tokens": statistics.mean(r["output_tokens"] for r in rec) if rec else nan,
            "calls_made": len(calls),
            "calls_with_thinking": sum(c["thinking"] for c in calls),
            # wrong PRINTED values by field, for the pooled table (hallucinated values are counted on their own)
            "_errors": Counter(field_type(v.path) for v in values if v.printed and not v.correct),
        })
    return rows


def _subset_table(rows: list[dict]) -> list[str]:
    lines = [
        "| Model | View | Effort | Value accuracy | Avg claim accuracy | Perfect claims | Hallucinated values "
        "| Avg cost / claim | Avg latency / claim | Max latency | Calls with thinking |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {MODEL_NAMES.get(r['model'], r['model'])} | {r['view']} | {r['effort']}{_incomplete_note(r)} "
            f"| {_rate(r['printed_values_right'], r['printed_values_total'])} | {r['avg_claim_accuracy']:.2%} "
            f"| {r['perfect_claims']}/{r['claims_expected']} | {r['hallucinated_values']} | ${r['avg_cost']:.4f} "
            f"| {r['avg_latency_s']:.1f} s | {r['max_latency_s']:.1f} s "
            f"| {r['calls_with_thinking']}/{r['calls_made']} |"
        )
    return lines


def summary_markdown(rows: list[dict]) -> str:
    counts = {subset: len(subset_claims(subset)) for subset in SUBSETS}
    complete_runs = {r["run"] for r in rows if r["claims"] == "all" and _complete(r)}
    prompts = sorted({r["prompt"] for r in rows})
    blank_box = blank_reader_baseline([load_ub04_answer_key(c).model_dump(mode="json") for c in subset_claims("all")])
    every_claim = [r for r in rows if r["claims"] == "all"]
    incomplete = [r for r in every_claim if not _complete(r)]
    spent = sum(r["total_cost"] + r["api_error_cost"] for r in every_claim)
    lines = [
        "# Model selection for the UB-04: choosing the model, input view and effort on the dev set",
        "",
        f"The dev split has {counts['all']} UB-04 claims: {counts['digital']} digital PDFs and "
        f"{counts['scanned']} scanned or faxed claims, which are page images only (no text layer). The extractor "
        "reads each claim in two calls, side by side: one for the header boxes, one for the service lines and "
        "their totals. Each run extracts every claim with one setup: one run per model, view and effort, and "
        f"the same prompts for every model (fingerprint {', '.join(prompts)}). Generated by "
        f"`python -m evals.model_selection_ub04 summary` on {datetime.now():%Y-%m-%d} from the saved runs.",
        "",
        "These are DEV-split numbers, used to choose the configuration. The final results come from one run "
        "of the chosen configuration on the held-out eval split.",
    ]
    for subset, title in SUBSETS.items():
        subset_rows = [r for r in rows if r["claims"] == subset]
        first_complete = next((r for r in subset_rows if _complete(r)), None)
        values = (f", {first_complete['printed_values_total']:,} printed values per complete run"
                  if first_complete else "")
        lines += ["", f"## {title} ({counts[subset]} claims{values})", ""]
        lines += _subset_table(subset_rows)
    pooled = {subset: pooled_by_model([r for r in rows if r["claims"] == subset and r["run"] in complete_runs])
              for subset in SUBSETS}
    shapes = {model: (a["runs"], a["total"]) for model, a in pooled["all"].items()}
    # A model whose runs are all incomplete has no pooled row at all: name it, never drop it silently.
    without = sorted({r["model"] for r in every_claim} - set(shapes), key=MODELS.index)
    if len(set(shapes.values())) == 1 and not without:
        n_runs, n_values = next(iter(shapes.values()))
        pooled_note = (f"Only complete runs are pooled: every model has {n_runs} runs and {n_values:,} printed "
                       "values.")
    else:
        pooled_note = ("WARNING: the models do not have the same complete runs, so their pooled numbers are not "
                       "directly comparable: "
                       + ", ".join([f"{MODEL_NAMES.get(m, m)} {r} runs / {v:,} values" for m, (r, v) in shapes.items()]
                                   + [f"{MODEL_NAMES.get(m, m)} no complete run" for m in without])
                       + ".")
    if incomplete:
        decision = ("Not chosen yet: every run must be complete first. Incomplete: "
                    + "; ".join(f"{r['run']}{_incomplete_note(r)}" for r in incomplete) + ".")
    else:
        best, _ = choose(rows, FORM)
        decision = (f"Chosen: **{MODEL_NAMES.get(best['model'], best['model'])}, {best['view']} view, effort "
                    f"{best['effort']}** ({best['value_accuracy']:.2%} value accuracy on all {counts['all']} claims, "
                    f"${best['avg_cost']:.4f} and {best['avg_latency_s']:.1f} s per claim).")
    lines += [
        "",
        f"Total spent on these {len(every_claim)} runs: ${spent:.2f} (the calls of claims retried after an API "
        "error included).",
        "",
        "## Each model, its runs pooled",
        "",
        pooled_note,
        "",
        "| Model | Runs | Scanned or faxed | Digital PDFs | All claims | Wrong values (all) "
        "| Claim reads with an error (all) | Hallucinated values (all) | Avg cost / claim | Avg latency / claim "
        "| Most common wrong values (field and count) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model in sorted(pooled["all"], key=MODELS.index):
        a = pooled["all"][model]
        rates = [_rate(pooled[s][model]["right"], pooled[s][model]["total"], 3) if model in pooled[s] else "-"
                 for s in SUBSETS]
        common = ", ".join(f"{field} {n}" for field, n in a["errors"].most_common(4)) or "none"
        lines.append(
            f"| {MODEL_NAMES.get(model, model)} | {a['runs']} | {' | '.join(rates)} | {a['total'] - a['right']} "
            f"| {a['claim_reads'] - a['perfect']}/{a['claim_reads']} | {a['invented']} | ${a['avg_cost']:.4f} "
            f"| {a['avg_latency_s']:.1f} s | {common} |"
        )
    lines += [
        "",
        "## Selection rule: accuracy first, then cost, then latency",
        "",
        "The rule of the CMS-1500 (results/model_selection_dev.md): the model is chosen on its accuracy over "
        "all claims, pooled over its runs (more data, less noise), then the most accurate, cheapest and fastest "
        "view and effort within that model. A configuration is chosen only once every run is complete: every "
        "claim extracted, none failed, none answered by a fallback model. Otherwise a run with a failed claim "
        "would drop out of its model's pool instead of counting against the model.",
        "",
        decision,
        "",
        "## How to read the tables",
        "",
        "- **Value accuracy**: correct values / all values printed on the forms, pooled over the claims "
        "(micro average). Blank boxes are left out: an extractor that leaves every box blank would already "
        f"get {blank_box.rate:.1%} of ALL values right.",
        "- **Avg claim accuracy**: each claim's printed-value accuracy, averaged over the claims (macro average).",
        "- **Perfect claims**: claims with every value right.",
        "- **Hallucinated values**: a value written where the form is blank, or for a line that does not exist.",
        "- **Avg cost / claim**: both calls, from the token counts the API returns, at each model's list price. "
        "Token counts are in the CSV.",
        "- **Latency / claim**: wall-clock seconds for one claim end to end (prepare the input, the two API calls "
        "side by side, validate, convert), with 4 claims processed in parallel.",
        "- **Views**: pdf sends the PDF file itself; image sends page images rendered at 144 dpi, below the "
        "scans' 150 to 200 dpi and the faxes' 204 dpi across the page.",
        "- **Calls with thinking**: how many calls (two per claim) returned a thinking block. At these effort "
        "levels the LLM often answers without thinking.",
        "- **Uncertainty**: these are small samples. Zero errors in n claims still allows an error on up to "
        "~3/n of claims at 95% confidence (the rule of three): "
        + ", ".join(f"~{3 / counts[s]:.0%} for {phrase.format(n=counts[s])}"
                    for s, phrase in (("scanned", "the {n} scanned or faxed claims"),
                                      ("digital", "the {n} digital claims"), ("all", "all {n} claims"))
                    if counts[s]) + ". "
        "Ties at 100% therefore say \"no difference found on this data\", not \"no difference\".",
        "- Effort levels are calibrated per model: \"medium\" on one model is not the same amount of "
        "thinking as \"medium\" on another.",
    ]
    return "\n".join(lines) + "\n"


def cmd_summary(args) -> None:
    run_dirs = [d for d in sorted(MODEL_SELECTION_UB04_DIR.iterdir()) if (d / "settings.json").exists()]
    rows = sorted((row for d in run_dirs for row in run_summary(d)), key=_order)
    check_comparable(rows, "outputs/model_selection_ub04")
    RESULTS_DIR.mkdir(exist_ok=True)
    markdown = summary_markdown(rows)
    (RESULTS_DIR / "model_selection_ub04_dev.md").write_text(markdown, encoding="utf-8", newline="\n")
    with (RESULTS_DIR / "model_selection_ub04_dev.csv").open("w", newline="", encoding="utf-8") as f:
        fields = [k for k in rows[0] if not k.startswith("_")]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(markdown)
    print(f"Saved model_selection_ub04_dev.md and model_selection_ub04_dev.csv to {RESULTS_DIR}")


# =============================================================================
# 6. Entry point
# =============================================================================


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Model selection: evaluate the extractor on the dev UB-04 claims.")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="extract every dev UB-04 claim (COSTS MONEY)")
    run.add_argument("run", help="a name for this run, e.g. opus_pdf_low")
    run.add_argument("--model", default=MODEL, choices=MODELS)
    run.add_argument("--view", default=DEFAULT_VIEW, choices=VIEWS)
    run.add_argument("--effort", default=DEFAULT_EFFORT, choices=EFFORTS)
    run.add_argument("--workers", type=int, default=4, help="claims extracted at the same time (two calls each)")
    run.add_argument("--limit", type=int, help="only the first N claims (a cheap first check)")
    run.set_defaults(func=cmd_run)

    score = commands.add_parser("score", help="score a run against the answer keys (free)")
    score.add_argument("run")
    score.set_defaults(func=cmd_score)

    compare = commands.add_parser("compare", help="compare two runs value by value (free)")
    compare.add_argument("run_a")
    compare.add_argument("run_b")
    compare.set_defaults(func=cmd_compare)

    summary = commands.add_parser("summary", help="every run on scanned, digital and all claims, saved to results/ "
                                                  "(free)")
    summary.set_defaults(func=cmd_summary)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
