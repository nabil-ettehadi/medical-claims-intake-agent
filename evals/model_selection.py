"""Model selection: run the extractor on every dev CMS-1500 claim and score it, per model, view and effort.

Three commands. Running costs money; scoring and comparing are free.

    python -m evals.model_selection run opus_pdf_medium --view pdf   # ~$3 with Opus, a few minutes
    python -m evals.model_selection run haiku_image_low --model claude-haiku-5-5 --view image --effort low
    python -m evals.model_selection score opus_pdf_medium            # free, repeat any time
    python -m evals.model_selection compare opus_pdf_medium haiku_image_low   # free
    python -m evals.model_selection summary                          # free: every run, scanned / digital / all

run      calls the API once per claim and saves EVERYTHING to outputs/model_selection/<run>/:
           settings.json        model, view, effort, prompt and request fingerprints,
                                git commit, date
           claims/<id>.json     raw values, final claim, problems, tokens, cost, time
           responses/<id>.json  the full API response
           api_errors.jsonl     calls that failed on the API side (network, overload).
                                These are NOT scored: running the same command again
                                retries them.
         Claims already saved are skipped, so an interrupted run resumes without
         paying twice. --limit 3 runs only the first 3 claims (a cheap first check).
score    reads the saved results, compares them with the answer keys, prints the
         report, and writes report.txt and wrong_values.csv (opens in Excel).
compare  compares two runs value by value on the same claims.
summary  one row per run (accuracy, cost, latency), written to results/model_selection_dev.md
         and .csv: the table that shows how the configuration was chosen.

Every command first checks that a saved run still describes today's code: the
same prompts and requests, and the same conversion of the saved readings
(check_run). A run that fails the check is refused, never reported.
"""

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import anthropic

from evals.evaluate import (
    GROUP_ORDER, ClaimScore, Tally, blank_reader_baseline, breakdown, compare_runs, field_group,
    field_type, score_claim,
)
from intake.config import DEFAULT_EFFORT, DEFAULT_VIEW, MODEL, MODELS, has_text_layer, OUTPUT_DIR, PRICES_PER_MTOK, REPO_ROOT, dev_cms1500_claim_ids, manifest
from intake.extractor import RAW_JSON_SCHEMA, SYSTEM_PROMPT, USER_INSTRUCTION, extract_claim, extraction_request
from intake.llm import get_client, request_fingerprint
from intake.normalize import to_claim
from intake.pdf_views import TEXT_VIEWS, VIEWS
from intake.raw_schema import RawCms1500Claim
from intake.schema import load_answer_key

MODEL_SELECTION_DIR = OUTPUT_DIR / "model_selection"
EFFORTS = ["low", "medium", "high", "xhigh", "max"]

# =============================================================================
# 1. Run settings: what a number means
# =============================================================================
# A score without its settings is useless a month later ("94%... of what?").
# So every run stores its setup. The "setup" part must stay identical for a
# run to be resumed: mixing two prompts in one run would measure neither.


def prompt_fingerprint() -> str:
    """A short hash of everything the LLM is told: the system prompt,
    the instruction and the schema (field descriptions are instructions too).
    Change one word and the fingerprint changes."""
    text = SYSTEM_PROMPT + USER_INSTRUCTION + json.dumps(RAW_JSON_SCHEMA, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def git_commit() -> str:
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()

    commit = git("rev-parse", "--short", "HEAD")
    return commit + (" + uncommitted changes" if git("status", "--porcelain", "intake", "evals") else "")


# The prompt fingerprint covers the words; the request fingerprint covers
# everything else the request carries (max_tokens, the fallback setting, the
# view: the PDF, or the page pictures with their size and pixels). It is taken
# on a digital claim, and on a faxed one for the views that read scans too.
FINGERPRINT_CLAIM = "claim_0170"  # a digital dev CMS-1500 claim of 3 pages
FINGERPRINT_SCAN = "claim_0252"   # a faxed dev CMS-1500 claim of 2 pages


def run_setup(view: str, effort: str, model: str = MODEL) -> dict:
    claims = [FINGERPRINT_CLAIM] + ([] if view in TEXT_VIEWS else [FINGERPRINT_SCAN])
    requests = [extraction_request(claim_id, view=view, effort=effort, model=model) for claim_id in claims]
    return {"model": model, "view": view, "effort": effort, "prompt_fingerprint": prompt_fingerprint(),
            "request_fingerprint": request_fingerprint(requests)}


def setup_differences(saved: dict, now: dict) -> list[str]:
    """What differs between a saved setup and the one today's code uses ([] if nothing).
    A setting missing on one side counts as a difference."""
    return [f"{key}: saved {saved.get(key)}, now {now.get(key)}" for key in sorted(set(saved) | set(now))
            if saved.get(key) != now.get(key)]


def check_setup(what: str, saved: dict, now: dict, advice: str) -> None:
    """Stop when saved results were made with another setup than the one today's code uses."""
    differences = setup_differences(saved, now)
    if differences:
        raise SystemExit(f"{what} was made with another setup than today's code uses:\n  "
                         + "\n  ".join(differences) + f"\n{advice}")


# =============================================================================
# 2. RUN: extract every claim and save everything
# =============================================================================

_print_lock = threading.Lock()  # several threads print progress; one line at a time


def run_one(client, claim_id: str, setup: dict, run_dir: Path) -> str:
    """Extract one claim and save the result. Returns a one-line progress message.

    Three outcomes:
      ok      a claim came back: saved and scored later
      failed  the LLM's reply was unusable (cut off, refused, invalid):
              saved, counted as a failure; a real outcome of our pipeline
      API error  the call itself failed (network, overload, rate limit after
              the SDK's own retries): logged but NOT saved, so the next run
              retries it. Plumbing problems must never be scored as model errors.
    """
    try:
        result = extract_claim(client, claim_id, view=setup["view"], effort=setup["effort"], model=setup["model"])
    except (anthropic.BadRequestError, anthropic.AuthenticationError,
            anthropic.PermissionDeniedError, anthropic.NotFoundError):
        raise  # our request or key is wrong: every claim would fail the same way, so stop
    except anthropic.APIError as error:
        with _print_lock, (run_dir / "api_errors.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"claim_id": claim_id, "time": datetime.now().isoformat(timespec="seconds"),
                                "error": type(error).__name__, "message": str(error)}) + "\n")
        return f"{claim_id}  API ERROR, not scored, will be retried: {type(error).__name__}"

    record = {
        "claim_id": claim_id,
        "status": "ok" if result.ok else "failed",
        "error": result.error,
        "stop_reason": result.stop_reason,
        # With fallbacks on, another model may have answered. A score from the
        # wrong model measures nothing, so we record who actually answered.
        "served_model": getattr(result.response, "model", None),
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost": result.cost,
        "seconds": round(result.seconds, 2),              # the API call alone
        "total_seconds": round(result.total_seconds, 2),  # the whole claim, end to end (latency)
        "raw": result.raw.model_dump(mode="json") if result.raw else None,
        "claim": result.claim.model_dump(mode="json") if result.claim else None,
        "problems": [asdict(p) for p in result.problems],
    }
    (run_dir / "claims" / f"{claim_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if result.response is not None:
        (run_dir / "responses" / f"{claim_id}.json").write_text(result.response.to_json(), encoding="utf-8")
    return (f"{claim_id}  {record['status']:<6} {result.input_tokens:>6,} in / {result.output_tokens:>5,} out"
            f"  ${result.cost:.4f}  {result.total_seconds:5.1f} s" + (f"  ERROR: {result.error}" if result.error else ""))


def estimated_cost(model: str) -> float:
    """A rough cost per claim before running: ~11K tokens in, ~1.1K out (the averages of the dev runs)."""
    price_input, price_output = PRICES_PER_MTOK[model]
    return (11_000 * price_input + 1_100 * price_output) / 1_000_000


def claims_for(view: str) -> list[str]:
    """The dev CMS-1500 claims a view can read: text views only read digital PDFs."""
    claim_ids = dev_cms1500_claim_ids()
    return [c for c in claim_ids if has_text_layer(c)] if view in TEXT_VIEWS else claim_ids


def capture(row: dict) -> str:
    """'digital', or the capture type and severity of a scanned or faxed claim, e.g. 'fax moderate'."""
    return "digital" if row["source"] == "digital" else f"{row['source']} {row['degradation']}"


def cmd_run(args) -> None:
    run_dir = MODEL_SELECTION_DIR / args.run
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

    claim_ids = claims_for(args.view)[: args.limit]  # [:None] = all of them
    todo = [c for c in claim_ids if not (run_dir / "claims" / f"{c}.json").exists()]
    print(f"Run '{args.run}': {setup}")
    skipped = len(dev_cms1500_claim_ids()) - len(claims_for(args.view))
    if skipped:
        print(f"{skipped} scanned or faxed claims skipped: the {args.view} view needs a text layer.")
    print(f"{len(claim_ids) - len(todo)} claims already done, {len(todo)} to run "
          f"with {args.workers} at a time (roughly ${estimated_cost(args.model) * len(todo):.2f}).\n")

    # The SDK waits and retries on rate limits and overloads by itself; with
    # several calls at once we may hit the rate limit, so allow more retries.
    client = get_client().with_options(max_retries=6)
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, client, c, setup, run_dir) for c in todo]
        try:
            for future in as_completed(futures):
                done += 1
                with _print_lock:
                    print(f"[{done:>2}/{len(todo)}] {future.result()}", flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)  # stop the calls not started yet
            raise

    print(f"\nNext: python -m evals.model_selection score {args.run}")


# =============================================================================
# 3. SCORE: compare the saved results with the answer keys
# =============================================================================


def check_run(run_dir: Path) -> tuple[dict, dict[str, dict]]:
    """(settings, saved records by claim id) of a run that still describes today's code.

    Two free checks. The run's setup (prompts and requests) must be the one
    today's code uses. And today's normalize.py must convert every saved reading
    into exactly the final claim that was saved: the readings are what was
    measured, the conversion is plain code that may have changed since.
    """
    if not (run_dir / "settings.json").exists():
        raise SystemExit(f"No run found at {run_dir}")
    settings = json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
    saved = settings["setup"]
    check_setup(f"Run '{run_dir.name}'", saved, run_setup(saved["view"], saved["effort"], saved["model"]),
                "Its results no longer describe this code: run it again under a new name, "
                "or go back to the code that made it.")
    records = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "claims").glob("*.json"))}
    converted_otherwise = []
    for claim_id, record in records.items():
        if record["raw"] is not None:
            claim, problems = to_claim(RawCms1500Claim.model_validate(record["raw"]))
            if claim.model_dump(mode="json") != record["claim"] or [asdict(p) for p in problems] != record["problems"]:
                converted_otherwise.append(claim_id)
    if converted_otherwise:
        raise SystemExit(f"Run '{run_dir.name}': today's normalize.py converts {len(converted_otherwise)} of its "
                         f"saved readings differently ({', '.join(converted_otherwise[:5])}). "
                         "Its results no longer describe this code.")
    return settings, records


def load_run(run_dir: Path) -> tuple[dict, dict[str, dict], dict[str, ClaimScore]]:
    """(settings, saved records by claim id, scores of the claims that came back), once check_run passes."""
    settings, records = check_run(run_dir)
    scores = {
        claim_id: score_claim(claim_id, load_answer_key(claim_id).model_dump(mode="json"), r["claim"], r["raw"])
        for claim_id, r in records.items() if r["status"] == "ok"
    }
    return settings, records, scores


def _short(value, width: int) -> str:
    text = "-" if value is None else str(value)
    return text if len(text) <= width else text[: width - 2] + ".."


def _table(title: str, rows: dict, order=None) -> list[str]:
    lines = [f"\n{title:<34} {'printed values':<22} {'all values':<22} hallucinated"]
    for key in order or sorted(rows):
        if key in rows:
            r = rows[key]
            lines.append(f"  {key:<32} {str(r.printed):<22} {str(r.all_values):<22} {r.invented}")
    return lines


def build_report(run_name: str, settings: dict, records: dict, scores: dict[str, ClaimScore]) -> list[str]:
    info = manifest()
    setup = settings["setup"]
    claim_ids = claims_for(setup["view"])
    values = [v for s in scores.values() for v in s.values]
    failed = {c: r for c, r in records.items() if r["status"] != "ok"}
    other_model = {c: r["served_model"] for c, r in records.items() if r["served_model"] not in (None, setup["model"])}
    not_run = [c for c in claim_ids if c not in records]
    out = []
    say = out.append

    say(f"=== Model selection run: {run_name} ===")
    say(f"Setup: {setup['model']} | view {setup['view']} | effort {setup['effort']} | "
        f"prompt {setup['prompt_fingerprint']} | request {setup['request_fingerprint']} | "
        f"code {settings['git_commit']} | started {settings['started']}")
    n_scanned = sum(not has_text_layer(c) for c in claim_ids)
    say(f"Claims: {len(claim_ids)} dev CMS-1500 ({len(claim_ids) - n_scanned} digital, {n_scanned} scanned or faxed)"
        f" | {len(scores)} extracted | {len(failed)} failed | {len(not_run)} not run yet")
    for c, r in failed.items():
        say(f"  FAILED {c}: {r['error']}")
    if other_model:
        say(f"  WARNING: answered by another model (fallback): {other_model}")

    # --- Headline ------------------------------------------------------------
    total = breakdown(values, lambda v: "all")["all"] if values else None
    if total is None:
        say("\nNothing to score yet.")
        return out
    baseline = blank_reader_baseline([load_answer_key(c).model_dump(mode="json") for c in scores])
    perfect = sum(s.perfect for s in scores.values())
    line_count_wrong = [s for s in scores.values() if not s.lines_match]
    problems = [(c, p) for c, r in records.items() for p in r["problems"]]
    say("\nHEADLINE")
    say(f"  Printed values correct    {str(total.printed):<22} boxes with something printed: THE main number")
    say(f"  All values correct        {str(total.all_values):<22} also counts blank boxes left blank")
    say(f"  Blank-box baseline        {str(baseline):<22} an extractor that leaves EVERY box blank")
    say(f"  Hallucinated values       {total.invented:<22} a value written where the form is blank, or for a line "
        "that does not exist")
    say(f"  Perfect claims            {f'{perfect}/{len(claim_ids)}':<22} every value right (failed or not run = not perfect)")
    say(f"  Service-line count wrong  {len(line_count_wrong):<22} claims (a wrong count shifts every later line)")
    say(f"  Conversion problems       {len(problems):<22} values normalize.py could not convert")

    # --- Breakdowns ------------------------------------------------------------
    out += _table("BY FIELD GROUP", breakdown(values, lambda v: field_group(v.path)), GROUP_ORDER)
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
    costs, secs = [r["cost"] for r in rec], [_latency(r) for r in rec]
    say(f"\nCOST AND TIME ({len(rec)} calls)")
    say(f"  total ${sum(costs):.2f} | per claim: average ${statistics.mean(costs):.3f}, max ${max(costs):.3f}")
    say(f"  tokens per claim: input {statistics.mean(r['input_tokens'] for r in rec):,.0f} average, "
        f"output {statistics.mean(r['output_tokens'] for r in rec):,.0f} average / "
        f"{max(r['output_tokens'] for r in rec):,} max")
    say(f"  seconds per claim (latency): average {statistics.mean(secs):.1f}, max {max(secs):.1f}")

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


def _latency(record: dict) -> float:
    """Seconds to process the whole claim. Claims saved before total_seconds was
    recorded (digital claims only) have only the API call time; the local work
    adds under 0.1 s per digital claim on average (measured)."""
    return record.get("total_seconds", record["seconds"])


def write_wrong_values(path: Path, scores: dict[str, ClaimScore]) -> None:
    """One row per wrong value, for error analysis in Excel. The empty 'cause'
    column is for us to fill in by hand (misread digit, wrong box, ...)."""
    info = manifest()
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: Excel reads it correctly
        writer = csv.writer(f)
        writer.writerow(["claim_id", "capture", "difficulty", "pages", "field_group", "field", "answer_key",
                         "extracted", "kind", "read_on_form", "cause"])
        for s in scores.values():
            for v in s.wrong:
                writer.writerow([v.claim_id, capture(info[v.claim_id]), info[v.claim_id]["difficulty"],
                                 info[v.claim_id]["page_count"],
                                 field_group(v.path), v.path, v.expected, v.got, v.kind, v.printed_as, ""])


def cmd_score(args) -> None:
    run_dir = MODEL_SELECTION_DIR / args.run
    settings, records, scores = load_run(run_dir)
    report = build_report(args.run, settings, records, scores)
    print("\n".join(report))
    (run_dir / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_wrong_values(run_dir / "wrong_values.csv", scores)
    print(f"\nSaved report.txt and wrong_values.csv to {run_dir}")


# =============================================================================
# 4. COMPARE: two runs, value by value
# =============================================================================


def cmd_compare(args) -> None:
    settings_a, records_a, a = load_run(MODEL_SELECTION_DIR / args.run_a)
    settings_b, records_b, b = load_run(MODEL_SELECTION_DIR / args.run_b)
    both = sorted(a.keys() & b.keys())
    if not both:
        raise SystemExit(f"Runs '{args.run_a}' and '{args.run_b}' have no extracted claim in common: "
                         "nothing to compare.")
    counts, differences = compare_runs(a, b)
    n = sum(counts.values())

    print(f"Comparing {args.run_a} and {args.run_b} on the {len(both)} claims both extracted ({n:,} values)\n")
    for name, settings, records, scores in ((args.run_a, settings_a, records_a, a), (args.run_b, settings_b, records_b, b)):
        values = [v for c in both for v in scores[c].values]
        row = breakdown(values, lambda v: "all")["all"]
        cost = sum(records[c]["cost"] for c in both)
        s = settings["setup"]
        print(f"  {name:<16} view {s['view']:<7} effort {s['effort']:<7} prompt {s['prompt_fingerprint']}  "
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

RESULTS_DIR = REPO_ROOT / "results"
MODEL_NAMES = {"claude-opus-5-5": "Opus 5.5", "claude-sonnet-5-5": "Sonnet 5.5", "claude-haiku-5-5": "Haiku 5.5"}
VIEW_ORDER = ["pdf", "image", "layout", "plain"]


def _has_thinking(response_path: Path) -> bool:
    if not response_path.exists():
        return False
    return any(b["type"] == "thinking" for b in json.loads(response_path.read_text(encoding="utf-8"))["content"])


# The claim subsets each run is reported on, in the order of the summary.
SUBSETS = {
    "scanned": "Scanned or faxed claims only",
    "digital": "Digital PDF claims only",
    "all": "All claims, digital and scanned or faxed",
}


def subset_claims(subset: str) -> list[str]:
    """The dev CMS-1500 claims in a subset: 'scanned' (scanned or faxed), 'digital' or 'all'."""
    claim_ids = dev_cms1500_claim_ids()
    if subset == "all":
        return claim_ids
    return [c for c in claim_ids if has_text_layer(c) == (subset == "digital")]


def run_summary(run_dir: Path) -> list[dict]:
    """The averages for one run: one row per claim subset (scanned, digital, all).

    A run gets a row for a subset only if its view can read every claim in it:
    text views (plain, layout) have no row for scanned claims or for all
    claims, so every table compares runs on exactly the same claims.
    """
    settings, records, scores = load_run(run_dir)
    setup = settings["setup"]
    readable = set(claims_for(setup["view"]))

    def claim_accuracy(score: ClaimScore) -> float:  # printed values of one claim
        printed_values = [v for v in score.values if v.printed]
        return sum(v.correct for v in printed_values) / len(printed_values)

    rows = []
    for subset in SUBSETS:
        claim_ids = subset_claims(subset)
        if not claim_ids or not readable.issuperset(claim_ids):
            continue
        rec = [records[c] for c in claim_ids if c in records]
        sub_scores = {c: scores[c] for c in claim_ids if c in scores}
        values = [v for s in sub_scores.values() for v in s.values]
        printed = breakdown(values, lambda v: "all")["all"].printed if values else Tally()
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
            "answers_from_other_model": sum(r.get("served_model") not in (None, setup["model"]) for r in rec),
            "printed_values_right": printed.right,
            "printed_values_total": printed.total,
            "value_accuracy": printed.rate,  # pooled over all printed values (micro average)
            "avg_claim_accuracy": statistics.mean(map(claim_accuracy, sub_scores.values())) if sub_scores else nan,
            "perfect_claims": sum(s.perfect for s in sub_scores.values()),
            "hallucinated_values": sum(v.invented for v in values),
            "line_count_wrong": sum(not s.lines_match for s in sub_scores.values()),
            "avg_cost": statistics.mean(r["cost"] for r in rec) if rec else nan,
            "total_cost": sum(r["cost"] for r in rec),
            "avg_latency_s": statistics.mean(map(_latency, rec)) if rec else nan,
            "max_latency_s": max(map(_latency, rec)) if rec else nan,
            "latency_timed": _latency_timed(rec),
            "avg_input_tokens": statistics.mean(r["input_tokens"] for r in rec) if rec else nan,
            "avg_output_tokens": statistics.mean(r["output_tokens"] for r in rec) if rec else nan,
            "replies_with_thinking": sum(_has_thinking(run_dir / "responses" / f"{c}.json") for c in sub_scores),
            # wrong PRINTED values by field, for the pooled table (hallucinated values are counted on their own)
            "_errors": Counter(field_type(v.path) for v in values if v.printed and not v.correct),
        })
    return rows


def _latency_timed(rec: list[dict]) -> str:
    api_only = sum("total_seconds" not in r for r in rec)
    if not api_only:
        return "end to end"
    return "API call only" if api_only == len(rec) else f"API call only for {api_only} of {len(rec)} claims"


def check_comparable(rows: list[dict], folder: str = "outputs/model_selection") -> None:
    """A fair comparison: every model / view / effort counted once, and the same prompt for every run.
    folder: where the runs are saved, for the message."""
    runs_by_setup, runs_by_prompt = {}, {}
    for r in rows:
        runs_by_setup.setdefault((r["model"], r["view"], r["effort"]), set()).add(r["run"])
        runs_by_prompt.setdefault(r["prompt"], set()).add(r["run"])
    duplicates = {setup: sorted(runs) for setup, runs in runs_by_setup.items() if len(runs) > 1}
    if duplicates:
        raise SystemExit(f"These setups have more than one run; keep one per setup in {folder} "
                         f"(move the others elsewhere) so that every setup counts once: {duplicates}")
    if len(runs_by_prompt) > 1:
        by_prompt = {p: sorted(runs) for p, runs in runs_by_prompt.items()}
        raise SystemExit(f"The runs used different prompts, so they cannot be compared; re-run them with one prompt: {by_prompt}")


def _order(row: dict) -> tuple:
    view = VIEW_ORDER.index(row["view"]) if row["view"] in VIEW_ORDER else 99
    return list(SUBSETS).index(row["claims"]), MODELS.index(row["model"]), view, EFFORTS.index(row["effort"])


def _complete(row: dict) -> bool:
    return (row["claims_extracted"] == row["claims_expected"] and row["claims_failed"] == 0
            and row.get("answers_from_other_model", 0) == 0)


def _incomplete_note(row: dict) -> str:
    problems = []
    if row["claims_extracted"] < row["claims_expected"]:
        problems.append(f"{row['claims_extracted']}/{row['claims_expected']} claims")
    if row["claims_failed"]:
        problems.append(f"{row['claims_failed']} failed")
    if row.get("answers_from_other_model"):
        problems.append(f"{row['answers_from_other_model']} answered by another model")
    return f" (incomplete: {', '.join(problems)})" if problems else ""


def pooled_by_model(rows: list[dict]) -> dict[str, dict]:
    """Each model's runs added together: more values per estimate, so less noise.
    Pass the rows of one claim subset."""
    pooled = {}
    for r in rows:
        m = pooled.setdefault(r["model"], {"runs": 0, "right": 0, "total": 0, "claim_reads": 0, "perfect": 0,
                                           "invented": 0, "costs": [], "latencies": [], "errors": Counter()})
        m["runs"] += 1
        m["right"] += r["printed_values_right"]
        m["total"] += r["printed_values_total"]
        m["claim_reads"] += r["claims_extracted"]
        m["perfect"] += r["perfect_claims"]
        m["invented"] += r["hallucinated_values"]
        m["costs"].append(r["avg_cost"])
        m["latencies"].append(r["avg_latency_s"])
        m["errors"].update(r["_errors"])
    for m in pooled.values():
        m["accuracy"] = m["right"] / m["total"] if m["total"] else float("nan")
        m["avg_cost"] = statistics.mean(m["costs"])
        m["avg_latency_s"] = statistics.mean(m["latencies"])
    return pooled


def choose(rows: list[dict], form: str = "CMS-1500") -> tuple[dict, dict]:
    """The selection rule (accuracy first, then cost, then latency), made robust to noise.

    Picking the single best of many runs rewards luck: a run can score 100%
    by chance while the same model errs in its other runs (the "winner's
    curse"; like choosing a checkpoint on a tiny validation set). So:
      1. choose the MODEL with the highest accuracy pooled over all its runs
         (ties: the cheaper model);
      2. within that model, choose the run with the highest accuracy, then
         the lowest cost, then the lowest latency.
    Only complete runs on ALL dev claims of the form take part (form: "CMS-1500"
    or "UB-04"): every claim extracted, scanned and faxed ones included, none
    failed, none answered by a fallback model. (Text views cannot read scans,
    so they have no row for all claims.)
    Returns (the chosen run's row, the pooled numbers per model)."""
    complete = [r for r in rows if r["claims"] == "all" and _complete(r)]
    if not complete:
        raise SystemExit(f"No complete run yet: a run must read every dev {form} claim, "
                         "scanned and faxed ones included, before choosing.")
    pooled = pooled_by_model(complete)
    best_model = min(pooled, key=lambda m: (-pooled[m]["accuracy"], pooled[m]["avg_cost"]))
    candidates = [r for r in complete if r["model"] == best_model]
    best = min(candidates, key=lambda r: (-r["value_accuracy"], r["avg_cost"], r["avg_latency_s"]))
    return best, pooled


def _rate(right: int, total: int, digits: int = 2) -> str:
    return f"{right / total:.{digits}%} ({right:,}/{total:,})" if total else "-"


def _subset_table(rows: list[dict]) -> list[str]:
    lines = [
        "| Model | View | Effort | Value accuracy | Avg claim accuracy | Perfect claims | Hallucinated values "
        "| Avg cost / claim | Avg latency / claim | Max latency | Replies with thinking |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        api_only = "" if r["latency_timed"] == "end to end" else " †"
        lines.append(
            f"| {MODEL_NAMES.get(r['model'], r['model'])} | {r['view']} | {r['effort']}{_incomplete_note(r)} "
            f"| {_rate(r['printed_values_right'], r['printed_values_total'])} | {r['avg_claim_accuracy']:.2%} "
            f"| {r['perfect_claims']}/{r['claims_expected']} | {r['hallucinated_values']} | ${r['avg_cost']:.4f} "
            f"| {r['avg_latency_s']:.1f} s{api_only} | {r['max_latency_s']:.1f} s "
            f"| {r['replies_with_thinking']}/{r['claims_extracted']} |"
        )
    return lines


def summary_markdown(rows: list[dict]) -> str:
    counts = {subset: len(subset_claims(subset)) for subset in SUBSETS}
    complete_runs = {r["run"] for r in rows if r["claims"] == "all" and _complete(r)}
    every_claim = [r for r in rows if r["claims"] == "all"]  # text views have no row here: they never take part
    incomplete = [r for r in every_claim if not _complete(r)]
    prompts = sorted({r["prompt"] for r in rows})
    blank_box = blank_reader_baseline([load_answer_key(c).model_dump(mode="json") for c in subset_claims("all")])
    widest = {}  # each run's widest row, for its total cost
    for r in rows:
        if r["run"] not in widest or r["claims_expected"] > widest[r["run"]]["claims_expected"]:
            widest[r["run"]] = r
    lines = [
        "# Model selection: choosing the model, input view and effort on the dev set",
        "",
        f"The dev split has {counts['all']} CMS-1500 claims: {counts['digital']} digital PDFs and "
        f"{counts['scanned']} scanned or faxed claims, which are page images only (no text layer). Each run "
        "extracts them with one setup: one run per model, view and effort, and the same prompt for every model "
        f"(fingerprint {', '.join(prompts)}). Text views (layout) need a text layer, so they appear only in the "
        "digital table. Generated by `python -m evals.model_selection summary` "
        f"on {datetime.now():%Y-%m-%d} from the saved runs.",
        "",
        "These are DEV-split numbers, used to choose the configuration. The final results come from one run "
        "of the chosen configuration on the held-out eval split.",
    ]
    for subset, title in SUBSETS.items():
        subset_rows = [r for r in rows if r["claims"] == subset]
        if not subset_rows:
            continue
        first_complete = next((r for r in subset_rows if _complete(r)), None)
        values = f", {first_complete['printed_values_total']:,} printed values per complete run" if first_complete else ""
        lines += ["", f"## {title} ({counts[subset]} claims{values})", ""]
        lines += _subset_table(subset_rows)
    pooled = {subset: pooled_by_model([r for r in rows if r["claims"] == subset and r["run"] in complete_runs])
              for subset in SUBSETS}
    shapes = {model: (a["runs"], a["total"]) for model, a in pooled["all"].items()}
    # A model whose runs are all incomplete has no pooled row at all: name it, never drop it silently.
    without = sorted({r["model"] for r in every_claim} - set(shapes), key=MODELS.index)
    if len(set(shapes.values())) == 1 and not without:
        n_runs, n_values = next(iter(shapes.values()))
        pooled_note = (f"Only complete runs on all claims are pooled (pdf and image views): every model has {n_runs} "
                       f"runs and {n_values:,} printed values.")
    else:
        pooled_note = ("WARNING: the models have different numbers of complete runs or values, so their pooled "
                       "numbers are not directly comparable: "
                       + ", ".join([f"{MODEL_NAMES.get(m, m)} {r} runs / {v:,} values" for m, (r, v) in shapes.items()]
                                   + [f"{MODEL_NAMES.get(m, m)} no complete run" for m in without])
                       + ".")
    # Choose only when every run on all claims is complete: otherwise a run with a failed claim would drop
    # out of its model's pool instead of counting against the model.
    if incomplete:
        decision = ("Not chosen yet: every run must be complete first. Incomplete: "
                    + "; ".join(f"{r['run']}{_incomplete_note(r)}" for r in incomplete) + ".")
    else:
        best, _ = choose(rows)
        decision = (f"Chosen: **{MODEL_NAMES.get(best['model'], best['model'])}, {best['view']} view, effort "
                    f"{best['effort']}** ({best['value_accuracy']:.2%} value accuracy on all {counts['all']} claims, "
                    f"${best['avg_cost']:.4f} and {best['avg_latency_s']:.1f} s per claim).")
    lines += [
        "",
        f"Total spent on these {len(widest)} runs: ${sum(r['total_cost'] for r in widest.values()):.2f}.",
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
        "Picking the single best run rewards luck: a run can score 100% by chance while the same model makes "
        "errors in its other runs. So the model is chosen on its accuracy over all claims, pooled over its "
        "runs (more data, less noise), then the most accurate, cheapest and fastest view and effort within that "
        "model. Only runs that can read every claim, scanned and faxed ones included, take part.",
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
        "- **Avg cost / claim**: from the token counts the API returns, at each model's list price. Output "
        "token counts are in the CSV.",
        "- **Latency / claim**: wall-clock seconds for one claim end to end (prepare the input, API call, "
        "validate, convert), with 4 claims processed in parallel. Latencies marked † include digital claims "
        "timed on the API call alone (saved before end-to-end timing was added; the CSV column latency_timed "
        "says how many); the local work adds under 0.1 s per digital claim on average (measured).",
        "- **Views**: pdf sends the PDF file itself; image sends page images rendered at 144 dpi, below the "
        "scans' 150 to 200 dpi and the faxes' 204 dpi across the page; layout sends the text layer, spaced like "
        "the page (digital PDFs only).",
        "- **Replies with thinking**: how many replies contained a thinking block. At these effort levels "
        "the LLM often answers without thinking.",
        "- **Uncertainty**: these are small samples. Zero errors in n claims still allows an error on up to "
        "~3/n of claims at 95% confidence (the rule of three): "
        + ", ".join(f"~{3 / counts[s]:.0%} for {phrase.format(n=counts[s])}"
                    for s, phrase in (("scanned", "the {n} scanned or faxed claims"), ("digital", "the {n} digital claims"),
                                      ("all", "all {n} claims")) if counts[s]) + ". "
        "Ties at 100% therefore say \"no difference found on this data\", not \"no difference\".",
        "- Effort levels are calibrated per model: \"medium\" on one model is not the same amount of "
        "thinking as \"medium\" on another.",
    ]
    return "\n".join(lines) + "\n"


def cmd_summary(args) -> None:
    run_dirs = [d for d in sorted(MODEL_SELECTION_DIR.iterdir()) if (d / "settings.json").exists()]
    rows = sorted((row for d in run_dirs for row in run_summary(d)), key=_order)
    check_comparable(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    markdown = summary_markdown(rows)
    (RESULTS_DIR / "model_selection_dev.md").write_text(markdown, encoding="utf-8", newline="\n")
    with (RESULTS_DIR / "model_selection_dev.csv").open("w", newline="", encoding="utf-8") as f:
        fields = [k for k in rows[0] if not k.startswith("_")]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(markdown)
    print(f"Saved model_selection_dev.md and model_selection_dev.csv to {RESULTS_DIR}")


# =============================================================================
# 6. Entry point
# =============================================================================


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Model selection: evaluate the extractor on the dev CMS-1500 claims.")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="extract every dev CMS-1500 claim (COSTS MONEY)")
    run.add_argument("run", help="a name for this run, e.g. pdf_run1")
    run.add_argument("--model", default=MODEL, choices=MODELS)
    run.add_argument("--view", default=DEFAULT_VIEW, choices=VIEWS)
    run.add_argument("--effort", default=DEFAULT_EFFORT, choices=EFFORTS)
    run.add_argument("--workers", type=int, default=4, help="claims extracted at the same time")
    run.add_argument("--limit", type=int, help="only the first N claims (a cheap first check)")
    run.set_defaults(func=cmd_run)

    score = commands.add_parser("score", help="score a run against the answer keys (free)")
    score.add_argument("run")
    score.set_defaults(func=cmd_score)

    compare = commands.add_parser("compare", help="compare two runs value by value (free)")
    compare.add_argument("run_a")
    compare.add_argument("run_b")
    compare.set_defaults(func=cmd_compare)

    summary = commands.add_parser("summary", help="every run on scanned, digital and all claims, saved to results/ (free)")
    summary.set_defaults(func=cmd_summary)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
