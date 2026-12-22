"""Re-read evaluation for the UB-04: does the blind re-read fix misreads, and does it ever do harm?

    python -m evals.reread_eval_ub04 previews   # close-ups of a digital and a faxed claim (free)
    python -m evals.reread_eval_ub04 estimate   # what the paid run will cost (free)
    python -m evals.reread_eval_ub04 run        # re-read every flagged claim read (COSTS MONEY)
    python -m evals.reread_eval_ub04 report     # results/reread_ub04_dev.md (free)

The same measurement as reread_eval.py for the CMS-1500 (read its
docstring first), on the 40 dev UB-04 claims: every claim read that the UB-04
rule checks flag, in the 12 saved UB-04 model-selection runs, is re-read by the
chosen setup (Opus 5.5, low effort), and every decision is graded against the
answer keys.

Two tests, with these success criteria:
  A  The chosen setup's own flags (opus_image_low). A flag on a value read
     as printed (an error printed on the claim) must be CONFIRMED; a flag on a
     misread should be fixed.
  B  Every flagged claim read. How many misreads get fixed (reported), and
     two things that must never happen:
       - an error printed on the claim "fixed" by the re-read      must be 0
       - a value read correctly changed into a wrong one, or a
         list item that is on the form removed                    must be 0
     If either is not 0, the re-read is demoted: it only proposes a value to
     a person, and never replaces one.

Every command first checks that the saved results still describe today's
code (the model-selection runs, and the re-read setup), and refuses them otherwise.
"""

import argparse
import json
import statistics
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import anthropic

from evals.evaluate import ValueResult, score_claim
from evals.model_selection import RESULTS_DIR, check_setup, git_commit
from evals.model_selection_ub04 import MODEL_SELECTION_UB04_DIR, check_run
from evals.checks_eval_ub04 import chosen_run_name, flags_of_record
from evals.reread_eval import MISREAD_RESULTS, PRINTED_RESULTS, READERS, ReplayClient, _table, outcome_json
from intake.checks import UNREADABLE, Flag
from intake.checks_ub04 import CHECKS
from intake.config import MODEL, OUTPUT_DIR, PRICES_PER_MTOK, UB04_EFFORT, dev_ub04_claim_ids, pdf_path
from intake.crops import crop_box, is_scanned
from intake.form_layout_ub04 import region
from intake.llm import get_client
from intake.normalize import Problem
from intake.reread import MISSING, fingerprint_plans, page_count
from intake.reread_ub04 import (REMOVED, SYSTEM_PROMPT, every_question_plans, filled_raw, plan_items, plan_reread,
                                prompt_fingerprint, question_json, question_routes, reread_ub04_claim, value_at)
from intake.schema_ub04 import Ub04Claim, load_ub04_answer_key

REREAD_EVAL_UB04_DIR = OUTPUT_DIR / "reread_eval_ub04"
EFFORT = UB04_EFFORT  # the re-read uses the chosen setup: Opus 5.5, low effort

# The request fingerprint covers what the prompt fingerprint does not: the close-ups
# (which part of the page, at what dpi), max_tokens, the fallback setting, and which
# box each flagged value sends the LLM to. Taken on made-up flags that ask every
# kind of question, for a digital and a faxed claim (their close-ups have different
# margins), through the functions reread_ub04_claim uses.
FINGERPRINT_CLAIMS = ("claim_0055", "claim_0216")  # digital, 2 pages; fax, 2 pages


def setup() -> dict:
    plans = [plan for claim_id in FINGERPRINT_CLAIMS
             for plan in every_question_plans(claim_id, model=MODEL, effort=EFFORT)]
    routes = [route for claim_id in FINGERPRINT_CLAIMS for route in question_routes(claim_id)]
    return {"form": "UB-04", "model": MODEL, "effort": EFFORT, "prompt_fingerprint": prompt_fingerprint(),
            "request_fingerprint": fingerprint_plans(plans, routes)}


def check_saved() -> None:
    """Stop if the saved re-reads were made with another re-read setup than today's,
    or if there are saved re-reads but no record of the setup that made them."""
    settings_path = REREAD_EVAL_UB04_DIR / "settings.json"
    if settings_path.exists():
        check_setup("outputs/reread_eval_ub04", json.loads(settings_path.read_text(encoding="utf-8"))["setup"], setup(),
                    "Its re-reads no longer describe this code: move the folder away and run them again.")
    elif any(REREAD_EVAL_UB04_DIR.glob("rereads/*/*.json")):
        raise SystemExit("outputs/reread_eval_ub04 has saved re-reads but no settings.json: nobody can tell which "
                         "setup made them. Move the folder away and run them again.")


# =============================================================================
# 1. What to re-read: the flagged claim reads of the saved model-selection runs
# =============================================================================


@dataclass
class Job:
    run: str            # the model-selection run that made the first reading, e.g. haiku_pdf_low
    claim_id: str
    record: dict        # that run's saved result for this claim
    flags: list[Flag]

    @property
    def reader(self) -> str:  # which model made the first reading
        return self.run.split("_")[0]


def saved_runs() -> dict[str, dict[str, dict]]:
    """The saved UB-04 model-selection runs (each reads a picture of the page): run name -> its saved records by
    claim id. The first readings must still describe today's code (check_run)."""
    runs = [d for d in sorted(MODEL_SELECTION_UB04_DIR.iterdir()) if (d / "settings.json").exists()]
    if not any(d.name == chosen_run_name() for d in runs):
        raise SystemExit(f"The UB-04 model-selection runs are missing from {MODEL_SELECTION_UB04_DIR}: run them first.")
    return {run_dir.name: check_run(run_dir)[1] for run_dir in runs}


def flagged_jobs(runs: dict[str, dict[str, dict]] | None = None) -> list[Job]:
    dev = set(dev_ub04_claim_ids())
    jobs = []
    for run, records in (saved_runs() if runs is None else runs).items():
        for claim_id, record in records.items():
            if claim_id in dev and record["status"] == "ok":
                flags = flags_of_record(record)
                if flags:
                    jobs.append(Job(run, claim_id, record, flags))
    return jobs


def saved_path(job: Job, folder: str = "rereads") -> Path:
    return REREAD_EVAL_UB04_DIR / folder / job.run / f"{job.claim_id}.json"


def up_to_date(job: Job) -> bool:
    """A saved re-read counts only if it answered exactly the questions today's code asks for today's
    flags: same questions, same words, same order (the answers are matched to the questions by number)."""
    path = saved_path(job)
    if not path.exists():
        return False
    saved = json.loads(path.read_text(encoding="utf-8"))
    first_raw, n_pages = filled_raw(job.record["raw"]), page_count(str(pdf_path(job.claim_id)))
    return saved.get("questions") == [question_json(item) for item in plan_items(job.flags, first_raw, n_pages)]


def reread_job(client, job: Job):
    record = job.record
    return reread_ub04_claim(client, job.claim_id, record["raw"], Ub04Claim.model_validate(record["claim"]),
                             [Problem(**p) for p in record["problems"]], job.flags, model=MODEL, effort=EFFORT)


def current(job: Job) -> dict:
    """A saved re-read, decided again by today's code: the saved answers are replayed, no API call."""
    saved = json.loads(saved_path(job).read_text(encoding="utf-8"))
    result = reread_job(ReplayClient(saved), job)
    return {**saved, "outcomes": [outcome_json(o) for o in result.outcomes],
            "claim": result.claim.model_dump(mode="json"),
            "flags": [{"rule": f.rule, "paths": f.paths, "message": f.message} for f in result.flags]}


# =============================================================================
# 2. PREVIEWS and ESTIMATE (free)
# =============================================================================

PREVIEW_CLAIMS = {"claim_0055": "digital, 2 pages", "claim_0216": "fax, 2 pages"}
PREVIEW_BOXES = [("lines", 0), ("lines", 1), ("10-17", 0), ("39-41", 0), ("58-62", 0), ("66-67", 0), ("69", 0),
                 ("77", 0), ("78", 0)]


def cmd_previews(_args) -> None:
    folder = REREAD_EVAL_UB04_DIR / "previews"
    folder.mkdir(parents=True, exist_ok=True)
    for claim_id, kind in PREVIEW_CLAIMS.items():
        pdf = pdf_path(claim_id)
        scanned = is_scanned(pdf)
        for box, page in PREVIEW_BOXES:
            crop = crop_box(pdf, page, region(box), scanned)
            name = f"{claim_id}_p{page + 1}_box{box}.png"
            (folder / name).write_bytes(crop.png)
            print(f"{name:<34} {kind:<18} {crop.width:>4} x {crop.height:<4} px at {crop.dpi} dpi, "
                  f"{crop.tokens:>4} image tokens")
    print(f"\nSaved to {folder}")


def estimate(jobs: list[Job]) -> tuple[int, int, int]:
    """(re-reads, image tokens, text tokens): image tokens are exact, text is ~3 characters a token."""
    image_tokens = text_tokens = 0
    for job in jobs:
        plan = plan_reread(job.claim_id, job.flags, job.record["raw"], model=MODEL, effort=EFFORT)
        image_tokens += plan.image_tokens
        texts = [SYSTEM_PROMPT, json.dumps(plan.request["output_config"]["format"]["schema"])]
        texts += [b["text"] for b in plan.request["messages"][0]["content"] if b["type"] == "text"]
        text_tokens += sum(len(t) for t in texts) // 3
    return len(jobs), image_tokens, text_tokens


def cmd_estimate(_args) -> None:
    check_saved()
    jobs = [j for j in flagged_jobs() if not up_to_date(j)]
    n, image_tokens, text_tokens = estimate(jobs)
    price_in, price_out = PRICES_PER_MTOK[MODEL]
    input_cost = (image_tokens + text_tokens) * price_in / 1e6
    print(f"{n} flagged claim reads to re-read ({Counter(j.run for j in jobs).most_common()})")
    print(f"input: {image_tokens:,} image tokens (exact) + ~{text_tokens:,} text tokens = ${input_cost:.2f}")
    for out in (500, 1500, 3000):
        print(f"  with {out:>5,} output tokens per re-read (thinking + answer): "
              f"total ${input_cost + n * out * price_out / 1e6:.2f}")


# =============================================================================
# 3. RUN (costs money)
# =============================================================================

_print_lock = threading.Lock()


def run_one(client, job: Job) -> str:
    """Re-read one flagged claim read and save the result. API errors are logged, not saved (retried next time)."""
    try:
        result = reread_job(client, job)
    except (anthropic.BadRequestError, anthropic.AuthenticationError,
            anthropic.PermissionDeniedError, anthropic.NotFoundError):
        raise  # our request or key is wrong: every call would fail the same way, so stop
    except anthropic.APIError as error:
        with _print_lock, (REREAD_EVAL_UB04_DIR / "api_errors.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"run": job.run, "claim_id": job.claim_id, "error": type(error).__name__,
                                "message": str(error), "time": datetime.now().isoformat(timespec="seconds")}) + "\n")
        return f"{job.run}/{job.claim_id}  API ERROR, will be retried: {type(error).__name__}"

    saved = {
        "run": job.run, "claim_id": job.claim_id, "error": result.error, "served_model": result.served_model,
        "input_tokens": result.input_tokens, "output_tokens": result.output_tokens, "cost": result.cost,
        "seconds": round(result.seconds, 2), "questions": result.questions, "answers": result.answers,
        "outcomes": [outcome_json(o) for o in result.outcomes],
        "claim": result.claim.model_dump(mode="json"),
        "flags": [{"rule": f.rule, "paths": f.paths, "message": f.message} for f in result.flags],
    }
    for folder, text in (("rereads", json.dumps(saved, indent=2)),
                         ("responses", result.response.to_json() if result.response is not None else None)):
        if text is not None:
            saved_path(job, folder).parent.mkdir(parents=True, exist_ok=True)
            saved_path(job, folder).write_text(text, encoding="utf-8")
    statuses = Counter(o.status for o in result.outcomes)
    return (f"{job.run}/{job.claim_id}  {dict(statuses)}  {result.input_tokens:,} in / {result.output_tokens:,} out  "
            f"${result.cost:.4f}  {result.seconds:.1f} s" + (f"  ERROR: {result.error}" if result.error else ""))


def cmd_run(args) -> None:
    settings_path = REREAD_EVAL_UB04_DIR / "settings.json"
    now = setup()
    if settings_path.exists():  # resuming: same setup only
        check_setup("outputs/reread_eval_ub04", json.loads(settings_path.read_text(encoding="utf-8"))["setup"], now,
                    "Move it away to start over; never mix two setups in one result.")
    elif any(REREAD_EVAL_UB04_DIR.glob("rereads/*/*.json")):
        check_saved()  # saved re-reads without a settings.json: refuse
    else:
        REREAD_EVAL_UB04_DIR.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(json.dumps({"setup": now, "git_commit": git_commit(),
                                             "started": datetime.now().isoformat(timespec="seconds")}, indent=2),
                                 encoding="utf-8")
    jobs = flagged_jobs()
    if args.run:
        jobs = [j for j in jobs if j.run == args.run]
    left = [j for j in jobs if not up_to_date(j)]
    stale = sum(saved_path(j).exists() for j in left)
    todo = left[: args.limit]  # [:None] = all of them
    print(f"Re-read setup: {now}\n{len(jobs) - len(left)} of {len(jobs)} done"
          + (f" ({stale} saved re-reads answer older flags and are redone)" if stale else "")
          + f", {len(todo)} to run now, {args.workers} at a time.\n")

    client = get_client().with_options(max_retries=6)
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, client, job) for job in todo]
        try:
            for future in as_completed(futures):
                done += 1
                with _print_lock:
                    print(f"[{done:>3}/{len(todo)}] {future.result()}", flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    print("\nNext: python -m evals.reread_eval_ub04 report")


def cmd_redecide(_args) -> None:
    """Re-apply the decision rules to the saved answers, after a fix to the decision code (no API call)."""
    check_saved()
    changed = 0
    for job in flagged_jobs():
        path = saved_path(job)
        if not path.exists():
            continue
        if not up_to_date(job):
            print(f"{job.run}/{job.claim_id}: saved re-read asked other questions; run `run` to redo it")
            continue
        saved = json.loads(path.read_text(encoding="utf-8"))
        new = {k: v for k, v in current(job).items() if k in ("outcomes", "claim", "flags")}
        if any(saved[k] != v for k, v in new.items()):
            changed += 1
            print(f"{job.run}/{job.claim_id}: {[o['status'] for o in saved['outcomes']]} -> "
                  f"{[o['status'] for o in new['outcomes']]}")
            saved.update(new)
            path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    print(f"{changed} saved re-reads have new decisions.")


# =============================================================================
# 4. REPORT (free): grade every decision against the answer keys
# =============================================================================
# A flag is on a MISREAD if any of its values differs from the answer key (a list
# item the answer key does not have is a misread too); otherwise every value was
# read as printed, and the claim really is printed that way.


@dataclass
class Graded:
    run: str
    claim_id: str
    rule: str
    message: str
    paths: list
    status: str
    misread: bool
    result: str              # what happened, in words
    first: dict
    second: dict
    truth: dict

    @property
    def reader(self) -> str:
        return self.run.split("_")[0]


def grade(saved: dict) -> list[Graded]:
    truth_claim = load_ub04_answer_key(saved["claim_id"]).model_dump(mode="json")
    graded = []
    for o in saved["outcomes"]:
        # MISSING: the answer key has no such list item (the first reading added it); None: a blank box
        truth = {p: value_at(truth_claim, p)[1] for p in o["paths"]}
        first, second = o["first"], o["second"]
        final = ({p: MISSING if second[p] == REMOVED else second[p] for p in o["paths"]}
                 if o["status"] == "changed" else first)
        misread = o["rule"] == UNREADABLE or any(first[p] != truth[p] for p in o["paths"])
        if misread:
            result = {"changed": "fixed" if final == truth else "changed, still wrong",
                      "confirmed": "same misread again"}.get(o["status"], o["status"])
        else:
            result = "wrongly fixed" if o["status"] == "changed" else o["status"]
        graded.append(Graded(saved["run"], saved["claim_id"], o["rule"], o["message"], o["paths"], o["status"],
                             misread, result, first, second, truth))
    return graded


def harmed(claim_id: str, first_claim: dict, final_claim: dict) -> list[ValueResult]:
    """The values the first reading got right and the final claim gets wrong: changed, blanked or
    removed by the re-read. Over the WHOLE claim, not only the flagged values: a physician row read
    blank as a whole, or a removed item, takes away values no flag points at."""
    truth = load_ub04_answer_key(claim_id).model_dump(mode="json")
    right = {v.path for v in score_claim(claim_id, truth, first_claim).values if v.correct}
    return [v for v in score_claim(claim_id, truth, final_claim).wrong if v.path in right]


def _short(value, width: int = 34, missing: str = "(not re-read)") -> str:
    if value == MISSING:
        return missing
    if value == REMOVED:
        return "(removed: blank on the form)"
    text = "(blank)" if value in (None, "", []) else json.dumps(value) if not isinstance(value, str) else value
    return text if len(text) <= width else text[: width - 2] + ".."


def _values(values: dict, paths: list, missing: str = "(not re-read)") -> str:
    """The values of a flag; `missing` is how a value that is not there reads (in the answer key: a
    list item the key does not have)."""
    if len(paths) == 1:
        return _short(values[paths[0]], missing=missing)
    return "; ".join(f"{p.split('.')[-1]}={_short(values[p], 14, missing)}" for p in paths)


def _first(g: Graded) -> str:
    """The first reading; for an unreadable value, what was read ("read as '3 | '")."""
    return g.message.split(": ")[0] if g.rule == UNREADABLE else _values(g.first, g.paths)


def _check_title(rule: str) -> str:
    return CHECKS[rule][0] if rule in CHECKS else rule


def cmd_report(_args) -> None:
    check_saved()
    settings = json.loads((REREAD_EVAL_UB04_DIR / "settings.json").read_text(encoding="utf-8"))
    runs = saved_runs()
    jobs = flagged_jobs(runs)
    saved = {(j.run, j.claim_id): current(j) for j in jobs if up_to_date(j)}  # decided by today's code
    missing = len(jobs) - len(saved)
    graded = [g for s in saved.values() for g in grade(s)]
    errors = [s for s in saved.values() if s["error"]]
    chosen_run = chosen_run_name()
    records = {(j.run, j.claim_id): j.record for j in jobs}
    harm = {key: harmed(key[1], records[key]["claim"], s["claim"]) for key, s in saved.items()}

    lines = [
        "# Blind re-read of flagged boxes for the UB-04, on the dev set",
        "",
        "When a check flags a box, the LLM reads close-ups of just the flagged boxes once more, **blind**: "
        "it is never told the first reading, the check, or why. Code then decides, flag by flag: the same "
        "value again is **confirmed** (a person still reviews it), a new value that passes the check is "
        "**changed** (kept with the first reading, lower confidence), a new value that still fails is "
        "**unstable** (a person decides). A flagged list item whose box is blank on the form, at the end of its "
        "list, is **removed** (a changed decision). Bounded to one round, so cost and behavior stay predictable.",
        "",
        f"Re-read setup: {settings['setup']['model']}, {settings['setup']['effort']} effort, prompt fingerprint "
        f"{settings['setup']['prompt_fingerprint']}. Generated by `python -m evals.reread_eval_ub04 report` "
        f"on {datetime.now():%Y-%m-%d}.",
    ]
    if missing:
        lines += ["", f"**Incomplete: {missing} of {len(jobs)} flagged claim reads have no re-read yet.**"]

    # ---- Test A ---------------------------------------------------------------
    chosen = [g for g in graded if g.run == chosen_run]
    printed_a = [g for g in chosen if not g.misread]
    misread_a = [g for g in chosen if g.misread]
    confirmed = sum(g.status == "confirmed" for g in printed_a)
    fixed = sum(g.result == "fixed" for g in misread_a)
    harm_a = sum(len(values) for (run, _), values in harm.items() if run == chosen_run)
    passed_a = chosen and confirmed == len(printed_a) and harm_a == 0
    lines += ["", "## Test A: the chosen setup's own flags", "",
              f"The claims flagged in the chosen setup's run ({chosen_run}). A flag on a value read as printed "
              f"(an error printed on the claim) must be confirmed, and no value read correctly may be changed: "
              f"**{confirmed}/{len(printed_a)} confirmed, {harm_a} values harmed, "
              f"{'PASS' if passed_a else 'FAIL'}**. Flags on misreads, fixed: **{fixed}/{len(misread_a)}**.", ""]
    lines += _table(["Claim", "Check", "First reading", "Re-read", "Answer key", "Result"],
                    [[g.claim_id, _check_title(g.rule), _first(g), _values(g.second, g.paths),
                      _values(g.truth, g.paths, missing="(no such item)"), g.result] for g in chosen])

    # ---- Test B ---------------------------------------------------------------
    misreads = [g for g in graded if g.misread]
    printed = [g for g in graded if not g.misread]
    wrongly_fixed = sum(g.result == "wrongly fixed" for g in printed)
    correct_changed = sum(len(values) for values in harm.values())
    lines += ["", "## Test B: every flagged claim read in the saved runs", "",
              f"{len(saved)} flagged claim reads from the {len(runs)} saved UB-04 model-selection runs (pdf and image "
              "views; Haiku 5.5, Sonnet 5.5 and Opus 5.5; low and medium effort). The first readings come from those "
              f"runs; the re-read is always {settings['setup']['model']}. {len(graded)} flags in all: "
              f"{len(misreads)} on misread values, {len(printed)} on values read correctly (the claim is printed "
              "that way).", "",
              "### Flags on misread values", "",
              "First reading by, then what the re-read did. *Fixed* = changed to the right value (or a list item "
              "that is not on the form removed).", ""]
    rows = []
    for reader in READERS + ["all"]:
        group = [g for g in misreads if reader in ("all", g.reader)]
        counts = Counter(g.result for g in group)
        rows.append([f"**{reader}**" if reader == "all" else reader, len(group)] +
                    [counts[r] for r in MISREAD_RESULTS])
    lines += _table(["First reading by", "Flags"] + [r.capitalize() for r in MISREAD_RESULTS], rows)

    lines += ["", "### Flags on values read correctly (errors printed on the claim)", ""]
    rows = []
    for reader in READERS + ["all"]:
        group = [g for g in printed if reader in ("all", g.reader)]
        counts = Counter(g.result for g in group)
        rows.append([f"**{reader}**" if reader == "all" else reader, len(group)] +
                    [counts[r] for r in PRINTED_RESULTS])
    lines += _table(["First reading by", "Flags"] + [r.capitalize() for r in PRINTED_RESULTS], rows)

    passed_b = wrongly_fixed == 0 and correct_changed == 0
    lines += ["", "### The two criteria that must be zero", "",
              f"- Errors printed on the claim wrongly \"fixed\": **{wrongly_fixed}**",
              f"- Values read correctly, anywhere on the claim, changed, blanked or removed: **{correct_changed}**",
              "",
              ("Both are zero: the re-read may replace a value (marked lower confidence, both readings kept)."
               if passed_b else "**Not met: the re-read is demoted. It only proposes a value to a person, and "
               "never replaces one.**")]

    if correct_changed:
        lines += ["", "Every value read correctly that the re-read changed:", ""]
        lines += _table(["Run", "Claim", "Value", "Answer key", "Final claim"],
                        [[run, claim_id, v.path, _short(v.expected, missing="(no such item)"),
                          _short(v.got, missing="(removed)")]
                         for (run, claim_id), values in sorted(harm.items()) for v in values])

    # ---- wrong values on the flagged claim reads, before and after -------------
    rows = []
    for reader in READERS + ["all"]:
        before = after = n = 0
        for (run, claim_id), s in saved.items():
            if reader not in ("all", run.split("_")[0]):
                continue
            truth = load_ub04_answer_key(claim_id).model_dump(mode="json")
            before += len(score_claim(claim_id, truth, records[(run, claim_id)]["claim"]).wrong)
            after += len(score_claim(claim_id, truth, s["claim"]).wrong)
            n += 1
        rows.append([f"**{reader}**" if reader == "all" else reader, n, before, after])
    lines += ["", "### Wrong values on the flagged claim reads", "",
              "Every wrong value on these claims, flagged or not, before and after the re-read.", ""]
    lines += _table(["First reading by", "Claim reads", "Wrong before", "Wrong after"], rows)

    # ---- every decision that was not a plain confirmation ---------------------
    detail = [g for g in graded if g.result != "confirmed"]
    lines += ["", "### Every flag the re-read did not simply confirm", ""]
    lines += _table(["Run", "Claim", "Check", "First reading", "Re-read", "Answer key", "Result"],
                    [[g.run, g.claim_id, g.rule, _first(g), _values(g.second, g.paths),
                      _values(g.truth, g.paths, missing="(no such item)"), g.result]
                     for g in sorted(detail, key=lambda g: (g.result, g.run, g.claim_id))])

    # ---- cost and time --------------------------------------------------------
    costs = [s["cost"] for s in saved.values()]
    seconds = [s["seconds"] for s in saved.values() if s["seconds"]]
    served = Counter(s["served_model"] for s in saved.values())
    lines += ["", "## Cost and time", "",
              f"- {len(saved)} re-reads, ${sum(costs):.2f} in all, ${statistics.mean(costs):.4f} per re-read "
              f"(one call per flagged claim, with close-ups of the flagged boxes only).",
              f"- API time per re-read: median {statistics.median(seconds):.1f} s, longest {max(seconds):.1f} s.",
              f"- Answered by: {', '.join(f'{m} ({n})' for m, n in served.items())}.",
              f"- Re-reads that failed (no usable answer, so every flag went to a person): {len(errors)}."]
    markdown = "\n".join(lines) + "\n"
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "reread_ub04_dev.md").write_text(markdown, encoding="utf-8", newline="\n")
    print(markdown)
    print(f"Saved reread_ub04_dev.md to {RESULTS_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind re-read of flagged boxes for the UB-04, on the dev set.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("previews", help="close-ups of a digital and a faxed claim (free)")
    commands.add_parser("estimate", help="what the paid run will cost (free)")
    run = commands.add_parser("run", help="re-read every flagged claim read (COSTS MONEY)")
    run.add_argument("--workers", type=int, default=4, help="re-reads at the same time")
    run.add_argument("--limit", type=int, help="only the first N (a cheap first check)")
    run.add_argument("--run", help="only the flagged claim reads of this model-selection run, e.g. opus_image_low")
    commands.add_parser("redecide", help="apply the current decision code to the saved answers (free, no API)")
    commands.add_parser("report", help="grade the re-reads, write results/reread_ub04_dev.md (free)")
    args = parser.parse_args()
    {"previews": cmd_previews, "estimate": cmd_estimate, "run": cmd_run, "redecide": cmd_redecide,
     "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
