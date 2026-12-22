"""The final evaluation: the agent, end to end, on the held-out eval claims.

    python -m evals.final_eval estimate      # what the run will cost, from the dev runs (free)
    python -m evals.final_eval run --pilot   # the first 3 claims of each group (COSTS MONEY)
    python -m evals.final_eval run           # every eval claim not done yet (COSTS MONEY)
    python -m evals.final_eval status        # spent so far, cost and time per claim, errors (free)
    python -m evals.final_eval report        # results/final_eval.md, with the eval 837 files (free)

    run --limit 36                  # another spending limit (dollars) than SPEND_LIMIT
    run --replies-from FOLDER       # a new evaluation that starts with the replies saved in FOLDER

No choice about the agent was made on the eval split (data/splits/eval.txt, 210 claims): every setup was
chosen, and the LLM's readings measured, on the dev split. Here each eval claim's PDF goes through
the front door (front_door.process_file), exactly as the agent ships: sort, read, check, re-read, verify
and decide, with the setups chosen on dev (config.py). Each claim's 837 file goes through the front door
too (free).

Success criteria:
  - no silent error (a wrong value on a claim accepted with no person looking at it), for each form,
    digital and scanned
  - every claim with an error printed on it that a check can see goes to a person
  - the text-layer readers: no false alarm on the eval digital claims (plain code, no LLM: the
    unit tests check it on every digital claim of the dataset, eval included)
  - the 837 files: every value right, every planted issue a check can see goes to a person, no false
    alarm, no silent error (as on the PDF claims: the intake extracts what the claim says; finding
    code-list and billing-rule problems is future work)
The random audit (config.AUDIT_RATE) sends a few accepted claims to a person anyway, picked by a hash of
the claim id; it is set aside when grading, so that it cannot hide a silent error. The eval split is not
for tuning: an agent changed because of these results would be graded on claims it was fixed for. The
report needs every claim done, and the agent's code the claims were run with.

What keeps the run from wasting money:
  - every reply is saved the moment it arrives, under the fingerprint of its request (replies/). A
    request asked again (a claim run again after a crash or a network error) gets the saved reply:
    nothing is paid twice, and the whole run can be graded again later for free.
  - a spending limit (SPEND_LIMIT, or --limit): no claim starts once the saved replies cost that much.
  - the run starts only from committed code, and resumes only with the setup and the agent's code it
    started with (this runner's own files, RUNNER_FILES, may change: they decide nothing).
  - errors: a rejected key or account (STOP_AT_ONCE) stops the run at once. A claim whose request was
    rejected (REJECTED_ERRORS: not paid), whose call failed in another way (network, overload, rate
    limit after the SDK's own retries), or that crashed is logged in errors.jsonl and not saved: the next
    run takes it again, with the replies it already got. The run stops when too many claims end that way
    (MAX_FAILED): every claim would likely fail the same way.
  - if the agent's code must change during the evaluation (a crash fixed), the evaluation starts again
    in a new folder: move the old one away and run with --replies-from it. Every request the new code
    makes the same way gets its saved reply, free, and every claim is decided by the same code.
"""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import anthropic
from anthropic._models import construct_type  # how the SDK builds a reply (anthropic pinned in requirements.txt)
from anthropic.types.beta import BetaMessage

from evals import (model_selection, model_selection_ub04, reread_eval, reread_eval_ub04,
                   review_eval, review_eval_ub04, x12_run_dev)
from evals.evaluate import MISSING, score_claim
from evals.model_selection import RESULTS_DIR, check_setup
from intake import verify, verify_ub04
from intake.checks import run_checks, touches
from intake.checks_ub04 import run_ub04_checks
from intake.config import (AUDIT_RATE, DEFAULT_EFFORT, DEFAULT_VIEW, MODEL, OUTPUT_DIR, PRICES_PER_MTOK,
                           REPO_ROOT, SPLITS_DIR, UB04_EFFORT, UB04_VIEW, manifest, pdf_path)
from intake.forms import CMS1500, UB04
from intake.front_door import process_file
from intake.llm import get_client, request_fingerprint
from intake.pipeline import to_json
from intake.review import ACCEPT, AUDIT, REVIEW
from intake.schema import load_answer_key
from intake.schema_ub04 import load_ub04_answer_key

EVAL_DIR = OUTPUT_DIR / "final_eval"
SPEND_LIMIT = 34.00   # dollars. The estimate is about $28; at most WORKERS claims are still running when
                      # the limit is reached (about $0.45 each at most), so the run stays under about $36
WORKERS = 4           # claims at a time, as in every dev run
PILOT_PER_GROUP = 3   # the pilot: the first claims of each group, in the order of eval.txt
GROUPS = [(CMS1500, "digital"), (CMS1500, "scan"), (UB04, "digital"), (UB04, "scan")]
UNKNOWN_PRICE = (10.00, 50.00)  # $ per million tokens (in, out) for a reply from a model not in the price
                                # list (a fallback): counted high, so the spending limit errs on the safe side

# What happened to a claim in a run.
SAVED, NOT_STARTED, API_ERROR, REJECTED, CRASHED = "saved", "not started", "API error", "rejected", "crashed"
# A wrong key, no credit, no access: every claim would fail the same way, so the run stops at once.
STOP_AT_ONCE = (anthropic.AuthenticationError, anthropic.PaymentRequiredError, anthropic.PermissionDeniedError,
                anthropic.NotFoundError)
# A request the API refused to answer (not paid): logged, and the claim is left for later.
REJECTED_ERRORS = (anthropic.BadRequestError, anthropic.ContentTooLargeError, anthropic.UnprocessableEntityError)
# The run stops (the claims not started yet are left for the next run) once this many claims ended so:
# two rejected or crashed claims, or ten failed calls, mean something is wrong for every claim (no credit
# left is a rejected request too; a network down fails every call).
MAX_FAILED = {REJECTED: 2, CRASHED: 2, API_ERROR: 10}
# This runner's own files: they grade and keep the replies, and decide nothing about a claim, so they may
# change during an evaluation. Every other file of intake/, evals/ and data/ may not.
RUNNER_FILES = ("evals/final_eval.py", "evals/x12_run_dev.py")

_print_lock = threading.Lock()  # several threads print progress and log errors; one at a time


# =============================================================================
# 1. The claims and the setup
# =============================================================================


def eval_claim_ids() -> list[str]:
    """The held-out claims (data/splits/eval.txt), in their order."""
    lines = (SPLITS_DIR / "eval.txt").read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def group_of(claim_id: str, rows: dict | None = None) -> tuple[str, str]:
    """(form, capture) of a claim: capture is 'digital' or 'scan' (scanned or faxed)."""
    row = (rows or manifest())[claim_id]
    return row["form_type"], "digital" if row["source"] == "digital" else "scan"


def run_order(claim_ids: list[str]) -> list[str]:
    """The CMS-1500 claims first, then the UB-04 claims, each in the order given: if the spending limit
    ever stops the run, one form is complete."""
    rows = manifest()
    return sorted(claim_ids, key=lambda c: [CMS1500, UB04].index(rows[c]["form_type"]))  # stable: keeps the order


def pilot_ids(claim_ids: list[str]) -> list[str]:
    """The first PILOT_PER_GROUP claims of each group, in the order given."""
    rows = manifest()
    return [c for group in GROUPS for c in [c for c in claim_ids if group_of(c, rows) == group][:PILOT_PER_GROUP]]


def setup() -> dict:
    """Everything that decides what the LLM is asked, for both forms: the model, effort, view and
    fingerprints of each step (from the step runners, which fingerprint the same request builders the
    pipeline calls), and the audit rate. One level of keys, so that a difference names its setting."""
    steps = {
        CMS1500: {"extraction": model_selection.run_setup(DEFAULT_VIEW, DEFAULT_EFFORT, MODEL),
                  "re-read": reread_eval.setup(), "second reading": review_eval.setup()},
        UB04: {"extraction": model_selection_ub04.run_setup(UB04_VIEW, UB04_EFFORT, MODEL),
               "re-read": reread_eval_ub04.setup(), "second reading": review_eval_ub04.setup()},
    }
    flat = {f"{form} {step} {key}": value for form, by_step in steps.items()
            for step, settings in by_step.items() for key, value in settings.items()}
    return {**flat, "audit_rate": AUDIT_RATE}


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)


def code_changes(since: str | None = None) -> str:
    """What is not committed in the code and data of the evaluation (intake/, evals/ and data/, except
    RUNNER_FILES), or (with `since`, a commit) what changed there since that commit: '' if nothing."""
    paths = ["--", "intake", "evals", "data", *(f":(exclude){f}" for f in RUNNER_FILES)]
    out = _git("diff", "--name-only", since, "HEAD", *paths) if since else _git("status", "--porcelain", *paths)
    if out.returncode != 0:
        return f"git failed: {out.stderr.strip()}"
    return out.stdout.strip()


def _replace(temp: Path, path: Path) -> None:
    """os.replace, tried again for a few seconds: on Windows a virus scanner or the search indexer may
    hold a new file for a moment."""
    for attempt in range(20):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.25)


# =============================================================================
# 2. The replies: saved the moment they arrive, never paid twice
# =============================================================================


def reply_cost(usage, served_model: str | None) -> float:
    """What one reply cost, at the price of the model that answered."""
    price_in, price_out = PRICES_PER_MTOK.get(served_model, UNKNOWN_PRICE)
    return (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1_000_000


class ReplyStore:
    """Every reply of the LLM, saved the moment it arrives, in folder/<request fingerprint>.json.

    The fingerprint (llm.request_fingerprint) covers every setting and every word and picture of the
    request, so a saved reply answers exactly that request. `spent` is what the saved replies cost.
    """

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.spent = sum(reply["cost"] for reply in self.replies())

    def replies(self) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.folder.glob("*.json"))]

    def get(self, key: str) -> dict | None:
        path = self.folder / f"{key}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def put(self, key: str, claim_id: str, model: str, response, seconds: float) -> dict:
        saved = {"request": key, "claim_id": claim_id, "model": model, "served_model": response.model,
                 "input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens,
                 "cost": reply_cost(response.usage, response.model), "seconds": round(seconds, 2),
                 "time": datetime.now().isoformat(timespec="seconds"), "response": json.loads(response.to_json())}
        path = self.folder / f"{key}.json"
        temp = path.with_name(f"{key}.{threading.get_ident()}.tmp")  # written whole, then renamed:
        temp.write_text(json.dumps(saved), encoding="utf-8")         # a crash never leaves half a reply
        _replace(temp, path)
        with self.lock:
            self.spent += saved["cost"]
        return saved


class ClaimClient:
    """The client the steps of one claim call (client.beta.messages.create).

    A request with a saved reply gets it back with no API call; any other goes to the LLM, and
    its reply is saved before the steps see it. Either way the steps get the reply as read back from
    the file, so a claim run again from saved replies is decided exactly as the first time. It is read
    back the way the SDK builds a reply from the API (construct_type: a field the SDK does not know is
    kept, not refused), so the steps get what they would get from the API directly.
    """

    def __init__(self, inner, store: ReplyStore, claim_id: str):
        self.inner, self.store, self.claim_id = inner, store, claim_id
        self.beta = self.messages = self
        self.lock = threading.Lock()  # the two UB-04 extraction calls run side by side
        self.replies: list[str] = []  # the fingerprints of the replies this claim used
        self.paid = 0                 # how many of them were paid for now (the others were saved before)

    def create(self, **request):
        key = request_fingerprint([request])
        saved = self.store.get(key)
        if saved is None:
            start = time.perf_counter()
            response = self.inner.beta.messages.create(**request)
            saved = self.store.put(key, self.claim_id, request["model"], response, time.perf_counter() - start)
            with self.lock:
                self.paid += 1
        with self.lock:
            self.replies.append(key)
        return construct_type(type_=BetaMessage, value=saved["response"])


# =============================================================================
# 3. RUN: each claim through the front door, saved as soon as it is decided
# =============================================================================


def _flag(flag) -> dict:
    return {"rule": flag.rule, "paths": flag.paths, "message": flag.message}


def claim_record(claim_id: str, result, client: ClaimClient, seconds: float) -> dict:
    """What is kept of one claim: the agent's output, and what grading and the status need."""
    first, again, evidence = result.extraction, result.reread, result.evidence
    return {
        "claim_id": claim_id,
        "output": to_json(result),  # exactly what the agent puts out
        "form_reason": result.form.reason if result.form else None,
        "first_reading": None if first is None else {
            "claim": first.claim.model_dump(mode="json") if first.claim else None,
            "error": first.error, "flags": [_flag(f) for f in result.first_flags]},
        "reread": None if again is None else {
            "error": again.error,
            "outcomes": [{"rule": o.flag.rule, "paths": o.flag.paths, "status": o.status} for o in again.outcomes]},
        "evidence": None if evidence is None else {"kind": evidence.kind, "error": evidence.error},
        "replies": client.replies,
        "paid_now": client.paid,
        "seconds": round(seconds, 2),  # end to end; it means something only if paid_now == len(replies)
        "time": datetime.now().isoformat(timespec="seconds"),
    }


def _log_failure(folder: Path, claim_id: str, outcome: str, error: BaseException) -> None:
    entry = {"claim_id": claim_id, "time": datetime.now().isoformat(timespec="seconds"), "outcome": outcome,
             "error": type(error).__name__, "message": str(error)[:2000]}
    if outcome == CRASHED:
        entry["traceback"] = "".join(traceback.format_exception(error))
    with _print_lock, (folder / "errors.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def run_one(connect, store: ReplyStore, claim_id: str, folder: Path, limit: float,
            stop: threading.Event) -> tuple[str, str]:
    """Take one claim through the front door and save it. Returns (its outcome, a one-line progress message).

    A wrong key or account (STOP_AT_ONCE) is raised: every claim would fail the same way. A rejected
    request, any other API error, or a crash is logged and the claim is not saved: the next run takes it
    again, and the replies it already got are used again for free. Plumbing problems are never graded
    as readings.
    """
    if stop.is_set():
        return NOT_STARTED, f"{claim_id}  not started: the run is stopping"
    if store.spent >= limit:
        return NOT_STARTED, f"{claim_id}  not started: the spending limit (${limit:.2f}) is reached"
    client = ClaimClient(connect(claim_id), store, claim_id)
    start = time.perf_counter()
    try:
        results = process_file(pdf_path(claim_id), client, folder=folder / "review_sheets")
        seconds = time.perf_counter() - start
        [result] = results  # a PDF holds one claim
        record = claim_record(claim_id, result, client, seconds)
        path = folder / "claims" / f"{claim_id}.json"
        temp = path.with_name(f"{claim_id}.tmp")
        temp.write_text(json.dumps(record, indent=1), encoding="utf-8")
        _replace(temp, path)
    except STOP_AT_ONCE:
        raise
    except Exception as error:
        outcome = (REJECTED if isinstance(error, REJECTED_ERRORS) else
                   API_ERROR if isinstance(error, anthropic.APIError) else CRASHED)
        _log_failure(folder, claim_id, outcome, error)
        return outcome, f"{claim_id}  {outcome.upper()}, not saved (see errors.jsonl): {type(error).__name__}"
    cost = sum(store.get(key)["cost"] for key in client.replies)
    reused = len(client.replies) - client.paid
    return SAVED, (f"{claim_id}  {len(client.replies)} replies  ${cost:.4f}  {seconds:5.1f} s"
                   + (f"  ({reused} saved replies used again)" if reused else ""))


def _write_settings(path: Path, settings: dict) -> None:
    temp = path.with_name("settings.tmp")
    temp.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    _replace(temp, path)


def start_or_resume(folder: Path, now: dict, require_committed: bool, limit: float,
                    replies_from: Path | None = None) -> None:
    """Write settings.json for a new evaluation (with `replies_from`: starting with the replies saved by
    an evaluation of the same setup), or check that a saved one has today's setup (and, for the real run,
    the agent's code it started with). The spending limit of the latest run is kept in it too."""
    settings_path = folder / "settings.json"
    if settings_path.exists():
        if replies_from is not None:
            raise SystemExit(f"--replies-from starts a new evaluation, and {folder} has one already: move it "
                             "away first.")
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        check_setup(str(folder), settings["setup"], now, "Never mix two setups in one evaluation.")
        if require_committed and (changed := code_changes(since=settings["git_commit"])):
            raise SystemExit(f"The agent's code changed since this evaluation started ({settings['git_commit']}):"
                             f"\n{changed}\nNever mix two versions of the agent in one evaluation: move the folder "
                             "away and start again with --replies-from it (the replies are used again for free).")
    elif any((folder / "claims").glob("*.json")) or any((folder / "replies").glob("*.json")):
        raise SystemExit(f"{folder} has saved results but no settings.json: nobody can tell which setup "
                         "made them. Move the folder away.")
    else:
        settings = {"setup": now, "git_commit": _git("rev-parse", "--short", "HEAD").stdout.strip(),
                    "started": datetime.now().isoformat(timespec="seconds")}
        if replies_from is not None:
            old_settings = replies_from / "settings.json"
            if replies_from.resolve() == folder.resolve() or not old_settings.exists():
                raise SystemExit(f"{replies_from} is not another evaluation (no settings.json there).")
            check_setup(str(replies_from), json.loads(old_settings.read_text(encoding="utf-8"))["setup"], now,
                        "Its replies answer other requests: start without them.")
            (folder / "replies").mkdir(parents=True, exist_ok=True)
            copied = [shutil.copy2(p, folder / "replies" / p.name) for p in (replies_from / "replies").glob("*.json")]
            settings |= {"replies_from": str(replies_from), "replies_copied": len(copied)}
        (folder / "claims").mkdir(parents=True, exist_ok=True)
    _write_settings(settings_path, {**settings, "limit": limit})


def run(claim_ids: list[str], folder: Path, connect, *, limit: float = SPEND_LIMIT, workers: int = WORKERS,
        require_committed: bool = True, replies_from: Path | None = None) -> Counter:
    """Every claim of `claim_ids` not saved yet, `workers` at a time. `connect(claim_id)` gives the client
    a claim's steps use (the real one, shared by all claims; or a fake). Returns counts of the outcomes."""
    if require_committed and (changed := code_changes()):
        raise SystemExit(f"Commit the code first: the evaluation must describe a commit.\n{changed}")
    now = setup()
    start_or_resume(folder, now, require_committed, limit, replies_from)
    store = ReplyStore(folder / "replies")
    todo = [c for c in claim_ids if not (folder / "claims" / f"{c}.json").exists()]
    print(f"{len(claim_ids) - len(todo)} of {len(claim_ids)} claims already done, {len(todo)} to run, {workers} "
          f"at a time. Spent so far: ${store.spent:.2f} (limit ${limit:.2f}).\n", flush=True)
    outcomes, done, stop, counting = Counter(), 0, threading.Event(), threading.Lock()

    def one(claim_id: str) -> tuple[str, str]:
        """run_one, then count its outcome in the worker thread itself: when there are too many failures,
        `stop` is set before this thread takes another claim."""
        outcome, message = run_one(connect, store, claim_id, folder, limit, stop)
        with counting:
            outcomes[outcome] += 1
            too_many = [o for o, most in MAX_FAILED.items() if outcomes[o] >= most]
            if too_many and not stop.is_set():
                stop.set()  # the claims not started yet return at once, NOT_STARTED
                message += (f"\n\nSTOPPING: {outcomes[too_many[0]]} claims ended '{too_many[0]}' in this run (see "
                            "errors.jsonl). The claims running now finish; the others wait for the next run.\n")
        return outcome, message

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, c) for c in todo]
        try:
            waiting_shown = False  # one line says why claims wait; the others are counted at the end
            for future in as_completed(futures):
                outcome, message = future.result()
                done += 1
                if outcome != NOT_STARTED or not waiting_shown:
                    waiting_shown |= outcome == NOT_STARTED
                    with _print_lock:
                        print(f"[{done:>3}/{len(todo)}] {message}", flush=True)
        except BaseException:
            stop.set()
            pool.shutdown(cancel_futures=True)  # stop the claims not started yet
            raise
    print(f"\nSpent so far: ${store.spent:.2f} of the ${limit:.2f} limit. {dict(outcomes)}", flush=True)
    return outcomes


def cmd_run(args) -> None:
    claim_ids = eval_claim_ids()
    claim_ids = pilot_ids(claim_ids) if args.pilot else run_order(claim_ids)
    # The SDK waits and retries on rate limits and overloads by itself; with several claims at once we
    # may hit the rate limit, so allow more retries (as in every dev run).
    client = get_client().with_options(max_retries=6)
    run(claim_ids, EVAL_DIR, lambda _claim_id: client, limit=args.limit, replies_from=args.replies_from)
    print("\nNext: python -m evals.final_eval status")


# =============================================================================
# 4. ESTIMATE and STATUS: cost and time, never the results
# =============================================================================

# The saved dev runs of the chosen setups: first reading, re-read, second reading (scans only).
DEV_RUNS = {
    CMS1500: (OUTPUT_DIR / "model_selection" / "opus_pdf_low" / "claims", OUTPUT_DIR / "reread_eval" / "rereads" / "opus_pdf_low",
              OUTPUT_DIR / "review_eval" / "second_readings"),
    UB04: (OUTPUT_DIR / "model_selection_ub04" / "opus_image_low" / "claims",
           OUTPUT_DIR / "reread_eval_ub04" / "rereads" / "opus_image_low", OUTPUT_DIR / "review_eval_ub04" / "second_readings"),
}


def _saved_costs(folder: Path) -> dict[str, float]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))["cost"] for p in folder.glob("claim_*.json")
            if "." not in p.stem}


def estimate() -> dict[tuple[str, str], dict]:
    """For each group: the dev cost per claim and per page (every step of the chosen setup), and the
    eval estimate, the larger of the two ways of scaling it up."""
    rows = manifest()
    dev = [line.strip() for line in (SPLITS_DIR / "dev.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    claims = eval_claim_ids()
    out = {}
    for form, capture in GROUPS:
        folders = DEV_RUNS[form]
        if not all(f.exists() for f in folders):
            raise SystemExit(f"The saved dev runs are missing ({', '.join(str(f) for f in folders)}).")
        first, again, second = (_saved_costs(f) for f in folders)
        d = [c for c in dev if group_of(c, rows) == (form, capture)]
        e = [c for c in claims if group_of(c, rows) == (form, capture)]
        cost = sum(first[c] + again.get(c, 0.0) + second.get(c, 0.0) for c in d)
        pages_d, pages_e = (sum(int(rows[c]["page_count"]) for c in ids) for ids in (d, e))
        out[(form, capture)] = {"dev claims": len(d), "eval claims": len(e), "eval pages": pages_e,
                                "per claim": cost / len(d), "per page": cost / pages_d,
                                "estimate": max(cost / len(d) * len(e), cost / pages_d * pages_e)}
    return out


def cmd_estimate(_args) -> None:
    table = estimate()
    print(f"{'Group':<20} {'Claims':>6} {'Pages':>6} {'Dev $/claim':>12} {'Dev $/page':>11} {'Estimate':>9}")
    for (form, capture), e in table.items():
        print(f"{form + ' ' + capture:<20} {e['eval claims']:>6} {e['eval pages']:>6} {e['per claim']:>12.4f} "
              f"{e['per page']:>11.4f} {e['estimate']:>9.2f}")
    print(f"{'Total':<20} {sum(e['eval claims'] for e in table.values()):>6} "
          f"{sum(e['eval pages'] for e in table.values()):>6} {'':>12} {'':>11} "
          f"{sum(e['estimate'] for e in table.values()):>9.2f}")
    print(f"\nSpending limit: ${SPEND_LIMIT:.2f}. Pilot: the first {PILOT_PER_GROUP} claims of each group.")


def load_records(folder: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((folder / "claims").glob("*.json"))}


def claim_cost(record: dict, replies: dict[str, dict]) -> float:
    """What the replies of one claim cost (each paid once)."""
    return sum(replies[key]["cost"] for key in record["replies"])


def status_lines(folder: Path, claim_ids: list[str]) -> list[str]:
    """Cost, time and errors so far, by group, and the projected total. No decision and no accuracy:
    nothing about the results is looked at before every claim is done."""
    rows, records = manifest(), load_records(folder)
    replies = {r["request"]: r for r in ReplyStore(folder / "replies").replies()}
    spent = sum(r["cost"] for r in replies.values())
    try:
        estimates = estimate()
    except SystemExit:
        estimates = {}
    lines = [f"{'Group':<20} {'Done':>9} {'$/claim':>8} {'Estimate':>9} {'Mean s':>7} {'Max s':>6} {'Failed':>7}"]
    projected = spent
    for group in GROUPS:
        ids = [c for c in claim_ids if group_of(c, rows) == group]
        done = [records[c] for c in ids if c in records]
        costs = [claim_cost(r, replies) for r in done]
        timed = [r["seconds"] for r in done if r["paid_now"] == len(r["replies"])]
        failed = sum(bool((r["first_reading"] or {}).get("error") or (r["reread"] or {}).get("error")
                          or (r["evidence"] or {}).get("error")) for r in done)
        per_claim = statistics.mean(costs) if costs else estimates.get(group, {}).get("per claim", 0.0)
        projected += per_claim * (len(ids) - len(done))
        expected = estimates.get(group, {}).get("per claim")
        lines.append(f"{group[0] + ' ' + group[1]:<20} {f'{len(done)}/{len(ids)}':>9} "
                     f"{(f'{statistics.mean(costs):.4f}' if costs else '-'):>8} "
                     f"{(f'{expected:.4f}' if expected else '-'):>9} "
                     f"{(f'{statistics.mean(timed):.1f}' if timed else '-'):>7} "
                     f"{(f'{max(timed):.1f}' if timed else '-'):>6} {failed:>7}")
    errors_path = folder / "errors.jsonl"
    errors = [json.loads(line) for line in errors_path.read_text(encoding="utf-8").splitlines()] \
        if errors_path.exists() else []
    by_outcome = Counter(e["outcome"] for e in errors)
    not_saved = sorted({e["claim_id"] for e in errors} - set(records))
    other_model = [r for r in replies.values() if r["served_model"] != r["model"]]
    limit = json.loads((folder / "settings.json").read_text(encoding="utf-8")).get("limit", SPEND_LIMIT) \
        if (folder / "settings.json").exists() else SPEND_LIMIT
    lines += ["", f"Spent: ${spent:.2f} ({len(replies)} replies). Projected for every claim: ${projected:.2f} "
                  f"(limit ${limit:.2f}).",
              f"Logged in errors.jsonl: {sum(by_outcome.values())} ("
              + (", ".join(f"{n} {o}" for o, n in sorted(by_outcome.items())) or "none") + "); claims still "
              f"not saved after one: {len(not_saved)}" + (f" ({', '.join(not_saved)})" if not_saved else "") + ".",
              f"Replies from another model (fallback): {len(other_model)}. "
              "Failed: claims with a reply that could not be used (they go to a person)."]
    return lines


def cmd_status(_args) -> None:
    print("\n".join(status_lines(EVAL_DIR, eval_claim_ids())))


# =============================================================================
# 5. REPORT: grade every decision against the answer keys
# =============================================================================


def decision_without_audit(output: dict) -> str:
    """The decision with the random audit set aside: a claim only the audit sends to a person counts as
    accepted, so a wrong value on it counts as silent."""
    return REVIEW if any(item["kind"] != AUDIT for item in output["review_items"]) else ACCEPT


def fate(output: dict, path: str) -> str:
    """What happens to one wrong value: a review item points at it (caught), the claim goes to a person
    for another reason (claim reviewed), or the claim is accepted (silent)."""
    if any(item["kind"] != AUDIT and any(touches(path, p) for p in item["paths"]) for item in output["review_items"]):
        return "caught"
    return "claim reviewed" if decision_without_audit(output) == REVIEW else "silent"


def _values(claim_id: str, truth: dict, claim: dict | None) -> list:
    """Every value of the answer key against a claim (None: the agent gave no claim of this form, so
    every printed value is missing, and every blank one is blank)."""
    if claim is None:
        return [replace(v, got=MISSING if v.printed else v.expected) for v in score_claim(claim_id, truth, truth).values]
    return score_claim(claim_id, truth, claim).values


def grade(record: dict, replies: dict[str, dict], rows: dict) -> dict:
    """One claim: its decision, its wrong values and their fate, the first reading's accuracy, cost and time."""
    claim_id, output = record["claim_id"], record["output"]
    form, capture = group_of(claim_id, rows)
    key = load_answer_key(claim_id) if form == CMS1500 else load_ub04_answer_key(claim_id)
    truth = key.model_dump(mode="json")
    right_form = output["form"] == form
    final = _values(claim_id, truth, output["claim"] if right_form else None)
    first_claim = (record["first_reading"] or {}).get("claim")
    first = _values(claim_id, truth, first_claim if right_form else None)
    wrong = [v.path for v in final if not v.correct]
    return {
        "claim_id": claim_id, "form": form, "capture": capture, "output": output, "record": record,
        "right_form": right_form, "decision": decision_without_audit(output),
        "audited": any(item["kind"] == AUDIT for item in output["review_items"]),
        "printed_error": bool((run_checks if form == CMS1500 else run_ub04_checks)(key)),
        "wrong": wrong, "fates": {path: fate(output, path) for path in wrong},
        "printed": sum(v.printed for v in final), "printed_right": sum(v.printed and v.correct for v in final),
        "invented": sum(v.invented for v in final),
        "first_printed_right": sum(v.printed and v.correct for v in first),
        "values": {v.path: (v.got, v.expected) for v in final if not v.correct},
        "cost": claim_cost(record, replies),
        "seconds": record["seconds"] if record["paid_now"] == len(record["replies"]) else None,
    }


def text_layer_false_alarms(claim_ids: list[str]) -> dict[str, int]:
    """Values where the text-layer reader differs from the answer key, on the digital claims of each form."""
    rows, out = manifest(), {CMS1500: 0, UB04: 0}
    for claim_id in claim_ids:
        form, capture = group_of(claim_id, rows)
        if capture != "digital":
            continue
        if form == CMS1500:
            out[form] += len(verify.disagreements(load_answer_key(claim_id), verify.text_layer(claim_id)))
        else:
            out[form] += len(verify_ub04.disagreements(load_ub04_answer_key(claim_id), verify_ub04.text_layer(claim_id)))
    return out


def _table(header: list, rows: list) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def _cut(text: str, limit: int = 100) -> str:
    """The text, or as many of its first words as fit in `limit` characters, then "…" (a short table cell)."""
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:=(") + "…"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _pct(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.1%})" if whole else "-"


CONFIDENCE_ORDER = ("low", "medium", "high")


def _review_row(g: dict) -> list:
    """One row per claim sent to a person: its review items (the random audit aside) by kind, and what
    they say, each different reason once with how many items give it."""
    items = [item for item in g["output"]["review_items"] if item["kind"] != AUDIT]
    kinds = Counter(item["kind"] for item in items)
    reasons = Counter(_cut(item["reason"]) for item in items)
    return [g["claim_id"], f"{g['form']} {g['capture']}", len(g["wrong"]),
            ", ".join(_plural(n, kind) for kind, n in sorted(kinds.items())),
            "; ".join(reason + (f" (x{n})" if n > 1 else "") for reason, n in reasons.items()),
            min((item["confidence"] for item in items), key=CONFIDENCE_ORDER.index)]


def report_lines(folder: Path, claim_ids: list[str], title: str, *, x12: dict | None) -> tuple[list[str], bool]:
    """The report, as markdown lines, and whether every criterion is met. `x12`: the measurement of the
    claims' 837 files (x12_run_dev.measure), or None to leave the 837 files out."""
    rows, records = manifest(), load_records(folder)
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    check_setup(str(folder), settings["setup"], setup(), "Its results no longer describe this code.")
    replies = {r["request"]: r for r in ReplyStore(folder / "replies").replies()}
    graded = [grade(records[c], replies, rows) for c in claim_ids if c in records]
    missing = [c for c in claim_ids if c not in records]
    s = settings["setup"]
    lines = [
        f"# {title}",
        "",
        "Each claim's PDF taken through the front door (`intake/front_door.py`), exactly as the agent ships: "
        "sort, read, check, re-read, verify and decide. A claim is **accepted** when every value has high "
        "confidence; otherwise it goes to a person with a short list of what to check. A **silent error** is "
        "a wrong value on an accepted claim. The random audit (a few accepted claims sent to a person anyway, "
        "picked by a hash of the claim id) is set aside here: a claim that only the audit sends to a person is "
        "graded as accepted, so that the audit cannot hide a silent error.",
        "",
        f"Setup: {s[f'{CMS1500} extraction model']}; CMS-1500 {s[f'{CMS1500} extraction view']} view, "
        f"{s[f'{CMS1500} extraction effort']} effort; UB-04 {s[f'{UB04} extraction view']} view, "
        f"{s[f'{UB04} extraction effort']} effort. Agent code: commit {settings['git_commit']}, run from "
        f"{settings['started'][:10]}"
        + (f", starting with the {settings['replies_copied']} replies saved by an earlier run of the same setup"
           if settings.get("replies_from") else "")
        + f". Generated by `python -m evals.final_eval report` on {datetime.now():%Y-%m-%d}.",
    ]
    if missing:
        lines += ["", f"**Incomplete: {len(missing)} of {len(claim_ids)} claims have no result ("
                      f"{', '.join(missing)}); they are left out, and the criteria cannot be met.**"]

    # ---- the results, by group ----------------------------------------------------------
    lines += ["", "## Results", ""]
    table = []
    for label, group in [(f"{form} {capture}", [g for g in graded if (g["form"], g["capture"]) == (form, capture)])
                         for form, capture in GROUPS] + [("**all**", graded)]:
        fates = Counter(f for g in group for f in g["fates"].values())
        timed = [g["seconds"] for g in group if g["seconds"] is not None]
        table.append([label, len(group), _pct(sum(g["decision"] == ACCEPT for g in group), len(group)),
                      _pct(sum(g["first_printed_right"] for g in group), sum(g["printed"] for g in group)),
                      _pct(sum(g["printed_right"] for g in group), sum(g["printed"] for g in group)),
                      sum(g["invented"] for g in group), sum(len(g["wrong"]) for g in group),
                      fates["caught"], fates["claim reviewed"], fates["silent"],
                      f"${statistics.mean(g['cost'] for g in group):.3f}" if group else "-",
                      f"{statistics.mean(timed):.1f} s" if timed else "-"])
    lines += _table(["Group", "Claims", "Accepted (straight-through)", "Printed values right, first reading",
                     "Printed values right, output", "Hallucinated values", "Wrong values", "Caught",
                     "Claim reviewed", "Silent", "Cost per claim", "Time per claim"], table)
    spent = sum(r["cost"] for r in replies.values())
    other_model = sum(r["served_model"] != r["model"] for r in replies.values())
    lines += ["", f"*Hallucinated values*: a value written where the form is blank, or for a line that does not "
                  f"exist. *Wrong values*: in the agent's output, against the answer key. *Caught*: a review item points "
                  f"at the value. *Claim reviewed*: the claim goes to a person for another reason. *Silent*: the "
                  f"claim is accepted. Spent: ${spent:.2f} for {len(replies)} replies"
                  + (f", {other_model} of them from another model (fallback)." if other_model else ".")]

    # ---- the criteria ----------------------------------------------------------------------
    silent = {f"{form} {capture}": sum(f == "silent" for g in graded if (g["form"], g["capture"]) == (form, capture)
                                       for f in g["fates"].values()) for form, capture in GROUPS}
    printed = [g for g in graded if g["printed_error"]]
    printed_to_person = sum(g["decision"] == REVIEW for g in printed)
    false_alarms = text_layer_false_alarms(claim_ids)
    met = not missing and not any(silent.values()) and printed_to_person == len(printed) and not any(
        false_alarms.values()) and (x12 is None or x12_run_dev.passed_checkable(x12))
    lines += ["", "## Success criteria", ""]
    lines += [f"- Silent errors, {group}: {n} (must be 0)" for group, n in silent.items()]
    lines += [f"- Claims with an error printed on them that a check can see, sent to a person: "
              f"{printed_to_person}/{len(printed)} (must be all)",
              f"- Text-layer readers, values differing from the answer key on the digital claims: CMS-1500 "
              f"{false_alarms[CMS1500]}, UB-04 {false_alarms[UB04]} (must be 0; plain code, no LLM: the "
              f"unit tests check this on every digital claim of the dataset too)"]
    if x12 is not None:
        lines.append(f"- 837 files: every value right, every planted issue a check can see sent to a person, no false "
                     f"alarm, no silent error: {'yes' if x12_run_dev.passed_checkable(x12) else 'NO'}")
    lines += ["", f"**{'All met.' if met else 'Not met.'}**"]

    # ---- who goes to a person, and why -----------------------------------------------------------
    reviewed = [g for g in graded if g["decision"] == REVIEW]
    needless = [g for g in reviewed if not g["wrong"] and not g["printed_error"]]
    both = sum(bool(g["wrong"] and g["printed_error"]) for g in reviewed)
    kinds = Counter(item["kind"] for g in reviewed for item in g["output"]["review_items"] if item["kind"] != AUDIT)
    lines += ["", "## Claims sent to a person", "",
              f"{len(reviewed)} of {len(graded)} claims: {sum(g['printed_error'] for g in reviewed)} have an error "
              f"printed on them that a check can see, {sum(bool(g['wrong']) for g in reviewed)} have a wrong "
              f"value{f' ({both} of them both)' if both else ''}, and {len(needless)} have "
              f"neither. Review items: " + ", ".join(_plural(n, k) for k, n in sorted(kinds.items())) + ". The "
              f"random audit also picked {sum(g['audited'] for g in graded)} accepted claims.", ""]
    lines += _table(["Claim", "Group", "Wrong values", "Review items", "What they say", "Lowest confidence"],
                    [_review_row(g) for g in reviewed])

    # ---- every wrong value -----------------------------------------------------------------------
    wrong_rows = [[g["claim_id"], f"{g['form']} {g['capture']}", f"`{path}`", json.dumps(g["values"][path][0]),
                   json.dumps(g["values"][path][1]), g["fates"][path]] for g in graded for path in g["wrong"]]
    lines += ["", "## Every wrong value in the output", ""]
    lines += _table(["Claim", "Group", "Value", "Output", "Answer key", "Fate"], wrong_rows) if wrong_rows else ["None."]

    # ---- the sorting, and replies that could not be used -------------------------------------------
    wrong_form = [g["claim_id"] for g in graded if not g["right_form"]]
    failed = [(g["claim_id"], step, (g["record"][step] or {}).get("error")) for g in graded
              for step in ("first_reading", "reread", "evidence") if (g["record"][step] or {}).get("error")]
    lines += ["", "## Sorting and unusable replies", "",
              f"- Claims sorted to their form: {len(graded) - len(wrong_form)}/{len(graded)}"
              + (f" (not: {', '.join(wrong_form)})" if wrong_form else ""),
              f"- Replies that could not be used (the claim goes to a person): {len(failed)}"]
    lines += [f"  - {claim_id}, {step}: {error[:150]}" for claim_id, step, error in failed]

    # ---- the 837 files -----------------------------------------------------------------------------------
    if x12 is not None:
        n = x12["n"]
        lines += ["", "## The same claims as 837 files", "",
                  f"Each claim's 837 file ({n['837P files']} 837P, {n['837I files']} 837I) taken through the front "
                  "door: read by `intake/x12_reader.py`, checked by the same checks, decided by "
                  "`review.review_electronic_claim`. Free: no LLM.", "",
                  *x12_run_dev.summary_table(x12, checkable=True), ""]
        not_checkable = Counter(kind for _, kind in x12["not_checkable"])
        if not_checkable:
            n_seen, n_seen_to_person = n["planted a check can see"], n["planted a check can see, to a person"]
            lines += [f"{sum(not_checkable.values())} of the planted issues are of kinds no check looks for ("
                      + ", ".join(f"{count} {kind}" for kind, count in sorted(not_checkable.items()))
                      + "): code-list and billing-rule problems, outside the scope of the intake (finding them is "
                      f"future work), as on the PDF claims. {n_seen_to_person} of the {n_seen} planted issues a "
                      "check can see go to a person.", ""]
        lines += x12_run_dev.details(x12, heading="###")
    return lines, met


def check_report(folder: Path, claim_ids: list[str], allow_missing: bool) -> None:
    """Stop unless every claim is done and the agent's code is the one the claims were run with: the
    report runs the checks, the text-layer readers and the 837 reader again."""
    settings_path = folder / "settings.json"
    if not settings_path.exists():
        raise SystemExit(f"No evaluation in {folder}: run it first.")
    commit = json.loads(settings_path.read_text(encoding="utf-8"))["git_commit"]
    if changed := code_changes() or code_changes(since=commit):
        raise SystemExit(f"The agent's code differs from commit {commit}, which the claims were run with:\n"
                         f"{changed}\nThe report runs that code again (checks, text-layer and 837 readers).")
    missing = [c for c in claim_ids if not (folder / "claims" / f"{c}.json").exists()]
    if missing and not allow_missing:
        raise SystemExit(f"{len(missing)} of {len(claim_ids)} claims have no result yet: run them first "
                         "(python -m evals.final_eval run). The report covers the whole split; if some claim "
                         "can never be run, --allow-missing reports it as missing.")


def cmd_report(args) -> None:
    claim_ids = eval_claim_ids()
    check_report(EVAL_DIR, claim_ids, args.allow_missing)
    x12 = x12_run_dev.measure(claim_ids, EVAL_DIR / "x12_review_sheets")
    lines, met = report_lines(EVAL_DIR, claim_ids, "Final evaluation on the held-out eval split", x12=x12)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "final_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    print(f"\nSaved final_eval.md to {RESULTS_DIR}; review sheets in {EVAL_DIR / 'review_sheets'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("estimate", help="what the run will cost, from the dev runs (free)")
    run_parser = commands.add_parser("run", help="every eval claim not done yet (COSTS MONEY)")
    run_parser.add_argument("--pilot", action="store_true",
                            help=f"only the first {PILOT_PER_GROUP} claims of each group")
    run_parser.add_argument("--limit", type=float, default=SPEND_LIMIT,
                            help=f"no claim starts once the replies cost this much (default ${SPEND_LIMIT:.2f})")
    run_parser.add_argument("--replies-from", type=Path, metavar="FOLDER",
                            help="start a new evaluation with the replies saved in FOLDER (same setup)")
    commands.add_parser("status", help="spent so far, cost and time per claim, errors (free)")
    report_parser = commands.add_parser("report", help="grade every claim, write results/final_eval.md (free)")
    report_parser.add_argument("--allow-missing", action="store_true",
                               help="report even if some claims have no result (they are listed as missing)")
    args = parser.parse_args()
    {"estimate": cmd_estimate, "run": cmd_run, "status": cmd_status, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
