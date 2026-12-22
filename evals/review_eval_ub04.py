"""Review evaluation for the UB-04: does confidence-based review stop silent errors?

    python -m evals.review_eval_ub04 estimate   # cost of the second readings (free)
    python -m evals.review_eval_ub04 run        # second reading of each scanned dev claim (COSTS MONEY)
    python -m evals.review_eval_ub04 report     # results/review_ub04_dev.md (free)

The same measurement as review_eval.py for the CMS-1500 (read its
docstring first), on the 40 dev UB-04 claims (24 digital, 16 scanned or
faxed): every claim read of the 12 saved UB-04 model-selection runs (pdf and
image views, three models, two efforts), taken through the rest of the
pipeline: the UB-04 checks, the saved re-reads, the independent reading (the text
layer of a digital claim, one second blind reading of a scanned one), and the
review decision.

A silent error is a wrong value on a claim that is ACCEPTED without a person
looking at it.

Success criteria:
  - the chosen setup (opus_image_low): no silent errors
  - the chosen setup: every claim with an error printed on it goes to a person
  - the text-layer reader agrees with every digital dev claim: no false alarms

Every command first checks that the saved results still describe today's
code (the model-selection runs, the saved re-reads, the second readings), and refuses
them otherwise.
"""

import argparse
import json
import statistics
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import anthropic

from evals.evaluate import score_claim
from evals.model_selection import RESULTS_DIR, check_setup, git_commit
from evals.checks_eval_ub04 import caught_by, chosen_run_name, flags_of_record
from evals.reread_eval import ReplayClient as RereadReplayClient
from evals.reread_eval_ub04 import Job, reread_job, saved_path, saved_runs, up_to_date
from evals.reread_eval_ub04 import check_saved as check_saved_rereads
from evals.review_eval import ReplayClient, _pct, _table
from intake.checks import touches
from intake.checks_ub04 import run_ub04_checks
from intake.claim_paths import flatten
from intake.config import MODEL, OUTPUT_DIR, PRICES_PER_MTOK, UB04_EFFORT, dev_ub04_claim_ids, pdf_path
from intake.crops import is_scanned
from intake.forms import UB04
from intake.llm import get_client
from intake.pipeline import write_review_sheet
from intake.reread import fingerprint_plans
from intake.reread_ub04 import SYSTEM_PROMPT, prompt_fingerprint
from intake.review import ACCEPT, AUDIT, REVIEW, review_claim
from intake.schema_ub04 import Ub04Claim, load_ub04_answer_key
from intake.verify_ub04 import Evidence, disagreements, plan_second_reading, second_reading, text_layer

REVIEW_EVAL_UB04_DIR = OUTPUT_DIR / "review_eval_ub04"
READINGS_DIR = REVIEW_EVAL_UB04_DIR / "second_readings"
EFFORT = UB04_EFFORT  # the second reading uses the chosen setup: Opus 5.5, low effort


# The request fingerprint covers the close-ups (which part of the page, at what
# dpi, the pixels), max_tokens, the split into several requests, the flat answer
# schemas and the fallback setting (see reread_eval.setup).
FINGERPRINT_CLAIM = "claim_0216"  # a faxed dev UB-04 claim of 2 pages


def setup() -> dict:
    plans = plan_second_reading(FINGERPRINT_CLAIM, model=MODEL, effort=EFFORT)
    return {"form": UB04, "model": MODEL, "effort": EFFORT, "prompt_fingerprint": prompt_fingerprint(),
            "request_fingerprint": fingerprint_plans(plans)}


def check_saved() -> None:
    """Stop if the saved second readings were made with another setup than today's,
    or if there are saved second readings but no record of the setup that made them."""
    settings_path = REVIEW_EVAL_UB04_DIR / "settings.json"
    if settings_path.exists():
        check_setup("outputs/review_eval_ub04", json.loads(settings_path.read_text(encoding="utf-8"))["setup"], setup(),
                    "Its second readings no longer describe this code: move the folder away and run them again.")
    elif any(REVIEW_EVAL_UB04_DIR.glob("second_readings/*.json")):
        raise SystemExit("outputs/review_eval_ub04 has saved second readings but no settings.json: nobody can tell "
                         "which setup made them. Move the folder away and run them again.")


def scanned_dev_claims() -> list[str]:
    return [c for c in dev_ub04_claim_ids() if is_scanned(pdf_path(c))]


# =============================================================================
# 1. ESTIMATE and RUN: one second reading per scanned dev claim
# =============================================================================


def cmd_estimate(_args) -> None:
    check_saved()
    todo = [c for c in scanned_dev_claims() if not (READINGS_DIR / f"{c}.json").exists()]
    price_in, price_out = PRICES_PER_MTOK[MODEL]
    image = text = requests = 0
    for claim_id in todo:
        for plan in plan_second_reading(claim_id, model=MODEL, effort=EFFORT):
            requests += 1
            image += plan.image_tokens
            texts = [SYSTEM_PROMPT, json.dumps(plan.request["output_config"]["format"]["schema"])]
            texts += [b["text"] for b in plan.request["messages"][0]["content"] if b["type"] == "text"]
            text += sum(len(t) for t in texts) // 3
    input_cost = (image + text) * price_in / 1e6
    print(f"{len(todo)} second readings to make ({requests} requests): {image:,} image tokens (exact) + "
          f"~{text:,} text tokens = ${input_cost:.2f} input")
    for out in (2000, 4000, 8000):
        print(f"  with {out:>5,} output tokens per claim: total ${input_cost + len(todo) * out * price_out / 1e6:.2f}")


_print_lock = threading.Lock()


def run_one(client, claim_id: str) -> str:
    try:
        evidence = second_reading(client, claim_id, model=MODEL, effort=EFFORT)
    except (anthropic.BadRequestError, anthropic.AuthenticationError,
            anthropic.PermissionDeniedError, anthropic.NotFoundError):
        raise  # our request or key is wrong: stop
    except anthropic.APIError as error:
        with _print_lock, (REVIEW_EVAL_UB04_DIR / "api_errors.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"claim_id": claim_id, "error": type(error).__name__, "message": str(error),
                                "time": datetime.now().isoformat(timespec="seconds")}) + "\n")
        return f"{claim_id}  API ERROR, will be retried: {type(error).__name__}"
    saved = {"claim_id": claim_id, "error": evidence.error, "served_model": evidence.served_model,
             "input_tokens": evidence.input_tokens, "output_tokens": evidence.output_tokens,
             "cost": evidence.cost, "seconds": round(evidence.seconds, 2), "answers": evidence.answers}
    READINGS_DIR.mkdir(parents=True, exist_ok=True)
    (READINGS_DIR / f"{claim_id}.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
    if evidence.responses:
        (READINGS_DIR / f"{claim_id}.responses.json").write_text(
            "[" + ",\n".join(r.to_json() for r in evidence.responses) + "]", encoding="utf-8")
    return (f"{claim_id}  {evidence.input_tokens:,} in / {evidence.output_tokens:,} out  ${evidence.cost:.4f}  "
            f"{evidence.seconds:.1f} s" + (f"  ERROR: {evidence.error}" if evidence.error else ""))


def cmd_run(args) -> None:
    settings_path = REVIEW_EVAL_UB04_DIR / "settings.json"
    now = setup()
    if settings_path.exists():
        check_setup("outputs/review_eval_ub04", json.loads(settings_path.read_text(encoding="utf-8"))["setup"], now,
                    "Move it away to start over; never mix two setups.")
    elif any(REVIEW_EVAL_UB04_DIR.glob("second_readings/*.json")):
        check_saved()  # saved second readings without a settings.json: refuse
    else:
        REVIEW_EVAL_UB04_DIR.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(json.dumps({"setup": now, "git_commit": git_commit(),
                                             "started": datetime.now().isoformat(timespec="seconds")}, indent=2),
                                 encoding="utf-8")
    claims = scanned_dev_claims()
    left = [c for c in claims if not (READINGS_DIR / f"{c}.json").exists()]
    todo = [c for c in left if not args.claims or c in args.claims][: args.limit]
    print(f"Setup: {now}\n{len(claims) - len(left)} of {len(claims)} done, {len(todo)} to run now.\n")
    client = get_client().with_options(max_retries=6)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, client, c) for c in todo]
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                with _print_lock:
                    print(f"[{done:>2}/{len(todo)}] {future.result()}", flush=True)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    print("\nNext: python -m evals.review_eval_ub04 report")


# =============================================================================
# 2. Rebuilding every claim read as the pipeline would finish it (free)
# =============================================================================


def evidence_for(claim_id: str, cache: dict) -> Evidence | None:
    """The independent reading of a claim: its text layer, or its saved second reading (None if not run yet)."""
    if claim_id not in cache:
        path = READINGS_DIR / f"{claim_id}.json"
        if not is_scanned(pdf_path(claim_id)):
            cache[claim_id] = text_layer(claim_id)
        elif path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            evidence = second_reading(ReplayClient(saved), claim_id, model=MODEL, effort=EFFORT)
            evidence.error = saved["error"] or evidence.error
            cache[claim_id] = evidence
        else:
            cache[claim_id] = None
    return cache[claim_id]


def finished(run: str, claim_id: str, record: dict):
    """(final claim, final flags, re-read outcomes, re-read cost) of one saved claim read: its saved
    re-read answers, decided by today's code (no API call)."""
    flags = flags_of_record(record)
    claim = Ub04Claim.model_validate(record["claim"])
    if not flags:
        return claim, [], [], 0.0
    job = Job(run, claim_id, record, flags)
    if not up_to_date(job):
        raise SystemExit(f"{run}/{claim_id} has no saved re-read for its current flags: "
                         "run `python -m evals.reread_eval_ub04 run` first.")
    saved = json.loads(saved_path(job).read_text(encoding="utf-8"))
    result = reread_job(RereadReplayClient(saved), job)
    return result.claim, result.flags, result.outcomes, saved["cost"]


# =============================================================================
# 3. REPORT: grade every decision against the answer keys
# =============================================================================


def grade_all() -> list[dict]:
    """Every first reading of the saved model-selection runs, decided by today's code. The saved second
    readings and re-reads must still describe today's code (and so must the model-selection runs)."""
    check_saved()
    check_saved_rereads()
    dev, cache, rows = set(dev_ub04_claim_ids()), {}, []
    for run, records in saved_runs().items():  # it checks that the first readings still describe today's code
        for claim_id, record in records.items():
            if claim_id not in dev or record["status"] != "ok":
                continue
            evidence = evidence_for(claim_id, cache)
            if evidence is None and is_scanned(pdf_path(claim_id)):
                continue  # no second reading yet
            claim, flags, outcomes, reread_cost = finished(run, claim_id, record)
            review = review_claim(claim, flags, outcomes, evidence, claim_id=claim_id)
            truth = load_ub04_answer_key(claim_id).model_dump(mode="json")
            wrong = score_claim(claim_id, truth, claim.model_dump(mode="json")).wrong
            first_flags = flags_of_record(record)
            first_wrong = score_claim(claim_id, truth, record["claim"]).wrong
            unflagged = never_flagged(first_wrong, first_flags)
            rows.append({
                "run": run, "reader": run.split("_")[0], "claim_id": claim_id,
                "scanned": is_scanned(pdf_path(claim_id)), "review": review, "claim": claim,
                "wrong": [v.path for v in wrong], "unflagged_first": unflagged,
                "printed_error": bool(run_ub04_checks(load_ub04_answer_key(claim_id))),
                "cost": record["cost"] + reread_cost + (evidence.cost if evidence else 0.0),
                "evidence": evidence,
            })
    return rows


def never_flagged(wrong_values: list, flags: list) -> list[str]:
    """The wrong values of a first reading that no check flags, as checks_eval_ub04 counts them (caught_by: a
    value of a list item the reader added is flagged when a flag points at any box of that item)."""
    return [v.path for v in wrong_values if not caught_by(v, flags)]


def caught(row: dict, path: str) -> str:
    """What happened to one wrong value: caught by an item, claim reviewed anyway, or silent."""
    review = row["review"]
    if any(i.kind != AUDIT and any(touches(path, p) for p in i.paths) for i in review.items):
        return "caught"
    return "claim reviewed" if review.decision == REVIEW else "silent"


def cmd_report(_args) -> None:
    if not (REVIEW_EVAL_UB04_DIR / "settings.json").exists():
        raise SystemExit("No second readings yet: run `python -m evals.review_eval_ub04 run` first.")
    rows = grade_all()  # it first checks every saved result it uses
    settings = json.loads((REVIEW_EVAL_UB04_DIR / "settings.json").read_text(encoding="utf-8"))
    readings = {c: json.loads((READINGS_DIR / f"{c}.json").read_text(encoding="utf-8"))
                for c in scanned_dev_claims() if (READINGS_DIR / f"{c}.json").exists()}
    missing = len(scanned_dev_claims()) - len(readings)
    chosen_run = chosen_run_name()

    lines = [
        "# Confidence and human review for the UB-04, on the dev set",
        "",
        "Every value gets an independent second reading: the **text layer** of a digital PDF, read by code "
        "from the box positions (free), or a **second blind reading** of every box of a scanned claim "
        "(a few API calls). Code then gives each value a confidence: **high** (no check fails, the "
        "independent reading agrees), **medium** (changed or removed by the blind re-read), **low** (a check "
        "still fails, or the independent reading disagrees). A claim is **accepted** only if every value is "
        "high; otherwise it goes to a person with a short list of what to check. A **silent error** is a "
        "wrong value on an accepted claim.",
        "",
        f"Second reading: {settings['setup']['model']}, {settings['setup']['effort']} effort, prompt fingerprint "
        f"{settings['setup']['prompt_fingerprint']}. Generated by `python -m evals.review_eval_ub04 report` "
        f"on {datetime.now():%Y-%m-%d}.",
    ]
    if missing:
        lines += ["", f"**Incomplete: {missing} scanned claims have no second reading yet; they are left out.**"]

    # ---- the text-layer reader ------------------------------------------------
    digital = [c for c in dev_ub04_claim_ids() if not is_scanned(pdf_path(c))]
    false_alarms = {c: disagreements(load_ub04_answer_key(c), text_layer(c)) for c in digital}
    n_false = sum(len(d) for d in false_alarms.values())
    lines += ["", "## The text-layer reader", "",
              f"Read by code from the {len(digital)} digital dev UB-04 claims and compared with their answer keys: "
              f"**{n_false} differences** (a difference here would be a false alarm on a correct reading). "
              "The test suite runs the same comparison on every digital UB-04 claim of the dataset."]

    # ---- the chosen setup -------------------------------------------------------
    chosen = [r for r in rows if r["run"] == chosen_run]
    silent = sum(caught(r, p) == "silent" for r in chosen for p in r["wrong"])
    printed = [r for r in chosen if r["printed_error"]]
    printed_reviewed = sum(r["review"].decision == REVIEW for r in printed)
    unneeded = [r for r in chosen if r["review"].decision == REVIEW and not r["wrong"] and not r["printed_error"]]
    lines += ["", f"## The chosen setup ({chosen_run})", ""]
    table = []
    for label, group in (("digital", [r for r in chosen if not r["scanned"]]),
                         ("scanned or faxed", [r for r in chosen if r["scanned"]]), ("**all**", chosen)):
        accepted = [r for r in group if r["review"].decision == ACCEPT]
        table.append([label, len(group), _pct(len(accepted), len(group)),
                      sum(len(r["wrong"]) for r in group),
                      sum(caught(r, p) == "silent" for r in group for p in r["wrong"]),
                      f"${statistics.mean(r['cost'] for r in group):.3f}" if group else "-"])
    lines += _table(["Group", "Claims", "Accepted (straight-through)", "Wrong values", "Silent errors",
                     "Cost per claim"], table)
    lines += ["", f"- Silent errors: **{silent}** (must be 0).",
              f"- Claims with an error printed on them sent to a person: **{printed_reviewed}/{len(printed)}** "
              "(must be all).",
              f"- Claims sent to a person with nothing wrong on them: {len(unneeded)}."]
    lines += ["", "Every claim the chosen setup sends to a person, and why:", ""]
    lines += _table(["Claim", "Capture", "Item", "Kind", "Confidence", "Values", "Other reading"],
                    [[r["claim_id"], "scan/fax" if r["scanned"] else "digital", i.reason[:90], i.kind,
                      i.confidence, "; ".join(f"{p}={json.dumps(i.values.get(p))}" for p in i.paths[:3]),
                      "; ".join(f"{json.dumps(v)}" for v in list(i.other.values())[:3]) or "-"]
                     for r in chosen if r["review"].decision == REVIEW for i in r["review"].items])

    # ---- all saved runs -----------------------------------------------------------
    lines += ["", "## Every saved run (stress test with weaker readers)", "",
              f"{len(rows)} claim reads from the {len({r['run'] for r in rows})} saved runs. Wrong values are "
              "counted after the blind re-read. *Caught*: a review item points at the value. *Claim "
              "reviewed*: the claim goes to a person for another reason. *Silent*: the claim is accepted.", ""]
    table = []
    for reader in ("haiku", "sonnet", "opus", "all"):
        group = [r for r in rows if reader in ("all", r["reader"])]
        fates = Counter(caught(r, p) for r in group for p in r["wrong"])
        accepted = sum(r["review"].decision == ACCEPT for r in group)
        needless = sum(r["review"].decision == REVIEW and not r["wrong"] and not r["printed_error"] for r in group)
        table.append([f"**{reader}**" if reader == "all" else reader, len(group), _pct(accepted, len(group)),
                      sum(fates.values()), fates["caught"], fates["claim reviewed"], fates["silent"], needless])
    lines += _table(["First reading by", "Claim reads", "Accepted", "Wrong values", "Caught", "Claim reviewed",
                     "Silent", "Reviewed, nothing wrong"], table)
    silent_all = [(r, p) for r in rows for p in r["wrong"] if caught(r, p) == "silent"]
    if silent_all:
        lines += ["", "Silent errors:", ""]
        lines += _table(["Run", "Claim", "Value", "Read as", "Answer key"],
                        [[r["run"], r["claim_id"], p, json.dumps(_value(r["claim"].model_dump(mode="json"), p)),
                          json.dumps(_value(load_ub04_answer_key(r["claim_id"]).model_dump(mode="json"), p))]
                         for r, p in silent_all])

    # ---- the values the checks never flag -------------------------------------------
    gap = [(r, p) for r in rows for p in r["unflagged_first"]]
    lines += ["", "### The wrong values the checks never flag", "",
              f"Without verification and review, all {len(gap)} of these wrong values would have passed silently.", ""]
    table = []
    for label, group in (("digital", [g for g in gap if not g[0]["scanned"]]),
                         ("scanned or faxed", [g for g in gap if g[0]["scanned"]]), ("**all**", gap)):
        # a value no flag points at is never changed by the re-read, so it is still wrong after it
        fates = Counter(caught(r, p) if p in r["wrong"] else "no longer wrong" for r, p in group)
        table.append([label, len(group), fates["caught"], fates["claim reviewed"], fates["silent"]]
                     + ([fates["no longer wrong"]] if any(p not in r["wrong"] for r, p in gap) else []))
    lines += _table(["Claims", "Wrong values", "Caught", "Claim reviewed", "Silent"]
                    + (["No longer wrong"] if any(p not in r["wrong"] for r, p in gap) else []), table)

    # ---- the second readings ---------------------------------------------------------
    lines += ["", "## The second readings of the scanned claims", "",
              "Each scanned dev claim read once more, every box, blind; compared here with its answer key.", ""]
    table = []
    for claim_id, saved in sorted(readings.items()):
        evidence = evidence_for(claim_id, {})
        differ = disagreements(load_ub04_answer_key(claim_id), evidence) if evidence and evidence.claim else None
        table.append([claim_id, len(differ) if differ is not None else "-",
                      "; ".join(f"{p}: {json.dumps(v[1])}" for p, v in list(differ.items())[:3]) if differ else "-",
                      f"${saved['cost']:.4f}", f"{saved['seconds']:.1f} s", saved["error"] or "-"])
    lines += _table(["Claim", "Values differing from the answer key", "First differences (second reading)", "Cost",
                     "Time", "Error"], table)
    costs = [s["cost"] for s in readings.values()]
    if costs:
        lines += ["", f"{len(costs)} second readings, ${sum(costs):.2f} in all, ${statistics.mean(costs):.4f} each; "
                      f"time per claim (requests one after another): median "
                      f"{statistics.median(s['seconds'] for s in readings.values()):.1f} s."]

    # ---- criteria --------------------------------------------------------------------
    passed = silent == 0 and printed_reviewed == len(printed) and n_false == 0
    lines += ["", "## Success criteria", "",
              f"- Chosen setup, silent errors: {silent} (must be 0)",
              f"- Chosen setup, claims with printed errors sent to a person: {printed_reviewed}/{len(printed)} "
              "(must be all)",
              f"- Text-layer reader, false alarms on the digital dev claims: {n_false} (must be 0)",
              "", f"**{'All met.' if passed else 'Not met.'}**"]

    markdown = "\n".join(lines) + "\n"
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "review_ub04_dev.md").write_text(markdown, encoding="utf-8", newline="\n")
    for r in chosen:  # review sheets of the chosen setup, to look at (git-ignored)
        write_review_sheet(r["claim_id"], r["review"], REVIEW_EVAL_UB04_DIR / "review_sheets" / r["claim_id"],
                           form=UB04)
    print(markdown)
    print(f"Saved review_ub04_dev.md to {RESULTS_DIR}; review sheets in {REVIEW_EVAL_UB04_DIR / 'review_sheets'}")


def _value(data: dict, path: str):
    """The value at a flattened path of a claim dict (None if it is not there)."""
    return flatten(data).get(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Confidence and human review for the UB-04, on the dev set.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("estimate", help="cost of the second readings of the scanned dev claims (free)")
    run = commands.add_parser("run", help="second reading of each scanned dev claim (COSTS MONEY)")
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--limit", type=int, help="only the first N (a cheap first check)")
    run.add_argument("--claims", nargs="+", help="only these claims")
    commands.add_parser("report", help="grade every decision, write results/review_ub04_dev.md (free)")
    args = parser.parse_args()
    {"estimate": cmd_estimate, "run": cmd_run, "report": cmd_report}[args.command](args)


if __name__ == "__main__":
    main()
