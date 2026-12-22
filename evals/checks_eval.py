"""Measure the rule checks (intake/checks.py) on the dev claims. Free: no API calls.

    python -m evals.checks_eval        # prints the report, saves results/checks_dev.md

It answers three questions, using the model-selection runs saved in outputs/model_selection/:

  1. CORRECT CLAIMS  On the 50 answer keys (every value right), do the checks
                     stay quiet, except for the errors printed on the claims?
  2. SAVED MISREADS  Of the wrong values in the 18 saved runs, how many does a
                     check flag? Mostly Haiku's errors: the chosen setup made none.
  3. ONE-CHARACTER TEST  Start from the chosen setup's correct readings, change
                     one character into a look-alike (Z->2, O->0, ...), and count
                     how often a check flags the changed box. This is the kind of
                     error the chosen setup makes, so it is the main measurement.

A flag only counts when it is NEW and points at the wrong box: a check that
already fires on the correct claim (because of a printed error) gets no
credit, and neither does a flag elsewhere (the blind re-read reads only the flagged boxes).
"""

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from evals.model_selection import MODEL_NAMES, RESULTS_DIR, MODEL_SELECTION_DIR, load_run
from intake.checks import CHECKS, UNREADABLE, Flag, run_checks, touches
from intake.config import DEFAULT_EFFORT, DEFAULT_VIEW, MODEL, dev_cms1500_claim_ids, ground_truth_path
from intake.normalize import Problem, to_claim
from intake.raw_schema import RawCms1500Claim
from intake.schema import Cms1500Claim, load_answer_key

# =============================================================================
# 1. Helpers
# =============================================================================


def flag_keys(flags: list[Flag]) -> set:
    """What makes two flags the same finding: the rule and the boxes."""
    return {(f.rule, tuple(f.paths)) for f in flags}


def new_flags(flags: list[Flag], before: set) -> list[Flag]:
    return [f for f in flags if (f.rule, tuple(f.paths)) not in before]


def flags_of_record(record: dict) -> list[Flag]:
    """Run the checks on one claim saved by a model-selection run."""
    claim = Cms1500Claim.model_validate(record["claim"])
    return run_checks(claim, [Problem(**p) for p in record["problems"]])


def _rate(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "-"


# =============================================================================
# 2. Correct claims: false alarms and planted issues
# =============================================================================


def correct_claims_report(claim_ids: list[str]) -> list[str]:
    in_scope = set(Cms1500Claim.model_fields)  # planted issues in boxes we don't extract can't be found
    found = total = 0
    false_alarms, rows = [], []
    for claim_id in claim_ids:
        flags = run_checks(load_answer_key(claim_id))
        planted = json.loads(ground_truth_path(claim_id).read_text(encoding="utf-8"))["metadata"]["planted_issues"]
        for issue in planted:
            by = sorted({f.rule for f in flags if any(touches(issue["field_path"], p) for p in f.paths)})
            if issue["field_path"].split(".")[0].split("[")[0] not in in_scope:
                result = "not checked (a box the agent does not read)"
            else:
                total += 1
                found += bool(by)
                result = f"found by: {', '.join(by)}" if by else "MISSED"
            rows.append(f"| {claim_id} | {issue['type']} | `{issue['field_path']}` | {result} |")
        for flag in flags:
            if not any(touches(i["field_path"], p) for i in planted for p in flag.paths):
                false_alarms.append(f"- {claim_id}: {flag.rule}: {flag.message}")
    return [
        f"## 1. The {len(claim_ids)} answer keys (every value read correctly)",
        "",
        f"Planted issues found: **{found} of {total}** in the boxes we extract. "
        f"False alarms: **{len(false_alarms)}**.",
        "",
        "| Claim | Planted issue | Box | Result |",
        "|---|---|---|---|",
        *rows,
        "",
        *(false_alarms or ["No check fired on a claim without a planted issue."]),
    ]


# =============================================================================
# 3. Saved misreads from the model-selection runs
# =============================================================================


def saved_misreads_report(claim_ids: list[str]) -> list[str]:
    key_flags = {c: flag_keys(run_checks(load_answer_key(c))) for c in claim_ids}
    by_model = {}  # model -> Counter of the numbers below
    by_rule = Counter()
    run_dirs = [d for d in sorted(MODEL_SELECTION_DIR.iterdir()) if (d / "settings.json").exists()]
    for run_dir in run_dirs:
        settings, records, scores = load_run(run_dir)
        n = by_model.setdefault(settings["setup"]["model"], Counter())
        n["runs"] += 1
        for claim_id, score in scores.items():
            flags = new_flags(flags_of_record(records[claim_id]), key_flags[claim_id])
            if score.wrong:
                n["reads_wrong"] += 1
                n["reads_wrong_flagged"] += bool(flags)
            else:
                n["reads_right"] += 1
                n["reads_right_flagged"] += bool(flags)  # a false alarm
            for value in score.wrong:
                rules = {f.rule for f in flags if any(touches(value.path, p) for p in f.paths)}
                n["wrong"] += 1
                n["wrong_caught"] += bool(rules)
                by_rule.update(rules)
    lines = [
        f"## 2. The wrong values in the {len(run_dirs)} saved model-selection runs",
        "",
        "A wrong value counts as caught when a new flag points at its box. Most of these errors are "
        "Haiku's: they test the checks, but they are not the errors the chosen setup would make.",
        "",
        "| Model | Runs | Wrong values caught | Claim reads with an error, flagged | Correct claim reads flagged (false alarms) |",
        "|---|---|---|---|---|",
    ]
    for model, n in by_model.items():
        lines.append(f"| {MODEL_NAMES.get(model, model)} | {n['runs']} | {_rate(n['wrong_caught'], n['wrong'])} "
                     f"| {_rate(n['reads_wrong_flagged'], n['reads_wrong'])} "
                     f"| {_rate(n['reads_right_flagged'], n['reads_right'])} |")
    total = Counter()
    for n in by_model.values():
        total.update(n)
    lines += [f"| **All** | {total['runs']} | {_rate(total['wrong_caught'], total['wrong'])} "
              f"| {_rate(total['reads_wrong_flagged'], total['reads_wrong'])} "
              f"| {_rate(total['reads_right_flagged'], total['reads_right'])} |",
              "", "Wrong values caught, by check (a value can be caught by more than one):", ""]
    titles = {rule: title for rule, (title, _) in CHECKS.items()} | {UNREADABLE: "Value could not be converted"}
    lines += [f"- {titles[rule]} (`{rule}`): {count}" for rule, count in by_rule.most_common()]
    return lines


# =============================================================================
# 4. The one-character test
# =============================================================================

# Characters a scan, a fax or a reader can mistake for each other: the usual
# look-alikes, plus those seen in the model-selection runs (Z/S, P/F, G/C, 1/2).
LOOK_ALIKES = "0O 0D 0Q 08 06 1I 1L 17 12 2Z 27 38 3B 49 5S 56 6G 68 8B 9G CG EF FP MN OD OQ UV ZS"
SWAPS = {}
for a, b in LOOK_ALIKES.split():
    SWAPS.setdefault(a, []).append(b)
    SWAPS.setdefault(b, []).append(a)

CHECKBOXES = {"sex", "relationship_to_insured", "insurance_type", "type", "qualifier"}  # chosen, not spelled


def plausible_swaps(text: str, i: int) -> list[str]:
    """Look-alikes a reader could plausibly write for text[i]: it keeps the kind of
    characters the word holds. A date, an amount or a ZIP (digits only) gets digit swaps,
    a name gets letter swaps, and a code or ID that mixes both gets every look-alike
    (Z7984 read as 27984)."""
    start = text.rfind(" ", 0, i) + 1
    end = text.find(" ", i) % (len(text) + 1)  # -1 (no space after) becomes the end of the text
    word = text[start:end]
    has_letters = any(c.isalpha() for c in word)
    has_digits = any(c.isdigit() for c in word)
    return [s for s in SWAPS.get(text[i], [])
            if (has_letters and has_digits) or (s.isdigit() if has_digits else s.isalpha())]


def final_path(path: tuple) -> str:
    """The final-claim box a raw value feeds: ('service_lines', 0, 'charge_dollars') -> 'service_lines[0].charges'."""
    keys = list(path)
    if keys[-1] in ("charge_dollars", "charge_cents"):
        keys[-1] = "charges"
    elif keys[-1] in ("total_charge_dollars", "total_charge_cents"):
        keys[-1] = "total_charge"
    elif keys[-1] in ("amount_paid_dollars", "amount_paid_cents"):
        keys[-1] = "amount_paid"
    elif keys[-1] == "city_state_zip":
        keys.pop()  # city, state and ZIP are one printed line: the whole address
    elif keys[-1] == "street":
        keys[-1] = "line1"
    elif keys[-2:-1] == ["modifiers"]:
        keys.pop()  # the modifiers of a line are one value
    text = ""
    for key in keys:
        text += f"[{key}]" if isinstance(key, int) else (f".{key}" if text else key)
    return text


def printed_strings(value, path=()):
    """Every typed value of a raw claim with its location, e.g. (('service_lines', 0, 'units'), '1')."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key not in CHECKBOXES:
                yield from printed_strings(child, path + (key,))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from printed_strings(child, path + (i,))
    elif value:
        yield path, value


def field_label(path: tuple, medicare: bool) -> str:
    """A readable group for a raw location: ('service_lines', 0, 'charge_dollars') -> 'Charges and total'."""
    keys = [k for k in path if isinstance(k, str)]
    first, last = keys[0], keys[-1]
    labels = {
        "npi": "NPIs", "rendering_provider_npi": "NPIs",
        "charge_dollars": "Charges and total", "charge_cents": "Charges and total",
        "total_charge_dollars": "Charges and total", "total_charge_cents": "Charges and total",
        "amount_paid_dollars": "Amount paid", "amount_paid_cents": "Amount paid",
        "units": "Units", "procedure_code": "Procedure codes", "modifiers": "Modifiers",
        "place_of_service": "Place of service", "diagnosis_pointers": "Diagnosis pointers",
        "date_from": "Service dates", "date_to": "Service dates", "date_of_birth": "Birth dates",
        "policy_group_or_feca_number": "Group number", "account_number": "Patient account number",
        "phone": "Phone",
    }
    if first == "diagnosis_codes":
        return "Diagnosis codes"
    if keys[:2] == ["insured", "id"]:
        return "Member ID (Original Medicare)" if medicare else "Member ID (other payers)"
    if first == "federal_tax_id":
        return "Tax ID"
    if last in labels:
        return labels[last]
    if last == "name" and first in ("patient", "insured"):
        return "Patient and insured names"
    if "address" in keys:
        return "Addresses"
    return "Payer, plan and provider names"


def _set(raw: dict, path: tuple, value: str) -> None:
    for key in path[:-1]:
        raw = raw[key]
    raw[path[-1]] = value


def one_character_test(claim_ids: list[str]) -> tuple[list[str], int]:
    run_dir = MODEL_SELECTION_DIR / f"{MODEL.split('-')[1]}_{DEFAULT_VIEW}_{DEFAULT_EFFORT}"  # e.g. opus_pdf_low
    _, records, scores = load_run(run_dir)
    base_claims = [c for c in claim_ids if c in scores and scores[c].perfect]
    noticed, changes = Counter(), Counter()
    for claim_id in base_claims:
        raw = records[claim_id]["raw"]
        original = records[claim_id]["claim"]
        before = flag_keys(flags_of_record(records[claim_id]))
        medicare = original["insured"]["policy_group_or_feca_number"] == "NONE"
        for path, text in list(printed_strings(raw)):
            box = final_path(path)
            for i, char in enumerate(text):
                for swap in plausible_swaps(text, i):
                    _set(raw, path, text[:i] + swap + text[i + 1:])
                    claim, problems = to_claim(RawCms1500Claim.model_validate(raw))
                    if claim.model_dump(mode="json") != original:  # the change reached the final claim
                        label = field_label(path, medicare)
                        changes[label] += 1
                        flags = new_flags(run_checks(claim, problems), before)
                        noticed[label] += any(touches(box, p) for f in flags for p in f.paths)
            _set(raw, path, text)  # put the correct value back
    order = sorted(changes, key=lambda label: (-noticed[label] / changes[label], label))
    lines = [
        "## 3. One-character test (the main measurement)",
        "",
        f"Starting from the chosen setup's readings ({run_dir.name}: {len(base_claims)} claims, every value "
        "right), each printed character is changed, one at a time, into a look-alike "
        f"({LOOK_ALIKES}), and the checks run on the result. A swap keeps the kind of characters the "
        "word holds (digits in a date or ZIP, letters in a name; both in a code). Checkboxes are left out: they "
        "are chosen, not spelled. A change counts as caught when a new flag points at the changed box.",
        "",
        f"Caught: **{_rate(sum(noticed.values()), sum(changes.values()))}** of all one-character changes. "
        "The share depends on which boxes have long text, so the table by field matters more:",
        "",
        "| Field | Changes | Flagged at the changed box |",
        "|---|---|---|",
        *[f"| {label} | {changes[label]:,} | {_rate(noticed[label], changes[label])} |" for label in order],
    ]
    return lines, len(base_claims)


# =============================================================================
# 5. The report
# =============================================================================


def main() -> None:
    claim_ids = dev_cms1500_claim_ids()
    one_char, _ = one_character_test(claim_ids)
    lines = [
        "# Rule-based checks on the dev set",
        "",
        f"{len(CHECKS)} checks (intake/checks.py), plus values the converter could not read. A flag means "
        "\"look at this box again\": the form may be misread, or printed wrong. Dev CMS-1500 claims only; "
        "no API calls. Generated by `python -m evals.checks_eval` "
        f"on {datetime.now():%Y-%m-%d}.",
        "",
        *correct_claims_report(claim_ids),
        "",
        *saved_misreads_report(claim_ids),
        "",
        *one_char,
        "",
        "## What the checks cannot see",
        "",
        "A misread that still looks valid and agrees with every other box: a changed letter in a name or "
        "street, a changed digit in an account or group number. Verification and human review "
        "cover those.",
    ]
    markdown = "\n".join(lines) + "\n"
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "checks_dev.md").write_text(markdown, encoding="utf-8", newline="\n")
    print(markdown)
    print(f"Saved checks_dev.md to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
