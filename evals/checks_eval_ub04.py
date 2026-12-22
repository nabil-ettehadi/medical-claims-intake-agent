"""Measure the UB-04 rule checks (intake/checks_ub04.py) on the dev UB-04 claims. Free: no API calls.

    python -m evals.checks_eval_ub04   # prints the report, saves results/checks_ub04_dev.md

The same three questions as checks_eval.py (see there), using the 12
model-selection runs saved in outputs/model_selection_ub04/:

  1. CORRECT CLAIMS  On the 40 answer keys (every value right), do the checks
                     stay quiet, except for the errors printed on the claims?
  2. SAVED MISREADS  Of the wrong values in the 12 saved runs, how many does a
                     check flag? Among them, the values read from boxes outside
                     the field list (FL66, FL70, FL72, FL81CC) into a neighbor.
  3. ONE-CHARACTER TEST  Start from the chosen setup's correct readings, change
                     one character into a look-alike, and count how often a
                     check flags the changed box.

A flag only counts when it is NEW and points at the wrong box, as for the CMS-1500.
"""

import json
from collections import Counter
from datetime import datetime

from evals.evaluate import MISSING
from evals.model_selection import MODEL_NAMES, RESULTS_DIR
from evals.model_selection_ub04 import MODEL_SELECTION_UB04_DIR, load_run
from evals.checks_eval import LOOK_ALIKES, _rate, flag_keys, new_flags, plausible_swaps
from intake.checks import UNREADABLE, Flag, touches
from intake.checks_ub04 import CHECKS, _original_medicare, run_ub04_checks
from intake.claim_paths import flatten
from intake.config import MODEL, UB04_EFFORT, UB04_VIEW, dev_ub04_claim_ids, ground_truth_path
from intake.normalize import Problem, add_icd_decimal
from intake.normalize_ub04 import raw_sources, to_ub04_claim
from intake.raw_schema_ub04 import RawUb04Claim
from intake.schema_ub04 import Ub04Claim, load_ub04_answer_key

# =============================================================================
# 1. Helpers
# =============================================================================

def flags_of_record(record: dict) -> list[Flag]:
    """Run the checks on one claim saved by a model-selection run."""
    claim = Ub04Claim.model_validate(record["claim"])
    return run_ub04_checks(claim, [Problem(**p) for p in record["problems"]])


def item_path(path: str) -> str | None:
    """The list item a value belongs to: 'other_diagnoses[4].poa' -> 'other_diagnoses[4]'."""
    head, bracket, rest = path.partition("]")
    return head + bracket if bracket and "[" in head else None


def caught_by(value, flags: list[Flag]) -> set:
    """The rules whose flags point at a wrong value's box. A value of a list item that is not on the
    form (the reader added the item) is caught when a flag points at any box of that item: the
    re-read looks at the item, and a blank answer removes it."""
    boxes = [value.path]
    if value.expected == MISSING and item_path(value.path):
        boxes.append(item_path(value.path))
    return {f.rule for f in flags if any(touches(box, p) for box in boxes for p in f.paths)}


def unasked_values(claim_id: str) -> set:
    """What a claim prints in the boxes outside our field list that sit next to boxes we read:
    FL66 (the ICD version, "0"), FL70 (patient's reason for visit), FL72 (external cause) and
    FL81CC (a qualifier and a code, e.g. B3 and a taxonomy code)."""
    fields = json.loads(ground_truth_path(claim_id).read_text(encoding="utf-8"))["fields"]
    values = {fields.get("dx_version_qualifier")}
    values |= {add_icd_decimal(code) for code in fields.get("patient_reason_diagnoses") or []}
    values |= {add_icd_decimal(cause["code"]) for cause in fields.get("external_cause_codes") or []}
    if fields.get("code_code"):
        values |= {fields["code_code"]["qualifier"], fields["code_code"]["code"]}
    return values - {None, ""}


def run_dirs() -> list:
    return [d for d in sorted(MODEL_SELECTION_UB04_DIR.iterdir()) if (d / "settings.json").exists()]


# =============================================================================
# 2. Correct claims: false alarms and planted issues
# =============================================================================


def correct_claims_report(claim_ids: list[str]) -> list[str]:
    in_scope = set(Ub04Claim.model_fields)  # planted issues in boxes we don't extract can't be found
    found = total = 0
    false_alarms, rows = [], []
    for claim_id in claim_ids:
        flags = run_ub04_checks(load_ub04_answer_key(claim_id))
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
    key_flags = {c: flag_keys(run_ub04_checks(load_ub04_answer_key(c))) for c in claim_ids}
    unasked = {c: unasked_values(c) for c in claim_ids}
    by_model = {}  # model -> Counter of the numbers below
    by_rule = Counter()
    dirs = run_dirs()
    for run_dir in dirs:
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
                rules = caught_by(value, flags)
                n["wrong"] += 1
                n["wrong_caught"] += bool(rules)
                by_rule.update(rules)
                if isinstance(value.got, str) and value.got in unasked[claim_id]:
                    n["mixups"] += 1
                    n["mixups_caught"] += bool(rules)
    lines = [
        f"## 2. The wrong values in the {len(dirs)} saved model-selection runs",
        "",
        "A wrong value counts as caught when a new flag points at its box. A value of a list item the "
        "reader added (a row that is not on the form, its blank boxes and line number included) counts when "
        "a flag points at any box of that item. Most of these errors are Haiku's and Sonnet's: they test the "
        "checks, but they are not the errors the chosen setup would make. These runs are in-sample: some "
        "rules (the order of the codes, the operating physician, the boxes outside the field list) were "
        "written after studying these errors, so the rates here are higher than on new errors. The "
        "one-character test (section 3) measures the checks on changes they were not built from.",
        "",
        "| Model | Runs | Wrong values caught | Claim reads with an error, flagged "
        "| Correct claim reads flagged (false alarms) |",
        "|---|---|---|---|---|",
    ]
    total = Counter()
    for model, n in by_model.items():
        total.update(n)
        lines.append(f"| {MODEL_NAMES.get(model, model)} | {n['runs']} | {_rate(n['wrong_caught'], n['wrong'])} "
                     f"| {_rate(n['reads_wrong_flagged'], n['reads_wrong'])} "
                     f"| {_rate(n['reads_right_flagged'], n['reads_right'])} |")
    lines += [f"| **All** | {total['runs']} | {_rate(total['wrong_caught'], total['wrong'])} "
              f"| {_rate(total['reads_wrong_flagged'], total['reads_wrong'])} "
              f"| {_rate(total['reads_right_flagged'], total['reads_right'])} |",
              "",
              "### Values read from a box outside the field list",
              "",
              "The field list leaves out FL66 (the ICD version, \"0\" on every claim), FL70 (patient's "
              "reason for visit), FL72 (external cause) and FL81CC (a qualifier and a code). A reader sometimes "
              "puts what they print into a neighboring field we do read: FL70's code into the admitting "
              "diagnosis (FL69), the \"0\" into a POA indicator or as an extra diagnosis, FL81CC into an "
              "other physician (FL78-79). Counted here: wrong values equal to what those boxes print on the claim. "
              "The rules for them were written after seeing these mix-ups, so every one is caught by "
              "construction; a kind not seen here, such as FL72's code read as an extra diagnosis, is not "
              "flagged. FL70's code read as the admitting diagnosis is also the principal diagnosis on 11 of "
              "them: it may have come from FL67 instead.",
              "",
              "| Model | Values from a box outside the field list, caught |",
              "|---|---|"]
    for model, n in by_model.items():
        lines.append(f"| {MODEL_NAMES.get(model, model)} | {_rate(n['mixups_caught'], n['mixups'])} |")
    lines += [f"| **All** | {_rate(total['mixups_caught'], total['mixups'])} |",
              "", "Wrong values caught, by check (a value can be caught by more than one):", ""]
    titles = {rule: title for rule, (title, _) in CHECKS.items()} | {UNREADABLE: "Value could not be converted"}
    lines += [f"- {titles[rule]} (`{rule}`): {count}" for rule, count in by_rule.most_common()]
    return lines


# =============================================================================
# 4. The one-character test
# =============================================================================


def filled_rows(raw: dict) -> dict:
    """The raw reading without its blank list rows, as to_ub04_claim() drops them, so that item i of
    a raw list is item i of the final list."""
    clean = json.loads(json.dumps(raw))
    for part in clean.values():
        for name, value in part.items():
            if isinstance(value, list):
                part[name] = [item for item in value if any(str(v).strip() for v in item.values())]
    return clean


def printed_strings(value, path=()):
    """Every printed value of a raw claim with its location, e.g. (('lines', 'service_lines', 0, 'units'), '1').
    Every UB-04 box is typed (no checkboxes), so all of them are in."""
    if isinstance(value, dict):
        for key, child in value.items():
            yield from printed_strings(child, path + (key,))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from printed_strings(child, path + (i,))
    elif value:
        yield path, value


def raw_key(path: tuple) -> str:
    """('header', 'other_diagnoses', 0, 'code') -> 'header.other_diagnoses[0].code', the key flatten() gives."""
    text = ""
    for key in path:
        text += f"[{key}]" if isinstance(key, int) else (f".{key}" if text else key)
    return text


def final_boxes(claim_json: dict) -> dict:
    """Raw key -> the final boxes it feeds, by inverting raw_sources() over the claim's final values."""
    boxes = {}
    for path in flatten(claim_json):
        for key in raw_sources(path):
            boxes.setdefault(key, []).append(path)
    return boxes


NUMBER_FIELDS = {
    "units": "Units", "revenue_code": "Revenue codes", "service_date": "Service dates",
    "total_dollars": "Line charges and total", "total_cents": "Line charges and total",
    "non_covered_dollars": "Non-covered charges", "total_non_covered_dollars": "Non-covered charges",
    "non_covered_cents": "Non-covered charges", "total_non_covered_cents": "Non-covered charges",
    "amount_dollars": "Value code amounts", "amount_cents": "Value code amounts",
    "prior_payments_dollars": "Prior payments", "prior_payments_cents": "Prior payments",
    "principal_diagnosis_code": "Diagnosis codes", "admitting_diagnosis": "Diagnosis codes",
    "principal_diagnosis_poa": "POA indicators", "poa": "POA indicators",
    "principal_procedure_code": "Procedure codes", "principal_procedure_date": "Procedure dates",
    "statement_from": "Statement and admission dates", "statement_through": "Statement and admission dates",
    "admission_date": "Statement and admission dates", "patient_date_of_birth": "Birth date",
    "billing_provider_npi": "NPIs", "attending_npi": "NPIs", "operating_npi": "NPIs", "npi": "NPIs",
    "federal_tax_id": "Tax ID", "billing_provider_phone": "Phone",
    "patient_control_number": "Patient control and record numbers",
    "medical_record_number": "Patient control and record numbers",
    "health_plan_id": "Plan IDs and group numbers", "group_number": "Plan IDs and group numbers",
    "pps_code": "Codes (bill type, admission, status, value, relationship, ...)",
}
CODE_FIELDS = {"type_of_bill", "admission_hour", "admission_type", "admission_point_of_origin", "discharge_hour",
               "patient_discharge_status", "patient_sex", "relationship_code", "qualifier"}
NAME_FIELDS = {"patient_name", "attending_last", "attending_first", "operating_last", "operating_first",
               "last", "first"}
ADDRESS_FIELDS = {"billing_provider_street", "billing_provider_city_state_zip", "patient_street", "patient_city",
                  "patient_state", "patient_zip"}


def field_label(path: tuple, text: str, medicare_rows: set) -> str:
    """A readable group for a raw location: ('lines', 'service_lines', 0, 'units') -> 'Units'."""
    keys = [k for k in path if isinstance(k, str)]
    list_name, last = (keys[1] if len(keys) > 2 else None), keys[-1]
    if last == "hcpcs_rate":
        return "Rates (FL44)" if "." in text else "HCPCS codes and modifiers"
    if list_name == "other_diagnoses" and last == "code":
        return "Diagnosis codes"
    if list_name == "other_procedures":
        return "Procedure codes" if last == "code" else "Procedure dates"
    if list_name == "value_codes" and last == "code":
        return "Codes (bill type, admission, status, value, relationship, ...)"
    if list_name == "insureds" and last == "unique_id":
        return "Member ID (Original Medicare)" if path[2] in medicare_rows else "Member ID (other payers)"
    if (list_name == "insureds" and last == "name") or last in NAME_FIELDS:
        return "Patient, insured and physician names"
    if last in NUMBER_FIELDS:
        return NUMBER_FIELDS[last]
    if last in CODE_FIELDS:
        return "Codes (bill type, admission, status, value, relationship, ...)"
    if last in ADDRESS_FIELDS:
        return "Addresses"
    return "Payer, plan, group and provider names"


def _set(raw: dict, path: tuple, value: str) -> None:
    for key in path[:-1]:
        raw = raw[key]
    raw[path[-1]] = value


def chosen_run_name() -> str:
    """The chosen UB-04 setup's run folder, e.g. opus_image_low."""
    return f"{MODEL.split('-')[1]}_{UB04_VIEW}_{UB04_EFFORT}"


def one_character_test(claim_ids: list[str]) -> list[str]:
    run_dir = MODEL_SELECTION_UB04_DIR / chosen_run_name()
    _, records, scores = load_run(run_dir)
    base_claims = [c for c in claim_ids if c in scores and scores[c].perfect]
    noticed, changes = Counter(), Counter()
    for claim_id in base_claims:
        raw = filled_rows(records[claim_id]["raw"])
        original = records[claim_id]["claim"]
        boxes = final_boxes(original)
        before = flag_keys(flags_of_record(records[claim_id]))
        medicare_rows = {i for i, payer in enumerate(original["payers"]) if _original_medicare(payer["name"])}
        for path, text in list(printed_strings(raw)):
            targets = boxes.get(raw_key(path), [])
            for i in range(len(text)):
                for swap in plausible_swaps(text, i):
                    _set(raw, path, text[:i] + swap + text[i + 1:])
                    claim, problems = to_ub04_claim(RawUb04Claim.model_validate(raw))
                    if claim.model_dump(mode="json") != original:  # the change reached the final claim
                        label = field_label(path, text, medicare_rows)
                        changes[label] += 1
                        flags = new_flags(run_ub04_checks(claim, problems), before)
                        noticed[label] += any(touches(box, p) for f in flags for p in f.paths for box in targets)
            _set(raw, path, text)  # put the correct value back
    order = sorted(changes, key=lambda label: (-noticed[label] / changes[label], label))
    return [
        "## 3. One-character test (the main measurement)",
        "",
        f"Starting from the chosen setup's readings ({run_dir.name}: {len(base_claims)} claims, every value "
        "right), each printed character is changed, one at a time, into a look-alike "
        f"({LOOK_ALIKES}), and the checks run on the result. A swap keeps the kind of characters the "
        "word holds (digits in a date or ZIP, letters in a name; both in a code). A change counts as caught "
        "when a new flag points at the changed box.",
        "",
        f"Caught: **{_rate(sum(noticed.values()), sum(changes.values()))}** of all one-character changes. "
        "The share depends on which boxes have long text, so the table by field matters more:",
        "",
        "| Field | Changes | Flagged at the changed box |",
        "|---|---|---|",
        *[f"| {label} | {changes[label]:,} | {_rate(noticed[label], changes[label])} |" for label in order],
    ]


# =============================================================================
# 5. The report
# =============================================================================


def main() -> None:
    claim_ids = dev_ub04_claim_ids()
    lines = [
        "# Rule-based checks for the UB-04, on the dev set",
        "",
        f"{len(CHECKS)} checks (intake/checks_ub04.py), plus values the converter could not read, from "
        "Medicare's instructions for the form (Claims Processing Manual, chapter 25). A flag means \"look at "
        "this box again\": the form may be misread, or printed wrong. Dev UB-04 claims only; no API calls. "
        f"Generated by `python -m evals.checks_eval_ub04` on {datetime.now():%Y-%m-%d}.",
        "",
        *correct_claims_report(claim_ids),
        "",
        *saved_misreads_report(claim_ids),
        "",
        *one_character_test(claim_ids),
        "",
        "## What the checks cannot see",
        "",
        "A misread that still looks valid and agrees with every other box: a changed letter in a name or "
        "street, a changed digit in a birth date, an ID or a diagnosis code that "
        "keeps its shape. Verification and human review cover those.",
    ]
    markdown = "\n".join(lines) + "\n"
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "checks_ub04_dev.md").write_text(markdown, encoding="utf-8", newline="\n")
    print(markdown)
    print(f"Saved checks_ub04_dev.md to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
