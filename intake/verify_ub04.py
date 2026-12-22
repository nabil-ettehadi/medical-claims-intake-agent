"""Building block 7a for the UB-04: independent evidence for every value.

The same design as verify.py for the CMS-1500 (read its docstring first): many
values cannot break any rule, so every value gets a second, independent
reading, and the two are compared.

    digital PDF   the text layer: code reads the typed text in each box, by
                  position (form_layout_ub04.py section 3): free
    scan or fax   no text layer: a second blind reading of EVERY box, from
                  close-ups, with the questions of the Step 6 re-read
                  (reread_ub04.py)

    verify(client, claim_id)        ->  Evidence (a whole second claim)
    disagreements(ours, evidence)   ->  the values where the two differ

The second reading of a scan never depends on a first reading: every claim is
asked about every box, and every service-line column is asked for all 22 rows
of every page, so the questions do not even tell how many lines a first
reading found.
"""

from typing import get_origin

from intake.checks_ub04 import _problem_paths
from intake.claim_paths import flatten
from intake.config import MODEL, UB04_EFFORT, pdf_path
from intake.crops import is_scanned
from intake.form_layout_ub04 import (DIAGNOSIS_SLOTS, HEADER_ZONES, INSURED_ROWS, LINE_CELLS, LINE_COLUMNS,
                                     LINES_PER_PAGE, PAYER_ROWS, PHYSICIAN_ROWS, PROCEDURE_SLOTS, TOTALS_ROW,
                                     VALUE_CODE_SLOTS, line_cell)
from intake.normalize_ub04 import to_ub04_claim
from intake.raw_schema_ub04 import RawUb04Claim, RawUb04Header, RawUb04Lines, api_schema
from intake.reread import Item, RereadPlan, page_count
from intake.reread_ub04 import (HEADER_ITEMS, LISTS, MONEY_COLUMNS, _blank, build_plan, column_item, header_item,
                                list_item, whole_list_item)
from intake.schema_ub04 import Ub04Claim
from intake.verify import SECOND_READING, TEXT_LAYER, Evidence, NoTypedText, _text, ask, typed_runs
from intake.verify import disagreements as _disagreements

# =============================================================================
# 1. The text layer of a digital PDF, read by position
# =============================================================================
# The claim data is typed in Courier and the form itself in Helvetica (as on
# the CMS-1500), so verify.typed_runs() finds the typed values and their
# positions, and the zones of form_layout_ub04.py say which box each is in.


def _slots(runs, slots: list[dict]) -> list[dict]:
    """The text of every slot (or row) of a list of boxes, blank ones included, in order."""
    return [{key: _text(runs, region) for key, region in slot.items()} for slot in slots]


def _filled(items: list[dict]) -> list[dict]:
    return [item for item in items if any(item.values())]


def read_text_layer(pdf) -> RawUb04Claim:
    """The claim as typed on a digital PDF, read by position: no LLM model involved. NoTypedText if nothing on
    it is typed in Courier."""
    runs = typed_runs(pdf)
    if not runs:
        raise NoTypedText()
    n_pages = page_count(str(pdf))
    first = [r for r in runs if r.page == 0]  # every page repeats the header boxes
    last = [r for r in runs if r.page == n_pages - 1]

    header = {field: _text(first, region) for field, region in HEADER_ZONES.items()}
    header["value_codes"] = _filled(_slots(first, VALUE_CODE_SLOTS))
    header["payers"] = _filled(_slots(first, PAYER_ROWS))
    header["insureds"] = _filled(_slots(first, INSURED_ROWS))

    diagnoses = _slots(first, DIAGNOSIS_SLOTS)  # slot 0 is the principal diagnosis
    header["principal_diagnosis_code"], header["principal_diagnosis_poa"] = diagnoses[0]["code"], diagnoses[0]["poa"]
    header["other_diagnoses"] = _filled(diagnoses[1:])

    procedures = _slots(first, PROCEDURE_SLOTS)  # slot 0 is the principal procedure
    header["principal_procedure_code"], header["principal_procedure_date"] = procedures[0]["code"], procedures[0]["date"]
    header["other_procedures"] = _filled(procedures[1:])

    attending, operating, *others = _slots(first, PHYSICIAN_ROWS)
    for prefix, row in (("attending", attending), ("operating", operating)):  # FL76 and FL77 have no qualifier
        for key in ("npi", "last", "first"):
            header[f"{prefix}_{key}"] = row[key]
    header["other_providers"] = _filled(others)

    lines = []
    for page in range(n_pages):
        on_page = [r for r in runs if r.page == page]
        for row in range(LINES_PER_PAGE):
            line = {field: _text(on_page, line_cell(field, row)) for field in LINE_CELLS}
            if any(line.values()):
                lines.append(line)
    totals = {f"total_{part}": _text(last, line_cell(f"total_{part}", TOTALS_ROW)) for part in ("dollars", "cents")}
    totals |= {f"total_non_covered_{part}": _text(last, line_cell(f"non_covered_{part}", TOTALS_ROW))
               for part in ("dollars", "cents")}
    return RawUb04Claim.model_validate({"header": header, "lines": {"service_lines": lines, **totals}})


# =============================================================================
# 2. The second reading of a scanned or faxed claim
# =============================================================================
# The questions of the Step 6 re-read, asked about every box: each header box,
# each list as a whole ("every filled slot, in order", as the first reading is
# asked), FL78 and FL79 one by one (two boxes), and every column of the
# service-line table, page by page, all 22 rows with their printed numbers.
#
# A few requests, not one: before the LLM model writes, the API compiles the
# answer schema into a grammar, and refuses one above a size limit ("The
# compiled grammar is too large", see raw_schema_ub04.py). Even the boxes
# outside the service-line table are too many for one request. So two requests
# ask about them, the top of the form (FL1 to FL41) and the bottom (FL50 to
# FL79), and one more per page asks about the table's columns; the last page's
# request also asks for the totals on line 23, which are in that page's
# close-up. Each close-up is sent once. The answer schemas are written flat
# (api_schema()), which keeps the grammar small.

TOP_BOXES = {"1", "3a", "3b", "4", "5", "6", "8", "9", "10-17", "39-41"}  # FL1 to FL41


def plan_items(n_pages: int) -> list[list[Item]]:
    """The questions of the second reading, one list per request."""
    header = [header_item(path, n_pages) for path, (_, part, _, _) in HEADER_ITEMS.items() if part == "header"]
    header += [whole_list_item(name) for name, box in LISTS.items() if box.box]
    header += [list_item("other_providers", k) for k in range(LISTS["other_providers"].slots)]
    parts = [[i for i in header if i.box in TOP_BOXES], [i for i in header if i.box not in TOP_BOXES]]
    for page in range(n_pages):
        part = [column_item(column, page, LINES_PER_PAGE) for column in LINE_COLUMNS]
        if page == n_pages - 1:
            part += [header_item(path, n_pages) for path, (_, where, _, _) in HEADER_ITEMS.items() if where == "lines"]
        parts.append(part)
    return parts


def plan_second_reading(claim_id: str, *, model: str = MODEL, effort: str = UB04_EFFORT) -> list[RereadPlan]:
    """The requests of the second reading: the top and the bottom of the form, then the table page by page."""
    plans = []
    for items in plan_items(page_count(str(pdf_path(claim_id)))):
        plan = build_plan(claim_id, items, model=model, effort=effort, max_tokens=16000)
        plan.request["output_config"]["format"]["schema"] = api_schema(plan.answer_model)
        plans.append(plan)
    return plans


def blank_raw() -> dict:
    """A raw claim with every box blank: the starting point for the second reading."""
    def blank(model) -> dict:
        return {name: [] if get_origin(info.annotation) is list else "" for name, info in model.model_fields.items()}
    return {"header": blank(RawUb04Header), "lines": blank(RawUb04Lines)}


def raw_from_answers(answered: list[tuple]) -> tuple[dict, set]:
    """A whole raw claim built from (question, answer) pairs, and the parts with no usable answer.

    The table is read column by column, 22 rows each, with the row numbers; a
    row with any value is a service line. A column whose row numbers are not 1
    to 22 in order cannot be lined up with the others, so the service lines
    have no second reading.
    """
    raw, columns, missing = blank_raw(), {}, set()
    for item, answer in answered:
        kind = item.target[0]
        if kind == "header":
            _, part, keys, _ = HEADER_ITEMS[item.target[1]]
            for key in keys:
                raw[part][key] = answer if len(keys) == 1 else getattr(answer, key)
        elif kind == "list":
            raw["header"][item.target[1]] = [a.model_dump() for a in answer]
        elif kind == "item":  # FL78 and FL79, one question each: a filled row is the next item
            if not _blank(answer):
                raw["header"][item.target[1]].append(answer.model_dump())
        else:
            _, column, page = item.target
            if [a.row.strip() for a in answer] != [str(r) for r in range(1, LINES_PER_PAGE + 1)]:
                missing.add("service_lines")
            else:
                columns[(page, column)] = answer
    if "service_lines" not in missing:
        for page in sorted({page for page, _ in columns}):
            for row in range(LINES_PER_PAGE):
                line = {}
                for column in LINE_COLUMNS:
                    value = columns[(page, column)][row]
                    if column in MONEY_COLUMNS:
                        line[f"{column}_dollars"], line[f"{column}_cents"] = value.dollars, value.cents
                    else:
                        line[column] = value.value
                if any(v.strip() for v in line.values()):
                    raw["lines"]["service_lines"].append(line)
    return raw, missing


def second_reading(client, claim_id: str, *, model: str = MODEL, effort: str = UB04_EFFORT) -> Evidence:
    """Read every box of a scanned claim again, blind. Never raises for model-side failures.

    If one request fails, the rest are not sent: the claim has no second reading.
    """
    evidence = Evidence(SECOND_READING)
    answered = ask(client, plan_second_reading(claim_id, model=model, effort=effort), evidence, model)
    if answered is None:
        return evidence
    raw, evidence.missing = raw_from_answers(answered)
    evidence.raw = raw
    evidence.claim, evidence.problems = to_ub04_claim(RawUb04Claim.model_validate(raw))
    return evidence


# =============================================================================
# 3. Evidence, and where it disagrees with our reading
# =============================================================================


def text_layer(claim_id: str) -> Evidence:
    try:
        raw = read_text_layer(pdf_path(claim_id))
    except NoTypedText as error:   # no independent reading: the claim goes to a person (review.py)
        return Evidence(TEXT_LAYER, error=str(error))
    claim, problems = to_ub04_claim(raw)
    return Evidence(TEXT_LAYER, claim, problems, raw=raw.model_dump())


def verify(client, claim_id: str, *, model: str = MODEL, effort: str = UB04_EFFORT) -> Evidence:
    """The independent reading of a claim: its text layer if it has one, else a second blind reading."""
    if is_scanned(pdf_path(claim_id)):
        return second_reading(client, claim_id, model=model, effort=effort)
    return text_layer(claim_id)


def values_of(claim: Ub04Claim) -> dict:
    """Every value of a UB-04 claim by path; the items of a list one by one (each fills its own box)."""
    return flatten(claim.model_dump(mode="json"))


def disagreements(ours: Ub04Claim, evidence: Evidence) -> dict[str, tuple]:
    """verify.disagreements for the UB-04: path -> (our value, the independent reading's value)."""
    return _disagreements(ours, evidence, values=values_of, problem_paths=_problem_paths)
