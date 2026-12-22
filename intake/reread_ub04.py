"""The blind re-read for the UB-04: read the flagged boxes again, blind, and let code decide.

    reread_ub04_claim(client, claim_id, first reading, flags)  ->  RereadResult

The same design as reread.py for the CMS-1500 (read its docstring first): one
extra API call with close-ups of just the flagged boxes, asked BLIND (never
the first reading, the check that fired, or why), then a decision in code,
flag by flag: confirmed, changed, unstable or not re-read. Bounded to one round.

What is new for the UB-04:

  1. Its own box map (form_layout_ub04.py) and questions. A close-up of the
     service lines is the whole table of a page, and each answer comes with its
     printed row number, so code can check that no row was skipped.
  2. Questions that name the neighboring box. The first readings of model selection
     sometimes put a value of a box we don't extract into a box we do: the
     patient's reason for visit (FL70) into the admitting diagnosis (FL69), the
     ICD version "0" (FL66) into a POA indicator or as an extra diagnosis, the
     FL81CC taxonomy code into an other physician (FL78-79). The question for
     each of those boxes says which neighbor is another box.
  3. Removing a list item. When a flagged item of a list (a diagnosis slot, a
     value code, a payer row, ...) is read again and its box is blank on the
     form, the first reading added an item that is not there. If it is the last
     item of its list (or every item after it is blank too), the decision may
     remove it; a blank box in the middle of a list leaves the flag to a person,
     because then the first reading's items no longer line up with the boxes.
  4. Three safety rules, because a box read BLANK proves less than it seems:
     most checks have nothing to check on a blank box, so a re-read that
     wrongly comes back blank would pass them.
     - A new value counts as changed only if the second reading raises no NEW
       flag of any check on the same box (a blank box often makes "required"
       fire, a blank FL74 makes the operating physician check fire).
     - A change may only blank or remove values that a changed decision points
       at. A physician row or FL74 read blank as a whole, or a removed item, may
       not take away a value no check flagged (a correct last name, say).
     - A whole list read shorter than the first reading is unstable: only a
       flagged item found blank at the end of its list is removed, never an
       item in the middle (the items after it would move up a box).
     A change that breaks one of these rules is not applied; the flag goes to
     a person as unstable. And a change must hold on the FINAL claim too: a flag
     is decided on the second reading (every answer in place), but the final
     claim takes only the changed values, so its checks are run again, and a
     changed flag that fails there (or raises a new flag on its box) goes to a
     person as well.
"""

import copy
import dataclasses
import functools
import hashlib
import json
import re
import time
from dataclasses import dataclass, field

from anthropic import transform_schema
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from intake.checks import UNREADABLE, Flag, touches
from intake.checks_ub04 import _problem_paths, run_ub04_checks
from intake.config import MODEL, SERVER_FALLBACK_MODELS, UB04_EFFORT, pdf_path
from intake.crops import crop_box, is_scanned
from intake.form_layout_ub04 import BOXES, LINE_COLUMNS, LINES_PER_PAGE, region
from intake.llm import cost_in_dollars
from intake.normalize import Problem
from intake.normalize_ub04 import _filled, to_ub04_claim
from intake.pdf_views import to_base64
from intake.raw_schema_ub04 import (RawDiagnosis, RawInsured, RawOtherPhysician, RawPayer, RawProcedure,
                                    RawUb04Claim, RawUb04Header, RawUb04Lines, RawValueCode)
from intake.reread import (MISSING, FlagOutcome, Item, RereadPlan, _every_field, _paths, _tokens, page_count,
                           set_at, still_wrong)
from intake.schema_ub04 import Ub04Claim

# =============================================================================
# 1. The prompt (blind: no first reading, no check, no reason)
# =============================================================================

SYSTEM_PROMPT = """\
You are a medical claims data-entry specialist. You are shown close-ups cut \
out of a US UB-04 (CMS-1450) claim form, and you transcribe the values asked for.

Rules:
- Copy every value exactly as printed. Do not correct, reformat, complete or \
guess anything. A value that looks wrong must still be recorded exactly as printed.
- A blank box is an empty string "".
- A close-up may also show parts of neighbouring boxes. Read only the box named \
for each item: the printed box numbers and labels show which box is which.
- Each item in the output schema says which image and which box to read."""

USER_INSTRUCTION = "Transcribe the items described in the output schema."

# =============================================================================
# 2. What can be re-read: from a flagged box to a question
# =============================================================================

AS_PRINTED = 'exactly as printed, keeping spaces ("" if blank)'
DATE = 'the date exactly as printed, e.g. "021926" (MMDDYY) or "11161963" (MMDDYYYY) ("" if blank)'
NO_DECIMAL = "no decimal point is printed; do not add one"

# final path -> (box, part of the raw claim, its raw fields, what to copy). The answer is a
# string for one raw field, or an object of the raw fields (their raw-schema descriptions).
HEADER_ITEMS = {
    "billing_provider": ("1", "header", ["billing_provider_name", "billing_provider_street",
                                         "billing_provider_city_state_zip", "billing_provider_phone"],
                         "the four lines of box 1 (name, street, city state ZIP, phone), each exactly as printed"),
    "billing_provider.npi": ("56", "header", ["billing_provider_npi"],
                             f'the NPI printed next to the "56 NPI" label, {AS_PRINTED}. The rows under it are '
                             "box 57 (OTHER PRV ID), another box"),
    "patient_control_number": ("3a", "header", ["patient_control_number"], f"the number, {AS_PRINTED}"),
    "medical_record_number": ("3b", "header", ["medical_record_number"], f"the number, {AS_PRINTED}"),
    "type_of_bill": ("4", "header", ["type_of_bill"], f"the type of bill, {AS_PRINTED}"),
    "federal_tax_id": ("5", "header", ["federal_tax_id"], f"the federal tax number, {AS_PRINTED}"),
    "statement_period": ("6", "header", ["statement_from", "statement_through"],
                         "the FROM date and the THROUGH date, each exactly as printed"),
    "patient.name": ("8", "header", ["patient_name"],
                     'the patient name on line b, exactly as printed, "LAST, FIRST, MI" ("" if blank)'),
    "patient.address": ("9", "header", ["patient_street", "patient_city", "patient_state", "patient_zip"],
                        "the street (line a), city (b), state (c) and ZIP code (d), each exactly as printed"),
    "patient.date_of_birth": ("10-17", "header", ["patient_date_of_birth"], f"box 10 BIRTHDATE: {DATE}"),
    "patient.sex": ("10-17", "header", ["patient_sex"], f"box 11 SEX, {AS_PRINTED}"),
    "admission.date": ("10-17", "header", ["admission_date"], f"box 12 (ADMISSION DATE): {DATE}"),
    "admission.hour": ("10-17", "header", ["admission_hour"], f"box 13 HR (admission hour), {AS_PRINTED}"),
    "admission.type": ("10-17", "header", ["admission_type"], f"box 14 TYPE, {AS_PRINTED}"),
    "admission.point_of_origin": ("10-17", "header", ["admission_point_of_origin"], f"box 15 SRC, {AS_PRINTED}"),
    "discharge_hour": ("10-17", "header", ["discharge_hour"], f"box 16 DHR (discharge hour), {AS_PRINTED}"),
    "patient_discharge_status": ("10-17", "header", ["patient_discharge_status"], f"box 17 STAT, {AS_PRINTED}"),
    "principal_diagnosis": ("66-67", "header", ["principal_diagnosis_code", "principal_diagnosis_poa"],
                            f"the first slot of box 67 (labelled 67): its code ({NO_DECIMAL}) and the letter in "
                            "the small box at its right, each exactly as printed. Box 66 (DX), left of it, is "
                            "another box"),
    "admitting_diagnosis": ("69", "header", ["admitting_diagnosis"],
                            f"the code in box 69 ADMIT DX, exactly as printed ({NO_DECIMAL}; \"\" if blank). "
                            "Box 70 PATIENT REASON DX, right of it, is another box"),
    "pps_code": ("71", "header", ["pps_code"], f"the PPS code, {AS_PRINTED}"),
    "principal_procedure": ("74", "header", ["principal_procedure_code", "principal_procedure_date"],
                            "box 74 PRINCIPAL PROCEDURE (top left): its CODE and DATE, each exactly as printed; "
                            'both "" if blank. The a. to e. OTHER PROCEDURE boxes are other boxes'),
    "attending_provider": ("76", "header", ["attending_npi", "attending_last", "attending_first"],
                           'the row labelled 76 ATTENDING: NPI, LAST and FIRST, each exactly as printed; all "" '
                           "if blank. The rows under it (77 OPERATING, 78 and 79 OTHER) are other boxes"),
    "operating_provider": ("77", "header", ["operating_npi", "operating_last", "operating_first"],
                           'the row labelled 77 OPERATING: NPI, LAST and FIRST, each exactly as printed; all "" '
                           "if blank. The row above it (76 ATTENDING) and the rows under it (78 and 79 OTHER) "
                           "are other boxes"),
    "total_charges": ("lines", "lines", ["total_dollars", "total_cents"],
                      "box 47 TOTAL CHARGES on line 23 (the TOTALS row, under row 22): the dollars and the "
                      "cents, each as printed"),
    "total_non_covered_charges": ("lines", "lines", ["total_non_covered_dollars", "total_non_covered_cents"],
                                  "box 48 NON-COVERED CHARGES on line 23 (the TOTALS row, under row 22): the "
                                  "dollars and the cents, each as printed"),
}


@dataclass(frozen=True)
class ListBox:
    """A list of the final claim and the boxes of the form its items are read from."""

    item_type: type   # the raw item, which is also the answer to one item's question
    slots: int        # how many items the form has room for
    labels: str       # the printed label of each slot, in order
    one: str          # the question for slot {label}
    all: str          # the question for the whole list
    box: str = ""     # the box of every slot ("" when each slot has its own box)

    def box_of(self, k: int) -> str:
        return self.box or str(78 + k)  # FL78 and FL79: one box per row


LISTS = {
    "value_codes": ListBox(RawValueCode, 12, "39a 40a 41a 39b 40b 41b 39c 40c 41c 39d 40d 41d",
                           "value code box {label}: its CODE and its AMOUNT (dollars and cents), each exactly as "
                           'printed; all "" if the box is blank',
                           "every filled value code box, in reading order: row a from left to right (39a, 40a, "
                           "41a), then rows b, c and d; [] if none", box="39-41"),
    "payers": ListBox(RawPayer, 3, "A B C",
                      "payer row {label}: 50 PAYER NAME, 51 HEALTH PLAN ID and 54 PRIOR PAYMENTS (dollars and "
                      'cents), each exactly as printed; all "" if the row is blank',
                      "every filled payer row (A, B, C), in order; [] if none", box="50-55"),
    "insureds": ListBox(RawInsured, 3, "A B C",
                        "insured row {label}: 58 INSURED'S NAME, 59 P. REL, 60 INSURED'S UNIQUE ID, 61 GROUP NAME "
                        'and 62 INSURANCE GROUP NO., each exactly as printed; all "" if the row is blank',
                        "every filled insured row (A, B, C), in order; [] if none", box="58-62"),
    "other_diagnoses": ListBox(RawDiagnosis, 17, "A B C D E F G H I J K L M N O P Q",
                               "slot {label} of box 67 (the first row of slots is 67, then A to H; the second row "
                               "is I to Q): its code (" + NO_DECIMAL + ") and the letter in the small box at its "
                               'right, each exactly as printed; both "" if the slot is blank. Box 66 (DX), at the '
                               "far left, is not a diagnosis slot",
                               "every filled slot of box 67 after the first one (labelled 67): slots A to H on "
                               "the first row, I to Q on the second, in order, skipping blank slots; [] if none. "
                               "Box 66 (DX), at the far left, is not a diagnosis slot", box="66-67"),
    "other_procedures": ListBox(RawProcedure, 5, "a b c d e",
                                "box {label}. OTHER PROCEDURE: its CODE and DATE, each exactly as printed; both \"\" "
                                "if the box is blank",
                                "every filled a. to e. OTHER PROCEDURE box, in order, skipping blank boxes; [] if "
                                "none. Box 74 PRINCIPAL PROCEDURE is another box", box="74"),
    "other_providers": ListBox(RawOtherPhysician, 2, "78 79",
                               "the row labelled {label} OTHER (the physician rows 76 ATTENDING, 77 OPERATING, 78 "
                               "OTHER and 79 OTHER are stacked in that order, top to bottom): the qualifier in the "
                               'small box before the NPI, the NPI, LAST and FIRST, each exactly as printed; all "" if '
                               "the row is blank. Box 81CC, just left of rows 78 and 79, holds a qualifier and a "
                               "code, not a physician",
                               ""),  # no whole-list question: FL78 and FL79 are two boxes
}


class RowText(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row: str = Field(description="The row number printed at the left edge of the table.")
    value: str = Field(description="The value in that row and column, as printed.")


class RowMoney(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row: str = Field(description="The row number printed at the left edge of the table.")
    dollars: str = Field(description='Dollars (left of the dotted line), as printed. "" if blank.')
    cents: str = Field(description='Cents (right of the dotted line), as printed. "" if blank.')


MONEY_COLUMNS = {"total", "non_covered"}
COLUMN = ("column {column} of the service-line table: exactly {n} items, one for each of rows 1 to {n} in order "
          "(the row numbers are printed at the left edge of the table; line 23, with PAGE and TOTALS, is not "
          "one of them), each with its row number and {each}")
COLUMN_EACH = {
    "hcpcs_rate": 'everything printed in that row, as one string, e.g. "9928325" (a code with its modifiers run '
                  'together) or "2162.00" (a rate) ("" if blank)',
    "service_date": 'the date exactly as printed, e.g. "021926" ("" if blank)',
    "total": 'the dollars and the cents, as printed ("" and "" if blank)',
    "non_covered": 'the dollars and the cents, as printed ("" and "" if blank)',
}
# a final field of a service line -> the column it is printed in
COLUMN_OF = {"revenue_code": "revenue_code", "hcpcs": "hcpcs_rate", "modifiers": "hcpcs_rate", "rate": "hcpcs_rate",
             "hcpcs_rate": "hcpcs_rate", "service_date": "service_date", "units": "units",
             "total_charges": "total", "non_covered_charges": "non_covered"}


def _target(path: str):
    """Which question re-reads a flagged path (None: there is no single box to zoom into)."""
    if m := re.match(r"service_lines\[(\d+)\]\.(\w+)", path):
        line, name = int(m.group(1)), m.group(2)
        return ("column", COLUMN_OF[name], line // LINES_PER_PAGE) if name in COLUMN_OF else None
    for name, box in LISTS.items():
        if path == name:
            return ("list", name) if box.box else None
        if m := re.match(rf"{name}\[(\d+)\](\.|$)", path):
            k = int(m.group(1))
            return ("item", name, k) if k < box.slots else None  # past the last slot: not on the form
    prefixes = [p for p in HEADER_ITEMS if path == p or path.startswith(p + ".")]
    return ("header", max(prefixes, key=len)) if prefixes else None  # e.g. "service_lines" (no lines at all)


@functools.cache
def _answer_type(path: str):
    """A string for one raw field; else an object of the raw fields, with their raw-schema descriptions.
    Made once per box, so that two plans asking the same box ask it with the same type."""
    _, part, keys, _ = HEADER_ITEMS[path]
    schema = RawUb04Header if part == "header" else RawUb04Lines
    if len(keys) == 1:
        return str
    fields = {key: (str, Field(description=schema.model_fields[key].description)) for key in keys}
    return create_model(f"Box_{path.replace('.', '_')}", __config__=ConfigDict(extra="forbid"), **fields)


def header_item(path: str, n_pages: int) -> Item:
    box, part, _, what = HEADER_ITEMS[path]
    page = n_pages - 1 if part == "lines" else 0  # the totals are on the last page; the header is on every page
    return Item(("header", path), box, page, _answer_type(path), what)


def list_item(name: str, k: int) -> Item:
    box = LISTS[name]
    return Item(("item", name, k), box.box_of(k), 0, box.item_type, box.one.format(label=box.labels.split()[k]))


def whole_list_item(name: str) -> Item:
    box = LISTS[name]
    return Item(("list", name), box.box, 0, list[box.item_type], box.all)


def column_item(column: str, page: int, rows: int) -> Item:
    answer = list[RowMoney] if column in MONEY_COLUMNS else list[RowText]
    each = COLUMN_EACH.get(column, f"the value in that row, {AS_PRINTED}")
    what = COLUMN.format(column=LINE_COLUMNS[column], n=LINES_PER_PAGE, each=each)
    return Item(("column", column, page), "lines", page, answer, what, rows)


def plan_items(flags: list[Flag], first_raw: dict, n_pages: int) -> list[Item]:
    """The questions that re-read every box a flag points at (each box asked once).

    `first_raw` is the first reading without its blank list rows (filled_raw()), so that item k
    of a raw list is item k of the final claim."""
    targets = {}
    for flag in flags:
        for path in flag.paths:
            target = _target(path)
            if target:
                targets.setdefault(target, None)
    lists = {t[1] for t in targets if t[0] == "list"}  # a whole list asked: no need to ask its items
    n_lines = len(first_raw["lines"]["service_lines"])
    items = []
    for target in targets:
        kind = target[0]
        if kind == "header":
            items.append(header_item(target[1], n_pages))
        elif kind == "list":
            items.append(whole_list_item(target[1]))
        elif kind == "item":
            if target[1] not in lists:
                items.append(list_item(target[1], target[2]))
        else:
            _, column, page = target
            rows = min(LINES_PER_PAGE, n_lines - page * LINES_PER_PAGE)
            if rows <= 0 or page >= n_pages:
                continue  # the first reading has no line there: nothing to compare
            items.append(column_item(column, page, rows))
    return items


def filled_raw(raw: dict) -> dict:
    """A raw claim without its blank list rows, as to_ub04_claim() drops them: item k of a raw list is
    then item k of the final list, and the questions about item k ask about the k-th box."""
    model = RawUb04Claim.model_validate(raw)
    out = model.model_dump()
    for part_name in ("header", "lines"):
        part = getattr(model, part_name)
        for name, value in out[part_name].items():
            if isinstance(value, list):
                out[part_name][name] = [item.model_dump() for item in _filled(getattr(part, name))]
    return out


def prompt_fingerprint() -> str:
    """A short hash of everything the re-read can tell the LLM: the prompts, the wording of
    every question, the box names, and the raw-schema descriptions the answers reuse."""
    words = {
        "prompts": [SYSTEM_PROMPT, USER_INSTRUCTION, COLUMN, COLUMN_EACH, AS_PRINTED, DATE, NO_DECIMAL],
        "header": {path: [box, part, keys, what] for path, (box, part, keys, what) in HEADER_ITEMS.items()},
        "lists": {name: [box.one, box.all, box.labels, box.box] for name, box in LISTS.items()},
        "answers": [transform_schema(m) for m in (RawUb04Header, RawUb04Lines, RowText, RowMoney)],
        "boxes": {key: r.name for key, r in BOXES.items()} | {"lines": region("lines").name},
        "columns": LINE_COLUMNS,
    }
    return hashlib.sha256(json.dumps(words, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


# =============================================================================
# 3. The request: close-ups plus a small output schema
# =============================================================================


def plan_reread(claim_id: str, flags: list[Flag], first_raw: dict, *, model: str = MODEL,
                effort: str = UB04_EFFORT) -> RereadPlan:
    """The re-read of the flagged boxes of one claim (`first_raw`: as saved by model selection)."""
    items = plan_items(flags, filled_raw(first_raw), page_count(str(pdf_path(claim_id))))
    return build_plan(claim_id, items, model=model, effort=effort)


def build_plan(claim_id: str, items: list[Item], *, model: str = MODEL, effort: str = UB04_EFFORT,
               max_tokens: int = 8000) -> RereadPlan:
    """Close-ups of the boxes the items ask about, and one request that asks them all."""
    pdf = pdf_path(claim_id)
    scanned = is_scanned(pdf)
    crops, index = [], {}
    for item in items:
        key = (item.box, item.page)
        if key not in index:
            index[key] = len(crops) + 1
            crops.append((item.box, item.page, crop_box(pdf, item.page, region(item.box), scanned)))

    content, fields = [], {}
    for n, (box, page, crop) in enumerate(crops, start=1):
        content.append({"type": "text", "text": f"Image {n}: {region(box).name}, page {page + 1} of the claim."})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                    "data": to_base64(crop.png)}})
    content.append({"type": "text", "text": USER_INSTRUCTION})
    for k, item in enumerate(items, start=1):
        n = index[(item.box, item.page)]
        fields[f"item_{k}"] = (item.type, Field(description=f"Image {n}, {region(item.box).name}: {item.what}."))
    answer_model = create_model("RereadAnswer", __config__=ConfigDict(extra="forbid"), **fields)

    fallback = {}
    if model in SERVER_FALLBACK_MODELS:  # same safety net as the extractor
        fallback = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    request = dict(
        model=model, max_tokens=max_tokens, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
        output_config={"effort": effort,
                       "format": {"type": "json_schema", "schema": transform_schema(answer_model)}},
        **fallback,
    )
    return RereadPlan(claim_id, items, crops, request, answer_model)


def _made_up_first_reading(claim_id: str) -> tuple[dict, int]:
    """(a first reading, the page count) for the setup fingerprint: every list full, and service
    lines on every page, the last page one line short (so a column of fewer rows is asked too)."""
    n_pages = page_count(str(pdf_path(claim_id)))
    raw = {"header": {name: [{}] * box.slots for name, box in LISTS.items()},
           "lines": {"service_lines": [{}] * (n_pages * LINES_PER_PAGE - 1)}}
    return raw, n_pages


def every_question_flags(n_pages: int) -> list[Flag]:
    """Made-up flags that make the re-read ask every kind of question it can ask: every header box,
    every slot of every list, every whole list (which replaces its slots, so they are asked on their
    own as well, see every_question_plans), and every column on every page; then slots and whole
    lists together, so the rule that a whole list replaces its slots is in the fingerprint too."""
    header = [Flag("every question", [path], "") for path in HEADER_ITEMS]
    slots = [Flag("every question", [f"{name}[{k}]"], "") for name, box in LISTS.items() for k in range(box.slots)]
    columns = [Flag("every question", [f"service_lines[{line}].{name}"], "")
               for line in range(n_pages * LINES_PER_PAGE) for name in COLUMN_OF if name != "hcpcs_rate"]
    lists = [Flag("every question", [name], "") for name, box in LISTS.items() if box.box]
    return [header + slots + columns, lists, slots + lists]  # the last: a whole list replaces its slots


def every_question_plans(claim_id: str, *, model: str = MODEL, effort: str = UB04_EFFORT) -> list[RereadPlan]:
    """The re-reads of one claim that ask every kind of question, through plan_items and build_plan,
    the functions reread_ub04_claim uses. For the setup fingerprint."""
    first_raw, n_pages = _made_up_first_reading(claim_id)
    return [build_plan(claim_id, plan_items(flags, first_raw, n_pages), model=model, effort=effort)
            for flags in every_question_flags(n_pages)]


def question_routes(claim_id: str) -> list:
    """Where a flag on each value sends the re-read of this claim: [path, [[box, page, target], ...]]
    for every path of the final schema, every list full. For the setup fingerprint."""
    first_raw, n_pages = _made_up_first_reading(claim_id)
    claim = _every_field(Ub04Claim)
    for name, box in LISTS.items():
        claim[name] = claim[name] * box.slots
    claim["service_lines"] = claim["service_lines"] * len(first_raw["lines"]["service_lines"])
    routes = []
    for path in _paths(claim):
        items = plan_items([Flag("route", [path], "")], first_raw, n_pages)
        routes.append([path, [[item.box, item.page, list(item.target)] for item in items]])
    return routes


# =============================================================================
# 4. Putting the answers back, and deciding
# =============================================================================

REMOVED = "<removed>"  # a list item whose box the re-read found blank, taken out of the claim


def value_at(data, path: str) -> tuple[str, object]:
    """(where, value): the value at `path`, or, when a box on the way is None (a physician row or FL74
    left blank), that box and None. MISSING when the path is not there at all (no such list item).

    'principal_procedure.code' with principal_procedure None -> ('principal_procedure', None)
    """
    where = ""
    for token in _tokens(path):
        if data is None:
            return where, None
        where += f"[{token}]" if isinstance(token, int) else f".{token}" if where else token
        try:
            data = data[token]
        except (KeyError, IndexError, TypeError):
            return path, MISSING
    return path, data


def _blank(answer: BaseModel) -> bool:
    return not any(str(value).strip() for value in answer.model_dump().values())


def apply_answers(first_raw: dict, items: list[Item], answers: BaseModel) -> tuple[dict, set, set]:
    """(the raw claim with the re-read values put in, the targets that could not be used, the list
    items found blank on the form). `first_raw` comes from filled_raw()."""
    raw, failed, removed = copy.deepcopy(first_raw), set(), set()
    blank = {}  # list name -> the items whose box came back blank
    for k, item in enumerate(items, start=1):
        answer, kind = getattr(answers, f"item_{k}"), item.target[0]
        if kind == "header":
            _, part, keys, _ = HEADER_ITEMS[item.target[1]]
            for key in keys:
                raw[part][key] = answer if len(keys) == 1 else getattr(answer, key)
        elif kind == "list":
            raw["header"][item.target[1]] = [a.model_dump() for a in answer]
        elif kind == "item":
            _, name, index = item.target
            if index >= len(raw["header"][name]):
                failed.add(item.target)  # no such item in the first reading: nothing to compare
            elif _blank(answer):
                blank.setdefault(name, set()).add(index)
            else:
                raw["header"][name][index] = answer.model_dump()
        else:
            _, column, page = item.target
            if [a.row.strip() for a in answer] != [str(r) for r in range(1, LINES_PER_PAGE + 1)]:
                failed.add(item.target)  # a row skipped or repeated: can't tell which row is which
                continue
            for row, value in enumerate(answer[:item.rows]):  # the rows the first reading has
                line = raw["lines"]["service_lines"][page * LINES_PER_PAGE + row]
                if column in MONEY_COLUMNS:
                    line[f"{column}_dollars"], line[f"{column}_cents"] = value.dollars, value.cents
                else:
                    line[column] = value.value
    for name, indexes in blank.items():
        # Only the items at the end of the list may go: the ones before them keep their place.
        end = len(raw["header"][name])
        while end - 1 in indexes:
            end -= 1
        for index in indexes:
            if index >= end:
                removed.add((name, index))
                raw["header"][name][index] = {key: "" for key in raw["header"][name][index]}
            else:
                failed.add(("item", name, index))  # a blank box in the middle: a person decides
    return raw, failed, removed


def _item_of(path: str):
    """'other_diagnoses[4].code' -> ('other_diagnoses', 4); None outside the lists of LISTS."""
    m = re.match(r"(\w+)\[(\d+)\](\.|$)", path)
    return (m.group(1), int(m.group(2))) if m and m.group(1) in LISTS else None


def _box_of_path(path: str) -> str:
    """The box a value sits in, as one question re-reads it: a list item ('other_diagnoses[2]'), a
    header box ('attending_provider', 'patient.address'), or the value itself: a cell of the
    service-line table (the table is re-read column by column, so a line is not one box)."""
    item = _item_of(path)
    if item:
        return f"{item[0]}[{item[1]}]"
    target = _target(path)
    return target[1] if target and target[0] == "header" else path


def decide_flag(flag: Flag, first: dict, second: dict, second_flags: list[Flag], reread: set, removed: set,
                *, first_flags: list[Flag]) -> FlagOutcome:
    """The decision rule of reread.decide_flag, plus removal (a value of a list item found blank on
    the form is REMOVED in the second reading) and two of the safety rules at the top of this file:
    a whole list read shorter, and a new flag of any check on the same box, make the flag unstable."""
    before = {p: value_at(first, p)[1] for p in flag.paths}
    if not all(p in reread for p in flag.paths):
        return FlagOutcome(flag, "not re-read", before, {p: MISSING for p in flag.paths})
    after = {p: REMOVED if _item_of(p) in removed else value_at(second, p)[1] for p in flag.paths}
    if MISSING in after.values():  # e.g. a whole list re-read shorter: this item has no second reading
        return FlagOutcome(flag, "unstable", before, after)
    if any(p in LISTS and len(after[p] or []) < len(before[p] or []) for p in flag.paths):
        return FlagOutcome(flag, "unstable", before, after)  # a whole list read shorter
    if flag.rule == UNREADABLE:
        again = [f for f in second_flags if f.rule == UNREADABLE and f.paths == flag.paths]
        if again:
            return FlagOutcome(flag, "confirmed" if again[0].message == flag.message else "unstable", before, after)
    elif after == before:
        return FlagOutcome(flag, "confirmed", before, after)
    return FlagOutcome(flag, "unstable" if _still_wrong(flag, second_flags, first_flags) else "changed", before, after)


def _still_wrong(flag: Flag, flags_now: list[Flag], first_flags: list[Flag]) -> bool:
    """reread.still_wrong, where a new flag counts anywhere in the flag's boxes: a whole header box or
    list item is re-read as one, and read blank as one."""
    return still_wrong(flag, flags_now, first_flags, boxes={_box_of_path(p) for p in flag.paths})


def _filled_leaves(value, path: str) -> list[str]:
    """The paths of the filled values at or under `path` ('attending_provider' -> its NPI, last name, ...)."""
    if isinstance(value, dict):
        return [leaf for key, child in value.items() for leaf in _filled_leaves(child, f"{path}.{key}")]
    if isinstance(value, list):
        return [leaf for i, child in enumerate(value) for leaf in _filled_leaves(child, f"{path}[{i}]")]
    return [] if value in (None, "", MISSING) else [path]


def apply_changes(first: dict, second: dict, outcomes: list[FlagOutcome], removed: set) -> tuple[dict, set, set, set]:
    """(the final claim as a dict, the paths changed, the list items removed, the outcomes whose change
    may NOT be applied): the third safety rule at the top of this file. A change may not be applied
    when it would remove an item that is not at the end of its list, or blank or remove a value that
    no changed decision points at, or when another flag on the same box was not changed."""
    final, changed, gone = copy.deepcopy(first), set(), set()
    blanked = {}  # outcome index -> the boxes or items it blanks as a whole
    for i, outcome in enumerate(outcomes):
        if outcome.status != "changed":
            continue
        for path in outcome.flag.paths:
            item = _item_of(path)
            if item in removed:
                gone.add(item)
                blanked.setdefault(i, set()).add(f"{item[0]}[{item[1]}]")
            else:
                where, value = value_at(second, path)  # a box found blank as a whole becomes None
                set_at(final, where, value, second)
                changed.add(where)
                if where != path:
                    blanked.setdefault(i, set()).add(where)
    pointed = [p for o in outcomes if o.status == "changed" for p in o.flag.paths]
    others = [p for o in outcomes if o.status != "changed" for p in o.flag.paths]
    not_applied = set()
    for i, boxes in blanked.items():
        for box in boxes:
            item = _item_of(box)
            if item:  # only the items at the end of the list go, so no item moves up a box
                name, index = item
                end = len(first[name])
                while (name, end - 1) in gone:
                    end -= 1
                if index < end:
                    not_applied.add(i)
            if any(not any(touches(p, leaf) for p in pointed) for leaf in _filled_leaves(value_at(first, box)[1], box)):
                not_applied.add(i)  # a value no changed decision points at would go
            if any(touches(p, box) for p in others):
                not_applied.add(i)  # another flag on this box was not changed
    for name, index in sorted(gone, key=lambda item: -item[1]):  # from the end, so no item moves
        del final[name][index]
    return final, changed, gone, not_applied


# =============================================================================
# 5. The re-read call
# =============================================================================


@dataclass
class RereadResult:
    claim_id: str
    outcomes: list[FlagOutcome] = field(default_factory=list)
    claim: Ub04Claim | None = None   # first reading + the values the re-read changed (or removed)
    flags: list[Flag] = field(default_factory=list)  # the checks on that final claim
    questions: list = field(default_factory=list)  # question_json() of each question, in order
    answers: dict | None = None      # what the re-read returned, as printed
    error: str | None = None
    served_model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    seconds: float = 0.0
    response: object = None


def question_json(item: Item) -> dict:
    """One question, as saved with a re-read: the answers are matched to the questions by number."""
    return {"target": list(item.target), "box": item.box, "page": item.page, "rows": item.rows, "what": item.what}


def _covered(target: tuple, items: list[Item], failed: set) -> bool:
    """Was this target asked (or covered by asking its whole list), and was the answer usable?"""
    asked = {item.target for item in items}
    if target[0] == "item" and ("list", target[1]) in asked:
        target = ("list", target[1])
    return target in asked and target not in failed


def reread_ub04_claim(client, claim_id: str, first_raw: dict, first_claim: Ub04Claim, first_problems: list[Problem],
                      flags: list[Flag], *, model: str = MODEL, effort: str = UB04_EFFORT) -> RereadResult:
    """Re-read the flagged boxes of one claim and decide every flag. Never raises for model-side failures."""
    result = RereadResult(claim_id, claim=first_claim, flags=flags)
    first = first_claim.model_dump(mode="json")
    first_raw = filled_raw(first_raw)
    plan = build_plan(claim_id, plan_items(flags, first_raw, page_count(str(pdf_path(claim_id)))),
                      model=model, effort=effort)
    result.questions = [question_json(item) for item in plan.items]

    def nothing_reread(error: str | None) -> RereadResult:
        result.error = error
        result.outcomes = [decide_flag(f, first, first, [], set(), set(), first_flags=flags) for f in flags]
        return result

    if not plan.items:
        return nothing_reread(None)
    start = time.perf_counter()
    response = client.beta.messages.create(**plan.request)
    result.seconds = time.perf_counter() - start
    result.response, result.served_model = response, getattr(response, "model", None)
    result.input_tokens, result.output_tokens = response.usage.input_tokens, response.usage.output_tokens
    result.cost = cost_in_dollars(response.usage, model)
    if response.stop_reason != "end_turn":
        return nothing_reread(f"the LLM stopped with stop_reason={response.stop_reason!r}")
    try:
        answers = plan.answer_model.model_validate_json(
            "".join(block.text for block in response.content if block.type == "text"))
    except ValidationError as error:
        return nothing_reread(f"reply does not match the re-read schema: {error}")
    result.answers = answers.model_dump(mode="json")

    second_raw, failed, removed = apply_answers(first_raw, plan.items, answers)
    second_claim, second_problems = to_ub04_claim(RawUb04Claim.model_validate(second_raw))
    second = second_claim.model_dump(mode="json")
    second_flags = run_ub04_checks(second_claim, second_problems)
    reread = {p for f in flags for p in f.paths if _target(p) and _covered(_target(p), plan.items, failed)}
    outcomes = [decide_flag(f, first, second, second_flags, reread, removed, first_flags=flags) for f in flags]
    while True:  # a change not applied goes to a person, which may stop another change: until none is left
        final, changed, gone, not_applied = apply_changes(first, second, outcomes, removed)
        if not not_applied:
            claim = Ub04Claim.model_validate(final)
            # a value the converter could not read, now re-read and accepted (or removed), is no longer a problem
            touched = changed | {f"{name}[{index}]" for name, index in gone}
            kept = [p for p in first_problems if not any(touches(pp, c) for pp in _problem_paths(p) for c in touched)]
            final_flags = run_ub04_checks(claim, kept)
            not_applied = {i for i, o in enumerate(outcomes)
                           if o.status == "changed" and _still_wrong(o.flag, final_flags, flags)}
            if not not_applied:
                break
        outcomes = [dataclasses.replace(o, status="unstable") if i in not_applied else o
                    for i, o in enumerate(outcomes)]
    result.outcomes, result.claim, result.flags = outcomes, claim, final_flags
    return result
