"""Building block 7a: independent evidence for every value.

The checks (Step 5) catch a value that breaks a rule, but many values cannot
break any rule: a name, a street, an ID, a checkbox. So every value gets a
second, independent reading, and the two are compared:

    digital PDF   the text layer: code reads the typed text in each box,
                  by position (free, no API call)
    scan or fax   no text layer: a second blind reading of EVERY box, from
                  close-ups (one API call, the Step 6 machinery)

    verify(client, claim_id, ...)  ->  Evidence (a whole second claim)
    disagreements(ours, evidence)  ->  the values where the two differ

A disagreement does not say which reading is right: it says a person should
look. The decision is made in review.py.
"""

import logging
import re
import time
from dataclasses import dataclass, field

from typing import get_origin

from pydantic import BaseModel, ValidationError
from pypdf import PdfReader

from intake.checks import _problem_paths, touches
from intake.claim_paths import align, flatten
from intake.config import DEFAULT_EFFORT, MODEL, pdf_path
from intake.crops import is_scanned
from intake.form_layout import (BILLING_NPI, BILLING_PHONE, BLOCKS, CHARGE_CENTS_X, CHECKBOXES, DIAGNOSIS_SLOTS,
                                FACILITY_NPI, LINES_PER_PAGE, MONEY_ZONES, VALUE_ZONES, Region, box24_cell)
from intake.llm import cost_in_dollars
from intake.normalize import Problem, to_claim
from intake.pdf_views import _PDFIUM_LOCK
from intake.raw_schema import RawCms1500Claim
from intake.reread import all_items, build_plan, page_count, put_answer
from intake.schema import Cms1500Claim

logging.getLogger("pypdf").setLevel(logging.ERROR)  # rotated margin labels (see pdf_views.py)

TEXT_LAYER, SECOND_READING = "text layer", "second reading"

# =============================================================================
# 1. The text layer of a digital PDF, read by position
# =============================================================================
# A digital PDF stores every character it shows, with its position and font.
# On the form, labels are printed in Helvetica and the claim data is typed in
# Courier, so the typed values can be told apart from the form itself.


class NoTypedText(ValueError):
    """A digital PDF with no text typed in Courier (made by other software, or a scan with a searchable text
    layer): its text layer cannot be read by position."""

    def __init__(self):
        super().__init__("the PDF's text layer holds no text typed in Courier, so it cannot be read by position")


@dataclass(frozen=True)
class Run:
    """One piece of typed text: where it starts, and what it says."""

    page: int
    x: float      # points from the left of the page
    base: float   # its baseline, points from the top
    text: str


def typed_runs(pdf) -> list[Run]:
    """Every piece of typed (Courier) text on every page, with its position."""
    runs = []
    with _PDFIUM_LOCK:  # one PDF at a time, like every other PDF reader here
        reader = PdfReader(str(pdf))
        for page_no, page in enumerate(reader.pages):
            height = float(page.mediabox.height)

            def visit(text, cm, tm, font, size, page_no=page_no, height=height):
                if text.strip() and font and "Courier" in str(font.get("/BaseFont", "")):
                    # text position = text matrix, then the page's transformation matrix
                    x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
                    y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
                    runs.append(Run(page_no, round(x, 1), round(height - y, 1), text.strip()))

            page.extract_text(visitor_text=visit)
    return runs


def _inside(run: Run, region: Region) -> bool:
    return region.x0 <= run.x < region.x1 and region.top <= run.base <= region.bottom


def _text(runs: list[Run], region: Region) -> str:
    """The typed text that starts in a zone ("" if none), left to right."""
    return " ".join(r.text for r in sorted(runs, key=lambda r: (r.base, r.x)) if _inside(r, region))


def _checked(runs: list[Run], box: str) -> str:
    """Which option of a checkbox group holds the typed X ("" if none)."""
    options, size = CHECKBOXES[box]
    for option, (x, top) in options.items():
        if any(r.text == "X" and x <= r.x <= x + size and top <= r.base <= top + size for r in runs):
            return option
    return ""


PAGE_LINE = re.compile(r"PAGE \d+ OF \d+")


def _block(runs: list[Run], region: Region) -> tuple[str, dict]:
    """An address block: (first line, {line1, line2, city_state_zip})."""
    lines = [r.text for r in sorted(runs, key=lambda r: r.base) if _inside(r, region)
             and not PAGE_LINE.fullmatch(r.text)]
    if not lines:
        return "", {"line1": "", "line2": "", "city_state_zip": ""}
    middle = lines[1:-1]
    return lines[0], {"line1": middle[0] if middle else "", "line2": " ".join(middle[1:]),
                      "city_state_zip": lines[-1] if len(lines) > 1 else ""}


def read_text_layer(pdf) -> RawCms1500Claim:
    """The claim as typed on a digital PDF, read by position: no LLM model involved. NoTypedText if nothing on
    it is typed in Courier."""
    runs = typed_runs(pdf)
    if not runs:
        raise NoTypedText()
    first = [r for r in runs if r.page == 0]
    last_page = max(r.page for r in runs)
    last = [r for r in runs if r.page == last_page]

    def value(*path):
        return _text(first, VALUE_ZONES[path])

    payer_name, payer_address = _block(first, BLOCKS["payer"])
    facility_name, facility_address = _block(first, BLOCKS["service_facility"])
    billing_name, billing_address = _block(first, BLOCKS["billing_provider"])

    lines = []
    for page in range(last_page + 1):
        on_page = [r for r in runs if r.page == page]
        for row in range(LINES_PER_PAGE):
            def cell(name, row=row, on_page=on_page):
                return [r for r in sorted(on_page, key=lambda r: r.x) if _inside(r, box24_cell(name, row))]

            charges = cell("charges")
            line = {
                "date_from": " ".join(r.text for r in cell("date_from")),
                "date_to": " ".join(r.text for r in cell("date_to")),
                "place_of_service": " ".join(r.text for r in cell("place_of_service")),
                "procedure_code": " ".join(r.text for r in cell("procedure_code")),
                "modifiers": [r.text for r in cell("modifiers")],
                "diagnosis_pointers": " ".join(r.text for r in cell("diagnosis_pointers")),
                "charge_dollars": " ".join(r.text for r in charges if r.x < CHARGE_CENTS_X),
                "charge_cents": " ".join(r.text for r in charges if r.x >= CHARGE_CENTS_X),
                "units": " ".join(r.text for r in cell("units")),
                "rendering_provider_npi": " ".join(r.text for r in cell("rendering_provider_npi")),
            }
            if any(line.values()):
                lines.append(line)

    money = {}
    for name, (dollars, cents) in MONEY_ZONES.items():
        money[f"{name}_dollars"], money[f"{name}_cents"] = _text(last, dollars), _text(last, cents)

    return RawCms1500Claim.model_validate({
        "payer": {"name": payer_name, "address": payer_address},
        "insurance_type": _checked(first, "1"),
        "insured": {"id": value("insured", "id"), "name": value("insured", "name"),
                    "date_of_birth": value("insured", "date_of_birth"), "sex": _checked(first, "11a"),
                    "policy_group_or_feca_number": value("insured", "policy_group_or_feca_number"),
                    "insurance_plan_name": value("insured", "insurance_plan_name")},
        "patient": {"name": value("patient", "name"), "date_of_birth": value("patient", "date_of_birth"),
                    "sex": _checked(first, "3"),
                    "address": {k: value("patient", "address", k) for k in ("street", "city", "state", "zip")},
                    "relationship_to_insured": _checked(first, "6"),
                    "account_number": value("patient", "account_number")},
        "diagnosis_codes": [code for code in (_text(first, slot) for slot in DIAGNOSIS_SLOTS) if code],
        "service_lines": lines,
        "referring_provider": {k: value("referring_provider", k) for k in ("qualifier", "name", "npi")},
        "federal_tax_id": {"number": value("federal_tax_id", "number"), "type": _checked(first, "25")},
        "service_facility": {"name": facility_name, "address": facility_address,
                             "npi": _text(first, FACILITY_NPI)},
        "billing_provider": {"phone": _text(first, BILLING_PHONE), "name": billing_name,
                             "address": billing_address, "npi": _text(first, BILLING_NPI)},
        **money,
    })


# =============================================================================
# 2. The second reading of a scanned or faxed claim
# =============================================================================
# A scan has no text layer, so the LLM model reads every box once more from
# close-ups (the Step 6 machinery, asked about every box). The questions never
# depend on the first reading: the second reading is blind.
#
# It takes a few requests, not one: an answer schema for the whole claim is too
# complex for the API's structured outputs ("compiled grammar is too large").
# So one request asks about every box outside box 24 (box 21 included), and one
# more per page asks about the box 24 columns. Each close-up is still sent once.


def blank_raw() -> dict:
    """A raw claim with every box blank: the starting point for the second reading."""
    def blank(model) -> dict:
        out = {}
        for name, info in model.model_fields.items():
            kind = info.annotation
            if isinstance(kind, type) and issubclass(kind, BaseModel):
                out[name] = blank(kind)
            else:
                out[name] = [] if get_origin(kind) is list else ""
        return out
    return blank(RawCms1500Claim)


def raw_from_answers(answered: list[tuple]) -> tuple[dict, set]:
    """A whole raw claim built from (question, answer) pairs, and the parts with no usable answer.

    Box 24 is read column by column, 6 rows each; a row with any value is a
    service line. A column that does not come back with 6 rows cannot be
    lined up with the others, so the service lines have no second reading.
    """
    raw, columns, missing = blank_raw(), {}, set()
    for item, answer in answered:
        if item.target[0] != "column":
            put_answer(raw, item, answer)
        elif len(answer) != LINES_PER_PAGE:
            missing.add("service_lines")
        else:
            columns[(item.page, item.target[1])] = answer
    pages = sorted({page for page, _ in columns})
    for page in pages:
        for row in range(LINES_PER_PAGE):
            line = {}
            for name in ("date_from", "date_to", "place_of_service", "procedure_code", "modifiers",
                         "diagnosis_pointers", "charges", "units", "rendering_provider_npi"):
                value = columns.get((page, name), [None] * LINES_PER_PAGE)[row]
                if name == "charges":
                    line["charge_dollars"], line["charge_cents"] = (value.dollars, value.cents) if value else ("", "")
                else:
                    line[name] = value if value is not None else ([] if name == "modifiers" else "")
            if any(line.values()):
                raw["service_lines"].append(line)
    return raw, missing


# =============================================================================
# 3. Evidence, and where it disagrees with our reading
# =============================================================================


@dataclass
class Evidence:
    kind: str                            # TEXT_LAYER or SECOND_READING
    claim: Cms1500Claim | None = None    # the independent reading, converted (None if it failed)
    problems: list[Problem] = field(default_factory=list)  # its values that could not be converted
    missing: set = field(default_factory=set)              # parts with no usable second reading
    raw: dict | None = None
    answers: list[dict] = field(default_factory=list)  # second reading: what each request returned
    error: str | None = None
    served_model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    seconds: float = 0.0
    responses: list = field(default_factory=list)


def plan_second_reading(claim_id: str, *, model: str = MODEL, effort: str = DEFAULT_EFFORT) -> list:
    """The requests of the second reading: the boxes outside box 24, then box 24 page by page."""
    items = all_items(page_count(str(pdf_path(claim_id))))
    parts = [[i for i in items if i.target[0] != "column"]]
    parts += [[i for i in items if i.target[0] == "column" and i.page == page]
              for page in sorted({i.page for i in items if i.target[0] == "column"})]
    return [build_plan(claim_id, part, model=model, effort=effort, max_tokens=16000) for part in parts]


def ask(client, plans: list, evidence: Evidence, model: str) -> list[tuple] | None:
    """Send the requests of a second reading one after another: the (question, answer) pairs, or None
    if one failed (evidence.error says why; the rest are not sent, and the claim has no second reading).
    Tokens, cost and time go into `evidence`. Shared with the UB-04 (verify_ub04.py)."""
    answered = []
    for plan in plans:
        start = time.perf_counter()
        response = client.beta.messages.create(**plan.request)
        evidence.seconds += time.perf_counter() - start
        evidence.responses.append(response)
        evidence.served_model = getattr(response, "model", None)
        evidence.input_tokens += response.usage.input_tokens
        evidence.output_tokens += response.usage.output_tokens
        evidence.cost += cost_in_dollars(response.usage, model)
        if response.stop_reason != "end_turn":
            evidence.error = f"the LLM model stopped with stop_reason={response.stop_reason!r}"
            return None
        try:
            answers = plan.answer_model.model_validate_json(
                "".join(block.text for block in response.content if block.type == "text"))
        except ValidationError as error:
            evidence.error = f"reply does not match the schema: {error}"
            return None
        evidence.answers.append(answers.model_dump(mode="json"))
        answered += [(item, getattr(answers, f"item_{k}")) for k, item in enumerate(plan.items, start=1)]
    return answered


def second_reading(client, claim_id: str, *, model: str = MODEL, effort: str = DEFAULT_EFFORT) -> Evidence:
    """Read every box of a scanned claim again, blind. Never raises for model-side failures.

    If one request fails, the rest are not sent: the claim has no second reading.
    """
    evidence = Evidence(SECOND_READING)
    answered = ask(client, plan_second_reading(claim_id, model=model, effort=effort), evidence, model)
    if answered is None:
        return evidence
    raw, evidence.missing = raw_from_answers(answered)
    evidence.raw = raw
    evidence.claim, evidence.problems = to_claim(RawCms1500Claim.model_validate(raw))
    return evidence


def text_layer(claim_id: str) -> Evidence:
    try:
        raw = read_text_layer(pdf_path(claim_id))
    except NoTypedText as error:   # no independent reading: the claim goes to a person (review.py)
        return Evidence(TEXT_LAYER, error=str(error))
    claim, problems = to_claim(raw)
    return Evidence(TEXT_LAYER, claim, problems, raw=raw.model_dump())


def verify(client, claim_id: str, *, model: str = MODEL, effort: str = DEFAULT_EFFORT) -> Evidence:
    """The independent reading of a claim: its text layer if it has one, else a second blind reading."""
    if is_scanned(pdf_path(claim_id)):
        return second_reading(client, claim_id, model=model, effort=effort)
    return text_layer(claim_id)


def values_of(claim: Cms1500Claim) -> dict:
    """Every value of a claim by path; diagnosis codes one by one (they are separate boxes)."""
    flat = flatten(claim.model_dump(mode="json"))
    codes = flat.pop("diagnosis_codes", None) or []
    flat.update({f"diagnosis_codes[{i}]": code for i, code in enumerate(codes)})
    return flat


NO_VALUE = "<none>"


def disagreements(ours: Cms1500Claim, evidence: Evidence, *, values=values_of,
                  problem_paths=_problem_paths) -> dict[str, tuple]:
    """path -> (our value, the independent reading's value), wherever the two differ.

    A value the independent reading could not convert, or a part it has no
    usable reading for, counts as a disagreement: a person should look.
    `values` and `problem_paths` are the form's own (verify_ub04.py passes the UB-04's).
    """
    a, b = align(values(ours), values(evidence.claim))
    unreadable = {path: f"read as {p.raw!r}" for p in evidence.problems for path in problem_paths(p)}
    out = {}
    for path in sorted(set(a) | set(b)):
        mine, theirs = a.get(path, NO_VALUE), b.get(path, NO_VALUE)
        read_as = next((text for u, text in unreadable.items() if touches(path, u)), None)
        if read_as:
            out[path] = (mine, read_as)
        elif any(touches(path, m) for m in evidence.missing):
            out[path] = (mine, "no usable second reading")
        elif mine != theirs:
            out[path] = (mine, theirs)
    return out
