"""Building block 6c: re-read the flagged boxes, blind, and let code decide.

    reread_claim(client, claim_id, first reading, flags)  ->  RereadResult
        1. RE-READ  the flagged boxes: one extra API call with close-ups of
                    just those boxes (crops.py), asked BLIND
        2. DECIDE   in code, flag by flag (decide_flag below)

The whole pipeline for one claim (read, check, re-read, verify, decide) is
process_claim() in pipeline.py.

Blind means the re-read is never told the first reading, the check that
fired, or why. If it were ("the total should equal the lines"), the LLM model
might "fix" a total that is really printed wrong, and a real problem on the
claim would disappear instead of reaching a person.

The decision, per flag:
    same value again               -> confirmed: what is printed, or a stubborn
                                      misread; the flag stays for a person
    new value, the check now passes -> changed: probably a misread, now fixed;
                                      both readings are kept (lower confidence)
    new value, the check still fails -> unstable: a person decides
    box could not be re-read        -> not re-read: a person decides

"The check now passes" is not enough on its own: a box read BLANK passes most
checks, because there is nothing to check. So a new value counts as changed
only if no check fires on its values that did not fire on the first reading
(a blank box often makes "required" fire), and only if the change holds on the
FINAL claim too: a flag is decided on the second reading, with every answer in
place, but the final claim takes only the changed values, so its checks are run
again, and a changed flag that fails there goes to a person as unstable.

One round only, never a loop: re-asking until the checks pass would keep
pushing until a value that really is printed wrong gets "fixed".
"""

import copy
import dataclasses
import hashlib
import json
import re
import time
import types
import typing
from dataclasses import dataclass, field

import pypdfium2 as pdfium
from anthropic import transform_schema
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from intake.checks import UNREADABLE, Flag, _problem_paths, run_checks, touches
from intake.config import DEFAULT_EFFORT, MODEL, SERVER_FALLBACK_MODELS, pdf_path
from intake.crops import Crop, crop_box, is_scanned
from intake.form_layout import BOX24_COLUMNS, BOXES, LAST_PAGE_BOXES, LINES_PER_PAGE, Region, box24_column
from intake.llm import cost_in_dollars, request_fingerprint
from intake.normalize import Problem, to_claim
from intake.pdf_views import _PDFIUM_LOCK, to_base64
from intake.raw_schema import (RawBillingProvider, RawCms1500Claim, RawFederalTaxId, RawPatientAddress,
                               RawPayer, RawReferringProvider, RawServiceFacility)
from intake.schema import Cms1500Claim

# =============================================================================
# 1. The prompt (blind: no first reading, no check, no reason)
# =============================================================================

SYSTEM_PROMPT = """\
You are a medical claims data-entry specialist. You are shown close-ups cut \
out of a US CMS-1500 (02/12) claim form, and you transcribe the values asked for.

Rules:
- Copy every value exactly as printed. Do not correct, reformat, complete or \
guess anything. A value that looks wrong must still be recorded exactly as printed.
- A blank box is an empty string "".
- A close-up may also show parts of neighbouring boxes. Read only the box named \
for each item: the printed box labels show which box is which.
- Each item in the output schema says which image and which box to read."""

USER_INSTRUCTION = "Transcribe the items described in the output schema."

# =============================================================================
# 2. What can be re-read: from a flagged box to a question
# =============================================================================


class Money(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dollars: str = Field(description='Dollars column (left of the dotted line), as printed. "" if blank.')
    cents: str = Field(description='Cents column (right of the dotted line), as printed. "" if blank.')


def _choices(model, name):
    """The checkbox options of a raw-schema field, e.g. Literal["M", "F", ""]."""
    return model.model_fields[name].annotation


AS_PRINTED = 'exactly as printed, keeping spaces ("" if blank)'
DATE = 'the date exactly as printed, keeping the spaces, e.g. "02 19 26" or "11 16 1963" ("" if blank)'
NAME = 'the name exactly as printed, "LAST, FIRST, MI" ("" if blank)'
NO_DECIMAL = "(no decimal point is printed; do not add one)"
ALL_DIAGNOSES = f"every diagnosis code, in slot order A., B., C., ..., skipping blank slots, each exactly as printed {NO_DECIMAL}"
ONE_DIAGNOSIS = 'the diagnosis code in slot {letter}., exactly as printed {no_decimal} ("" if blank)'
# Box 24: always all 6 rows of the form, so the question does not even reveal
# how many lines the first reading found. Empty rows come back blank.
COLUMN = ("box 24 has {n} service-line rows under the column header; give exactly {n} items, one per row "
          "from the top, each {each}. Each row has a narrow upper band (shaded on the form) and the main line "
          "under it: read the main line")
COLUMN_EACH = {"modifiers": "the modifiers in that row, left to right ([] if none)",
               "charges": 'the dollars and the cents of that row, as printed ("" and "" if blank)'}

# final path -> (box, where the answer goes in the raw claim, its type, what to copy)
HEADER_ITEMS = {
    "insurance_type": ("1", ("insurance_type",), _choices(RawCms1500Claim, "insurance_type"),
                       'the checked box ("" if none is checked)'),
    "payer": ("carrier", ("payer",), RawPayer, "the payer's name and address lines, each exactly as printed"),
    "insured.id": ("1a", ("insured", "id"), str, f"the insured's ID, {AS_PRINTED}"),
    "insured.name": ("4", ("insured", "name"), str, NAME),
    "insured.date_of_birth": ("11a", ("insured", "date_of_birth"), str, DATE),
    "insured.sex": ("11a", ("insured", "sex"), _choices(RawCms1500Claim.model_fields["insured"].annotation, "sex"),
                    'the checked SEX box ("" if none)'),
    "insured.policy_group_or_feca_number": ("11", ("insured", "policy_group_or_feca_number"), str,
                                            f"the number, {AS_PRINTED}"),
    "insured.insurance_plan_name": ("11c", ("insured", "insurance_plan_name"), str, f"the plan name, {AS_PRINTED}"),
    "patient.name": ("2", ("patient", "name"), str, NAME),
    "patient.date_of_birth": ("3", ("patient", "date_of_birth"), str, DATE),
    "patient.sex": ("3", ("patient", "sex"), _choices(RawCms1500Claim.model_fields["patient"].annotation, "sex"),
                    'the checked SEX box ("" if none)'),
    "patient.address": ("5", ("patient", "address"), RawPatientAddress,
                        "the street, CITY, STATE and ZIP CODE, each exactly as printed"),
    "patient.relationship_to_insured": ("6", ("patient", "relationship_to_insured"),
                                        _choices(RawCms1500Claim.model_fields["patient"].annotation,
                                                 "relationship_to_insured"),
                                        'the checked box ("" if none is checked)'),
    "patient.account_number": ("26", ("patient", "account_number"), str, f"the account number, {AS_PRINTED}"),
    "referring_provider": ("17", ("referring_provider",), RawReferringProvider,
                           "the qualifier, the name and the 17b NPI, each exactly as printed"),
    "federal_tax_id": ("25", ("federal_tax_id",), RawFederalTaxId, "the number as printed and the checked box"),
    "service_facility": ("32", ("service_facility",), RawServiceFacility,
                         "the facility name, address lines and 32a NPI, each exactly as printed"),
    "billing_provider": ("33", ("billing_provider",), RawBillingProvider,
                         "the phone, name, address lines and 33a NPI, each exactly as printed"),
    "total_charge": ("28", ("total_charge",), Money, "the total charge, dollars and cents as printed"),
    "amount_paid": ("29", ("amount_paid",), Money, "the amount paid, dollars and cents as printed"),
}
LETTERS = "ABCDEFGHIJKL"


@dataclass
class Item:
    """One question in the re-read: a box (or box 24 column) and what to copy from it."""

    target: tuple   # ("header", final path) | ("diagnosis", i) | ("diagnoses",) | ("column", field, page)
    box: str        # a key of BOXES, or "24:<field>" for a box 24 column
    page: int       # 0-based page index
    type: object    # the answer's type in the output schema
    what: str       # what to copy, in words
    rows: int = 0   # box 24 columns: how many service lines the first reading has on this page


def _target(path: str):
    """Which question re-reads a flagged path (None: there is no single box to zoom into)."""
    if path == "diagnosis_codes":
        return ("diagnoses",)
    if m := re.fullmatch(r"diagnosis_codes\[(\d+)\]", path):
        return ("diagnosis", int(m.group(1)))
    if m := re.match(r"service_lines\[(\d+)\]\.(\w+)", path):
        line, name = int(m.group(1)), m.group(2)
        return ("column", name, line // LINES_PER_PAGE) if name in BOX24_COLUMNS else None
    for prefix in HEADER_ITEMS:
        if path == prefix or path.startswith(prefix + "."):
            return ("header", prefix)
    return None  # e.g. "service_lines" (no lines at all)


def page_count(pdf: str) -> int:
    with _PDFIUM_LOCK:
        document = pdfium.PdfDocument(pdf)
        n = len(document)
        document.close()
    return n


def plan_items(flags: list[Flag], first_raw: dict, n_pages: int) -> list[Item]:
    """The questions that re-read every box a flag points at (each box asked once)."""
    targets = {}
    for flag in flags:
        for path in flag.paths:
            target = _target(path)
            if target:
                targets.setdefault(target, None)
    if ("diagnoses",) in targets:  # all of box 21 is asked: no need to ask single slots
        targets = {t: None for t in targets if t[0] != "diagnosis"}
    n_lines = len(first_raw["service_lines"])
    items = []
    for target in targets:
        kind = target[0]
        if kind == "header":
            box, _, kind_type, what = HEADER_ITEMS[target[1]]
            items.append(Item(target, box, n_pages - 1 if box in LAST_PAGE_BOXES else 0, kind_type, what))
        elif kind == "diagnoses":
            items.append(Item(target, "21", 0, list[str], ALL_DIAGNOSES))
        elif kind == "diagnosis":
            if target[1] >= len(LETTERS):
                continue  # box 21 has 12 slots: a 13th code cannot be on the form
            items.append(Item(target, "21", 0, str,
                              ONE_DIAGNOSIS.format(letter=LETTERS[target[1]], no_decimal=NO_DECIMAL)))
        else:
            _, name, page = target
            rows = min(LINES_PER_PAGE, n_lines - page * LINES_PER_PAGE)
            if rows <= 0 or page >= n_pages:
                continue  # the first reading has no line there: nothing to compare
            items.append(_column_item(name, page, rows))
    return items


def _column_item(name: str, page: int, rows: int) -> Item:
    answer = {"modifiers": list[list[str]], "charges": list[Money]}.get(name, list[str])
    each = COLUMN_EACH.get(name, f"the value, {AS_PRINTED}")
    return Item(("column", name, page), f"24:{name}", page, answer, COLUMN.format(n=LINES_PER_PAGE, each=each), rows)


def all_items(n_pages: int) -> list[Item]:
    """Questions for EVERY box of the claim: the second reading of a scanned claim (Step 7).

    Nothing here depends on a first reading: the same claim always gets the
    same questions, so the second reading is independent of the first.
    """
    items = []
    for path, (box, _, kind, what) in HEADER_ITEMS.items():
        items.append(Item(("header", path), box, n_pages - 1 if box in LAST_PAGE_BOXES else 0, kind, what))
    items.append(Item(("diagnoses",), "21", 0, list[str], ALL_DIAGNOSES))
    for page in range(n_pages):
        items += [_column_item(name, page, LINES_PER_PAGE) for name in BOX24_COLUMNS]
    return items


def prompt_fingerprint() -> str:
    """A short hash of everything the re-read can tell the LLM model: the prompts,
    the wording of every question, the box names, and the raw-schema field
    descriptions the answers reuse. Change one word and it changes."""
    words = {
        "prompts": [SYSTEM_PROMPT, USER_INSTRUCTION, ALL_DIAGNOSES, ONE_DIAGNOSIS, COLUMN, COLUMN_EACH, AS_PRINTED],
        "header": {path: [box, what, transform_schema(Money) if kind is Money else str(kind)]
                   for path, (box, _, kind, what) in HEADER_ITEMS.items()},
        "raw": transform_schema(RawCms1500Claim),
        "boxes": {key: region.name for key, region in BOXES.items()},
        "columns": {key: label for key, (label, _, _) in BOX24_COLUMNS.items()},
    }
    return hashlib.sha256(json.dumps(words, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


# =============================================================================
# 3. The request: close-ups plus a small output schema
# =============================================================================


def _region(box: str) -> Region:
    return box24_column(box.split(":", 1)[1]) if box.startswith("24:") else BOXES[box]


@dataclass
class RereadPlan:
    """Everything needed for the re-read call, built without calling the API."""

    claim_id: str
    items: list[Item]
    crops: list[tuple[str, int, Crop]]  # (box, page, close-up) in the order they are shown
    request: dict                        # the keyword arguments for messages.create()
    answer_model: type                   # the Pydantic model the answer must match

    @property
    def image_tokens(self) -> int:
        return sum(crop.tokens for _, _, crop in self.crops)


def plan_reread(claim_id: str, flags: list[Flag], first_raw: dict, *, model: str = MODEL,
                effort: str = DEFAULT_EFFORT) -> RereadPlan:
    """The re-read of the flagged boxes of one claim."""
    items = plan_items(flags, first_raw, page_count(str(pdf_path(claim_id))))
    return build_plan(claim_id, items, model=model, effort=effort)


def build_plan(claim_id: str, items: list[Item], *, model: str = MODEL, effort: str = DEFAULT_EFFORT,
               max_tokens: int = 8000) -> RereadPlan:
    """Close-ups of the boxes the items ask about, and one request that asks them all."""
    pdf = pdf_path(claim_id)
    scanned = is_scanned(pdf)
    crops, index = [], {}
    for item in items:
        key = (item.box, item.page)
        if key not in index:
            index[key] = len(crops) + 1
            crops.append((item.box, item.page, crop_box(pdf, item.page, _region(item.box), scanned)))

    content, fields = [], {}
    for n, (box, page, crop) in enumerate(crops, start=1):
        content.append({"type": "text", "text": f"Image {n}: {_region(box).name}, page {page + 1} of the claim."})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                    "data": to_base64(crop.png)}})
    content.append({"type": "text", "text": USER_INSTRUCTION})
    for k, item in enumerate(items, start=1):
        n = index[(item.box, item.page)]
        fields[f"item_{k}"] = (item.type, Field(description=f"Image {n}, {_region(item.box).name}: {item.what}."))
    answer_model = create_model("RereadAnswer", __config__=ConfigDict(extra="forbid"), **fields)

    fallback = {}
    if model in SERVER_FALLBACK_MODELS:  # same safety net as the extractor
        fallback = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    request = dict(
        model=model, max_tokens=max_tokens, system=SYSTEM_PROMPT,  # thinking + a short JSON
        messages=[{"role": "user", "content": content}],
        output_config={"effort": effort,
                       "format": {"type": "json_schema", "schema": transform_schema(answer_model)}},
        **fallback,
    )
    return RereadPlan(claim_id, items, crops, request, answer_model)


def every_question_flags(n_pages: int) -> list[list[Flag]]:
    """Made-up flags that make plan_reread ask every kind of question it can ask (two plans:
    one with every header box, every single box 21 slot and every box 24 column on every page;
    one with the whole of box 21, which replaces the single slots). For the setup fingerprint."""
    header = [Flag("every question", [path], "") for path in HEADER_ITEMS]
    slots = [Flag("every question", [f"diagnosis_codes[{i}]"], "") for i in range(len(LETTERS))]
    columns = [Flag("every question", [f"service_lines[{line}].{name}"], "")
               for line in range(n_pages * LINES_PER_PAGE) for name in BOX24_COLUMNS]
    return [header + slots + columns, [Flag("every question", ["diagnosis_codes"], "")]]


def _made_up_first_reading(claim_id: str) -> tuple[dict, int]:
    """(a first reading, the page count) for the setup fingerprint: service lines on every
    page, the last page one line short (so a column of fewer rows is asked too)."""
    n_pages = page_count(str(pdf_path(claim_id)))
    return {"service_lines": [{}] * (n_pages * LINES_PER_PAGE - 1)}, n_pages


def every_question_plans(claim_id: str, *, model: str = MODEL, effort: str = DEFAULT_EFFORT) -> list[RereadPlan]:
    """The re-reads of one claim that ask every kind of question, built by plan_reread, the
    function reread_claim sends. For the setup fingerprint."""
    first_raw, n_pages = _made_up_first_reading(claim_id)
    return [plan_reread(claim_id, flags, first_raw, model=model, effort=effort)
            for flags in every_question_flags(n_pages)]


def _every_field(annotation):
    """A value of this schema type with every field filled in (a list has one item), so that its
    paths are all the paths a flag can name."""
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):  # X | None: the X
        return _every_field(next(a for a in typing.get_args(annotation) if a is not type(None)))
    if typing.get_origin(annotation) is list:
        return [_every_field(typing.get_args(annotation)[0])]
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return {name: _every_field(info.annotation) for name, info in annotation.model_fields.items()}
    return "value"


def _paths(value, prefix: str = "") -> list[str]:
    """Every path in a claim's JSON: each value, each group of values, each list."""
    items = enumerate(value) if isinstance(value, list) else value.items()
    paths = []
    for key, item in items:
        path = f"{prefix}[{key}]" if isinstance(value, list) else f"{prefix}.{key}" if prefix else key
        paths.append(path)
        if isinstance(item, (dict, list)):
            paths += _paths(item, path)
    return paths


def question_routes(claim_id: str) -> list:
    """Where a flag on each value sends the re-read of this claim: [path, [[box, page, target], ...]]
    for every path of the final schema, with all 12 diagnosis slots and a service line in each row of
    the made-up first reading. The rules that turn a flag into questions, for the setup fingerprint."""
    first_raw, n_pages = _made_up_first_reading(claim_id)
    claim = _every_field(Cms1500Claim)
    claim["diagnosis_codes"] = claim["diagnosis_codes"] * len(LETTERS)
    claim["service_lines"] = claim["service_lines"] * len(first_raw["service_lines"])
    routes = []
    for path in _paths(claim):
        items = plan_items([Flag("route", [path], "")], first_raw, n_pages)
        routes.append([path, [[item.box, item.page, list(item.target)] for item in items]])
    return routes


def fingerprint_plans(plans: list[RereadPlan], routes: list | None = None) -> str:
    """The request fingerprint of re-read plans: their requests, where each close-up was cut,
    and (for flag re-reads) the routes from flagged values to questions."""
    close_ups = [[box, page, crop.dpi, [round(v, 4) for v in crop.rect]]
                 for plan in plans for box, page, crop in plan.crops]
    return request_fingerprint([plan.request for plan in plans], {"close_ups": close_ups, "routes": routes})


# =============================================================================
# 4. Putting the answers back, and deciding
# =============================================================================

MISSING = "<not re-read>"


def _tokens(path: str) -> list:
    """'service_lines[1].charges' -> ['service_lines', 1, 'charges']."""
    return [int(t) if t.isdigit() else t for t in re.findall(r"[^.\[\]]+", path)]


def get_at(data, path: str):
    for token in _tokens(path):
        try:
            data = data[token]
        except (KeyError, IndexError, TypeError):
            return MISSING
    return data


def set_at(data, path: str, value, source) -> None:
    """Set a value in a nested dict; if a parent is missing, copy it whole from `source`."""
    tokens = _tokens(path)
    for i, token in enumerate(tokens[:-1]):
        if isinstance(data, list):
            child = data[token] if token < len(data) else None
        else:
            child = data.get(token)
        if child is None:
            data[token] = copy.deepcopy(get_at(source, ".".join(map(str, tokens[:i + 1]))))
            return
        data = child
    data[tokens[-1]] = copy.deepcopy(value)


def put_answer(raw: dict, item: Item, answer) -> None:
    """Put the answer to a box question (outside box 24) where it belongs in a raw claim."""
    if item.target[0] == "diagnoses":
        raw["diagnosis_codes"] = list(answer)
        return
    location = HEADER_ITEMS[item.target[1]][1]
    if location in (("total_charge",), ("amount_paid",)):
        raw[f"{location[0]}_dollars"], raw[f"{location[0]}_cents"] = answer.dollars, answer.cents
    else:
        parent = raw
        for key in location[:-1]:
            parent = parent[key]
        parent[location[-1]] = answer.model_dump() if isinstance(answer, BaseModel) else answer


def apply_answers(first_raw: dict, items: list[Item], answers: BaseModel) -> tuple[dict, set]:
    """The raw claim with the re-read values put in, and the targets that could not be used."""
    raw, failed = copy.deepcopy(first_raw), set()
    for k, item in enumerate(items, start=1):
        answer = getattr(answers, f"item_{k}")
        kind = item.target[0]
        if kind in ("header", "diagnoses"):
            put_answer(raw, item, answer)
        elif kind == "diagnosis":
            codes = [c for c in raw["diagnosis_codes"] if c.strip()]
            if item.target[1] < len(codes):
                codes[item.target[1]] = answer
                raw["diagnosis_codes"] = codes
            else:
                failed.add(item.target)
        else:
            _, name, page = item.target
            if len(answer) != LINES_PER_PAGE:  # not one item per row: can't tell which row is which
                failed.add(item.target)
                continue
            for row, value in enumerate(answer[:item.rows]):  # the rows the first reading has
                line = raw["service_lines"][page * LINES_PER_PAGE + row]
                if name == "charges":
                    line["charge_dollars"], line["charge_cents"] = value.dollars, value.cents
                else:
                    line[name] = value
    return raw, failed


@dataclass
class FlagOutcome:
    flag: Flag
    status: str                 # confirmed / changed / unstable / not re-read
    first: dict                 # path -> value in the first reading
    second: dict                # path -> value after the re-read (MISSING if not re-read)


def still_wrong(flag: Flag, flags_now: list[Flag], first_flags: list[Flag], boxes=None) -> bool:
    """Do the checks on a new reading still find something wrong with this flag's values? The same
    check again on the same values, or a check that did not fire on the first reading now firing on
    them (a box re-read blank passes most checks, but often makes "required" fire). `boxes`: where a
    new flag counts, the flag's own paths unless given (the UB-04 counts its whole box)."""
    old = {(f.rule, tuple(f.paths)) for f in first_flags}
    boxes = flag.paths if boxes is None else boxes
    for f in flags_now:
        if f.rule in (flag.rule, UNREADABLE):
            if any(touches(a, b) for a in f.paths for b in flag.paths):
                return True
        elif (f.rule, tuple(f.paths)) not in old and any(touches(a, b) for a in f.paths for b in boxes):
            return True
    return False


def decide_flag(flag: Flag, first: dict, second: dict, second_flags: list[Flag], reread: set, *,
                first_flags: list[Flag]) -> FlagOutcome:
    """The decision rule for one flag (see the top of this file)."""
    before = {p: get_at(first, p) for p in flag.paths}
    if not all(p in reread for p in flag.paths):
        return FlagOutcome(flag, "not re-read", before, {p: MISSING for p in flag.paths})
    after = {p: get_at(second, p) for p in flag.paths}
    if MISSING in after.values():  # e.g. box 21 re-read with fewer codes: this one has no second reading
        return FlagOutcome(flag, "unstable", before, after)
    if flag.rule == UNREADABLE:
        # An unreadable value is stored as None, and so is a blank box: compare
        # what was READ ("read as '3 | '") instead of the stored values.
        again = [f for f in second_flags if f.rule == UNREADABLE and f.paths == flag.paths]
        if again:
            return FlagOutcome(flag, "confirmed" if again[0].message == flag.message else "unstable", before, after)
        # readable now (a value, or a clean blank): judged like any new value, below
    elif after == before:
        return FlagOutcome(flag, "confirmed", before, after)
    return FlagOutcome(flag, "unstable" if still_wrong(flag, second_flags, first_flags) else "changed", before, after)


# =============================================================================
# 5. The re-read call, and the whole pipeline for one claim
# =============================================================================


@dataclass
class RereadResult:
    claim_id: str
    outcomes: list[FlagOutcome] = field(default_factory=list)
    claim: Cms1500Claim | None = None   # first reading + the values the re-read changed
    flags: list[Flag] = field(default_factory=list)  # the checks on that final claim, for Step 7
    answers: dict | None = None          # what the re-read returned, as printed
    error: str | None = None
    served_model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    seconds: float = 0.0
    response: object = None


def reread_claim(client, claim_id: str, first_raw: dict, first_claim: Cms1500Claim, first_problems: list[Problem],
                 flags: list[Flag], *, model: str = MODEL, effort: str = DEFAULT_EFFORT) -> RereadResult:
    """Re-read the flagged boxes of one claim and decide every flag. Never raises for model-side failures."""
    result = RereadResult(claim_id, claim=first_claim, flags=flags)
    first = first_claim.model_dump(mode="json")
    plan = plan_reread(claim_id, flags, first_raw, model=model, effort=effort)

    def nothing_reread(error: str | None) -> RereadResult:
        result.error = error
        result.outcomes = [decide_flag(f, first, first, [], set(), first_flags=flags) for f in flags]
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
        return nothing_reread(f"the LLM model stopped with stop_reason={response.stop_reason!r}")
    try:
        answers = plan.answer_model.model_validate_json(
            "".join(block.text for block in response.content if block.type == "text"))
    except ValidationError as error:
        return nothing_reread(f"reply does not match the re-read schema: {error}")
    result.answers = answers.model_dump(mode="json")

    second_raw, failed = apply_answers(first_raw, plan.items, answers)
    second_claim, second_problems = to_claim(RawCms1500Claim.model_validate(second_raw))
    second = second_claim.model_dump(mode="json")
    second_flags = run_checks(second_claim, second_problems)
    reread = {p for f in flags for p in f.paths if _target(p) and _covered(_target(p), plan.items, failed)}
    outcomes = [decide_flag(f, first, second, second_flags, reread, first_flags=flags) for f in flags]
    while True:  # a change that fails on the final claim goes to a person, which may stop another one
        final, changed = copy.deepcopy(first), set()
        for outcome in outcomes:
            if outcome.status == "changed":
                for path in outcome.flag.paths:
                    set_at(final, path, get_at(second, path), second)
                    changed.add(path)
        claim = Cms1500Claim.model_validate(final)
        # a value the converter could not read, now re-read and accepted, is no longer a problem
        kept = [p for p in first_problems if not any(touches(pp, c) for pp in _problem_paths(p) for c in changed)]
        final_flags = run_checks(claim, kept)
        failing = {i for i, o in enumerate(outcomes)
                   if o.status == "changed" and still_wrong(o.flag, final_flags, flags)}
        if not failing:
            break
        outcomes = [dataclasses.replace(o, status="unstable") if i in failing else o for i, o in enumerate(outcomes)]
    result.outcomes, result.claim, result.flags = outcomes, claim, final_flags
    return result


def _covered(target: tuple, items: list[Item], failed: set) -> bool:
    """Was this target asked (or covered by asking all of box 21), and was the answer usable?"""
    asked = {item.target for item in items}
    if target[0] == "diagnosis" and ("diagnoses",) in asked:
        target = ("diagnoses",)
    return target in asked and target not in failed
