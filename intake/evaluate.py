"""Building block 4: the scorer. Compares extracted claims with the answer keys.

No API calls and no files: plain functions that take an answer key and an
extraction and say, value by value, what is right and what is wrong. Step 3
uses them for one claim, Step 4 for a whole run, and Steps 5-7 will measure
every change with the same yardstick.

How one claim is scored:

    1. FLATTEN  both claims into "path -> value" pairs
                (service_lines[2].charges -> 223.0)
    2. ALIGN    a box that is blank as a whole on one side ("no referring
                provider") is compared field by field with the other side
    3. COMPARE  every path: right or wrong? Was something printed in that box?
                Did the extractor invent a value for a blank box?
    4. LABEL    every value with its field group (patient, service lines, ...)
                and field type (service_lines[].charges), for the breakdowns

Two traps this module handles:
  - Blank boxes are "free points": most extractors leave a blank box blank.
    So we report accuracy on PRINTED values (boxes with something on them)
    next to accuracy on ALL values, plus a count of INVENTED values.
  - Service lines are compared by position, so one skipped line shifts every
    later line. ClaimScore records both line counts so that shows as one cause.
"""

import re
from collections import Counter
from dataclasses import dataclass, field

MISSING = "<missing>"  # the path exists on the other side only (e.g. an extra service line)

# =============================================================================
# 1. Flattening: nested JSON -> {"path": value}   (moved here from Step 2)
# =============================================================================
# {"patient": {"name": {"last": "HUSSAIN"}}}  ->  {"patient.name.last": "HUSSAIN"}
# A list of objects gets an index:   service_lines[0].charges
# A list of plain values (modifiers, pointers, diagnosis codes) stays ONE value,
# because ["RT", "59"] vs ["59", "RT"] is a single right-or-wrong answer.


def flatten(value, path: str = "") -> dict:
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            result.update(flatten(child, f"{path}.{key}" if path else key))
        return result
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        result = {}
        for i, child in enumerate(value):
            result.update(flatten(child, f"{path}[{i}]"))
        return result
    return {path: value}  # a plain value, None, or a list of plain values


def _is_blank(value) -> bool:
    """A blank box: None, or an empty list (no modifiers, no diagnosis codes)."""
    return value is None or value == []


# =============================================================================
# 2. Aligning the two sides
# =============================================================================


def align(truth: dict, ours: dict) -> tuple[dict, dict]:
    """Make whole blank boxes comparable field by field.

    Example: the answer key has no referring provider, flattened as
    {"referring_provider": None}. If the extractor read one, its side has
    referring_provider.qualifier, .name and .npi instead. Without aligning,
    the two sides share no path and the result is a confusing mix of
    <missing> rows. After aligning, the answer key side has those three paths
    set to None, so the report shows 3 invented values: clear and countable.
    """

    def expand(side: dict, other: dict) -> dict:
        result = {}
        for path, value in side.items():
            inner = []
            if _is_blank(value) and path not in other:
                inner = [p for p in other if p.startswith((f"{path}.", f"{path}["))]
            if inner:
                result.update(dict.fromkeys(inner))  # one None per inner field, same position
            else:
                result[path] = value
        return result

    truth = expand(truth, ours)
    ours = expand(ours, truth)
    return truth, ours


# =============================================================================
# 3. Labels: field group and field type
# =============================================================================
# Every path starts with one of the claim's top-level fields. FIELD_GROUPS
# puts them into the groups the report breaks accuracy down by.

FIELD_GROUPS = {
    "payer": "payer", "insurance_type": "payer",
    "insured": "insured",
    "patient": "patient",
    "diagnosis_codes": "diagnoses",
    "service_lines": "service lines",
    "referring_provider": "providers", "federal_tax_id": "providers",
    "service_facility": "providers", "billing_provider": "providers",
    "total_charge": "totals", "amount_paid": "totals",
}
GROUP_ORDER = ["payer", "insured", "patient", "diagnoses", "service lines", "providers", "totals"]

# The same for the UB-04 (schema_ub04.py), in form order.
UB04_FIELD_GROUPS = {
    "billing_provider": "provider", "federal_tax_id": "provider",
    "patient": "patient", "patient_control_number": "patient", "medical_record_number": "patient",
    "type_of_bill": "stay", "statement_period": "stay", "admission": "stay", "discharge_hour": "stay",
    "patient_discharge_status": "stay",
    "value_codes": "value codes",
    "service_lines": "service lines",
    "total_charges": "totals", "total_non_covered_charges": "totals",
    "payers": "payers and insureds", "insureds": "payers and insureds",
    "principal_diagnosis": "diagnoses", "other_diagnoses": "diagnoses", "admitting_diagnosis": "diagnoses",
    "pps_code": "diagnoses",
    "principal_procedure": "procedures", "other_procedures": "procedures",
    "attending_provider": "physicians", "operating_provider": "physicians", "other_providers": "physicians",
}
UB04_GROUP_ORDER = ["provider", "patient", "stay", "value codes", "service lines", "totals", "payers and insureds",
                    "diagnoses", "procedures", "physicians"]


def field_group(path: str, groups: dict = FIELD_GROUPS) -> str:
    """'service_lines[2].charges' -> 'service lines'. groups: FIELD_GROUPS, or UB04_FIELD_GROUPS."""
    return groups[re.match(r"[a-z_]+", path).group()]


def field_type(path: str) -> str:
    """'service_lines[2].charges' -> 'service_lines[].charges' (the same field on every line)."""
    return re.sub(r"\[\d+\]", "[]", path)


# =============================================================================
# 4. What the LLM model actually read for a value (for error analysis)
# =============================================================================
# The raw claim (raw_schema.py) stores values as printed, sometimes under a
# different name: the final "payer.address.city" comes from the raw
# "payer.address.city_state_zip", and "charges" from two columns. Showing the
# raw text next to a wrong value tells us WHO made the mistake:
#   raw text already wrong  -> the LLM model misread the form
#   raw text right          -> our conversion code (normalize.py) got it wrong

NAME_PARTS = ("last", "first", "middle_initial", "suffix")


def printed_value(raw_flat: dict, path: str) -> str:
    """The raw text behind one final value, or "" if there is none (line_number)."""
    head, _, last = path.rpartition(".")
    prefix = f"{head}." if head else ""
    candidates = [
        [path],                                                  # same name in both
        [f"{prefix}city_state_zip"] if last in ("city", "state", "zip") else [],
        [f"{prefix}street"] if last == "line1" else [],          # patient address
        [head] if last in NAME_PARTS else [],                    # "LAST, FIRST, MI"
        [f"{prefix}charge_dollars", f"{prefix}charge_cents"] if last == "charges" else [],
        [f"{path}_dollars", f"{path}_cents"] if path in ("total_charge", "amount_paid") else [],
    ]
    for keys in candidates:
        if keys and all(k in raw_flat for k in keys):
            return " | ".join(str(raw_flat[k]) for k in keys)  # money shows as "171 | 00"
    return ""


# =============================================================================
# 5. Scoring one claim
# =============================================================================


@dataclass
class ValueResult:
    """One value of one claim: what the answer key says, what we extracted."""

    claim_id: str
    path: str
    expected: object    # the answer key; None = the box is blank on the form
    got: object         # the extraction; None = left blank; MISSING = no such path
    printed_as: str = ""  # what the LLM model read, before conversion

    @property
    def correct(self) -> bool:
        return self.expected == self.got

    @property
    def printed(self) -> bool:
        """Is something printed in this box? (The values that really test reading.)"""
        return self.expected not in (None, MISSING)

    @property
    def invented(self) -> bool:
        """A value written where the form is blank (or for a line that doesn't exist)."""
        return self.expected in (None, MISSING) and self.got not in (None, MISSING)

    @property
    def kind(self) -> str:
        """For error analysis: misread (wrong value), missed (left blank) or invented."""
        if self.correct:
            return "ok"
        if self.invented:
            return "invented"
        return "missed" if self.got in (None, MISSING) else "misread"


@dataclass
class ClaimScore:
    claim_id: str
    values: list[ValueResult]
    lines_expected: int  # service lines in the answer key
    lines_got: int       # service lines extracted

    @property
    def right(self) -> int:
        return sum(v.correct for v in self.values)

    @property
    def wrong(self) -> list[ValueResult]:
        return [v for v in self.values if not v.correct]

    @property
    def perfect(self) -> bool:
        return not self.wrong

    @property
    def lines_match(self) -> bool:
        return self.lines_expected == self.lines_got


def score_claim(claim_id: str, truth: dict, extracted: dict, raw: dict | None = None) -> ClaimScore:
    """Compare one extracted claim with its answer key.

    truth and extracted are Cms1500Claim objects turned into dicts
    (model_dump()); raw is the RawCms1500Claim dict, used only to show what
    was read. Paths come in answer-key order, then any extra extracted paths.
    """
    truth_flat, ours_flat = align(flatten(truth), flatten(extracted))
    raw_flat = flatten(raw) if raw else {}

    def value(flat: dict, path: str):
        v = flat.get(path, MISSING)
        return None if v == [] else v  # an empty list and None both mean "blank"

    paths = list(truth_flat) + [p for p in ours_flat if p not in truth_flat]
    values = [
        ValueResult(claim_id, p, value(truth_flat, p), value(ours_flat, p), printed_value(raw_flat, p))
        for p in paths
    ]
    return ClaimScore(claim_id, values, len(truth["service_lines"]), len(extracted["service_lines"]))


# =============================================================================
# 6. Adding up: tallies and breakdowns
# =============================================================================


@dataclass
class Tally:
    right: int = 0
    total: int = 0

    def add(self, ok: bool) -> None:
        self.total += 1
        self.right += ok

    @property
    def rate(self) -> float:
        return self.right / self.total if self.total else float("nan")

    def __str__(self) -> str:
        return f"{self.right:,}/{self.total:,} ({self.rate:.1%})" if self.total else "-"


@dataclass
class Breakdown:
    """One row of a report table."""

    printed: Tally = field(default_factory=Tally)     # boxes with something printed
    all_values: Tally = field(default_factory=Tally)  # including blank boxes
    invented: int = 0


def breakdown(values, key) -> dict[str, Breakdown]:
    """Group values by key(value) and tally each group.

    breakdown(values, lambda v: field_group(v.path)) -> {"patient": Breakdown, ...}
    """
    rows: dict[str, Breakdown] = {}
    for v in values:
        row = rows.setdefault(key(v), Breakdown())
        row.all_values.add(v.correct)
        if v.printed:
            row.printed.add(v.correct)
        row.invented += v.invented
    return rows


def blank_reader_baseline(truths: list[dict]) -> Tally:
    """What an extractor that leaves EVERY box blank would score on all values.

    It gets every blank box "right" without reading anything. This number is
    the floor that "all values" accuracy must be judged against, and the
    reason the headline uses printed values.
    """
    tally = Tally()
    for truth in truths:
        for v in flatten(truth).values():
            tally.add(_is_blank(v))
    return tally


# =============================================================================
# 7. Comparing two runs, value by value (a "paired" comparison)
# =============================================================================


def compare_runs(a: dict[str, ClaimScore], b: dict[str, ClaimScore]):
    """Compare two runs on the claims both scored.

    Returns (counts, differences):
      counts       Counter of (right in A?, right in B?) over every value
      differences  the values right in one run and wrong in the other, as
                   (A's ValueResult, B's ValueResult)

    Paired = the same value in both runs. Far more sensitive than comparing
    two percentages, because the values both runs get right (or both get
    wrong) cancel out; only the differences remain.
    """
    counts, differences = Counter(), []
    for claim_id in sorted(a.keys() & b.keys()):
        in_b = {v.path: v for v in b[claim_id].values}
        for va in a[claim_id].values:
            vb = in_b.get(va.path)
            b_ok = vb.correct if vb else False
            counts[(va.correct, b_ok)] += 1
            if va.correct != b_ok:
                differences.append((va, vb))
    return counts, differences
