"""Building block 5: rule-based checks on an extracted claim.

    run_checks(claim, problems)  ->  list of Flags  (an empty list = nothing suspicious)

On a real claim there is no answer key, so these rules are the automatic
warning that something is off. They are plain Python: free, instant, and the
same claim always gives the same flags.

A flag never says WHO is wrong. Either the LLM model misread the form, or the
claim itself is printed that way. So a check only reports; it never changes a
value. Step 6 re-reads the flagged boxes to tell the two cases apart.

Three kinds of checks:
  1. FORMAT    one value alone has an impossible shape   (NPI with a bad check digit)
  2. REQUIRED  a box that must be filled is blank        (no member ID)
  3. AGREE     two boxes contradict each other           (line charges vs total)

Out of scope here: whether a code exists, or whether the billing makes sense
(duplicate lines, age limits, ...). That is the Claim Scrubber's job (Project 2).
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass

from intake.normalize import Problem
from intake.schema import Cms1500Claim
from intake.zip_prefixes import states_for_zip

# =============================================================================
# 1. What a check reports
# =============================================================================


@dataclass
class Flag:
    """One suspicious finding. `paths` are the boxes to look at again."""

    rule: str         # which check fired, e.g. "npi"
    paths: list[str]  # boxes involved, e.g. ["billing_provider.npi"]
    message: str      # what is wrong, in plain words


# Each check yields (paths, message) pairs; run_checks() adds the rule name.
Findings = Iterator[tuple[list[str], str]]


def touches(a: str, b: str) -> bool:
    """Is it the same box, or one inside the other? ("patient.name" touches "patient.name.last")"""
    return a == b or a.startswith((f"{b}.", f"{b}[")) or b.startswith((f"{a}.", f"{a}["))


# =============================================================================
# 2. FORMAT: one value alone
# =============================================================================
# A blank value is never a format error; blanks are handled by check_required.

STATES = set(
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY "
    "NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC PR VI GU AS MP FM MH PW AA AE AP".split()
)

# Medicare member ID (MBI): 11 characters, each position a digit or a letter by
# a fixed pattern. CMS leaves out S, L, O, I, B and Z because they look like digits.
_L = "AC-HJKMNP-RT-Y"
MBI = re.compile(rf"[1-9][{_L}][0-9{_L}][0-9][{_L}][0-9{_L}][0-9][{_L}]{{2}}[0-9]{{2}}")

# ICD-10-CM: a letter, a digit, a digit or A/B, then up to 4 characters after the point.
ICD10_CM = re.compile(r"[A-Z][0-9][0-9AB](\.[0-9A-Z]{1,4})?")


def _original_medicare(claim: Cms1500Claim) -> bool:
    """Original Medicare is the primary payer: box 1 MEDICARE and box 11 NONE."""
    return claim.insurance_type == "MEDICARE" and claim.insured.policy_group_or_feca_number == "NONE"


def check_diagnosis_format(claim: Cms1500Claim) -> Findings:
    """Box 21: every code has the ICD-10-CM shape (ICD10_CM)."""
    for i, code in enumerate(claim.diagnosis_codes):
        if not ICD10_CM.fullmatch(code):
            yield [f"diagnosis_codes[{i}]"], f"{code} does not look like an ICD-10 code"


def valid_npi(npi: str) -> bool:
    """10 digits starting with 1 or 2, where the last digit is a checksum.

    Luhn formula: put 80840 in front, double every second digit from the right
    (minus 9 if above 9) and add everything up; the sum must end in 0. Any
    single wrong digit breaks it.
    """
    if not re.fullmatch(r"[12][0-9]{9}", npi):
        return False
    total = 0
    for position, digit in enumerate(reversed("80840" + npi)):
        n = int(digit) * (2 if position % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def check_npi(claim: Cms1500Claim) -> Findings:
    npis = {"billing_provider.npi": claim.billing_provider.npi}
    if claim.referring_provider:
        npis["referring_provider.npi"] = claim.referring_provider.npi
    if claim.service_facility:
        npis["service_facility.npi"] = claim.service_facility.npi
    for i, line in enumerate(claim.service_lines):
        npis[f"service_lines[{i}].rendering_provider_npi"] = line.rendering_provider_npi
    for path, npi in npis.items():
        if npi and not valid_npi(npi):
            yield [path], f"{npi} is not a valid NPI (10 digits with a correct check digit)"


def check_service_codes(claim: Cms1500Claim) -> Findings:
    for i, line in enumerate(claim.service_lines):
        path = f"service_lines[{i}]"
        # CPT: 5 digits, or 4 digits and a letter. HCPCS: a letter and 4 digits.
        if line.procedure_code and not re.fullmatch(r"[0-9]{4}[0-9A-Z]|[A-Z][0-9]{4}", line.procedure_code):
            yield [f"{path}.procedure_code"], f"{line.procedure_code} does not look like a CPT or HCPCS code"
        if any(not re.fullmatch(r"[0-9A-Z]{2}", m) for m in line.modifiers):
            yield [f"{path}.modifiers"], f"modifiers {line.modifiers} are not all 2 characters"
        if line.place_of_service and not re.fullmatch(r"[0-9]{2}", line.place_of_service):
            yield [f"{path}.place_of_service"], f"place of service {line.place_of_service} is not 2 digits"


def _addresses(claim: Cms1500Claim) -> dict:
    addresses = {
        "payer.address": claim.payer.address,
        "patient.address": claim.patient.address,
        "billing_provider.address": claim.billing_provider.address,
    }
    if claim.service_facility:
        addresses["service_facility.address"] = claim.service_facility.address
    return addresses


def check_ids_and_addresses(claim: Cms1500Claim) -> Findings:
    for path, address in _addresses(claim).items():
        if address.state and address.state not in STATES:
            yield [f"{path}.state"], f"{address.state} is not a US state code"
        if address.zip and not re.fullmatch(r"[0-9]{5}(-[0-9]{4})?", address.zip):
            yield [f"{path}.zip"], f"{address.zip} is not a ZIP code"

    tax_id = claim.federal_tax_id.number
    if tax_id and not re.fullmatch(r"[0-9]{9}", tax_id.replace("-", "")):
        yield ["federal_tax_id.number"], f"tax ID {tax_id} is not 9 digits"
    member_id = claim.insured.id
    if _original_medicare(claim) and member_id and not MBI.fullmatch(member_id.replace("-", "")):
        yield ["insured.id"], f"{member_id} does not match the Medicare ID pattern"


# =============================================================================
# 3. REQUIRED: boxes that must be filled
# =============================================================================


def check_required(claim: Cms1500Claim) -> Findings:
    """Boxes a payer needs on every claim (NUCC instructions).

    "To" dates are not here: they may be blank for a one-day service.
    """
    values = {
        "insurance_type": claim.insurance_type,
        "payer.name": claim.payer.name,
        "insured.id": claim.insured.id,
        "patient.name.last": claim.patient.name.last,
        "patient.name.first": claim.patient.name.first,
        "patient.date_of_birth": claim.patient.date_of_birth,
        "patient.sex": claim.patient.sex,
        "diagnosis_codes": claim.diagnosis_codes,
        "service_lines": claim.service_lines,
        "federal_tax_id.number": claim.federal_tax_id.number,
        "federal_tax_id.type": claim.federal_tax_id.type,
        "billing_provider.name": claim.billing_provider.name,
        "billing_provider.npi": claim.billing_provider.npi,
        "total_charge": claim.total_charge,
    }
    if not _original_medicare(claim):  # with Original Medicare, boxes 4 and 6 stay blank
        values["insured.name"] = claim.insured.name
        values["patient.relationship_to_insured"] = claim.patient.relationship_to_insured
    for i, line in enumerate(claim.service_lines):
        for name in ("date_from", "place_of_service", "procedure_code", "diagnosis_pointers", "charges", "units"):
            values[f"service_lines[{i}].{name}"] = getattr(line, name)
    for path, value in values.items():
        if value is None or value == []:  # not `if not value`: a charge of 0.00 is filled in
            yield [path], f"required box {path} is blank"


# =============================================================================
# 4. AGREE: boxes that must not contradict each other
# =============================================================================


def check_total(claim: Cms1500Claim) -> Findings:
    """Box 28 = the sum of the 24F charges, compared in whole cents."""
    charges = [line.charges for line in claim.service_lines]
    if claim.total_charge is None or not charges or None in charges:
        return  # a missing amount is reported by check_required
    line_sum = sum(round(c * 100) for c in charges) / 100
    if line_sum != claim.total_charge:
        paths = ["total_charge"] + [f"service_lines[{i}].charges" for i in range(len(charges))]
        yield paths, f"line charges add up to {line_sum:.2f}, but the total is {claim.total_charge:.2f}"


def check_amount_paid(claim: Cms1500Claim) -> Findings:
    paid, total = claim.amount_paid, claim.total_charge
    if paid is not None and (total is None or paid > total):
        shown = "missing" if total is None else f"{total:.2f}"
        yield ["amount_paid", "total_charge"], f"amount paid is {paid:.2f}, but the total is {shown}"


def check_pointers(claim: Cms1500Claim) -> Findings:
    """24E letters point at box 21: with 3 diagnoses, only A, B and C exist."""
    n = len(claim.diagnosis_codes)
    existing = "ABCDEFGHIJKL"[:n]
    for i, line in enumerate(claim.service_lines):
        wrong = [p for p in line.diagnosis_pointers if p not in existing]
        if wrong:
            yield ([f"service_lines[{i}].diagnosis_pointers", "diagnosis_codes"],
                   f"pointer {', '.join(wrong)} has no diagnosis: box 21 lists {n}")


def check_dates(claim: Cms1500Claim) -> Findings:
    """ISO dates sort correctly as text, so < and > compare them directly."""
    starts = []
    for i, line in enumerate(claim.service_lines):
        if line.date_from:
            starts.append(line.date_from)
        if line.date_from and line.date_to and line.date_from > line.date_to:
            yield ([f"service_lines[{i}].date_from", f"service_lines[{i}].date_to"],
                   f"service ends ({line.date_to}) before it starts ({line.date_from})")
    births = {"patient.date_of_birth": claim.patient.date_of_birth,
              "insured.date_of_birth": claim.insured.date_of_birth}
    for path, birth in births.items():
        if birth and starts and birth > min(starts):
            yield [path], f"birth date {birth} is after the first service ({min(starts)})"


def check_self(claim: Cms1500Claim) -> Findings:
    """Box 6 "self" means the insured IS the patient; anything else means a different person."""
    patient, insured = claim.patient, claim.insured
    relationship = patient.relationship_to_insured
    if not relationship or not insured.name:
        return

    def full_name(name):
        return name.last, name.first, name.suffix  # JOHN SMITH SR and JOHN SMITH JR are two people

    same_name = full_name(patient.name) == full_name(insured.name)
    both_births = patient.date_of_birth and insured.date_of_birth
    births_differ = both_births and patient.date_of_birth != insured.date_of_birth
    if relationship == "self":
        if not same_name:
            yield (["patient.relationship_to_insured", "patient.name", "insured.name"],
                   "relationship is self, but the patient and insured names differ")
        if births_differ:
            yield (["patient.relationship_to_insured", "patient.date_of_birth", "insured.date_of_birth"],
                   "relationship is self, but the birth dates differ")
        if patient.sex and insured.sex and patient.sex != insured.sex:
            yield (["patient.relationship_to_insured", "patient.sex", "insured.sex"],
                   "relationship is self, but the sex differs")
    elif same_name and not births_differ:
        yield (["patient.relationship_to_insured", "patient.name", "insured.name"],
               f"relationship is {relationship}, but the patient and the insured are the same person")


# Programs that can be recognized in the payer's name.
PAYER_WORDS = {
    "CHAMPVA": r"\b(CHAMPVA|VHA|VETERANS)\b",
    "TRICARE": r"\b(TRICARE|HUMANA MILITARY|TRIWEST)\b",
    "MEDICARE": r"\bMEDICARE PART B\b",
}


def check_insurance_type(claim: Cms1500Claim) -> Findings:
    checked, payer = claim.insurance_type, claim.payer.name
    if not checked or not payer:
        return
    named = next((program for program, words in PAYER_WORDS.items() if re.search(words, payer.upper())), None)
    if named and named != checked:
        yield ["insurance_type", "payer.name"], f"box 1 says {checked}, but the payer is {payer}"
    elif not named and checked in ("CHAMPVA", "TRICARE"):  # other payers' names often don't show the program
        yield ["insurance_type", "payer.name"], f"box 1 says {checked}, but the payer is {payer}"


def check_facility_npi(claim: Cms1500Claim) -> Findings:
    """32a is for a facility other than the billing provider, so it should not repeat 33a."""
    facility = claim.service_facility
    if facility and facility.npi and facility.npi == claim.billing_provider.npi:
        yield ["service_facility.npi"], "facility NPI (32a) repeats the billing NPI (33a)"


def check_zip_state(claim: Cms1500Claim) -> Findings:
    """The first 3 digits of a ZIP code belong to one state (zip_prefixes.py): "30309" is in Georgia.

    A state or ZIP with the wrong shape is check_ids_and_addresses' finding,
    and a ZIP whose prefix is not in use says nothing about the state.
    """
    for path, address in _addresses(claim).items():
        state, zip_code = address.state, address.zip
        if not state or not zip_code or state not in STATES or not re.fullmatch(r"[0-9]{5}(-[0-9]{4})?", zip_code):
            continue
        states = states_for_zip(zip_code)
        if states and state not in states:
            yield ([f"{path}.state", f"{path}.zip"],
                   f"ZIP {zip_code} is in {' or '.join(sorted(states))}, but the state is {state}")


# =============================================================================
# 5. Running all checks
# =============================================================================

# rule name -> (what it checks, the function). To add a check: write the
# function and add a line here.
CHECKS = {
    "diagnosis_format": ("Diagnosis code looks like ICD-10", check_diagnosis_format),
    "npi": ("NPI has 10 digits and a valid check digit", check_npi),
    "service_codes": ("Procedure code, modifier, place of service have the right shape", check_service_codes),
    "ids_and_addresses": ("State, ZIP, tax ID, Medicare ID have the right shape", check_ids_and_addresses),
    "required": ("Required boxes are filled", check_required),
    "total": ("Line charges add up to the total", check_total),
    "amount_paid": ("Amount paid is not more than the total", check_amount_paid),
    "pointers": ("Diagnosis pointers refer to a listed diagnosis", check_pointers),
    "dates": ("Dates are in order", check_dates),
    "self": ("Box 6 agrees with the patient and insured", check_self),
    "insurance_type": ("Box 1 agrees with the payer name", check_insurance_type),
    "facility_npi": ("Facility NPI does not repeat the billing NPI", check_facility_npi),
    "zip_state": ("ZIP code belongs to the state", check_zip_state),
}
UNREADABLE = "unreadable"  # the rule name for values normalize.py could not convert


def _problem_paths(problem: Problem) -> list[str]:
    """Where a conversion problem sits in the final claim (one printed line can hold three values)."""
    if problem.path.endswith(".city_state_zip"):
        address = problem.path.removesuffix(".city_state_zip")
        return [f"{address}.{part}" for part in ("city", "state", "zip")]
    return [problem.path]


def run_checks(claim: Cms1500Claim, problems: list[Problem] = ()) -> list[Flag]:
    """Every flag for one claim: values we could not convert first, then the checks."""
    flags = [Flag(UNREADABLE, _problem_paths(p), f"read as {p.raw!r}: {p.message}") for p in problems]
    unreadable = [path for flag in flags for path in flag.paths]
    for rule, (_, check) in CHECKS.items():
        for paths, message in check(claim):
            # An unreadable value is stored as None. It is not blank on the form,
            # and it is flagged already, so don't report it as a blank box too.
            if rule == "required" and any(touches(paths[0], path) for path in unreadable):
                continue
            flags.append(Flag(rule, paths, message))
    return flags
