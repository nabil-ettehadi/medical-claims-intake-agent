"""Normalization: convert raw printed values into the final schema.

    RawCms1500Claim (as printed)  --to_claim()-->  Cms1500Claim (answer-key formats)

This is plain Python, no model: the same input always gives the same output,
every rule is written down, and tests/test_normalize.py tests each one.

When a value can't be converted (a date like "13 45 26", money with letters
in it), we do NOT guess and we do NOT stop the whole claim. We record a
Problem for that one field, store None for it, and convert the rest. Later
stages use the problems: the re-read can ask the LLM to read just those boxes
again, and the review sends what is still unclear to a person.

Important: this code fixes FORMAT, never CONTENT. "E1165" becomes "E11.65"
whether or not E11.65 is a real diagnosis code; a bad NPI stays a bad NPI.
Judging whether values are valid is the job of the checks (checks.py).
"""

import math
import re
from dataclasses import dataclass
from datetime import date

from intake.raw_schema import RawAddressBlock, RawCms1500Claim
from intake.schema import Cms1500Claim

# =============================================================================
# 1. Problems
# =============================================================================


class ConversionError(ValueError):
    """Raised by a converter when a printed value doesn't have the expected form."""


@dataclass
class Problem:
    """One value we could not convert. Kept for re-reading or human review."""

    path: str     # where in the final claim, e.g. "service_lines[2].date_from"
    raw: str      # what the LLM read from the form
    message: str  # why we could not convert it


# =============================================================================
# 2. The converters: one small function per kind of value
# =============================================================================
# Each takes the printed text and returns the final value, or None for a
# blank box, or raises ConversionError. They never look at other fields.


def text(value: str) -> str | None:
    """Plain text (IDs, NPIs, names of things): trim spaces; "" -> None."""
    value = value.strip()
    return value or None


def _split_date(value: str) -> tuple[int, int, str]:
    """'02 19 26' -> (2, 19, '26'). Shared by both date parsers below.

    The form prints MM DD YY or MM DD YYYY, sometimes without spaces or with
    slashes; we accept all of those. The year stays text, because whether it
    has 2 or 4 digits matters.
    """
    # A regular expression: 2 digits (month), optional space/slash/dash,
    # 2 digits (day), optional separator, then 4 or 2 digits (year).
    match = re.fullmatch(r"(\d{2})[ /-]?(\d{2})[ /-]?(\d{4}|\d{2})", value)
    if not match:
        raise ConversionError("expected a date like MM DD YY or MM DD YYYY")
    return int(match.group(1)), int(match.group(2)), match.group(3)


def _real_date(year: int, month: int, day: int) -> date:
    try:
        return date(year, month, day)  # rejects impossible dates such as Feb 30
    except ValueError as error:
        raise ConversionError(f"not a real calendar date ({error})") from None


def parse_date(value: str) -> str | None:
    """Service dates: '02 19 26' -> '2026-02-19'; '02 19 2026' -> '2026-02-19'.

    A 2-digit year on a service date can only mean 20YY: claims are filed
    for recent services, never for services a century ago.
    """
    value = value.strip()
    if not value:
        return None
    month, day, year = _split_date(value)
    full_year = int(year) + 2000 if len(year) == 2 else int(year)
    return _real_date(full_year, month, day).isoformat()


def parse_birth_date(value: str, service_date: str | None) -> str | None:
    """Birth dates: '11 16 1963' -> '1963-11-16', and '11 16 63' -> '1963-11-16'.

    A 4-digit year is used as printed. A 2-digit year could mean 19YY or
    20YY, so we keep only the readings that are possible: a real calendar
    date, on or before the date of service (you are born before you are
    treated). We use the service date, not today's date, so the same claim
    always gives the same answer, whenever the code runs.

        exactly one reading left -> use it      "63" (2063 is in the future)
        two readings left        -> Problem     "24" in 2026: a 2-year-old or
                                                a 102-year-old? A person decides.
        none left                -> Problem     the date can't be right either way

    service_date is the claim's earliest service date (ISO), or None when no
    service date could be read; then any 2-digit year stays undecided.
    """
    value = value.strip()
    if not value:
        return None
    month, day, year = _split_date(value)
    if len(year) == 4:
        return _real_date(int(year), month, day).isoformat()

    readings = []
    for century in (1900, 2000):
        try:
            readings.append(date(century + int(year), month, day))
        except ValueError:
            pass  # e.g. Feb 29 exists in 2000 but not in 1900
    if service_date:
        readings = [d for d in readings if d <= date.fromisoformat(service_date)]

    if len(readings) == 1:
        return readings[0].isoformat()
    if not readings:
        raise ConversionError("2-digit year gives no possible birth date on or before the service date")
    choices = " or ".join(d.isoformat() for d in readings)
    raise ConversionError(f"2-digit year is ambiguous: {choices}")


def add_icd_decimal(value: str) -> str:
    """'E1165' -> 'E11.65'; 'I10' -> 'I10'.

    ICD-10-CM codes are printed without their decimal point; it always goes
    after the 3rd character. We do not check that the code is real.
    """
    code = value.strip().upper().replace(" ", "")
    if "." in code or len(code) <= 3:
        return code
    return f"{code[:3]}.{code[3:]}"


def parse_money(dollars: str, cents: str) -> float | None:
    """('171', '00') -> 171.0 ; ('', '') -> None.

    We do the arithmetic in whole cents (integers) and divide once at the
    end: 0.1 + 0.2 is 0.30000000000000004 in floating point, and money
    must not drift.
    """
    dollars = dollars.strip().replace(",", "")  # tolerate "1,469"
    cents = cents.strip()
    if not dollars and not cents:
        return None
    if not re.fullmatch(r"-?\d+", dollars) or not re.fullmatch(r"\d{2}", cents):
        raise ConversionError("expected whole dollars and 2-digit cents")
    sign = -1 if dollars.startswith("-") else 1
    total_cents = int(dollars.lstrip("-")) * 100 + int(cents)
    return sign * total_cents / 100


def parse_number(value: str) -> float | None:
    """Units: '1' -> 1.0, '1.5' -> 1.5. 'nan' and 'inf' are refused: float() reads them,
    but they are not units, and a saved NaN never equals itself when a run is checked again."""
    value = value.strip()
    if not value:
        return None
    try:
        number = float(value)
    except ValueError:
        raise ConversionError("expected a number") from None
    if not math.isfinite(number):
        raise ConversionError("expected a number")
    return number


def format_phone(value: str) -> str | None:
    """'(208) 5550131' -> '(208) 555-0131'. Needs exactly 10 digits."""
    if not value.strip():
        return None
    digits = re.sub(r"\D", "", value)  # \D = any character that is not a digit
    if len(digits) != 10:
        raise ConversionError(f"expected 10 digits, found {len(digits)}")
    return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"


def split_pointers(value: str) -> list[str]:
    """'AB' -> ['A', 'B']. Spaces and commas between letters are ignored."""
    letters = value.upper().replace(" ", "").replace(",", "")
    if letters and not letters.isalpha():
        raise ConversionError("diagnosis pointers must be letters")
    return list(letters)


SUFFIXES = {"JR", "SR", "II", "III", "IV", "V"}
EMPTY_NAME = {"last": None, "first": None, "middle_initial": None, "suffix": None}


def split_name(value: str) -> dict | None:
    """'SMITH JR, JOHN, A' -> {last: SMITH, first: JOHN, middle_initial: A, suffix: JR}.

    The NUCC rule is LAST SUFFIX, FIRST, MI. The suffix is the last word of
    the first part, if it is one of the known suffixes ("DE LA CRUZ" has no
    suffix; "DE LA CRUZ III" does).
    """
    if not value.strip():
        return None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) not in (2, 3) or not parts[0] or not parts[1]:
        raise ConversionError('expected "LAST, FIRST" or "LAST, FIRST, MI"')
    last_words = parts[0].split()
    suffix = None
    if len(last_words) > 1 and last_words[-1] in SUFFIXES:
        suffix = last_words.pop()
    return {
        "last": " ".join(last_words),
        "first": parts[1],
        "middle_initial": (parts[2] or None) if len(parts) == 3 else None,
        "suffix": suffix,
    }


def split_city_state_zip(value: str) -> tuple[str | None, str | None, str | None]:
    """'SAN ANTONIO TX 78201' -> ('SAN ANTONIO', 'TX', '78201').

    Read from the right: the last word is the ZIP, the one before is the
    2-letter state, and everything before that is the city (cities can have
    spaces, states and ZIPs can't).
    """
    if not value.strip():
        return None, None, None
    match = re.fullmatch(r"(.+?)\s+([A-Z]{2})\s+(\d{5}(?:-\d{4})?)", value.strip())
    if not match:
        raise ConversionError('expected "CITY ST 12345"')
    return match.group(1), match.group(2), match.group(3)


# =============================================================================
# 3. Applying a converter and recording problems
# =============================================================================


class _Converter:
    """Runs converters; when one fails, records a Problem and returns a fallback."""

    def __init__(self):
        self.problems: list[Problem] = []

    def __call__(self, path, converter, *raw_values, fallback=None, **options):
        try:
            return converter(*raw_values, **options)
        except ConversionError as error:
            self.problems.append(Problem(path, " | ".join(raw_values), str(error)))
            return fallback


def _all_blank(model) -> bool:
    """True when every value in a raw object is blank ("", spaces only, or []): the whole box is empty."""
    def values(item):
        if isinstance(item, dict):
            for child in item.values():
                yield from values(child)
        elif isinstance(item, list):
            yield from (v for child in item for v in values(child))
        else:
            yield item
    return all(v is None or (isinstance(v, str) and not v.strip()) for v in values(model.model_dump()))


# =============================================================================
# 4. The whole claim: raw -> final
# =============================================================================


def _address_from_block(convert: _Converter, path: str, block: RawAddressBlock) -> dict:
    city, state, zip_code = convert(
        f"{path}.city_state_zip", split_city_state_zip, block.city_state_zip,
        fallback=(None, None, None),
    )
    return {"line1": text(block.line1), "line2": text(block.line2),
            "city": city, "state": state, "zip": zip_code}


def to_claim(raw: RawCms1500Claim) -> tuple[Cms1500Claim, list[Problem]]:
    """Convert a raw claim into the final schema, plus the list of problems."""
    convert = _Converter()

    # Box 24 first: the birth dates below need the earliest service date.
    # Code numbers the lines 1, 2, 3, ... in reading order.
    service_lines = []
    for number, line in enumerate(raw.service_lines, start=1):
        path = f"service_lines[{number - 1}]"
        service_lines.append({
            "line_number": number,
            "date_from": convert(f"{path}.date_from", parse_date, line.date_from),
            "date_to": convert(f"{path}.date_to", parse_date, line.date_to),
            "place_of_service": text(line.place_of_service),
            # Codes and modifiers are upper case (J1885, LT): a lower-case reading is the same code.
            "procedure_code": text(line.procedure_code.upper()),
            "modifiers": [m.strip().upper() for m in line.modifiers if m.strip()],
            "diagnosis_pointers": convert(f"{path}.diagnosis_pointers", split_pointers,
                                          line.diagnosis_pointers, fallback=[]),
            "charges": convert(f"{path}.charges", parse_money, line.charge_dollars, line.charge_cents),
            "units": convert(f"{path}.units", parse_number, line.units),
            "rendering_provider_npi": text(line.rendering_provider_npi),
        })
    # ISO dates ("2026-02-19") sort correctly as text, so min() finds the earliest.
    # default=None: no readable service date at all.
    first_service_date = min((ln["date_from"] for ln in service_lines if ln["date_from"]), default=None)

    patient = raw.patient
    insured = raw.insured
    data = {
        "payer": {
            "name": text(raw.payer.name),
            "address": _address_from_block(convert, "payer.address", raw.payer.address),
        },
        "insurance_type": raw.insurance_type or None,
        "insured": {
            "id": text(insured.id),
            "name": convert("insured.name", split_name, insured.name),
            "date_of_birth": convert("insured.date_of_birth", parse_birth_date,
                                     insured.date_of_birth, service_date=first_service_date),
            "sex": insured.sex or None,
            "policy_group_or_feca_number": text(insured.policy_group_or_feca_number),
            "insurance_plan_name": text(insured.insurance_plan_name),
        },
        "patient": {
            # The final schema requires a patient name object, so a blank name
            # or one we can't split becomes an object of None parts.
            "name": convert("patient.name", split_name, patient.name) or dict(EMPTY_NAME),
            "date_of_birth": convert("patient.date_of_birth", parse_birth_date,
                                     patient.date_of_birth, service_date=first_service_date),
            "sex": patient.sex or None,
            "address": {  # box 5 has separate sub-boxes and one street line
                "line1": text(patient.address.street), "line2": None,
                "city": text(patient.address.city), "state": text(patient.address.state),
                "zip": text(patient.address.zip),
            },
            "relationship_to_insured": patient.relationship_to_insured or None,
            "account_number": text(patient.account_number),
        },
        "diagnosis_codes": [add_icd_decimal(code) for code in raw.diagnosis_codes if code.strip()],
        "service_lines": service_lines,
        "referring_provider": None,
        "federal_tax_id": {"number": text(raw.federal_tax_id.number),
                           "type": raw.federal_tax_id.type or None},
        "service_facility": None,
        "billing_provider": {
            "name": text(raw.billing_provider.name),
            "address": _address_from_block(convert, "billing_provider.address",
                                           raw.billing_provider.address),
            "phone": convert("billing_provider.phone", format_phone, raw.billing_provider.phone),
            "npi": text(raw.billing_provider.npi),
        },
        "total_charge": convert("total_charge", parse_money,
                                raw.total_charge_dollars, raw.total_charge_cents),
        "amount_paid": convert("amount_paid", parse_money,
                               raw.amount_paid_dollars, raw.amount_paid_cents),
    }

    # Boxes 17 and 32 can be empty as a whole: then the final value is None.
    if not _all_blank(raw.referring_provider):
        rp = raw.referring_provider
        data["referring_provider"] = {"qualifier": rp.qualifier or None,
                                      "name": text(rp.name), "npi": text(rp.npi)}
    if not _all_blank(raw.service_facility):
        sf = raw.service_facility
        data["service_facility"] = {
            "name": text(sf.name),
            "address": _address_from_block(convert, "service_facility.address", sf.address),
            "npi": text(sf.npi),
        }

    # Finally, let the output schema (schema.py) check the shape of what was built.
    return Cms1500Claim.model_validate(data), convert.problems
