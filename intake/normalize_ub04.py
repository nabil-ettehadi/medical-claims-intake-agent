"""Building block 3b for the UB-04: convert the two raw replies into the final schema.

    RawUb04Claim (header + lines, as printed)  --to_ub04_claim()-->  Ub04Claim (answer-key formats)

The same rules as normalize.py, whose converters it reuses (see there why):
plain Python, no model; it fixes FORMAT, never CONTENT; and a value that
can't be converted becomes a Problem for that one field, stored as None,
while the rest of the claim is converted. tests/test_normalize_ub04.py proves
each rule, and that a flawless reading of every dev claim converts back to its
answer key exactly.

Two things are new for the UB-04:
  - FL44 holds a HCPCS code with its modifiers run together ("9928325"), or a
    rate ("2162.00"): split_hcpcs_rate() tells them apart and splits them.
  - The raw lists hold only filled rows. An item whose boxes are all blank is
    not a row and is dropped, so the final lists match the answer key's.

A problem on a value printed in one piece that holds several final values is
recorded under the raw name of that piece, like the CMS-1500's
"...city_state_zip": "service_lines[3].hcpcs_rate" covers hcpcs, modifiers and
rate.
"""

import re

from intake.claim_paths import flatten
from intake.normalize import (
    EMPTY_NAME,
    ConversionError,
    Problem,
    _Converter,
    add_icd_decimal,
    format_phone,
    parse_birth_date,
    parse_date,
    parse_money,
    parse_number,
    split_city_state_zip,
    split_name,
    text,
)
from intake.raw_schema_ub04 import RawUb04Claim
from intake.schema_ub04 import Ub04Claim

# =============================================================================
# 1. The new converter: FL44
# =============================================================================

HCPCS_LENGTH = 5    # every HCPCS code: CPT "99283", Level II "J1885"
MODIFIER_LENGTH = 2  # every modifier: "25", "LT"


def split_hcpcs_rate(value: str) -> tuple[str | None, list[str], float | None]:
    """FL44, printed in one piece: (hcpcs, modifiers, rate).

        '9928325'  -> ('99283', ['25'], None)   a 5-character code, then 2-character modifiers
        '99283'    -> ('99283', [], None)
        '2162.00'  -> (None, [], 2162.0)        a rate has a decimal point; a code never does
        ''         -> (None, [], None)

    Spaces are ignored ("99283 25" reads as "9928325"), and so are commas in a
    rate ("2,162.00"). Codes and modifiers are printed in capitals: a letter read
    in lower case is upper-cased ("j1885lt" -> "J1885", ["LT"]).
    """
    compact = re.sub(r"\s", "", value).upper()
    if not compact:
        return None, [], None
    if "." in compact:
        match = re.fullmatch(r"(\d+)\.(\d{2})", compact.replace(",", ""))
        if not match:
            raise ConversionError('expected a rate like "2162.00"')
        return None, [], parse_money(match.group(1), match.group(2))
    if not re.fullmatch(r"[A-Za-z0-9]+", compact) or len(compact) < HCPCS_LENGTH \
            or (len(compact) - HCPCS_LENGTH) % MODIFIER_LENGTH:
        raise ConversionError("expected a 5-character HCPCS code followed by 2-character modifiers")
    rest = compact[HCPCS_LENGTH:]
    modifiers = [rest[i:i + MODIFIER_LENGTH] for i in range(0, len(rest), MODIFIER_LENGTH)]
    return compact[:HCPCS_LENGTH], modifiers, None


def _icd(code: str) -> str | None:
    """A printed ICD-10-CM code ("S0181XA") with its decimal point ("S01.81XA"); "" -> None."""
    return add_icd_decimal(code) if code.strip() else None


def _filled(items: list) -> list:
    """The items of a raw list that hold a value: an item whose boxes are all blank ("" or only
    spaces) is not a row. The items are flat: every value is text."""
    return [item for item in items if any(value.strip() for value in item.model_dump().values())]


def _physician(npi: str, last: str, first: str) -> dict | None:
    """A physician row (FL76, FL77); None when the whole row is blank."""
    if not (npi.strip() or last.strip() or first.strip()):
        return None
    return {"npi": text(npi), "last": text(last), "first": text(first)}


# =============================================================================
# 2. The whole claim: raw -> final
# =============================================================================


def to_ub04_claim(raw: RawUb04Claim) -> tuple[Ub04Claim, list[Problem]]:
    """Convert both raw replies of a claim into the final schema, plus the list of problems."""
    convert = _Converter()
    h, ln = raw.header, raw.lines

    # The service lines first: a birth date with a 2-digit year needs a date of service.
    # Code numbers the lines 1, 2, 3, ... in reading order, across pages.
    service_lines = []
    for index, line in enumerate(_filled(ln.service_lines)):
        path = f"service_lines[{index}]"
        hcpcs, modifiers, rate = convert(f"{path}.hcpcs_rate", split_hcpcs_rate, line.hcpcs_rate,
                                         fallback=(None, [], None))
        service_lines.append({
            "line_number": index + 1,
            "revenue_code": text(line.revenue_code),
            "hcpcs": hcpcs,
            "modifiers": modifiers,
            "rate": rate,
            "service_date": convert(f"{path}.service_date", parse_date, line.service_date),
            "units": convert(f"{path}.units", parse_number, line.units),
            "total_charges": convert(f"{path}.total_charges", parse_money, line.total_dollars, line.total_cents),
            "non_covered_charges": convert(f"{path}.non_covered_charges", parse_money,
                                           line.non_covered_dollars, line.non_covered_cents),
        })

    statement_from = convert("statement_period.from", parse_date, h.statement_from)
    # The date the birth date must come before: the start of the billed period, or, if it
    # can't be read, the earliest service date (ISO dates sort correctly as text).
    first_service_date = statement_from or min(
        (line["service_date"] for line in service_lines if line["service_date"]), default=None
    )
    city, state, zip_code = convert("billing_provider.address.city_state_zip", split_city_state_zip,
                                    h.billing_provider_city_state_zip, fallback=(None, None, None))

    data = {
        "billing_provider": {
            "name": text(h.billing_provider_name),
            "address": {"line1": text(h.billing_provider_street), "city": city, "state": state, "zip": zip_code},
            "phone": convert("billing_provider.phone", format_phone, h.billing_provider_phone),
            "npi": text(h.billing_provider_npi),
        },
        "patient_control_number": text(h.patient_control_number),
        "medical_record_number": text(h.medical_record_number),
        "type_of_bill": text(h.type_of_bill),
        "federal_tax_id": text(h.federal_tax_id),
        "statement_period": {
            "from": statement_from,
            "through": convert("statement_period.through", parse_date, h.statement_through),
        },
        "patient": {
            # The final schema requires a patient name object, so a blank name
            # or one we can't split becomes an object of None parts.
            "name": convert("patient.name", split_name, h.patient_name) or dict(EMPTY_NAME),
            "address": {"line1": text(h.patient_street), "city": text(h.patient_city),
                        "state": text(h.patient_state), "zip": text(h.patient_zip)},
            "date_of_birth": convert("patient.date_of_birth", parse_birth_date, h.patient_date_of_birth,
                                     service_date=first_service_date),
            "sex": text(h.patient_sex),
        },
        "admission": {
            "date": convert("admission.date", parse_date, h.admission_date),
            "hour": text(h.admission_hour),
            "type": text(h.admission_type),
            "point_of_origin": text(h.admission_point_of_origin),
        },
        "discharge_hour": text(h.discharge_hour),
        "patient_discharge_status": text(h.patient_discharge_status),
        "value_codes": [
            {"code": text(v.code),
             "amount": convert(f"value_codes[{i}].amount", parse_money, v.amount_dollars, v.amount_cents)}
            for i, v in enumerate(_filled(h.value_codes))
        ],
        "service_lines": service_lines,
        "total_charges": convert("total_charges", parse_money, ln.total_dollars, ln.total_cents),
        "total_non_covered_charges": convert("total_non_covered_charges", parse_money,
                                             ln.total_non_covered_dollars, ln.total_non_covered_cents),
        "payers": [
            {"name": text(p.name), "health_plan_id": text(p.health_plan_id),
             "prior_payments": convert(f"payers[{i}].prior_payments", parse_money,
                                       p.prior_payments_dollars, p.prior_payments_cents)}
            for i, p in enumerate(_filled(h.payers))
        ],
        "insureds": [
            {"name": convert(f"insureds[{i}].name", split_name, r.name),
             "relationship_code": text(r.relationship_code), "unique_id": text(r.unique_id),
             "group_name": text(r.group_name), "group_number": text(r.group_number)}
            for i, r in enumerate(_filled(h.insureds))
        ],
        "principal_diagnosis": {"code": _icd(h.principal_diagnosis_code), "poa": text(h.principal_diagnosis_poa)},
        "other_diagnoses": [{"code": _icd(d.code), "poa": text(d.poa)} for d in _filled(h.other_diagnoses)],
        "admitting_diagnosis": _icd(h.admitting_diagnosis),
        "pps_code": text(h.pps_code),
        "principal_procedure": None,
        "other_procedures": [
            {"code": text(p.code), "date": convert(f"other_procedures[{i}].date", parse_date, p.date)}
            for i, p in enumerate(_filled(h.other_procedures))
        ],
        "attending_provider": _physician(h.attending_npi, h.attending_last, h.attending_first),
        "operating_provider": _physician(h.operating_npi, h.operating_last, h.operating_first),
        "other_providers": [
            {"qualifier": text(o.qualifier), "npi": text(o.npi), "last": text(o.last), "first": text(o.first)}
            for o in _filled(h.other_providers)
        ],
    }
    # FL74 can be blank as a whole: then the final value is None.
    if h.principal_procedure_code.strip() or h.principal_procedure_date.strip():
        data["principal_procedure"] = {
            "code": text(h.principal_procedure_code),
            "date": convert("principal_procedure.date", parse_date, h.principal_procedure_date),
        }

    # Finally, let the final schema check the shape of what we built.
    return Ub04Claim.model_validate(data), convert.problems


# =============================================================================
# 3. What the LLM model read for a final value (for error analysis)
# =============================================================================
# Like printed_value in evals/evaluate.py for the CMS-1500: the raw text next to a wrong
# value tells who made the mistake (raw text wrong: the LLM model misread;
# raw text right: the conversion got it wrong).

# Final path -> the raw field(s) it comes from, in the header reply, for the
# values outside the lists.
_HEADER_SOURCES = {
    "billing_provider.name": ["billing_provider_name"],
    "billing_provider.address.line1": ["billing_provider_street"],
    "billing_provider.address.city": ["billing_provider_city_state_zip"],
    "billing_provider.address.state": ["billing_provider_city_state_zip"],
    "billing_provider.address.zip": ["billing_provider_city_state_zip"],
    "billing_provider.phone": ["billing_provider_phone"],
    "billing_provider.npi": ["billing_provider_npi"],
    "statement_period.from": ["statement_from"],
    "statement_period.through": ["statement_through"],
    "patient.name": ["patient_name"],
    "patient.address.line1": ["patient_street"],
    "patient.address.city": ["patient_city"],
    "patient.address.state": ["patient_state"],
    "patient.address.zip": ["patient_zip"],
    "patient.date_of_birth": ["patient_date_of_birth"],
    "patient.sex": ["patient_sex"],
    "admission.date": ["admission_date"],
    "admission.hour": ["admission_hour"],
    "admission.type": ["admission_type"],
    "admission.point_of_origin": ["admission_point_of_origin"],
    "principal_diagnosis.code": ["principal_diagnosis_code"],
    "principal_diagnosis.poa": ["principal_diagnosis_poa"],
    "principal_procedure": ["principal_procedure_code", "principal_procedure_date"],
    "principal_procedure.code": ["principal_procedure_code"],
    "principal_procedure.date": ["principal_procedure_date"],
    "attending_provider": ["attending_npi", "attending_last", "attending_first"],
    "attending_provider.npi": ["attending_npi"],
    "attending_provider.last": ["attending_last"],
    "attending_provider.first": ["attending_first"],
    "operating_provider": ["operating_npi", "operating_last", "operating_first"],
    "operating_provider.npi": ["operating_npi"],
    "operating_provider.last": ["operating_last"],
    "operating_provider.first": ["operating_first"],
}
# Totals on line 23, in the lines reply.
_LINES_SOURCES = {
    "total_charges": ["total_dollars", "total_cents"],
    "total_non_covered_charges": ["total_non_covered_dollars", "total_non_covered_cents"],
}
# Inside an item of a list: final field -> raw field(s) of the same item.
_ITEM_SOURCES = {
    "amount": ["amount_dollars", "amount_cents"],
    "prior_payments": ["prior_payments_dollars", "prior_payments_cents"],
    "total_charges": ["total_dollars", "total_cents"],
    "non_covered_charges": ["non_covered_dollars", "non_covered_cents"],
    "hcpcs": ["hcpcs_rate"], "modifiers": ["hcpcs_rate"], "rate": ["hcpcs_rate"],
    "line_number": [],  # numbered by code, not read
}


def raw_sources(path: str) -> list[str]:
    """The raw fields (paths in flatten(RawUb04Claim)) behind one final value.

    'patient.name.last'             -> ['header.patient_name']
    'service_lines[3].hcpcs'        -> ['lines.service_lines[3].hcpcs_rate']
    'service_lines[3].line_number'  -> []  (numbered by code)
    """
    item = re.fullmatch(r"([a-z_]+)\[(\d+)\]\.([a-z_]+)(\..+)?", path)
    if item:
        name, index, field = item.group(1), item.group(2), item.group(3)
        part = "lines" if name == "service_lines" else "header"
        return [f"{part}.{name}[{index}].{key}" for key in _ITEM_SOURCES.get(field, [field])]
    if path.startswith("patient.name."):  # a part of the name, printed in one piece
        path = "patient.name"
    if path in _LINES_SOURCES:
        return [f"lines.{key}" for key in _LINES_SOURCES[path]]
    return [f"header.{key}" for key in _HEADER_SOURCES.get(path, [path])]


def printed_as(raw_flat: dict, path: str) -> str:
    """The raw text behind one final value, from flatten(raw.model_dump()); "" when there is none."""
    keys = raw_sources(path)
    if keys and all(key in raw_flat for key in keys):
        return " | ".join(str(raw_flat[key]) for key in keys)  # money shows as "4324 | 00"
    return ""


def raw_flat_of(raw: RawUb04Claim) -> dict:
    """flatten() of a raw claim, the input printed_as() reads.

    Blank rows are dropped first, as to_ub04_claim() drops them, so that item i
    of a raw list is the item that became item i of the final list.
    """
    parts = {}
    for name, part in (("header", raw.header), ("lines", raw.lines)):
        values = part.model_dump()
        for field_name, value in values.items():
            if isinstance(value, list):
                values[field_name] = [item.model_dump() for item in _filled(getattr(part, field_name))]
        parts[name] = values
    return flatten(parts)
