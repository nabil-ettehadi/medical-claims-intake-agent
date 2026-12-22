"""Tests for intake/normalize.py: printed values -> answer-key formats.

Two kinds of tests:
  1. Small tests, one rule at a time (dates, money, names, ...), including
     the inputs that must be REJECTED.
  2. The "perfect reader" test: for every CMS-1500 answer key, we write the
     values the way the form prints them, using the dataset generator's own
     print-formatting functions. That is exactly what a flawless LLM
     would return. to_claim() must turn it back into the answer key, with no
     problems. If it does for all 120 claims, every mistake left in model selection is
     a READING mistake, not a conversion mistake.
"""

import json

import pytest

from generator.render.common import fmt_mmddyy, fmt_mmddyyyy, name_lfm, nodot, phone_parts, split_money
from intake.config import GROUND_TRUTH_DIR
from intake.normalize import (
    ConversionError,
    add_icd_decimal,
    format_phone,
    parse_birth_date,
    parse_date,
    parse_money,
    parse_number,
    split_city_state_zip,
    split_name,
    split_pointers,
    to_claim,
)
from intake.raw_schema import RawCms1500Claim
from intake.schema import load_answer_key

# =============================================================================
# 1. One rule at a time
# =============================================================================


@pytest.mark.parametrize("printed, expected", [
    ("02 19 26", "2026-02-19"),    # 24A service date, MM DD YY
    ("02 19 2026", "2026-02-19"),  # MM DD YYYY
    ("021926", "2026-02-19"),      # no spaces
    ("02/19/26", "2026-02-19"),    # slashes
    ("", None),                    # blank box
])
def test_parse_date(printed, expected):
    assert parse_date(printed) == expected


@pytest.mark.parametrize("printed", ["02 30 26", "13 01 26", "2026-02-19", "Feb 19 26"])
def test_parse_date_rejects_impossible_or_unknown_dates(printed):
    with pytest.raises(ConversionError):
        parse_date(printed)


SERVICE = "2026-02-19"  # the claim's earliest date of service


@pytest.mark.parametrize("printed, expected", [
    ("11 16 1963", "1963-11-16"),  # 4-digit year: used as printed (the normal case)
    ("11 16 63", "1963-11-16"),    # 2063 would be after the service date -> only 1963 is possible
    ("03 01 26", "1926-03-01"),    # 2026-03-01 is after the 2026-02-19 service -> 1926
    ("02 29 00", "2000-02-29"),    # Feb 29 existed in 2000 but not in 1900 -> only 2000
    ("", None),
])
def test_parse_birth_date_clear_cases(printed, expected):
    assert parse_birth_date(printed, SERVICE) == expected


@pytest.mark.parametrize("printed, service_date", [
    ("08 04 24", SERVICE),  # 2024 (a 2-year-old) or 1924 (a 102-year-old): a person decides
    ("02 01 26", SERVICE),  # 2026-02-01 or 1926-02-01, both before the service date
    ("11 16 63", None),     # no service date to compare with
])
def test_parse_birth_date_ambiguous_two_digit_years_are_not_guessed(printed, service_date):
    with pytest.raises(ConversionError, match="ambiguous"):
        parse_birth_date(printed, service_date)


def test_two_digit_birth_year_in_a_whole_claim():
    """to_claim() compares birth dates with the claim's earliest service date."""
    fields = json.loads((GROUND_TRUTH_DIR / "claim_0006.json").read_text())["fields"]  # services 2026-02-19
    raw = printed_as_on_form(fields)
    raw.patient.date_of_birth = "11 16 63"  # clear: 1963
    raw.insured.date_of_birth = "08 04 24"  # ambiguous: 1924 or 2024
    claim, problems = to_claim(raw)
    assert claim.patient.date_of_birth == "1963-11-16"
    assert claim.insured.date_of_birth is None
    assert [p.path for p in problems] == ["insured.date_of_birth"]


@pytest.mark.parametrize("printed, expected", [
    ("E1165", "E11.65"), ("I10", "I10"), ("M5450", "M54.50"), ("z23", "Z23"), ("E11.65", "E11.65"),
])
def test_add_icd_decimal(printed, expected):
    assert add_icd_decimal(printed) == expected


@pytest.mark.parametrize("dollars, cents, expected", [
    ("171", "00", 171.0), ("1469", "00", 1469.0), ("0", "05", 0.05),
    ("1,469", "50", 1469.5), ("-12", "50", -12.5), ("", "", None),
])
def test_parse_money(dollars, cents, expected):
    assert parse_money(dollars, cents) == expected


@pytest.mark.parametrize("dollars, cents", [("171", ""), ("17l", "00"), ("171", "5")])
def test_parse_money_rejects_broken_columns(dollars, cents):
    with pytest.raises(ConversionError):
        parse_money(dollars, cents)


def test_parse_number():
    assert parse_number("9") == 9.0 and parse_number("1.5") == 1.5 and parse_number("") is None
    with pytest.raises(ConversionError):
        parse_number("one")
    for not_a_number in ("nan", "NaN", "inf", "-inf", "1e400"):
        with pytest.raises(ConversionError):
            parse_number(not_a_number)


def test_format_phone():
    assert format_phone("(208) 5550131") == "(208) 555-0131"
    assert format_phone("") is None
    with pytest.raises(ConversionError):
        format_phone("(208) 555013")  # 9 digits


def test_split_pointers():
    assert split_pointers("AB") == ["A", "B"]
    assert split_pointers("A, C") == ["A", "C"]
    assert split_pointers("") == []
    with pytest.raises(ConversionError):
        split_pointers("A1")


@pytest.mark.parametrize("printed, expected", [
    ("HUSSAIN, PATRICIA, B", {"last": "HUSSAIN", "first": "PATRICIA", "middle_initial": "B", "suffix": None}),
    ("EL-AMIN, EMMA", {"last": "EL-AMIN", "first": "EMMA", "middle_initial": None, "suffix": None}),
    ("SMITH JR, JOHN, A", {"last": "SMITH", "first": "JOHN", "middle_initial": "A", "suffix": "JR"}),
    ("DE LA CRUZ, ANA", {"last": "DE LA CRUZ", "first": "ANA", "middle_initial": None, "suffix": None}),
    ("", None),
])
def test_split_name(printed, expected):
    assert split_name(printed) == expected


def test_split_name_rejects_a_name_without_commas():
    with pytest.raises(ConversionError):
        split_name("PATRICIA HUSSAIN")


def test_split_city_state_zip():
    assert split_city_state_zip("SAN ANTONIO TX 78201") == ("SAN ANTONIO", "TX", "78201")
    assert split_city_state_zip("") == (None, None, None)
    with pytest.raises(ConversionError):
        split_city_state_zip("BOISE 83709")


# =============================================================================
# 2. The perfect reader: answer key -> printed form -> to_claim() -> answer key
# =============================================================================


def _s(value) -> str:
    """How a blank box reads: ""."""
    return "" if value is None else str(value)


def _block(address) -> dict:
    return {"line1": _s(address["line1"]), "line2": _s(address["line2"]),
            "city_state_zip": f"{address['city']} {address['state']} {address['zip']}"}


def printed_as_on_form(fields: dict) -> RawCms1500Claim:
    """What a flawless reader would copy from the form, built from the answer key
    with the generator's own print-formatting functions."""
    pt, ins = fields["patient"], fields["insured"]
    rp, sf, bp = fields["referring_provider"], fields["service_facility"], fields["billing_provider"]
    area, number = phone_parts(bp["phone"])
    total_d, total_c = split_money(fields["total_charge"])
    paid_d, paid_c = split_money(fields["amount_paid"])
    lines = []
    for ln in fields["service_lines"]:
        dollars, cents = split_money(ln["charges"])
        lines.append({
            "date_from": fmt_mmddyy(ln["date_from"]), "date_to": fmt_mmddyy(ln["date_to"]),
            "place_of_service": _s(ln["place_of_service"]), "procedure_code": _s(ln["procedure_code"]),
            "modifiers": ln["modifiers"], "diagnosis_pointers": "".join(ln["diagnosis_pointers"]),
            "charge_dollars": _s(dollars), "charge_cents": _s(cents),
            "units": f"{ln['units']:g}", "rendering_provider_npi": _s(ln["rendering_provider_npi"]),
        })
    return RawCms1500Claim.model_validate({
        "payer": {"name": fields["payer"]["name"], "address": _block(fields["payer"]["address"])},
        "insurance_type": _s(fields["insurance_type"]),
        "insured": {
            "id": _s(ins["id"]), "name": _s(name_lfm(ins["name"])),
            "date_of_birth": _s(fmt_mmddyyyy(ins["date_of_birth"])), "sex": _s(ins["sex"]),
            "policy_group_or_feca_number": _s(ins["policy_group_or_feca_number"]),
            "insurance_plan_name": _s(ins["insurance_plan_name"]),
        },
        "patient": {
            "name": name_lfm(pt["name"]), "date_of_birth": fmt_mmddyyyy(pt["date_of_birth"]),
            "sex": _s(pt["sex"]),
            "address": {"street": pt["address"]["line1"], "city": pt["address"]["city"],
                        "state": pt["address"]["state"], "zip": pt["address"]["zip"]},
            "relationship_to_insured": _s(pt["relationship_to_insured"]),
            "account_number": _s(pt["account_number"]),
        },
        "diagnosis_codes": [nodot(code) for code in fields["diagnosis_codes"]],
        "service_lines": lines,
        "referring_provider": {"qualifier": _s(rp and rp["qualifier"]), "name": _s(rp and rp["name"]),
                               "npi": _s(rp and rp["npi"])},
        "federal_tax_id": {"number": fields["federal_tax_id"]["number"],
                           "type": _s(fields["federal_tax_id"]["type"])},
        "service_facility": (
            {"name": sf["name"], "address": _block(sf["address"]), "npi": _s(sf["npi"])} if sf else
            {"name": "", "address": {"line1": "", "line2": "", "city_state_zip": ""}, "npi": ""}
        ),
        "billing_provider": {"phone": f"({area}) {number}", "name": bp["name"],
                             "address": _block(bp["address"]), "npi": _s(bp["npi"])},
        "total_charge_dollars": _s(total_d), "total_charge_cents": _s(total_c),
        "amount_paid_dollars": _s(paid_d), "amount_paid_cents": _s(paid_c),
    })


CMS1500_IDS = sorted(
    p.stem for p in GROUND_TRUTH_DIR.glob("claim_*.json")
    if json.loads(p.read_text())["fields"]["form_type"] == "CMS-1500"
)


@pytest.mark.parametrize("claim_id", CMS1500_IDS)
def test_perfect_reader_gives_back_the_answer_key(claim_id):
    fields = json.loads((GROUND_TRUTH_DIR / f"{claim_id}.json").read_text())["fields"]
    claim, problems = to_claim(printed_as_on_form(fields))
    assert problems == []
    assert claim.model_dump() == load_answer_key(claim_id).model_dump()


def test_a_bad_value_becomes_a_problem_not_a_crash():
    fields = json.loads((GROUND_TRUTH_DIR / "claim_0006.json").read_text())["fields"]
    raw = printed_as_on_form(fields)
    raw.service_lines[0].date_from = "02 31 26"   # no February 31st
    raw.total_charge_cents = ""                    # cents column misread as blank
    claim, problems = to_claim(raw)
    assert {p.path for p in problems} == {"service_lines[0].date_from", "total_charge"}
    assert claim.service_lines[0].date_from is None and claim.total_charge is None
    assert claim.service_lines[1].date_from == "2026-02-19"  # the rest is untouched


def test_codes_and_modifiers_read_in_lower_case_are_upper_cased():
    raw = printed_as_on_form(json.loads((GROUND_TRUTH_DIR / "claim_0006.json").read_text())["fields"])
    raw.service_lines[0].procedure_code = " j1885 "
    raw.service_lines[0].modifiers = ["lt", " 59 ", " "]
    claim, problems = to_claim(raw)
    assert problems == []
    assert (claim.service_lines[0].procedure_code, claim.service_lines[0].modifiers) == ("J1885", ["LT", "59"])


def test_a_box_read_as_spaces_only_is_blank_as_a_whole():
    raw = printed_as_on_form(json.loads((GROUND_TRUTH_DIR / "claim_0006.json").read_text())["fields"])
    assert to_claim(raw)[0].referring_provider is None  # boxes 17 and 32 are blank on this claim
    raw.referring_provider.name = "  "
    raw.service_facility.npi = " "
    claim, problems = to_claim(raw)
    assert claim.referring_provider is None and claim.service_facility is None and problems == []
