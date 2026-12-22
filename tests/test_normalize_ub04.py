"""Tests for intake/normalize_ub04.py: the two raw UB-04 replies -> answer-key formats.

Like tests/test_normalize.py:
  1. Small tests, one rule at a time, including the inputs that must be REJECTED.
  2. The "perfect reader" test: for every dev UB-04 answer key, write the values
     the way the form prints them, using the dataset generator's own
     print-formatting functions: what a flawless LLM model would return.
     to_ub04_claim() must turn it back into the answer key, with no problems.
     Then every mistake left in Step 4 is a READING mistake, not a conversion one.
"""

import json

import pytest

from generator.render.common import fmt_mmddyy, fmt_mmddyyyy, name_lfm, nodot, split_money
from generator.render.ub04 import _hcpcs_text
from intake.claim_paths import flatten
from intake.config import dev_ub04_claim_ids, ground_truth_path
from intake.normalize import ConversionError
from intake.normalize_ub04 import printed_as, raw_flat_of, raw_sources, split_hcpcs_rate, to_ub04_claim
from intake.raw_schema_ub04 import RawUb04Claim
from intake.schema_ub04 import load_ub04_answer_key

# =============================================================================
# 1. One rule at a time
# =============================================================================


@pytest.mark.parametrize("printed, expected", [
    ("9928325", ("99283", ["25"], None)),         # a code and one modifier, run together
    ("99283", ("99283", [], None)),               # a code alone
    ("J1885LTRT", ("J1885", ["LT", "RT"], None)),  # a Level II code and two modifiers
    ("99283 25", ("99283", ["25"], None)),        # read with a space
    ("j1885lt", ("J1885", ["LT"], None)),         # read in lower case: printed in capitals
    ("2162.00", (None, [], 2162.0)),              # a rate
    ("2,162.50", (None, [], 2162.5)),             # a rate with a comma
    ("", (None, [], None)),                       # blank
])
def test_split_hcpcs_rate(printed, expected):
    assert split_hcpcs_rate(printed) == expected


@pytest.mark.parametrize("printed", ["9928", "992832", "2162.0", "21.62.00", "99283-25", "2162"])
def test_split_hcpcs_rate_rejects_what_is_neither_a_code_nor_a_rate(printed):
    with pytest.raises(ConversionError):
        split_hcpcs_rate(printed)


# =============================================================================
# 2. The perfect reader: answer key -> printed form -> to_ub04_claim() -> answer key
# =============================================================================


def _s(value) -> str:
    """How a blank box reads: ""."""
    return "" if value is None else str(value)


def _money(amount) -> tuple[str, str]:
    dollars, cents = split_money(amount)
    return _s(dollars), _s(cents)


def _fields(claim_id: str) -> dict:
    return json.loads(ground_truth_path(claim_id).read_text())["fields"]


def printed_as_on_form(f: dict) -> RawUb04Claim:
    """What a flawless reader would copy from the form, built from the answer key with the
    generator's own print-formatting functions (generator/render/ub04.py)."""
    bp, pat, adm = f["billing_provider"], f["patient"], f["admission"]
    principal = f["principal_procedure"] or {"code": None, "date": None}
    empty_physician = {"npi": None, "last": None, "first": None}
    attending = f["attending_provider"] or empty_physician
    operating = f["operating_provider"] or empty_physician
    lines = []
    for ln in f["service_lines"]:
        total_d, total_c = _money(ln["total_charges"])
        non_d, non_c = _money(ln["non_covered_charges"] or None)  # printed only when not zero
        lines.append({
            "revenue_code": _s(ln["revenue_code"]), "hcpcs_rate": _s(_hcpcs_text(ln)),
            "service_date": _s(fmt_mmddyy(ln["service_date"], sep="")), "units": f"{ln['units']:g}",
            "total_dollars": total_d, "total_cents": total_c, "non_covered_dollars": non_d, "non_covered_cents": non_c,
        })
    total_d, total_c = _money(f["total_charges"])
    non_d, non_c = _money(f["total_non_covered_charges"] or None)  # printed only when not zero
    header = {
        "billing_provider_name": bp["name"], "billing_provider_street": _s(bp["address"]["line1"]),
        "billing_provider_city_state_zip": f"{bp['address']['city']} {bp['address']['state']} {bp['address']['zip']}",
        "billing_provider_phone": _s(bp["phone"]),
        "patient_control_number": _s(f["patient_control_number"]),
        "medical_record_number": _s(f["medical_record_number"]),
        "type_of_bill": _s(f["type_of_bill"]), "federal_tax_id": _s(f["federal_tax_id"]),
        "statement_from": _s(fmt_mmddyy(f["statement_period"]["from"], sep="")),
        "statement_through": _s(fmt_mmddyy(f["statement_period"]["through"], sep="")),
        "patient_name": _s(name_lfm(pat["name"])), "patient_street": _s(pat["address"]["line1"]),
        "patient_city": _s(pat["address"]["city"]), "patient_state": _s(pat["address"]["state"]),
        "patient_zip": _s(pat["address"]["zip"]),
        "patient_date_of_birth": _s(fmt_mmddyyyy(pat["date_of_birth"], sep="")), "patient_sex": _s(pat["sex"]),
        "admission_date": _s(fmt_mmddyy(adm["date"], sep="")), "admission_hour": _s(adm["hour"]),
        "admission_type": _s(adm["type"]), "admission_point_of_origin": _s(adm["point_of_origin"]),
        "discharge_hour": _s(f["discharge_hour"]), "patient_discharge_status": _s(f["patient_discharge_status"]),
        "value_codes": [{"code": _s(v["code"]), **dict(zip(("amount_dollars", "amount_cents"), _money(v["amount"])))}
                        for v in f["value_codes"]],
        "payers": [{"name": _s(p["name"]), "health_plan_id": _s(p["health_plan_id"]),
                    **dict(zip(("prior_payments_dollars", "prior_payments_cents"), _money(p["prior_payments"])))}
                   for p in f["payers"]],
        "billing_provider_npi": _s(bp["npi"]),
        "insureds": [{"name": _s(name_lfm(r["name"])), "relationship_code": _s(r["relationship_code"]),
                      "unique_id": _s(r["unique_id"]), "group_name": _s(r["group_name"]),
                      "group_number": _s(r["group_number"])} for r in f["insureds"]],
        "principal_diagnosis_code": _s(nodot(f["principal_diagnosis"]["code"])),
        "principal_diagnosis_poa": _s(f["principal_diagnosis"]["poa"]),
        "other_diagnoses": [{"code": _s(nodot(d["code"])), "poa": _s(d["poa"])} for d in f["other_diagnoses"]],
        "admitting_diagnosis": _s(nodot(f["admitting_diagnosis"])), "pps_code": _s(f["pps_code"]),
        "principal_procedure_code": _s(principal["code"]),
        "principal_procedure_date": _s(fmt_mmddyy(principal["date"], sep="")),
        "other_procedures": [{"code": _s(p["code"]), "date": _s(fmt_mmddyy(p["date"], sep=""))}
                             for p in f["other_procedures"]],
        "attending_npi": _s(attending["npi"]), "attending_last": _s(attending["last"]),
        "attending_first": _s(attending["first"]),
        "operating_npi": _s(operating["npi"]), "operating_last": _s(operating["last"]),
        "operating_first": _s(operating["first"]),
        "other_providers": [{"qualifier": _s(o["qualifier"]), "npi": _s(o["npi"]), "last": _s(o["last"]),
                             "first": _s(o["first"])} for o in f["other_providers"]],
    }
    return RawUb04Claim.model_validate({
        "header": header,
        "lines": {"service_lines": lines, "total_dollars": total_d, "total_cents": total_c,
                  "total_non_covered_dollars": non_d, "total_non_covered_cents": non_c},
    })


@pytest.mark.parametrize("claim_id", dev_ub04_claim_ids())
def test_perfect_reader_gives_back_the_answer_key(claim_id):
    claim, problems = to_ub04_claim(printed_as_on_form(_fields(claim_id)))
    assert problems == []
    assert claim.model_dump() == load_ub04_answer_key(claim_id).model_dump()


# =============================================================================
# 3. Bad values, blank rows, blank boxes
# =============================================================================


def test_a_bad_value_becomes_a_problem_not_a_crash():
    raw = printed_as_on_form(_fields("claim_0053"))
    raw.lines.service_lines[1].hcpcs_rate = "9928"        # a code missing a character
    raw.lines.service_lines[2].service_date = "023126"    # no February 31st
    raw.lines.total_cents = ""                            # cents column misread as blank
    raw.header.billing_provider_city_state_zip = "MINNEAPOLIS 55407"
    claim, problems = to_ub04_claim(raw)
    assert {p.path for p in problems} == {
        "service_lines[1].hcpcs_rate", "service_lines[2].service_date", "total_charges",
        "billing_provider.address.city_state_zip",
    }
    bad = claim.service_lines[1]
    assert (bad.hcpcs, bad.modifiers, bad.rate) == (None, [], None)
    assert claim.total_charges is None and claim.billing_provider.address.city is None
    truth = load_ub04_answer_key("claim_0053")
    assert claim.service_lines[0] == truth.service_lines[0]  # the rest is untouched
    assert claim.patient == truth.patient


def _with_blank_rows(claim_id: str, blank: str) -> RawUb04Claim:
    """A flawless reading with a blank row (every box `blank`) before the first item of every list."""
    raw = printed_as_on_form(_fields(claim_id)).model_dump()
    for part in raw.values():
        for name, items in part.items():
            if isinstance(items, list):
                row = dict.fromkeys(items[0] if items else {}, blank)
                part[name] = [row, *items] if items else items
    return RawUb04Claim.model_validate(raw)


@pytest.mark.parametrize("blank", ["", " ", "  "])
def test_a_blank_row_in_a_raw_list_is_not_a_row(blank):
    claim, problems = to_ub04_claim(_with_blank_rows("claim_0053", blank))
    assert problems == []
    assert claim.model_dump() == load_ub04_answer_key("claim_0053").model_dump()


def test_blank_procedure_and_physician_boxes_are_none():
    raw = printed_as_on_form(_fields("claim_0053"))
    raw.header.principal_procedure_code = raw.header.principal_procedure_date = ""
    raw.header.operating_npi = raw.header.operating_last = raw.header.operating_first = ""
    claim, _ = to_ub04_claim(raw)
    assert claim.principal_procedure is None and claim.operating_provider is None
    assert claim.attending_provider is not None


def test_a_two_digit_birth_year_is_decided_by_the_statement_period():
    raw = printed_as_on_form(_fields("claim_0053"))   # statement period from 2026-02-13
    raw.header.patient_date_of_birth = "031895"         # 2095 is after the stay: only 1995 is possible
    claim, problems = to_ub04_claim(raw)
    assert claim.patient.date_of_birth == "1995-03-18" and problems == []
    raw.header.patient_date_of_birth = "031824"         # 1924 or 2024: a person decides
    claim, problems = to_ub04_claim(raw)
    assert claim.patient.date_of_birth is None
    assert [p.path for p in problems] == ["patient.date_of_birth"]


# =============================================================================
# 4. What the LLM model read for each final value
# =============================================================================


@pytest.mark.parametrize("claim_id", dev_ub04_claim_ids())
@pytest.mark.parametrize("blank_rows", [False, True])
def test_every_printed_value_has_the_raw_text_it_came_from(claim_id, blank_rows):
    """Each value converted back from its raw text alone gives the value itself; with blank rows
    in the raw lists, the raw text of item i is still that of the item that became item i."""
    raw = _with_blank_rows(claim_id, "") if blank_rows else printed_as_on_form(_fields(claim_id))
    raw_flat = raw_flat_of(raw)
    for path, value in flatten(load_ub04_answer_key(claim_id).model_dump()).items():
        if path.endswith(".line_number"):
            assert raw_sources(path) == []
        elif value not in (None, []):
            assert printed_as(raw_flat, path).replace("|", "").strip(), f"{path} has no raw text"
    # The text matches the item, not just any text: spot checks on every list's first item.
    claim, _ = to_ub04_claim(raw)
    for index, line in enumerate(claim.service_lines):
        assert printed_as(raw_flat, f"service_lines[{index}].revenue_code") == line.revenue_code
    for index, code in enumerate(claim.value_codes):
        assert printed_as(raw_flat, f"value_codes[{index}].code") == code.code
    for index, payer in enumerate(claim.payers):
        assert printed_as(raw_flat, f"payers[{index}].name") == payer.name
    for index, diagnosis in enumerate(claim.other_diagnoses):
        assert printed_as(raw_flat, f"other_diagnoses[{index}].code") == diagnosis.code.replace(".", "")


def test_the_raw_text_of_a_few_values():
    raw_flat = raw_flat_of(printed_as_on_form(_fields("claim_0053")))
    assert printed_as(raw_flat, "patient.name.last") == "O'NEILL, JOSHUA, B"
    assert printed_as(raw_flat, "statement_period.from") == "021326"
    assert printed_as(raw_flat, "service_lines[0].rate") == "2162.00"
    assert printed_as(raw_flat, "service_lines[0].total_charges") == "4324 | 00"
    total = f'{raw_flat["lines.total_dollars"]} | {raw_flat["lines.total_cents"]}'
    assert printed_as(raw_flat, "total_charges") == total
    assert printed_as(raw_flat, "billing_provider.address.zip") == "MINNEAPOLIS MN 55407"
