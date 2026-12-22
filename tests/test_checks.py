"""Tests for intake/checks.py (rule-based checks) and the helpers of the checks evaluation.

Most tests start from a correct dev claim, break ONE thing, and expect exactly
that check to fire, pointing at the right box. Then two tests over all dev
answer keys: no false alarms, and every planted issue in scope is found.
"""

import json

import pytest

from evals.checks_eval import final_path, plausible_swaps
from intake.checks import CHECKS, STATES, Flag, run_checks, touches, valid_npi
from intake.config import dev_cms1500_claim_ids, ground_truth_path, manifest
from intake.normalize import Problem
from intake.schema import Cms1500Claim, load_answer_key
from intake.zip_prefixes import EXCEPTIONS, PREFIX_STATES, RANGES, states_for_zip

CLEAN = "claim_0006"     # commercial, patient is the insured, 3 lines, 3 diagnoses, no planted issue
MEDICARE = "claim_0031"  # Original Medicare: boxes 4 and 6 blank


def claim(claim_id: str = CLEAN) -> Cms1500Claim:
    return load_answer_key(claim_id)


def fired(c: Cms1500Claim) -> list[tuple[str, list[str]]]:
    return [(f.rule, f.paths) for f in run_checks(c)]


def rules(c: Cms1500Claim) -> set[str]:
    return {f.rule for f in run_checks(c)}


def test_the_example_claims_are_clean():
    assert fired(claim(CLEAN)) == [] and fired(claim(MEDICARE)) == []


# =============================================================================
# 1. FORMAT
# =============================================================================


@pytest.mark.parametrize("code, ok", [
    ("E11.65", True), ("I10", True), ("C4A.9", True), ("Z79.84", True), ("S72.001A", True),
    ("279.84", False),  # Z read as 2
    ("E1165", False),   # no decimal point: not what the converter produces
    ("EE1.65", False), ("Z79.84567", False),
])
def test_diagnosis_format(code, ok):
    c = claim()
    c.diagnosis_codes[1] = code
    assert fired(c) == ([] if ok else [("diagnosis_format", ["diagnosis_codes[1]"])])


def test_valid_npi_catches_every_single_wrong_digit():
    good = "1234567893"  # the NPI standard's own example
    assert valid_npi(good)
    for i in range(10):
        for digit in "0123456789":
            changed = good[:i] + digit + good[i + 1:]
            assert valid_npi(changed) == (changed == good)
    assert not valid_npi("123456789") and not valid_npi("3234567893") and not valid_npi("ZZ261QU0200X")


def test_npi_check_points_at_the_box():
    c = claim()
    c.service_lines[2].rendering_provider_npi = "NPI"
    c.billing_provider.npi = c.billing_provider.npi[:-1] + str((int(c.billing_provider.npi[-1]) + 1) % 10)
    assert fired(c) == [("npi", ["billing_provider.npi"]), ("npi", ["service_lines[2].rendering_provider_npi"])]


def test_service_code_shapes():
    c = claim()
    c.service_lines[0].procedure_code = "9921"       # a digit lost
    c.service_lines[1].modifiers = ["2S", "AB1"]     # 2S is a fine shape, AB1 is not
    c.service_lines[2].place_of_service = "1I"
    assert fired(c) == [("service_codes", ["service_lines[0].procedure_code"]),
                        ("service_codes", ["service_lines[1].modifiers"]),
                        ("service_codes", ["service_lines[2].place_of_service"])]
    c = claim()
    c.service_lines[0].procedure_code, c.service_lines[1].procedure_code = "J1100", "0001U"  # HCPCS, PLA code
    assert fired(c) == []


def test_ids_and_addresses():
    c = claim()
    c.patient.address.state, c.billing_provider.address.zip, c.federal_tax_id.number = "XX", "8370", "12-34567"
    assert fired(c) == [("ids_and_addresses", ["patient.address.state"]),
                        ("ids_and_addresses", ["billing_provider.address.zip"]),
                        ("ids_and_addresses", ["federal_tax_id.number"])]


@pytest.mark.parametrize("member_id, ok", [
    ("1EG4TE5MK73", True), ("1EG4-TE5-MK73", True),  # CMS's own example, with or without dashes
    ("1EG4TE5MK7", False), ("1EG4TE5MKZ3", False), ("IEG4TE5MK73", False), ("1SG4TE5MK73", False),
])
def test_medicare_id_pattern(member_id, ok):
    c = claim(MEDICARE)
    c.insured.id = member_id
    assert fired(c) == ([] if ok else [("ids_and_addresses", ["insured.id"])])
    commercial = claim()
    commercial.insured.id = member_id  # other payers use their own ID formats: never checked
    assert fired(commercial) == []


# =============================================================================
# 2. REQUIRED
# =============================================================================


def test_required_boxes():
    c = claim()
    c.insured.id, c.service_lines[1].units, c.diagnosis_codes = None, None, []
    c.service_lines[1].date_to = None  # NOT required: a one-day service may leave "To" blank
    found = fired(c)
    assert ("required", ["insured.id"]) in found and ("required", ["service_lines[1].units"]) in found
    assert ("required", ["diagnosis_codes"]) in found
    assert not any("date_to" in p for _, paths in found for p in paths)


def test_a_zero_charge_is_filled_in():
    c = claim()
    c.service_lines[0].charges = 0.0
    c.total_charge = round(sum(line.charges for line in c.service_lines), 2)
    assert fired(c) == []


def test_original_medicare_may_leave_boxes_4_and_6_blank():
    c = claim(MEDICARE)
    assert c.insured.name is None and c.patient.relationship_to_insured is None and fired(c) == []
    c = claim()
    c.insured.name, c.patient.relationship_to_insured = None, None
    assert {(r, p[0]) for r, p in fired(c)} == {("required", "insured.name"),
                                                ("required", "patient.relationship_to_insured")}


# =============================================================================
# 3. AGREE
# =============================================================================


def test_total_must_equal_the_sum_of_the_lines():
    c = claim()
    c.service_lines[1].charges += 100
    [(rule, paths)] = fired(c)
    assert rule == "total" and paths[0] == "total_charge" and "service_lines[1].charges" in paths


def test_amount_paid():
    c = claim()
    c.amount_paid = c.total_charge  # paying the whole claim is fine
    assert fired(c) == []
    c.amount_paid = c.total_charge + 1
    assert fired(c) == [("amount_paid", ["amount_paid", "total_charge"])]


def test_pointers_must_point_at_a_listed_diagnosis():
    c = claim()  # 3 diagnoses: A, B, C
    c.service_lines[0].diagnosis_pointers = ["A", "C"]
    assert fired(c) == []
    c.service_lines[0].diagnosis_pointers = ["A", "D"]
    assert fired(c) == [("pointers", ["service_lines[0].diagnosis_pointers", "diagnosis_codes"])]


def test_dates_in_order():
    c = claim()
    c.service_lines[0].date_to = "2000-01-01"
    c.patient.date_of_birth = c.insured.date_of_birth = "2099-01-01"
    assert rules(c) == {"dates"}
    assert ("dates", ["patient.date_of_birth"]) in fired(c) and ("dates", ["insured.date_of_birth"]) in fired(c)


def test_self_means_the_same_person():
    c = claim()
    c.patient.relationship_to_insured = "spouse"      # but the names and birth dates are the same
    assert rules(c) == {"self"}
    c = claim()
    c.insured.date_of_birth = "1950-01-01"            # self, but a different birth date
    assert fired(c) == [("self", ["patient.relationship_to_insured", "patient.date_of_birth",
                                  "insured.date_of_birth"])]
    c = claim()
    c.patient.relationship_to_insured = "child"       # a junior with his father's name: two people
    c.patient.name.suffix, c.insured.name.suffix = "JR", "SR"
    assert fired(c) == []
    c = claim()
    c.patient.relationship_to_insured = "child"       # same name, different birth date: two people
    c.insured.date_of_birth = "1950-01-01"
    assert fired(c) == []


@pytest.mark.parametrize("box1, payer, ok", [
    ("CHAMPVA", "UNITEDHEALTHCARE", False),            # the most common box 1 misread in model selection
    ("GROUP HEALTH PLAN", "CHAMPVA - VHA OFFICE OF COMMUNITY CARE", False),
    ("CHAMPVA", "VHA OFFICE OF COMMUNITY CARE", True),
    ("TRICARE", "TRICARE EAST REGION (HUMANA MILITARY)", True),
    ("TRICARE", "AETNA", False),
    ("GROUP HEALTH PLAN", "MEDICARE PART B - NORIDIAN", False),
    ("GROUP HEALTH PLAN", "AETNA MEDICARE", True),     # a Medicare Advantage plan: no rule
])
def test_box_1_agrees_with_the_payer(box1, payer, ok):
    c = claim()
    c.insurance_type, c.payer.name = box1, payer
    assert fired(c) == ([] if ok else [("insurance_type", ["insurance_type", "payer.name"])])


def test_facility_npi_must_not_repeat_the_billing_npi():
    c = claim("claim_0005")  # box 32 with its own NPI
    assert fired(c) == []
    c.service_facility.npi = c.billing_provider.npi
    assert fired(c) == [("facility_npi", ["service_facility.npi"])]


@pytest.mark.parametrize("address", ["patient.address", "payer.address", "billing_provider.address",
                                     "service_facility.address"])
def test_a_zip_must_belong_to_the_state(address):
    c = claim("claim_0005")  # all four addresses in Nebraska (ZIPs 68xxx)
    assert fired(c) == []
    who, _ = address.split(".")
    getattr(c, who).address.state = "IA"  # a real state, but not where 68xxx is
    assert fired(c) == [("zip_state", [f"{address}.state", f"{address}.zip"])]
    assert run_checks(c)[0].message.endswith("is in NE, but the state is IA")


@pytest.mark.parametrize("zip_code", ["30374", "30374-0001"])  # a ZIP+4 is checked by its first 5 digits
def test_the_atlanta_misread_is_caught(zip_code):
    c = claim(CLEAN)
    c.payer.address.state, c.payer.address.zip = "CA", zip_code  # "GA" read as "CA": 303xx is in Georgia
    assert fired(c) == [("zip_state", ["payer.address.state", "payer.address.zip"])]


@pytest.mark.parametrize("state, zip_code", [
    ("GA", "30374-0001"),  # ZIP+4
    ("", "30374"), ("GA", ""),  # nothing to compare (no check requires the address parts)
    ("XX", "30374"), ("CA", "3037"),  # a wrong shape is check_ids_and_addresses' finding, not this one
    ("CA", "00012"),  # a prefix not in use says nothing about the state
])
def test_zip_state_stays_quiet(state, zip_code):
    c = claim(CLEAN)
    c.payer.address.state, c.payer.address.zip = state, zip_code
    assert "zip_state" not in rules(c)


@pytest.mark.parametrize("zip_code, states", [
    ("30309", {"GA"}), ("39901", {"GA"}), ("90210", {"CA"}), ("00501", {"NY"}), ("10001", {"NY"}),
    ("20001", {"DC"}), ("20101", {"VA"}), ("20588", {"DC", "MD"}), ("06390", {"CT", "NY"}),
    ("05501", {"MA"}), ("73301", {"TX"}), ("73960", {"OK", "TX"}), ("88510", {"TX"}), ("83414", {"ID", "WY"}),
    ("00901", {"PR"}), ("00802", {"VI"}), ("09001", {"AE"}), ("34001", {"AA"}), ("96201", {"AP"}),
    ("96799", {"HI", "AS"}), ("96910", {"GU", "MP", "PW", "FM", "MH"}), ("99501", {"AK"}),
    ("88888", set()), ("00012", set()),
])
def test_states_for_zip(zip_code, states):
    assert states_for_zip(zip_code) == states


def test_the_zip_table_has_no_typos():
    in_table = {line.split()[0] for line in RANGES.strip().splitlines()}
    assert in_table <= STATES and set(EXCEPTIONS.values()) <= STATES
    shared = {p: s for p, s in PREFIX_STATES.items() if len(s) > 1}
    assert shared == {"967": {"HI", "AS"}, "969": {"GU", "MP", "PW", "FM", "MH"}}  # nothing else overlaps
    assert all(EXCEPTIONS[z] not in PREFIX_STATES[z[:3]] for z in EXCEPTIONS)  # each exception is a real one


def test_zip_state_raises_no_false_alarm_on_any_cms1500_answer_key():
    ids = [c for c, row in manifest().items() if row["form_type"] == "CMS-1500"]
    assert len(ids) == 167
    assert [c for c in ids if "zip_state" in rules(claim(c))] == []


# =============================================================================
# 4. run_checks: unreadable values, and the dev answer keys
# =============================================================================


def test_an_unreadable_value_is_flagged_once():
    c = claim()
    c.total_charge = None  # the converter stores None when it cannot read the box
    flags = run_checks(c, [Problem("total_charge", "1O8 | 00", "expected whole dollars and 2-digit cents")])
    assert [(f.rule, f.paths) for f in flags] == [("unreadable", ["total_charge"])]  # not also "required"
    flags = run_checks(claim(), [Problem("payer.address.city_state_zip", "BOISE 1D 83709", "expected ...")])
    assert flags[0].paths == ["payer.address.city", "payer.address.state", "payer.address.zip"]


def test_touches():
    assert touches("patient.name", "patient.name.last") and touches("diagnosis_codes[2]", "diagnosis_codes")
    assert not touches("patient.name", "patient.name_2") and not touches("total_charge", "total")


def test_every_check_has_a_title_and_flags_are_flags():
    assert len(CHECKS) == 13 and all(title and callable(check) for title, check in CHECKS.values())
    c = claim()
    c.diagnosis_codes[0] = "279.84"
    assert all(isinstance(f, Flag) and f.message for f in run_checks(c))


def _planted(claim_id: str) -> list[dict]:
    return json.loads(ground_truth_path(claim_id).read_text(encoding="utf-8"))["metadata"]["planted_issues"]


@pytest.mark.parametrize("claim_id", dev_cms1500_claim_ids())
def test_a_correct_claim_is_flagged_only_for_its_printed_errors(claim_id):
    """No false alarms: every flag on an answer key points at a planted issue."""
    issues = [i["field_path"] for i in _planted(claim_id)]
    for flag in run_checks(load_answer_key(claim_id)):
        assert any(touches(issue, p) for issue in issues for p in flag.paths), (flag.rule, flag.message)


def test_every_planted_issue_in_an_extracted_box_is_found():
    in_scope = set(Cms1500Claim.model_fields)
    checked = 0
    for claim_id in dev_cms1500_claim_ids():
        flags = run_checks(load_answer_key(claim_id))
        for issue in _planted(claim_id):
            if issue["field_path"].split(".")[0].split("[")[0] in in_scope:
                checked += 1
                assert any(touches(issue["field_path"], p) for f in flags for p in f.paths), (claim_id, issue)
    assert checked == 5


# =============================================================================
# 5. Helpers of the checks evaluation
# =============================================================================


def test_final_path():
    assert final_path(("service_lines", 0, "charge_dollars")) == "service_lines[0].charges"
    assert final_path(("total_charge_cents",)) == "total_charge"
    assert final_path(("payer", "address", "city_state_zip")) == "payer.address"
    assert final_path(("patient", "address", "street")) == "patient.address.line1"
    assert final_path(("service_lines", 2, "modifiers", 1)) == "service_lines[2].modifiers"
    assert final_path(("diagnosis_codes", 3)) == "diagnosis_codes[3]"


def test_plausible_swaps_keep_the_kind_of_characters():
    assert plausible_swaps("Z7984", 0) == ["2", "S"]                   # a code mixes both kinds
    assert set(plausible_swaps("02 19 26", 1)) == {"1", "7"}           # a date stays digits
    assert set(plausible_swaps("BOISE ID 83709", 9)) == {"0", "3", "6"}  # the ZIP stays digits
    assert set(plausible_swaps("BOISE ID 83709", 1)) == {"D", "Q"}     # the city stays letters
