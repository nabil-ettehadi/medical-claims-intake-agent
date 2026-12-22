"""Tests for intake/checks_ub04.py (rule-based checks on a UB-04) and the UB-04 checks evaluation helpers.

As in test_checks.py: most tests start from a correct dev claim, break ONE
thing, and expect exactly that check to fire, pointing at the right box. Then
two tests over all dev UB-04 answer keys: no false alarms, and every planted
issue in scope is found.
"""

import json

import pytest

from evals.evaluate import MISSING, ValueResult
from evals.checks_eval_ub04 import (
    caught_by, chosen_run_name, field_label, filled_rows, final_boxes, item_path, raw_key, unasked_values,
)
from intake.checks import Flag
from intake.checks_ub04 import CHECKS, bill_type, is_inpatient, run_ub04_checks
from intake.config import dev_ub04_claim_ids, ground_truth_path
from intake.normalize import Problem
from intake.schema_ub04 import (
    Diagnosis, OtherPhysician, Physician, Procedure, Ub04Claim, ValueCode, load_ub04_answer_key,
)

INPATIENT = "claim_0059"   # 0111, Medicare Part A, a hip replacement (0SRD0J9) with its surgeon, 1 room line
ICU = "claim_0137"         # 0111, a room line (0120) and an ICU line (0200), 2 procedures
OUTPATIENT = "claim_0110"  # 0131, Medicare, a referring doctor (DN) in FL78, 1 line with its date
CLINIC = "claim_0055"      # 0721, value codes 48, A8, A9, D5, two payers


def claim(claim_id: str = INPATIENT) -> Ub04Claim:
    return load_ub04_answer_key(claim_id)


def fired(c: Ub04Claim) -> list[tuple[str, list[str]]]:
    return [(f.rule, f.paths) for f in run_ub04_checks(c)]


def rules(c: Ub04Claim) -> set[str]:
    return {f.rule for f in run_ub04_checks(c)}


def test_the_example_claims_are_clean():
    for claim_id in (INPATIENT, ICU, OUTPATIENT, CLINIC):
        assert fired(claim(claim_id)) == [], claim_id


@pytest.mark.parametrize("tob, kind, inpatient", [
    ("0111", "11", True), ("0121", "12", True), ("0181", "18", True), ("0211", "21", True),
    ("0131", "13", False), ("0137", "13", False), ("0321", "32", False), ("0721", "72", False),
    ("0811", "81", False),
    ("111", None, False), ("1111", None, False), ("O111", None, False), (None, None, False),
])
def test_the_type_of_bill_decides_inpatient(tob, kind, inpatient):
    c = claim()
    c.type_of_bill = tob
    assert bill_type(c) == kind and is_inpatient(bill_type(c)) is inpatient


# =============================================================================
# 1. FORMAT
# =============================================================================


@pytest.mark.parametrize("code, ok", [
    ("M16.11", True), ("I10", True), ("S01.81XA", True), ("C4A.9", True),
    ("0", False),         # FL66, the ICD version, read as a diagnosis
    ("M1611", False),     # no decimal point: not what the converter produces
    ("216.11", False),    # M read as 2: an ICD-10-CM code starts with a letter
])
@pytest.mark.parametrize("box", ["principal_diagnosis.code", "other_diagnoses[0].code", "admitting_diagnosis"])
def test_diagnosis_format(box, code, ok):
    c = claim()
    if box == "principal_diagnosis.code":
        c.principal_diagnosis.code = code
    elif box == "admitting_diagnosis":
        c.admitting_diagnosis = code
    else:
        c.other_diagnoses[0].code = code
    assert fired(c) == ([] if ok else [("diagnosis_format", [box])])


@pytest.mark.parametrize("poa, ok", [("Y", True), ("N", True), ("U", True), ("W", True), ("1", True),
                                     ("0", False), ("V", False), ("YY", False)])
def test_poa_indicator(poa, ok):
    c = claim()
    c.other_diagnoses[0].poa = poa
    assert fired(c) == ([] if ok else [("poa", ["other_diagnoses[0].poa"])])


@pytest.mark.parametrize("code, ok", [("0SRD0J9", True), ("0SRD0JI", False), ("0SRD0O9", False), ("0SRD0J", False)])
def test_procedure_format(code, ok):
    c = claim()
    c.principal_procedure.code = code
    assert fired(c) == ([] if ok else [("procedure_format", ["principal_procedure.code"])])


@pytest.mark.parametrize("code, ok", [("027034Z", True), ("0270346", True),
                                      ("0270342", False),   # a Z read as a 2: the shape is right, the code is not
                                      ("0DB68EX", False)])  # 0DB68ZX with its Z read as an E
def test_a_procedure_code_must_be_in_the_icd10_pcs_code_set(code, ok):
    c = claim(ICU)
    c.other_procedures[0].code = code
    assert fired(c) == ([] if ok else [("procedure_code", ["other_procedures[0].code"])])


def test_a_procedure_code_of_the_wrong_shape_is_flagged_once():
    c = claim()
    c.principal_procedure.code = "0SRD0JI"
    assert fired(c) == [("procedure_format", ["principal_procedure.code"])]


def test_every_npi_is_checked_and_a_taxonomy_code_is_not_an_npi():
    for box in ("billing_provider", "attending_provider", "operating_provider"):
        c = claim()
        getattr(c, box).npi = "282N00000X"  # FL81CC's taxonomy code
        assert fired(c) == [("npi", [f"{box}.npi"])], box
    c = claim(OUTPATIENT)
    c.other_providers[0].npi = "1444867712"  # one digit off
    assert fired(c) == [("npi", ["other_providers[0].npi"])]


@pytest.mark.parametrize("qualifier, ok", [("DN", True), ("ZZ", True), ("82", True), ("B3", False), ("D", False)])
def test_other_provider_qualifier(qualifier, ok):
    c = claim(OUTPATIENT)
    c.other_providers[0].qualifier = qualifier
    assert fired(c) == ([] if ok else [("other_provider_qualifier", ["other_providers[0].qualifier"])])


def test_service_code_shapes():
    c = claim(CLINIC)
    c.service_lines[0].revenue_code = "030"  # a digit dropped (still in order)
    assert fired(c) == [("service_codes", ["service_lines[0].revenue_code"])]
    c = claim(CLINIC)
    c.service_lines[0].hcpcs = "8005"
    assert fired(c) == [("service_codes", ["service_lines[0].hcpcs"])]
    for modifiers in (["L"], ["LT", "RT", "59", "25", "XS"]):
        c = claim(CLINIC)
        c.service_lines[0].modifiers = modifiers
        assert fired(c) == [("service_codes", ["service_lines[0].modifiers"])]
    c = claim(CLINIC)
    c.service_lines[0].modifiers = ["LT", "RT", "59", "25"]  # four modifiers fit
    assert fired(c) == []


def test_revenue_code_0001_is_the_total_line_not_a_service():
    c = claim(CLINIC)
    c.service_lines[-1].revenue_code = "0001"
    assert ("service_codes", [f"service_lines[{len(c.service_lines) - 1}].revenue_code"]) in fired(c)


def test_a_hipps_rate_code_is_not_judged_as_hcpcs():
    c = claim(CLINIC)
    c.service_lines[0].revenue_code, c.service_lines[0].hcpcs = "0022", "KAAE1"  # a SNF HIPPS code
    c.service_lines.sort(key=lambda line: line.revenue_code)  # keep FL42 in order
    assert "service_codes" not in rules(c)


def test_hour_99_is_an_unknown_hour():
    c = claim()
    c.admission.hour = c.discharge_hour = "99"
    assert fired(c) == []


@pytest.mark.parametrize("box, value", [
    ("type_of_bill", "1111"), ("admission.hour", "24"), ("discharge_hour", "7"), ("admission.type", "6"),
    ("admission.point_of_origin", "22"), ("patient_discharge_status", "1"), ("patient.sex", "X"),
])
def test_code_shapes(box, value):
    c = claim()
    target, _, name = box.rpartition(".")
    setattr(getattr(c, target) if target else c, name, value)
    assert ("code_shapes", [box]) in fired(c)


def test_two_character_codes():
    c = claim(CLINIC)
    c.value_codes[1].code = "A"
    c.insureds[1].relationship_code = "1"
    assert ("code_shapes", ["value_codes[1].code"]) in fired(c)
    assert ("code_shapes", ["insureds[1].relationship_code"]) in fired(c)


def test_ids_and_addresses():
    c = claim()
    c.patient.address.state, c.billing_provider.address.zip, c.federal_tax_id = "XY", "4022", "87-150271"
    assert fired(c) == [("ids_and_addresses", ["billing_provider.address.zip"]),
                        ("ids_and_addresses", ["patient.address.state"]),
                        ("ids_and_addresses", ["federal_tax_id"])]


@pytest.mark.parametrize("member_id, ok", [("3WA7WA2YE35", True), ("3WA7-WA2-YE35", True),
                                           ("3WA7WA2YE3S", False), ("3WA7WA2Y35", False)])
def test_medicare_id_pattern_on_original_medicare(member_id, ok):
    c = claim()  # MEDICARE PART A
    c.insureds[0].unique_id = member_id
    assert fired(c) == ([] if ok else [("ids_and_addresses", ["insureds[0].unique_id"])])


def test_the_medicare_id_pattern_is_not_applied_to_other_payers():
    c = claim(CLINIC)  # row A MEDICARE, row B MUTUAL OF OMAHA
    c.insureds[1].unique_id = "NOT-AN-MBI"
    assert fired(c) == []
    c.payers[1].name = "AETNA MEDICARE"  # a Medicare Advantage plan: its own IDs
    assert fired(c) == []


# =============================================================================
# 2. REQUIRED
# =============================================================================


@pytest.mark.parametrize("box", ["patient_control_number", "type_of_bill", "federal_tax_id", "admission.type",
                                 "admission.point_of_origin", "patient_discharge_status", "total_charges"])
def test_required_boxes(box):
    c = claim()
    target, _, name = box.rpartition(".")
    setattr(getattr(c, target) if target else c, name, None)
    assert ("required", [box]) in fired(c)


def test_required_rows_and_their_boxes():
    c = claim()
    c.insureds[0].unique_id = None
    c.service_lines[1].units = None
    assert fired(c) == [("required", ["service_lines[1].units"]), ("required", ["insureds[0].unique_id"])]
    c = claim()
    c.attending_provider = None
    assert fired(c) == [("required", ["attending_provider"])]


def test_a_zero_charge_is_filled_in():
    c = claim()
    c.service_lines[1].total_charges = 0.0
    c.total_charges -= 2222.16
    assert "required" not in rules(c)


def test_inpatient_boxes_are_required_on_an_inpatient_bill_only():
    c = claim()
    c.admission.date, c.admitting_diagnosis = None, None
    assert fired(c) == [("required", ["admission.date"]), ("required", ["admitting_diagnosis"])]
    c = claim(OUTPATIENT)  # 0131: no admission date, no admitting diagnosis
    assert c.admission.date is None and c.admitting_diagnosis is None and fired(c) == []


def test_line_dates_are_required_on_an_outpatient_bill_only():
    c = claim(OUTPATIENT)
    c.service_lines[0].service_date = None
    assert fired(c) == [("required", ["service_lines[0].service_date"])]
    assert all(line.service_date is None for line in claim().service_lines) and fired(claim()) == []


def test_point_of_origin_is_not_required_on_bill_type_014x():
    c = claim(OUTPATIENT)
    c.type_of_bill, c.admission.point_of_origin = "0141", None
    assert fired(c) == []


def test_discharge_status_is_not_required_on_a_clinic_bill():
    c = claim(CLINIC)
    c.patient_discharge_status = None
    assert fired(c) == []


def test_a_blank_operating_physician_is_not_flagged():
    c = claim()  # which procedures count as surgery is a judgment: FL77 is never required here
    c.operating_provider = None
    assert fired(c) == []


def test_an_ambulance_bill_needs_no_attending_physician():
    c = claim(OUTPATIENT)
    c.service_lines[0].revenue_code, c.service_lines[0].hcpcs = "0540", "A0427"
    c.attending_provider = None
    assert fired(c) == []  # FL76: required unless the bill is only nonscheduled transportation
    c.service_lines[0].revenue_code = "0450"
    assert fired(c) == [("required", ["attending_provider"])]


def test_a_notice_bills_no_charges():
    c = claim(OUTPATIENT)
    c.type_of_bill, c.service_lines, c.total_charges = "081A", [], None  # a hospice notice of election
    assert fired(c) == []
    c.type_of_bill = "0811"
    assert fired(c) == [("required", ["service_lines"]), ("required", ["total_charges"])]


def test_a_critical_access_hospital_bill_needs_no_line_dates():
    c = claim(OUTPATIENT)
    c.type_of_bill, c.service_lines[0].service_date = "0851", None  # FL45: "with the exception of CAHs"
    assert fired(c) == []


# =============================================================================
# 3. NOT USED: boxes this claim should leave blank
# =============================================================================


def test_an_outpatient_bill_leaves_the_inpatient_boxes_blank():
    c = claim(OUTPATIENT)
    c.admitting_diagnosis = "R55"  # FL70's code, read as FL69
    c.principal_diagnosis.poa = "Y"
    c.principal_procedure = Procedure(code="4A023N7", date="2026-06-11")
    c.other_procedures = [Procedure(code=None, date="2026-06-11")]  # FL74 a-e too, even with no code
    assert fired(c) == [
        ("inpatient_boxes", ["admitting_diagnosis", "type_of_bill"]),
        ("inpatient_boxes", ["principal_procedure", "type_of_bill"]),
        ("inpatient_boxes", ["other_procedures[0]", "type_of_bill"]),
        ("inpatient_boxes", ["principal_diagnosis.poa", "type_of_bill"]),
    ]
    assert "dated 2026-06-11" in run_ub04_checks(c)[2].message


def test_inpatient_boxes_are_fine_on_inpatient_and_hospice_bills():
    assert fired(claim()) == []  # 0111 fills them all
    for tob in ("0121", "0221"):  # inpatient Part B: an admission, with dates on its lines
        c = claim()
        c.type_of_bill = tob
        assert "inpatient_boxes" not in rules(c)
    c = claim(OUTPATIENT)
    c.type_of_bill, c.admitting_diagnosis = "0811", "R55"  # hospice: not judged by this rule
    assert "inpatient_boxes" not in rules(c)


@pytest.mark.parametrize("hcpcs, flagged", [
    ("70450", True), ("73721", True), ("76700", True), ("78452", True), ("85025", True), ("99283", True),
    ("12002", False),  # a wound repair: CPT surgery
    ("93458", False), ("92928", False),  # a heart catheterization, a stent: invasive Medicine codes
    ("G0121", False), ("C9600", False), ("0449T", False),  # HCPCS Level II and Category III
    ("75710", False), ("77778", False),  # angiography, brachytherapy: not judged
])
def test_an_outpatient_operating_physician_needs_a_code_that_can_be_a_procedure(hcpcs, flagged):
    c = claim(OUTPATIENT)
    doctor = c.other_providers[0]  # FL78's referring doctor, read as FL77
    c.operating_provider = Physician(npi=doctor.npi, last=doctor.last, first=doctor.first)
    c.service_lines[0].hcpcs = hcpcs
    assert fired(c) == ([("operating_physician", ["operating_provider"])] if flagged else [])


def test_one_code_that_can_be_a_procedure_is_enough():
    c = claim(OUTPATIENT)  # a CT scan (70450) and a wound repair (12002) on one bill
    doctor = c.other_providers[0]
    c.operating_provider = Physician(npi=doctor.npi, last=doctor.last, first=doctor.first)
    c.service_lines.append(c.service_lines[0].model_copy(update={"hcpcs": "12002"}))
    c.total_charges += c.service_lines[0].total_charges
    assert fired(c) == []


def test_an_inpatient_operating_physician_needs_a_procedure():
    c = claim(ICU)
    c.principal_procedure.code = "10D00Z1"  # any FL74 procedure counts, surgical or not
    assert fired(c) == []
    c.principal_procedure, c.other_procedures = None, []
    assert fired(c) == [("operating_physician", ["operating_provider", "principal_procedure"])]
    c.operating_provider = None
    assert fired(c) == []


# =============================================================================
# 4. AGREE
# =============================================================================


def test_total_must_equal_the_sum_of_the_lines():
    c = claim()
    c.service_lines[2].total_charges = 706.38  # 760.38 with two digits swapped
    assert fired(c) == [("total", ["total_charges"] + [f"service_lines[{i}].total_charges" for i in range(14)])]


def test_non_covered_charges():
    c = claim(OUTPATIENT)
    c.service_lines[0].non_covered_charges = c.total_non_covered_charges = 3000.0
    assert fired(c) == [("non_covered", ["service_lines[0].non_covered_charges", "service_lines[0].total_charges"])]
    c = claim(OUTPATIENT)
    c.service_lines[0].non_covered_charges = 100.0
    assert fired(c) == [("non_covered", ["total_non_covered_charges", "service_lines[0].non_covered_charges"])]
    c = claim(OUTPATIENT)
    c.total_non_covered_charges = 100.0
    assert fired(c) == [("non_covered", ["total_non_covered_charges"])]
    c = claim(OUTPATIENT)
    c.service_lines[0].non_covered_charges = c.total_non_covered_charges = 100.0
    assert fired(c) == []
    c.service_lines[0].non_covered_charges = c.total_non_covered_charges = 2524.55  # the whole line: fine
    assert fired(c) == []


def test_rate_times_units_is_the_line_charge():
    c = claim()
    c.service_lines[0].rate = 1970.0  # 1907.00 with two digits swapped
    assert fired(c) == [("rate", ["service_lines[0].rate", "service_lines[0].units", "service_lines[0].total_charges"])]


def test_room_units_fill_the_stay_and_match_covered_days():
    c = claim()  # 2026-11-10 to 11-12: 2 days (the discharge day is not counted), value code 80 = 2
    c.service_lines[0].units, c.service_lines[0].total_charges, c.total_charges = 3.0, 5721.0, c.total_charges + 1907
    assert fired(c) == [
        ("room_days", ["service_lines[0].units", "statement_period.from", "statement_period.through"]),
        ("room_days", ["service_lines[0].units", "value_codes[0].amount"]),
    ]
    c = claim()
    c.value_codes[0].amount = 3.0  # value code 80 misread
    assert fired(c) == [("room_days", ["service_lines[0].units", "value_codes[0].amount"])]


def test_non_covered_days_count_with_covered_days():
    c = claim()  # 2 room days: value code 80 (covered) 1 and 81 (non-covered) 1
    c.value_codes = [ValueCode(code="80", amount=1.0), ValueCode(code="81", amount=1.0)]
    assert fired(c) == []
    c.value_codes[1].amount = 2.0
    assert fired(c) == [("room_days", ["service_lines[0].units", "value_codes[0].amount", "value_codes[1].amount"])]


def test_only_accommodation_lines_count_as_days():
    c = claim()  # line 1 is pharmacy (0250), 12 units
    c.service_lines[1].revenue_code = "0220"  # special charges, just past the accommodation codes
    assert "room_days" not in rules(c)
    c.service_lines[1].revenue_code = "0219"  # the last accommodation code
    assert "room_days" in rules(c)


def test_a_late_charges_bill_is_not_counted_in_days():
    c = claim()
    c.type_of_bill = "0115"  # late charges only: the room days are on another bill
    c.service_lines[0].units, c.service_lines[0].total_charges, c.total_charges = 1.0, 1907.0, c.total_charges - 1907
    assert "room_days" not in rules(c)


def test_room_and_icu_days_add_up():
    c = claim(ICU)  # 2 room days + 1 ICU day = 3 days, 02-18 to 02-21
    assert fired(c) == []
    c.service_lines[1].units, c.service_lines[1].total_charges, c.total_charges = 2.0, 13552.0, c.total_charges + 6776
    assert {f.rule for f in run_ub04_checks(c)} == {"room_days"}


def test_day_counting_rules():
    c = claim()
    c.patient_discharge_status = "30"  # still a patient: the last day counts too, 3 days
    assert ("room_days", ["service_lines[0].units", "statement_period.from", "statement_period.through"]) in fired(c)
    c = claim()  # admitted and discharged the same day: one day
    c.statement_period.through = c.statement_period.from_
    c.service_lines[0].units, c.service_lines[0].total_charges = 1.0, 1907.0
    c.value_codes[0].amount, c.total_charges = 1.0, c.total_charges - 1907
    assert "room_days" not in rules(c)


def test_leave_of_absence_days_fill_the_stay_but_are_not_days_of_care():
    c = claim()  # 2 days: 1 room day and 1 leave-of-absence day (0180, no charge), 1 covered day
    c.service_lines[0].units, c.service_lines[0].total_charges = 1.0, 1907.0
    leave = c.service_lines[1].model_copy(update={"revenue_code": "0180", "units": 1.0, "total_charges": 0.0})
    c.service_lines.insert(1, leave)
    c.value_codes[0].amount, c.total_charges = 1.0, c.total_charges - 1907
    assert fired(c) == []


def test_dates_in_order():
    c = claim()
    c.statement_period.from_ = "2026-11-13"
    assert ("dates", ["statement_period.from", "statement_period.through"]) in fired(c)
    c = claim()
    c.admission.date = "2026-11-11"
    assert fired(c) == [("dates", ["admission.date", "statement_period.from"])]
    c = claim()
    c.patient.date_of_birth = "2026-12-18"
    assert fired(c) == [("dates", ["patient.date_of_birth"])]


@pytest.mark.parametrize("day", ["2026-06-17", "2026-06-10"])  # after, and the day before (no window)
def test_line_dates_fall_within_the_period(day):
    c = claim(OUTPATIENT)  # 0131, 2026-06-11 to 2026-06-11
    c.service_lines[0].service_date = day
    assert fired(c) == [("dates", ["service_lines[0].service_date", "statement_period.from",
                                   "statement_period.through"])]


@pytest.mark.parametrize("day, ok", [("2026-11-07", True), ("2026-11-06", False)])
def test_inpatient_line_dates_may_fall_in_the_3_day_window(day, ok):
    c = claim()  # admitted 2026-11-10: a lab test 3 days before is billed on this claim
    c.service_lines[3].service_date = day
    expected = [("dates", ["service_lines[3].service_date", "statement_period.from", "statement_period.through"])]
    assert fired(c) == ([] if ok else expected)


def test_a_hipps_line_date_is_not_judged():
    c = claim(OUTPATIENT)  # an assessment date on a 0022 line can be before the period
    hipps = c.service_lines[0].model_copy(update={
        "revenue_code": "0022", "hcpcs": "RVSD1", "modifiers": [], "rate": None, "units": 1.0,
        "total_charges": 0.0, "non_covered_charges": None, "service_date": "2026-05-01"})
    c.service_lines.insert(0, hipps)
    assert fired(c) == []


def test_a_date_that_is_not_a_date_does_not_stop_the_checks():
    c = claim()
    c.statement_period.through = "2026-11-1Z"
    c.principal_procedure.date = "2026-11-11"
    assert run_ub04_checks(c) is not None
    c = claim()
    c.statement_period.from_, c.admission.date = "2026-11-1O", "2026-11-1O"
    assert run_ub04_checks(c) is not None


@pytest.mark.parametrize("day, ok", [("2026-11-07", True), ("2026-11-06", False), ("2026-11-12", True),
                                     ("2026-11-13", False)])
def test_procedure_dates_fall_within_the_stay_or_the_3_day_window(day, ok):
    c = claim()  # the stay: 2026-11-10 to 11-12
    c.principal_procedure.date = day
    expected = [("dates", ["principal_procedure.date", "statement_period.from", "statement_period.through"])]
    assert fired(c) == ([] if ok else expected)


@pytest.mark.parametrize("day, ok", [("2026-10-29", True), ("2026-10-28", False)])
def test_the_3_day_window_starts_from_the_admission(day, ok):
    c = claim()
    c.type_of_bill, c.admission.date = "0113", "2026-11-01"  # an interim bill: admitted before FROM
    c.principal_procedure.date = day
    expected = [("dates", ["principal_procedure.date", "statement_period.from", "statement_period.through"])]
    assert fired(c) == ([] if ok else expected)


def test_revenue_codes_and_value_codes_in_ascending_order():
    c = claim()
    c.service_lines[1].revenue_code, c.service_lines[2].revenue_code = "0270", "0250"
    assert fired(c) == [("order", ["service_lines[1].revenue_code", "service_lines[2].revenue_code"])]
    c = claim(CLINIC)  # a code repeated on the next line, once per date: fine
    assert c.service_lines[3].revenue_code == c.service_lines[4].revenue_code and fired(c) == []
    c.value_codes[1], c.value_codes[3] = c.value_codes[3], c.value_codes[1]  # D5 before A8
    assert fired(c) == [("order", ["value_codes"])]


def test_every_payer_row_has_its_insured_row():
    c = claim(CLINIC)
    c.insureds.pop()
    assert fired(c) == [("payer_rows", ["payers", "insureds"])]


def test_self_means_the_same_person():
    c = claim()
    c.insureds[0].name.first = "EVA"
    assert fired(c) == [("self", ["insureds[0].relationship_code", "patient.name", "insureds[0].name"])]
    c = claim()
    c.insureds[0].relationship_code = "01"  # spouse, yet the insured has the patient's name
    assert fired(c) == [("self", ["insureds[0].relationship_code", "patient.name", "insureds[0].name"])]


def test_a_zip_must_belong_to_the_state():
    c = claim()
    c.patient.address.zip = "30220"  # Georgia, in a Kentucky address
    assert fired(c) == [("zip_state", ["patient.address.state", "patient.address.zip"])]


# =============================================================================
# 5. The box mix-ups seen in the model-selection runs, and the whole run
# =============================================================================


def test_every_kind_of_box_mix_up_is_flagged():
    c = claim(OUTPATIENT)
    c.admitting_diagnosis = "R55"  # FL70 read as FL69
    assert "inpatient_boxes" in rules(c)
    c = claim(OUTPATIENT)
    c.principal_diagnosis.poa = "0"  # FL66 read as the POA
    assert {"poa", "inpatient_boxes"} <= rules(c)
    c = claim()
    c.other_diagnoses.append(Diagnosis(code="0", poa=None))  # FL66 read as one more diagnosis
    assert ("diagnosis_format", [f"other_diagnoses[{len(c.other_diagnoses) - 1}].code"]) in fired(c)
    c = claim()
    c.other_providers.append(OtherPhysician(qualifier="B3", npi="282N00000X", last=None, first=None))  # FL81CC
    assert {"other_provider_qualifier", "npi"} <= rules(c)


def test_an_unreadable_value_is_flagged_once():
    c = claim()
    c.service_lines[1].units = None
    flags = run_ub04_checks(c, [Problem("service_lines[1].units", "1O", "expected a number")])
    assert [(f.rule, f.paths) for f in flags] == [("unreadable", ["service_lines[1].units"])]


def test_problems_on_values_printed_in_one_piece_point_at_every_part():
    c = claim()
    flags = run_ub04_checks(c, [Problem("service_lines[0].hcpcs_rate", "19O7.00", "x"),
                                Problem("billing_provider.address.city_state_zip", "LOUISVILLE KY", "x")])
    assert [f.paths for f in flags[:2]] == [
        ["service_lines[0].hcpcs", "service_lines[0].modifiers", "service_lines[0].rate"],
        ["billing_provider.address.city", "billing_provider.address.state", "billing_provider.address.zip"],
    ]


def test_every_check_has_a_title_and_flags_are_flags():
    assert len(CHECKS) == 21
    for rule, (title, check) in CHECKS.items():
        assert title and callable(check), rule
    c = claim(OUTPATIENT)
    c.admitting_diagnosis = "0"
    assert all(isinstance(f, Flag) and f.paths and f.message for f in run_ub04_checks(c))


@pytest.mark.parametrize("claim_id", dev_ub04_claim_ids())
def test_a_correct_claim_is_flagged_only_for_its_printed_errors(claim_id):
    planted = json.loads(ground_truth_path(claim_id).read_text())["metadata"]["planted_issues"]
    planted_paths = {i["field_path"] for i in planted}
    for flag in run_ub04_checks(claim(claim_id)):
        assert any(p == q or p.startswith(q) or q.startswith(p) for p in flag.paths for q in planted_paths), flag


def test_every_planted_issue_in_an_extracted_box_is_found():
    found = 0
    for claim_id in dev_ub04_claim_ids():
        flags = run_ub04_checks(claim(claim_id))
        for issue in json.loads(ground_truth_path(claim_id).read_text())["metadata"]["planted_issues"]:
            assert any(issue["field_path"] in f.paths for f in flags), (claim_id, issue)
            found += 1
    assert found == 3


# =============================================================================
# 6. The helpers of the checks report
# =============================================================================


def test_item_path():
    assert item_path("other_diagnoses[4].poa") == "other_diagnoses[4]"
    assert item_path("service_lines[12].total_charges") == "service_lines[12]"
    assert item_path("admitting_diagnosis") is None and item_path("patient.name.last") is None


def test_a_value_of_an_added_list_item_is_caught_by_a_flag_on_the_item():
    flag = Flag("diagnosis_format", ["other_diagnoses[4].code"], "")
    added = ValueResult("claim_0255", "other_diagnoses[4].poa", MISSING, None)
    real = ValueResult("claim_0255", "other_diagnoses[4].poa", "N", "Y")
    assert caught_by(added, [flag]) == {"diagnosis_format"}
    assert caught_by(real, [flag]) == set()  # a wrong value on a real row needs a flag on its own box


def test_unasked_values():
    values = unasked_values("claim_0023")  # 0131 with FL70 S01.81XA and FL72 W22.8XXA
    assert {"0", "S01.81XA", "W22.8XXA", "B3", "282N00000X"} <= values and None not in values


def test_raw_values_map_to_their_final_boxes():
    boxes = final_boxes(claim().model_dump(mode="json"))
    assert boxes["lines.service_lines[0].hcpcs_rate"] == [
        "service_lines[0].hcpcs", "service_lines[0].modifiers", "service_lines[0].rate"]
    assert boxes["header.billing_provider_city_state_zip"] == [
        "billing_provider.address.city", "billing_provider.address.state", "billing_provider.address.zip"]
    assert boxes["lines.total_dollars"] == ["total_charges"]
    assert boxes["header.other_diagnoses[0].poa"] == ["other_diagnoses[0].poa"]
    assert raw_key(("header", "other_diagnoses", 0, "code")) == "header.other_diagnoses[0].code"


def test_filled_rows_drops_blank_rows_only():
    raw = {"header": {"payers": [{"name": " ", "health_plan_id": ""}, {"name": "AETNA", "health_plan_id": ""}],
                      "type_of_bill": "0131"},
           "lines": {"service_lines": []}}
    clean = filled_rows(raw)
    assert clean["header"]["payers"] == [{"name": "AETNA", "health_plan_id": ""}]
    assert raw["header"]["payers"][0]["name"] == " "  # the input is not changed


def test_field_labels():
    assert field_label(("lines", "service_lines", 0, "hcpcs_rate"), "1907.00", set()) == "Rates (FL44)"
    assert field_label(("lines", "service_lines", 0, "hcpcs_rate"), "9928325", set()) == "HCPCS codes and modifiers"
    assert field_label(("header", "insureds", 0, "unique_id"), "x", {0}) == "Member ID (Original Medicare)"
    assert field_label(("header", "insureds", 1, "unique_id"), "x", {0}) == "Member ID (other payers)"
    assert field_label(("header", "insureds", 0, "name"), "x", set()) == "Patient, insured and physician names"
    assert field_label(("header", "other_providers", 0, "last"), "x", set()) == "Patient, insured and physician names"
    assert field_label(("header", "payers", 0, "name"), "x", set()) == "Payer, plan, group and provider names"
    assert field_label(("lines", "total_dollars"), "x", set()) == "Line charges and total"


def test_the_one_character_test_uses_the_chosen_ub04_setup():
    assert chosen_run_name() == "opus_image_low"
