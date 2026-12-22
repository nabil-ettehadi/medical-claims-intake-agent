"""Tests for UB-04 verification and review: the text-layer reading, the second reading of a scan, confidence
and the review decision, and the whole pipeline for one UB-04 claim.
No API calls: a fake client answers like a perfect reader (the claim as printed), or as told.
"""

import copy
import json

import pytest

from generator.render.ub04 import render_ub04
from evals.evaluate import score_claim
from evals.review_eval import ReplayClient
from evals.review_eval_ub04 import caught, never_flagged
from intake import pipeline
from intake.checks import Flag
from intake.checks_ub04 import run_ub04_checks
from intake.config import claim_file, dev_ub04_claim_ids, ground_truth_path, has_text_layer, manifest, pdf_path
from intake.crops import MAX_EDGE, fits
from intake.extractor_ub04 import Ub04ExtractionResult
from intake.form_layout_ub04 import LINE_COLUMNS, LINES_PER_PAGE
from intake.forms import UB04
from intake.normalize_ub04 import to_ub04_claim
from intake.raw_schema_ub04 import RawUb04Claim
from intake.reread import FlagOutcome, page_count
from intake.reread_ub04 import HEADER_ITEMS, LISTS, REMOVED, plan_reread
from intake.review import ACCEPT, CLAIM_PROBLEM, HIGH, LOW, MEDIUM, READING_DOUBT, REVIEW, review_claim
from intake.schema_ub04 import load_ub04_answer_key
from intake.verify import SECOND_READING, TEXT_LAYER, NoTypedText
from intake.verify_ub04 import (TOP_BOXES, blank_raw, disagreements, plan_items, plan_second_reading,
                                read_text_layer, second_reading, text_layer)
from tests.test_normalize_ub04 import printed_as_on_form
from tests.test_reread_ub04 import (FAX, INPATIENT, OUTPATIENT, PRINTED_ERRORS, TWO_PAGES, FakeClient,
                                    _every_slot_filled, misread, printed, truthful_answers)
from tests.test_review import typed_in_helvetica

SCANNED_PRINTED_ERRORS = "claim_0300"  # a scan with room units that don't fill the stay (printed that way)
SCANS = [c for c in dev_ub04_claim_ids() if not has_text_layer(c)]


def ub04_claims() -> list[str]:
    return [c for c, row in manifest().items() if row["form_type"] == "UB-04"]


def claim_from(raw: dict):
    return to_ub04_claim(RawUb04Claim.model_validate(raw))[0]


def fields_of(claim_id: str) -> dict:
    return json.loads(ground_truth_path(claim_id).read_text(encoding="utf-8"))["fields"]


# =============================================================================
# 1. The text layer, read by code
# =============================================================================


def test_the_text_layer_reader_reads_every_digital_claim_exactly_as_printed():
    """Every digital UB-04 claim of the dataset (dev and eval): no false alarm on a correct reading."""
    digital = [c for c in ub04_claims() if has_text_layer(c)]
    differ = [c for c in digital if read_text_layer(pdf_path(c)).model_dump() != printed(c)]
    assert len(digital) == 80 and differ == []


def _full_claim(claim_id: str) -> dict:
    """A claim's fields with every list slot filled and two full pages of service lines (44), including
    rates, modifiers, non-covered charges and units of several widths, so that every zone is used."""
    fields = _every_slot_filled(fields_of(claim_id))
    first = fields["service_lines"][0]
    lines = []
    for k in range(2 * LINES_PER_PAGE):
        line = {**first, "revenue_code": f"0{300 + k}", "description": f"LINE {k}", "units": [1, 12, 2.5, 120][k % 4],
                "total_charges": 10.0 + 1000 * k, "non_covered_charges": 7.25 if k % 3 == 0 else None,
                "service_date": f"2026-01-{k % 28 + 1:02d}", "line_number": k + 1}
        if k % 2:
            line |= {"hcpcs": f"9928{k % 10}", "modifiers": ["25", "LT"][: k % 3], "rate": None}
        else:
            line |= {"hcpcs": None, "modifiers": [], "rate": 1500.0 + k}
        lines.append(line)
    fields["service_lines"] = lines
    fields["total_charges"] = sum(line["total_charges"] for line in lines)
    fields["total_non_covered_charges"] = sum(line["non_covered_charges"] or 0 for line in lines)
    fields["principal_procedure"] = {"code": "0PRINC1", "date": "2026-01-02"}
    fields["operating_provider"] = {"npi": "1234567893", "last": "OPERA", "first": "TOR"}
    return fields


def test_every_zone_of_the_map_reads_its_own_box(tmp_path):
    """A made-up claim with every slot filled and two full pages of lines, rendered by the generator:
    every list slot, every physician row and every row of the table is read from its own box."""
    fields = _full_claim(INPATIENT)
    pdf = tmp_path / "full.pdf"
    render_ub04(fields, pdf)
    assert page_count(str(pdf)) == 2
    assert read_text_layer(pdf).model_dump() == printed_as_on_form(fields).model_dump()


def _amounts(f: dict) -> None:
    """Negative and very large amounts in every money column."""
    f |= _every_slot_filled(f)
    f["value_codes"][0]["amount"], f["value_codes"][4]["amount"] = -1234.56, 123456789.99
    f["payers"][0]["prior_payments"], f["payers"][1]["prior_payments"] = -50.0, 9876543.21
    f["payers"][1]["estimated_amount_due"] = 99999999.99
    f["service_lines"][0] |= {"total_charges": -10.0, "non_covered_charges": 1234567.0, "units": 9999}
    f["total_charges"], f["total_non_covered_charges"] = 12345678.9, 1234567.0


def _long_values(f: dict) -> None:
    """Values that run past their box."""
    f["patient_control_number"], f["medical_record_number"] = "PCN" + "9" * 30, "MRN" + "8" * 30
    f["billing_provider"]["address"]["line1"] = "1234 A VERY LONG STREET NAME THAT GOES ON AND ON SUITE 5000"
    f["patient"]["address"]["line1"] = "9999 ANOTHER VERY LONG STREET NAME FOR THE PATIENT ADDRESS LINE APT 12B"
    f["patient"]["address"]["city"] = "A VERY LONG CITY NAME THAT OVERFLOWS"
    f["patient"]["id"] = "PATIENTID" + "7" * 30  # FL8a, not read
    f["service_lines"][0] |= {"hcpcs": "J1885", "modifiers": ["LT", "RT", "59", "XU"], "rate": None,
                              "description": "X" * 200}


def _unread_boxes_filled(f: dict) -> None:
    """Every box we do not read filled, so that none of it is taken for a box we read."""
    f["pay_to_provider"] = {"name": "PAY TO PROVIDER NAME"}
    f["responsible_party"] = {"name": {"last": "RESP", "first": "PARTY", "middle_initial": "Q"},
                              "address": {"line1": "1 MAIN", "city": "TOWN", "state": "MI", "zip": "48202"}}
    f["condition_codes"] = [f"{k:02d}" for k in range(11)]
    f["occurrence_codes"] = [{"code": f"{k:02d}", "date": "2026-01-02"} for k in range(8)]
    f["accident_state"], f["document_control_number"] = "MI", "DCN123456"
    f["treatment_authorization_codes"] = ["AUTH1", "AUTH2", "AUTH3"]
    f["employer_names"] = ["EMPLOYER A", "EMPLOYER B", "EMPLOYER C"]
    f["dx_version_qualifier"], f["remarks"] = "0", "REMARKS TEXT HERE"
    f["patient_reason_diagnoses"] = ["R10.9", "R11.0", "R51.9"]
    f["external_cause_codes"] = [{"code": "W01.XXXA", "poa": "Y"}, {"code": "V43.52XA", "poa": "N"},
                                 {"code": "Y92.009", "poa": "Y"}]
    f["code_code"] = {"qualifier": "B3", "code": "282N00000X"}
    for payer in f["payers"]:
        payer |= {"release_of_information": "Y", "assignment_of_benefits": "Y", "estimated_amount_due": 12.34}


@pytest.mark.parametrize("change", [_amounts, _long_values, _unread_boxes_filled])
def test_edge_values_are_read_from_their_own_box(change, tmp_path):
    fields = fields_of(INPATIENT)
    change(fields)
    pdf = tmp_path / "edge.pdf"
    render_ub04(fields, pdf)
    assert read_text_layer(pdf).model_dump() == printed_as_on_form(fields).model_dump()


def test_text_layer_evidence_agrees_with_the_answer_key():
    evidence = text_layer(INPATIENT)
    assert evidence.kind == TEXT_LAYER and evidence.problems == []
    assert disagreements(load_ub04_answer_key(INPATIENT), evidence) == {}


def test_a_digital_ub04_with_nothing_typed_in_courier_goes_to_a_person(tmp_path):
    pdf = typed_in_helvetica(pdf_path(INPATIENT), tmp_path / "helvetica.pdf")
    with pytest.raises(NoTypedText):
        read_text_layer(pdf)
    with claim_file(INPATIENT, pdf):
        evidence = text_layer(INPATIENT)
    assert evidence.kind == TEXT_LAYER and evidence.claim is None and "Courier" in evidence.error
    review = review_claim(load_ub04_answer_key(INPATIENT), [], [], evidence)
    assert review.decision == REVIEW and set(review.confidence.values()) == {LOW}


@pytest.mark.parametrize("change, path", [
    (lambda raw: raw["header"].__setitem__("patient_control_number", "PCN123"), "patient_control_number"),
    (lambda raw: raw["header"].__setitem__("patient_city", "DEARBORN"), "patient.address.city"),
    (lambda raw: raw["header"].__setitem__("medical_record_number", ""), "medical_record_number"),
    (lambda raw: raw["header"]["payers"][0].__setitem__("name", "AETNA"), "payers[0].name"),
    (lambda raw: raw["header"].__setitem__("attending_last", "SMYTH"), "attending_provider.last"),
    (lambda raw: raw["lines"]["service_lines"][1].__setitem__("revenue_code", "0258"), "service_lines[1].revenue_code"),
])
def test_the_text_layer_catches_what_no_check_can(change, path):
    ours = claim_from(misread(INPATIENT, change))
    assert run_ub04_checks(ours) == []                         # no rule can see it...
    assert list(disagreements(ours, text_layer(INPATIENT))) == [path]  # ...the text layer does


def test_an_invented_list_item_is_a_disagreement_on_each_of_its_values():
    ours = claim_from(misread(INPATIENT, lambda raw: raw["header"]["other_providers"].append(
        {"qualifier": "DN", "npi": "", "last": "B3", "first": ""})))
    differ = disagreements(ours, text_layer(INPATIENT))
    n = len(load_ub04_answer_key(INPATIENT).other_providers)
    assert differ and all(p.startswith(f"other_providers[{n}]") for p in differ)


# =============================================================================
# 2. The second reading of a scanned claim
# =============================================================================


class PartsClient(FakeClient):
    """A fake client with one reply per request, in order."""

    def __init__(self, texts: list[str], stop_reason: str = "end_turn"):
        super().__init__(stop_reason=stop_reason)
        self.texts = texts

    def create(self, **request):
        self.text = self.texts[len(self.requests)]
        return super().create(**request)


def perfect_replies(claim_id: str, answer_raw: dict | None = None) -> list[str]:
    """What a perfect reader answers to each request of the second reading."""
    return [json.dumps(truthful_answers(plan, answer_raw or printed(claim_id)))
            for plan in plan_second_reading(claim_id)]


def second(claim_id: str, answer_raw: dict | None = None, **fake):
    client = PartsClient(perfect_replies(claim_id, answer_raw), **fake)
    return second_reading(client, claim_id), client


def test_the_second_reading_asks_about_every_box_without_the_first_reading():
    top, bottom, page_1, page_2 = plan_items(n_pages=2)
    assert {i.box for i in top} == TOP_BOXES and not {i.box for i in bottom} & TOP_BOXES
    assert {i.target for i in top + bottom} == (
        {("header", p) for p, (_, part, _, _) in HEADER_ITEMS.items() if part == "header"}
        | {("list", name) for name, box in LISTS.items() if box.box}
        | {("item", "other_providers", 0), ("item", "other_providers", 1)})
    for page, part in enumerate((page_1, page_2)):
        columns = [i for i in part if i.target[0] == "column"]
        assert {i.target for i in columns} == {("column", c, page) for c in LINE_COLUMNS}
        assert {i.rows for i in columns} == {LINES_PER_PAGE}  # always all 22 rows: no line count given away
    assert [i.target for i in page_2 if i.target[0] == "header"] == [("header", "total_charges"),
                                                                     ("header", "total_non_covered_charges")]
    assert not any(i.target[0] == "header" for i in page_1)


def test_the_second_reading_is_two_requests_for_the_boxes_and_one_per_page_of_the_table():
    plans = plan_second_reading(FAX)
    assert len(plans) == 2 + page_count(str(pdf_path(FAX)))
    assert [{(box, page) for box, page, _ in p.crops} for p in plans[2:]] == [{("lines", 0)}, {("lines", 1)}]
    shown = [(box, page) for p in plans for box, page, _ in p.crops]
    assert len(shown) == len(set(shown))  # each close-up is sent once


def test_the_answer_schemas_are_flat_and_ask_for_nothing_else():
    for plan in plan_second_reading(FAX):
        schema = plan.request["output_config"]["format"]["schema"]
        assert "$ref" not in json.dumps(schema) and "$defs" not in schema
        assert sorted(schema["properties"]) == sorted(f"item_{k}" for k in range(1, len(plan.items) + 1))


def test_the_second_reading_fits_the_api_image_limits():
    for plan in plan_second_reading(FAX):
        crops = [c for _, _, c in plan.crops]
        limit = min(MAX_EDGE, 3000) if len(crops) > 20 else MAX_EDGE  # many images: each under 3,000 px a side
        assert all(max(c.width, c.height) <= limit and fits(c.width, c.height) for c in crops)


@pytest.mark.parametrize("claim_id", SCANS)
def test_a_perfect_second_reading_rebuilds_the_whole_claim(claim_id):
    evidence, client = second(claim_id)
    assert evidence.error is None and evidence.kind == SECOND_READING
    assert len(client.requests) == 2 + page_count(str(pdf_path(claim_id)))
    assert evidence.claim == load_ub04_answer_key(claim_id)
    assert disagreements(load_ub04_answer_key(claim_id), evidence) == {}


def test_a_second_reading_that_differs_is_a_disagreement():
    key = load_ub04_answer_key(FAX)
    other = misread(FAX, lambda raw: raw["header"].__setitem__("patient_control_number",
                                                               raw["header"]["patient_control_number"] + "9"))
    evidence, _ = second(FAX, answer_raw=other)
    assert disagreements(key, evidence) == {
        "patient_control_number": (key.patient_control_number, key.patient_control_number + "9")}


def test_a_line_missed_by_the_second_reading_is_a_disagreement():
    key = load_ub04_answer_key(FAX)
    other = misread(FAX, lambda raw: raw["lines"]["service_lines"].pop())
    differ = disagreements(key, second(FAX, answer_raw=other)[0])
    last = len(key.service_lines) - 1
    assert differ and all(p.startswith(f"service_lines[{last}].") for p in differ)


def test_a_column_with_misnumbered_rows_leaves_the_service_lines_without_a_second_reading():
    plans = plan_second_reading(FAX)
    replies = [truthful_answers(plan, printed(FAX)) for plan in plans]
    k = next(k for k, i in enumerate(plans[2].items, start=1) if i.target == ("column", "units", 0))
    rows = replies[2][f"item_{k}"]
    replies[2][f"item_{k}"] = rows[:5] + rows[6:] + [{"row": "23", "value": ""}]  # row 6 skipped
    evidence = second_reading(PartsClient([json.dumps(r) for r in replies]), FAX)
    differ = disagreements(load_ub04_answer_key(FAX), evidence)
    assert differ and all(p.startswith("service_lines") for p in differ)
    assert {v for _, v in differ.values()} == {"no usable second reading"}
    assert evidence.claim.total_charges == load_ub04_answer_key(FAX).total_charges  # the rest still counts


def test_fl78_and_fl79_are_read_one_by_one():
    fields = fields_of(OUTPATIENT)
    key = load_ub04_answer_key(OUTPATIENT)
    plans = plan_second_reading(OUTPATIENT)
    replies = [truthful_answers(plan, printed(OUTPATIENT)) for plan in plans]
    items = plans[1].items  # the bottom of the form
    k78, k79 = (next(k for k, i in enumerate(items, start=1) if i.target == ("item", "other_providers", n))
                for n in (0, 1))
    row = {"qualifier": "DN", "npi": "1234567893", "last": "LEE", "first": "ANN"}
    replies[1][f"item_{k78}"] = {key: "" for key in row}  # FL78 blank, FL79 filled
    replies[1][f"item_{k79}"] = row
    evidence = second_reading(PartsClient([json.dumps(r) for r in replies]), OUTPATIENT)
    assert [p.model_dump() for p in evidence.claim.other_providers] == [row]
    assert fields["other_providers"] != [row]


def test_a_failed_second_reading_has_no_claim_and_stops_asking():
    evidence, client = second(FAX, stop_reason="max_tokens")
    assert evidence.claim is None and "max_tokens" in evidence.error and evidence.cost > 0
    assert len(client.requests) == 1


def test_a_reply_that_breaks_the_schema_leaves_no_second_reading():
    replies = perfect_replies(FAX)
    evidence = second_reading(PartsClient([replies[0], '{"something": "else"}']), FAX)
    assert evidence.claim is None and "schema" in evidence.error and len(evidence.answers) == 1


def test_blank_raw_is_a_valid_blank_claim():
    claim = claim_from(blank_raw())
    assert claim.service_lines == [] and claim.payers == [] and claim.attending_provider is None


def test_a_saved_second_reading_replays_to_the_same_evidence():
    evidence, _ = second(FAX)
    saved = {"served_model": evidence.served_model, "input_tokens": evidence.input_tokens,
             "output_tokens": evidence.output_tokens, "answers": evidence.answers, "error": None}
    replayed = second_reading(ReplayClient(saved), FAX)
    assert replayed.claim == evidence.claim and replayed.error is None
    assert replayed.cost == pytest.approx(evidence.cost)


# =============================================================================
# 3. Confidence and the decision
# =============================================================================


def test_a_clean_claim_with_agreeing_evidence_is_accepted_with_every_value_high():
    review = review_claim(load_ub04_answer_key(INPATIENT), [], [], text_layer(INPATIENT))
    assert review.decision == ACCEPT and review.items == [] and set(review.confidence.values()) == {HIGH}


def test_an_error_printed_on_the_claim_is_a_claim_problem():
    claim = load_ub04_answer_key(PRINTED_ERRORS)
    flags = run_ub04_checks(claim)
    review = review_claim(claim, flags, [], text_layer(PRINTED_ERRORS))
    assert review.decision == REVIEW and len(review.items) == len(flags) == 3
    assert {i.kind for i in review.items} == {CLAIM_PROBLEM} and {i.confidence for i in review.items} == {LOW}
    assert review.items[0].reason.startswith("Required boxes are filled")  # the UB-04 check's own title


def test_on_a_scan_a_failing_check_stays_a_reading_doubt():
    claim = load_ub04_answer_key(SCANNED_PRINTED_ERRORS)
    evidence, _ = second(SCANNED_PRINTED_ERRORS)
    review = review_claim(claim, run_ub04_checks(claim), [], evidence)
    assert review.decision == REVIEW and {i.kind for i in review.items} == {READING_DOUBT}


def _changed(claim_id: str, path: str, first, second) -> FlagOutcome:
    return FlagOutcome(Flag("diagnosis_format", [path], "made up"), "changed", {path: first}, {path: second})


def test_a_value_changed_by_the_re_read_is_medium_and_goes_to_a_person():
    claim = load_ub04_answer_key(INPATIENT)
    outcome = _changed(INPATIENT, "admitting_diagnosis", "S0181XA", claim.admitting_diagnosis)
    review = review_claim(claim, [], [outcome], text_layer(INPATIENT))
    assert review.decision == REVIEW and review.confidence["admitting_diagnosis"] == MEDIUM
    assert review.items[0].reason.startswith("changed by the re-read")


def test_a_list_item_removed_by_the_re_read_goes_to_a_person():
    claim = load_ub04_answer_key(INPATIENT)
    n = len(claim.other_diagnoses)
    outcome = _changed(INPATIENT, f"other_diagnoses[{n}].code", "0", REMOVED)
    review = review_claim(claim, [], [outcome], text_layer(INPATIENT))
    assert review.decision == REVIEW and set(review.confidence.values()) == {HIGH}  # no value left is in doubt
    item = review.items[0]
    assert item.reason.startswith("removed by the re-read (blank on the form)") and item.confidence == MEDIUM
    assert item.paths == [f"other_diagnoses[{n}].code"] and item.values == {f"other_diagnoses[{n}].code": None}


def test_a_changed_value_the_text_layer_contradicts_is_low():
    claim = claim_from(misread(INPATIENT, lambda raw: raw["header"].__setitem__("pps_code", "999")))
    outcome = _changed(INPATIENT, "pps_code", "99", "999")
    review = review_claim(claim, [], [outcome], text_layer(INPATIENT))
    assert review.confidence["pps_code"] == LOW and review.items[0].other == {
        "pps_code": load_ub04_answer_key(INPATIENT).pps_code}


def test_without_independent_evidence_the_claim_goes_to_a_person():
    claim = load_ub04_answer_key(FAX)
    evidence, _ = second(FAX, stop_reason="max_tokens")
    review = review_claim(claim, [], [], evidence)
    assert review.decision == REVIEW and set(review.confidence.values()) == {LOW}
    assert "max_tokens" in review.items[0].reason


# =============================================================================
# 4. The whole pipeline for one UB-04 claim
# =============================================================================


def _extraction(claim_id: str, raw: dict) -> Ub04ExtractionResult:
    model = RawUb04Claim.model_validate(raw)
    claim, problems = to_ub04_claim(model)
    return Ub04ExtractionResult(claim_id, "image", raw=model, claim=claim, problems=problems)


def test_a_clean_digital_ub04_is_accepted_with_no_extra_api_call(monkeypatch):
    monkeypatch.setattr(pipeline, "extract_ub04_claim", lambda *a, **k: _extraction(INPATIENT, printed(INPATIENT)))
    client = FakeClient()
    result = pipeline.process_claim(client, INPATIENT, audit_rate=0.0)
    assert result.decision == ACCEPT and client.requests == [] and result.claim == load_ub04_answer_key(INPATIENT)
    out = pipeline.to_json(result)
    assert out["form"] == UB04 and out["review_items"] == [] and set(out["confidence"].values()) == {HIGH}


def test_a_misread_no_check_sees_sends_a_digital_ub04_to_a_person(monkeypatch):
    first = misread(INPATIENT, lambda raw: raw["header"].__setitem__("patient_city", "DEARBORN"))
    monkeypatch.setattr(pipeline, "extract_ub04_claim", lambda *a, **k: _extraction(INPATIENT, first))
    result = pipeline.process_claim(FakeClient(), INPATIENT, audit_rate=0.0)
    assert result.decision == REVIEW and result.review.confidence["patient.address.city"] == LOW


def test_a_flagged_ub04_is_re_read_and_the_fix_is_medium(monkeypatch):
    """FL70 read into the admitting diagnosis of an outpatient bill: the check flags it, the re-read
    finds box 69 blank, and the fix goes to a person as a value changed by the re-read."""
    first = misread(OUTPATIENT, lambda raw: raw["header"].__setitem__("admitting_diagnosis", "S0181XA"))
    monkeypatch.setattr(pipeline, "extract_ub04_claim", lambda *a, **k: _extraction(OUTPATIENT, first))
    flags = run_ub04_checks(claim_from(first))
    reply = json.dumps(truthful_answers(plan_reread(OUTPATIENT, flags, first), printed(OUTPATIENT)))
    client = FakeClient(reply)
    result = pipeline.process_claim(client, OUTPATIENT, audit_rate=0.0)
    assert len(client.requests) == 1 and result.claim == load_ub04_answer_key(OUTPATIENT)
    assert result.decision == REVIEW and result.review.confidence["admitting_diagnosis"] == MEDIUM


def test_a_scanned_ub04_gets_a_second_reading(monkeypatch):
    monkeypatch.setattr(pipeline, "extract_ub04_claim", lambda *a, **k: _extraction(FAX, printed(FAX)))
    client = PartsClient(perfect_replies(FAX))
    result = pipeline.process_claim(client, FAX, audit_rate=0.0)
    assert len(client.requests) == 4 and result.decision == ACCEPT and result.cost > 0


def test_the_review_sheet_shows_each_ub04_item_with_its_box(tmp_path):
    claim = load_ub04_answer_key(PRINTED_ERRORS)
    review = review_claim(claim, run_ub04_checks(claim), [], text_layer(PRINTED_ERRORS))
    sheet = pipeline.write_review_sheet(PRINTED_ERRORS, review, tmp_path, form=UB04)
    text = sheet.read_text(encoding="utf-8")
    assert "claim problem" in text and "insureds[0].unique_id" in text
    assert {p.name.split("_box")[1] for p in tmp_path.glob("*.png")} >= {"58-62.png", "lines.png"}


def test_a_line_read_past_the_last_page_has_no_close_up(tmp_path):
    """A first reading that took line 23 (TOTALS) of a full one-page claim for a 23rd line: the review
    sheet lists the value but has no page to cut a close-up from."""
    claim = load_ub04_answer_key(INPATIENT)
    flag = Flag("total", ["service_lines[22].total_charges"], "made up")
    review = review_claim(claim, [flag], [], text_layer(INPATIENT))
    sheet = pipeline.write_review_sheet(INPATIENT, review, tmp_path, form=UB04)
    assert "service_lines[22].total_charges" in sheet.read_text(encoding="utf-8")
    assert list(tmp_path.glob("*.png")) == []


def test_box_of_ub04():
    assert pipeline.box_of_ub04("insureds[1].unique_id", 1) == ("58-62", 0)
    assert pipeline.box_of_ub04("total_charges", 2) == ("lines", 1)
    assert pipeline.box_of_ub04("service_lines[30].units", 2) == ("lines", 1)
    assert pipeline.box_of_ub04("other_providers[1].npi", 1) == ("79", 0)
    assert pipeline.box_of_ub04("attending_provider.last", 1) == ("76", 0)
    assert pipeline.box_of_ub04("payers", 1) == ("50-55", 0)
    assert pipeline.box_of_ub04("service_lines[3].line_number", 1) is None
    assert page_count(str(pdf_path(TWO_PAGES))) == 2


# =============================================================================
# 5. The review report's counting
# =============================================================================


def test_a_value_of_an_added_item_counts_as_flagged_when_any_box_of_the_item_is():
    """As in the checks evaluation: a diagnosis the reader added (its code flagged) has a POA that is wrong too; the
    flag on the code covers the whole item, since the re-read looks at the item."""
    first = misread(INPATIENT, lambda raw: raw["header"]["other_diagnoses"].append({"code": "0", "poa": "Y"}))
    claim = claim_from(first)
    n = len(load_ub04_answer_key(INPATIENT).other_diagnoses)
    flags = [Flag("diagnosis_format", [f"other_diagnoses[{n}].code"], "made up")]
    wrong = score_claim(INPATIENT, load_ub04_answer_key(INPATIENT).model_dump(mode="json"),
                        claim.model_dump(mode="json")).wrong
    assert {v.path for v in wrong} == {f"other_diagnoses[{n}].code", f"other_diagnoses[{n}].poa"}
    assert never_flagged(wrong, flags) == []
    assert never_flagged(wrong, []) == [f"other_diagnoses[{n}].code", f"other_diagnoses[{n}].poa"]


def test_a_wrong_value_is_caught_reviewed_or_silent():
    claim = claim_from(misread(INPATIENT, lambda raw: raw["header"].__setitem__("patient_city", "DEARBORN")))
    review = review_claim(claim, [], [], text_layer(INPATIENT))
    assert caught({"review": review}, "patient.address.city") == "caught"
    assert caught({"review": review}, "pps_code") == "claim reviewed"
    assert review_claim(claim, [], [], None).decision == REVIEW  # no independent reading: never accepted
    agreeing = review_claim(claim, [], [], second(INPATIENT, answer_raw=misread(
        INPATIENT, lambda raw: raw["header"].__setitem__("patient_city", "DEARBORN")))[0])
    assert agreeing.decision == ACCEPT and caught({"review": agreeing}, "patient.address.city") == "silent"


def test_the_full_claim_helper_really_fills_every_slot():
    fields = _full_claim(INPATIENT)
    assert {name: len(fields[name]) for name in LISTS} == {name: box.slots for name, box in LISTS.items()}
    assert copy.deepcopy(fields)["service_lines"][-1]["line_number"] == 2 * LINES_PER_PAGE
