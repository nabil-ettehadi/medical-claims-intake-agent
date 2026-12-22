"""Tests for verification and review: the independent reading (text layer, second reading),
confidence and the review decision, and the whole pipeline for one claim.
No API calls: a fake client answers like a perfect reader, or not.
"""

import csv
import json

import pypdf
import pytest
from pypdf.generic import NameObject

from intake import pipeline
from intake.checks import Flag, run_checks
from intake.config import DEFAULT_EFFORT, DEFAULT_VIEW, MODEL, claim_file, has_text_layer, pdf_path
from intake.crops import MAX_EDGE, fits
from intake.extractor import ExtractionResult
from intake.forms import CMS1500
from intake.normalize import to_claim
from intake.raw_schema import RawCms1500Claim
from intake.reread import FlagOutcome, all_items, page_count
from intake.review import (ACCEPT, AUDIT, CLAIM_PROBLEM, HIGH, LOW, MEDIUM, READING_DOUBT, REVIEW, audited,
                           review_claim)
from intake.schema import load_answer_key
from intake.verify import (SECOND_READING, TEXT_LAYER, Evidence, NoTypedText, blank_raw, disagreements,
                           plan_second_reading, read_text_layer, second_reading, text_layer)
from tests.test_reread import CLEAN, PRINTED_ERRORS, FakeClient, misread, printed, truthful_answers

SCANNED = "claim_0248"   # heavy scan, 1 page
TWO_PAGE_SCAN = "claim_0252"  # heavy fax, 2 pages, 12 lines


def cms1500_claims() -> list[str]:
    with open("data/manifest.csv", encoding="utf-8") as f:
        return [row["claim_id"] for row in csv.DictReader(f) if row["form_type"] == "CMS-1500"]


def claim_from(raw: dict):
    return to_claim(RawCms1500Claim.model_validate(raw))[0]


# =============================================================================
# 1. The text layer, read by code
# =============================================================================


def test_the_text_layer_reader_reads_every_digital_claim_exactly_as_printed():
    """Every digital CMS-1500 claim of the dataset (dev and eval): no false alarm on a correct reading."""
    digital = [c for c in cms1500_claims() if has_text_layer(c)]
    differ = [c for c in digital if read_text_layer(pdf_path(c)).model_dump() != printed(c)]
    assert len(digital) == 120 and differ == []


def test_text_layer_evidence_agrees_with_the_answer_key():
    evidence = text_layer(CLEAN)
    assert evidence.kind == TEXT_LAYER and evidence.problems == [] and disagreements(load_answer_key(CLEAN), evidence) == {}


def typed_in_helvetica(source, target):
    """A copy of a digital claim with its values typed in Helvetica, as other billing software may type them."""
    writer = pypdf.PdfWriter(clone_from=pypdf.PdfReader(source))
    for page in writer.pages:
        for font in page["/Resources"]["/Font"].values():
            font = font.get_object()
            if "Courier" in str(font.get("/BaseFont", "")):
                font[NameObject("/BaseFont")] = NameObject("/Helvetica")
    writer.write(target)
    return target


def test_a_digital_pdf_with_nothing_typed_in_courier_goes_to_a_person(tmp_path):
    pdf = typed_in_helvetica(pdf_path(CLEAN), tmp_path / "helvetica.pdf")
    with pytest.raises(NoTypedText):
        read_text_layer(pdf)
    with claim_file(CLEAN, pdf):
        evidence = text_layer(CLEAN)
    assert evidence.kind == TEXT_LAYER and evidence.claim is None and "Courier" in evidence.error
    review = review_claim(load_answer_key(CLEAN), [], [], evidence)
    assert review.decision == REVIEW and set(review.confidence.values()) == {LOW}
    assert "Courier" in review.items[0].reason


@pytest.mark.parametrize("change, path", [
    (lambda raw: raw["insured"].__setitem__("id", "908416770"), "insured.id"),             # misread
    (lambda raw: raw["patient"].__setitem__("account_number", "A1"), "patient.account_number"),  # invented
    (lambda raw: raw["patient"]["address"].__setitem__("city", ""), "patient.address.city"),    # missed
    (lambda raw: raw.__setitem__("insurance_type", "MEDICAID"), "insurance_type"),        # checkbox
    (lambda raw: raw["diagnosis_codes"].__setitem__(1, "D493"), "diagnosis_codes[1]"),    # one code of several
])
def test_the_text_layer_catches_what_no_check_can(change, path):
    ours = claim_from(misread(CLEAN, change))
    assert run_checks(ours) == []                       # no rule can see it...
    assert list(disagreements(ours, text_layer(CLEAN))) == [path]  # ...the text layer does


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


def second(claim_id: str, answer_raw: dict | None = None, **fake) -> tuple[Evidence, PartsClient]:
    client = PartsClient(perfect_replies(claim_id, answer_raw), **fake)
    return second_reading(client, claim_id), client


def test_the_second_reading_asks_about_every_box_without_the_first_reading():
    items = all_items(n_pages=2)
    assert {i.target[0] for i in items} == {"header", "diagnoses", "column"}
    assert sum(i.target[0] == "column" for i in items) == 2 * 9  # 9 columns on each page


def test_the_second_reading_is_one_request_for_the_header_and_one_per_page_of_box_24():
    plans = plan_second_reading(TWO_PAGE_SCAN)
    assert [sorted({i.target[0] for i in p.items}) for p in plans] == [["diagnoses", "header"], ["column"], ["column"]]
    assert [{i.page for i in p.items} for p in plans[1:]] == [{0}, {1}]
    shown = [(box, page) for p in plans for box, page, _ in p.crops]
    assert len(shown) == len(set(shown))  # each close-up is sent once


def test_the_second_reading_fits_the_api_image_limits():
    crops = [c for plan in plan_second_reading(TWO_PAGE_SCAN) for _, _, c in plan.crops]
    assert len(crops) > 20  # more than 20 images: each must stay under 3,000 px a side
    assert all(max(c.width, c.height) <= min(MAX_EDGE, 3000) and fits(c.width, c.height) for c in crops)


@pytest.mark.parametrize("claim_id", [SCANNED, TWO_PAGE_SCAN])
def test_a_perfect_second_reading_rebuilds_the_whole_claim(claim_id):
    evidence, client = second(claim_id)
    assert evidence.error is None and len(client.requests) == 1 + page_count(str(pdf_path(claim_id)))
    assert evidence.claim == load_answer_key(claim_id) and disagreements(load_answer_key(claim_id), evidence) == {}


def test_a_second_reading_that_differs_is_a_disagreement():
    key = load_answer_key(SCANNED)
    other = misread(SCANNED, lambda raw: raw["insured"].__setitem__("id", raw["insured"]["id"] + "9"))
    evidence, _ = second(SCANNED, answer_raw=other)
    assert disagreements(key, evidence) == {"insured.id": (key.insured.id, key.insured.id + "9")}


def test_a_column_without_six_rows_leaves_the_service_lines_without_a_second_reading():
    header, columns = plan_second_reading(SCANNED)
    answers = truthful_answers(columns, printed(SCANNED))
    k = next(k for k, i in enumerate(columns.items, start=1) if i.target == ("column", "charges", 0))
    answers[f"item_{k}"] = answers[f"item_{k}"][:4]
    replies = [json.dumps(truthful_answers(header, printed(SCANNED))), json.dumps(answers)]
    evidence = second_reading(PartsClient(replies), SCANNED)
    differ = disagreements(load_answer_key(SCANNED), evidence)
    assert differ and all(p.startswith("service_lines") for p in differ)
    assert {v for _, v in differ.values()} == {"no usable second reading"}


def test_a_failed_second_reading_has_no_claim_and_stops_asking():
    evidence, client = second(SCANNED, stop_reason="max_tokens")
    assert evidence.claim is None and "max_tokens" in evidence.error and evidence.cost > 0
    assert len(client.requests) == 1


def test_a_reply_that_breaks_the_schema_leaves_no_second_reading():
    replies = perfect_replies(SCANNED)
    evidence = second_reading(PartsClient([replies[0], '{"item_1": "not a list"}']), SCANNED)
    assert evidence.claim is None and "schema" in evidence.error and len(evidence.answers) == 1


def test_blank_raw_is_a_valid_blank_claim():
    claim = claim_from(blank_raw())
    assert claim.service_lines == [] and claim.insured.id is None


# =============================================================================
# 3. Confidence and the decision
# =============================================================================


def test_a_clean_claim_with_agreeing_evidence_is_accepted_with_every_value_high():
    claim = load_answer_key(CLEAN)
    review = review_claim(claim, [], [], text_layer(CLEAN))
    assert review.decision == ACCEPT and review.items == [] and set(review.confidence.values()) == {HIGH}


def test_an_error_printed_on_the_claim_is_a_claim_problem():
    claim = load_answer_key(PRINTED_ERRORS)
    review = review_claim(claim, run_checks(claim), [], text_layer(PRINTED_ERRORS))
    assert review.decision == REVIEW and {i.kind for i in review.items} == {CLAIM_PROBLEM}
    assert review.confidence["insured.id"] == LOW and review.confidence["total_charge"] == LOW
    assert review.confidence["patient.name.last"] == HIGH


def test_on_a_scan_a_failing_check_stays_a_reading_doubt():
    """Only the text layer proves what is printed; a second reading of a scan can share a misread."""
    claim = load_answer_key(SCANNED)
    flag = Flag("required", ["insured.id"], "required box insured.id is blank")
    evidence, _ = second(SCANNED)
    review = review_claim(claim, [flag], [], evidence)
    assert [i.kind for i in review.items] == [READING_DOUBT]


def test_a_value_changed_by_the_re_read_is_medium_and_goes_to_a_person():
    claim = load_answer_key(CLEAN)
    flag = Flag("diagnosis_format", ["diagnosis_codes[0]"], "")
    changed = FlagOutcome(flag, "changed", {"diagnosis_codes[0]": "157.0"}, {"diagnosis_codes[0]": "L57.0"})
    review = review_claim(claim, [], [changed], text_layer(CLEAN))
    assert review.decision == REVIEW and review.confidence["diagnosis_codes[0]"] == MEDIUM
    assert "157.0" in review.items[0].reason


def test_a_changed_value_the_text_layer_contradicts_is_low():
    ours = claim_from(misread(CLEAN, lambda raw: raw["diagnosis_codes"].__setitem__(0, "L571")))
    changed = FlagOutcome(Flag("diagnosis_format", ["diagnosis_codes[0]"], ""), "changed",
                          {"diagnosis_codes[0]": "157.1"}, {"diagnosis_codes[0]": "L57.1"})
    review = review_claim(ours, [], [changed], text_layer(CLEAN))
    assert review.confidence["diagnosis_codes[0]"] == LOW and review.items[0].other == {"diagnosis_codes[0]": "L57.0"}


def test_a_disagreement_no_check_saw_is_a_low_reading_doubt():
    ours = claim_from(misread(CLEAN, lambda raw: raw["insured"].__setitem__("id", "908416770")))
    review = review_claim(ours, [], [], text_layer(CLEAN))
    assert review.decision == REVIEW and review.confidence["insured.id"] == LOW
    assert review.items[0].other == {"insured.id": "908416776"}


def test_without_independent_evidence_the_claim_goes_to_a_person():
    claim = load_answer_key(SCANNED)
    review = review_claim(claim, [], [], Evidence(SECOND_READING, error="the reply was cut off"))
    assert review.decision == REVIEW and set(review.confidence.values()) == {LOW}


def test_the_audit_picks_a_fixed_share_of_accepted_claims():
    ids = [f"claim_{i:05d}" for i in range(5000)]
    share = sum(audited(c, 0.02) for c in ids) / len(ids)
    assert 0.01 < share < 0.03 and audited("claim_0001", 0.02) == audited("claim_0001", 0.02)
    assert not any(audited(c, 0.0) for c in ids)
    clean = load_answer_key(CLEAN)
    picked = next(c for c in ids if audited(c, 0.02))
    review = review_claim(clean, [], [], text_layer(CLEAN), claim_id=picked, audit_rate=0.02)
    assert review.decision == REVIEW and review.items[0].kind == AUDIT
    assert set(review.confidence.values()) == {HIGH}  # an audit does not lower confidence


# =============================================================================
# 4. The whole pipeline for one claim
# =============================================================================


def _extraction(claim_id: str, raw: dict) -> ExtractionResult:
    claim, problems = to_claim(RawCms1500Claim.model_validate(raw))
    return ExtractionResult(claim_id, "pdf", raw=RawCms1500Claim.model_validate(raw), claim=claim,
                            problems=problems, cost=0.06)


def test_a_clean_digital_claim_is_accepted_with_no_extra_api_call(monkeypatch):
    monkeypatch.setattr(pipeline, "extract_claim", lambda *a, **k: _extraction(CLEAN, printed(CLEAN)))
    client = FakeClient()
    result = pipeline.process_claim(client, CLEAN, audit_rate=0.0)
    assert result.decision == ACCEPT and client.requests == [] and result.claim == load_answer_key(CLEAN)
    out = pipeline.to_json(result)
    assert out["decision"] == ACCEPT and out["review_items"] == [] and out["cost"] == 0.06
    assert out["form"] == "CMS-1500" and result.form.method == "title and picture"


def test_a_cms1500_is_read_with_its_own_chosen_setup(monkeypatch):
    asked = {}

    def read(client, claim_id, **setup):
        asked.update(setup)
        return _extraction(CLEAN, printed(CLEAN))

    monkeypatch.setattr(pipeline, "extract_claim", read)
    pipeline.process_claim(FakeClient(), CLEAN, audit_rate=0.0)
    assert asked == {"view": DEFAULT_VIEW, "effort": DEFAULT_EFFORT, "model": MODEL}


def test_a_misread_no_check_sees_sends_a_digital_claim_to_a_person(monkeypatch):
    first = misread(CLEAN, lambda raw: raw["patient"].__setitem__("account_number", "FHH12345"))
    monkeypatch.setattr(pipeline, "extract_claim", lambda *a, **k: _extraction(CLEAN, first))
    result = pipeline.process_claim(FakeClient(), CLEAN, audit_rate=0.0)
    assert result.decision == REVIEW and result.review.confidence["patient.account_number"] == LOW


def test_a_scanned_claim_gets_a_second_reading(monkeypatch):
    monkeypatch.setattr(pipeline, "extract_claim", lambda *a, **k: _extraction(SCANNED, printed(SCANNED)))
    client = PartsClient(perfect_replies(SCANNED))
    result = pipeline.process_claim(client, SCANNED, audit_rate=0.0)
    assert len(client.requests) == 2 and result.decision == ACCEPT
    assert result.cost > 0.06  # the second reading is paid


def test_an_unreadable_claim_goes_to_a_person(monkeypatch):
    failed = ExtractionResult(CLEAN, "pdf", error="the reply was cut off")
    monkeypatch.setattr(pipeline, "extract_claim", lambda *a, **k: failed)
    result = pipeline.process_claim(FakeClient(), CLEAN)
    assert result.decision == REVIEW and "could not be read" in result.review.items[0].reason


def test_the_review_sheet_shows_each_item_with_its_box(tmp_path):
    claim = load_answer_key(PRINTED_ERRORS)
    review = review_claim(claim, run_checks(claim), [], text_layer(PRINTED_ERRORS))
    sheet = pipeline.write_review_sheet(PRINTED_ERRORS, review, tmp_path, form=CMS1500)
    text = sheet.read_text(encoding="utf-8")
    assert "claim problem" in text and "insured.id" in text
    assert len(list(tmp_path.glob("*.png"))) >= 3  # box 1a, box 28, and the charges column
    accepted = review_claim(load_answer_key(CLEAN), [], [], text_layer(CLEAN))
    assert pipeline.write_review_sheet(CLEAN, accepted, tmp_path / "clean", form=CMS1500) is None


def test_box_of():
    assert pipeline.box_of("insured.id", 1) == ("1a", 0)
    assert pipeline.box_of("total_charge", 2) == ("28", 1)
    assert pipeline.box_of("diagnosis_codes[3]", 1) == ("21", 0)
    assert pipeline.box_of("service_lines[7].units", 2) == ("24:units", 1)
    assert page_count(str(pdf_path(TWO_PAGE_SCAN))) == 2


def test_a_saved_second_reading_replays_to_the_same_evidence():
    from evals.review_eval import ReplayClient
    evidence, _ = second(TWO_PAGE_SCAN)
    saved = {"served_model": evidence.served_model, "input_tokens": evidence.input_tokens,
             "output_tokens": evidence.output_tokens, "answers": evidence.answers, "error": None}
    replayed = second_reading(ReplayClient(saved), TWO_PAGE_SCAN)
    assert replayed.claim == evidence.claim and replayed.error is None
    assert replayed.cost == pytest.approx(evidence.cost)


def test_a_review_sheet_counts_its_items_in_plain_english():
    from types import SimpleNamespace
    one, two = SimpleNamespace(items=["a"], low=["x", "y"]), SimpleNamespace(items=["a", "b"], low=[])
    assert pipeline.items_to_check(one) == "1 item to check. Values with low confidence: 2."
    assert pipeline.items_to_check(two) == "2 items to check. Values with low confidence: 0."
