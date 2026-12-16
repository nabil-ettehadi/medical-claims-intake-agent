"""Tests for Step 6 on the UB-04: the box map, the crops, and the blind re-read with its decision
rules, including the removal of a list item the first reading added. No API calls: a fake client
answers like a perfect reader (the claim as printed), or as told.
"""

import copy
import json
from types import SimpleNamespace

import pypdfium2 as pdfium
import pytest

from intake import reread_ub04
from intake.checks import UNREADABLE, Flag
from intake.checks_ub04 import run_ub04_checks
from intake.config import dev_ub04_claim_ids, ground_truth_path, has_text_layer, pdf_path
from intake.crops import crop_dpi, crop_rect, fits
from intake.form_layout import PAGE_H, PAGE_W
from intake.form_layout_ub04 import BOXES, LINES, LINES_PER_PAGE, region
from intake.normalize_ub04 import to_ub04_claim
from intake.raw_schema_ub04 import RawUb04Claim
from intake.reread import MISSING, FlagOutcome
from intake.reread_ub04 import (HEADER_ITEMS, LISTS, MONEY_COLUMNS, REMOVED, _target, apply_answers, decide_flag,
                                filled_raw, plan_items, plan_reread, reread_ub04_claim, value_at)
from intake.schema_ub04 import load_ub04_answer_key
from intake.step6_run_reread_ub04 import grade, harmed
from tests.test_normalize_ub04 import printed_as_on_form
from tests.test_reread import _moved

INPATIENT = "claim_0059"      # digital, 0111, 1 page
PRINTED_ERRORS = "claim_0053"  # printed with a missing insured ID and room units that don't fill the stay
OUTPATIENT = "claim_0023"     # 0131: FL69 blank, FL70 S01.81XA, FL81CC B3 282N00000X
TWO_PAGES = "claim_0055"      # digital, 2 pages
FAX = "claim_0216"            # fax, 2 pages
IMAGING = "claim_0110"        # 0131, one CT scan (70450), a referring doctor (DN) in FL78
TWO_ROOMS = "claim_0090"      # 0111, room lines 0120 (2 days) and 0200 (1 day), a 3-day stay


def printed(claim_id: str) -> dict:
    """The claim exactly as printed on the form, in the raw (as-read) format."""
    fields = json.loads(ground_truth_path(claim_id).read_text(encoding="utf-8"))["fields"]
    return printed_as_on_form(fields).model_dump()


# =============================================================================
# 1. The box map: every printed value lies inside its box (digital dev claims)
# =============================================================================


def _where(raw: dict, n_pages: int) -> list[tuple[str, int, str]]:
    """(box, page, printed text) for the typed values of one claim."""
    h, ln = raw["header"], raw["lines"]
    one = {"1": ["billing_provider_name", "billing_provider_street", "billing_provider_city_state_zip",
                 "billing_provider_phone"],
           "3a": ["patient_control_number"], "3b": ["medical_record_number"], "4": ["type_of_bill"],
           "5": ["federal_tax_id"], "6": ["statement_from", "statement_through"], "8": ["patient_name"],
           "9": ["patient_street", "patient_city", "patient_state", "patient_zip"],
           "10-17": ["patient_date_of_birth", "patient_sex", "admission_date", "admission_hour", "admission_type",
                     "admission_point_of_origin", "discharge_hour", "patient_discharge_status"],
           "56": ["billing_provider_npi"], "66-67": ["principal_diagnosis_code", "principal_diagnosis_poa"],
           "69": ["admitting_diagnosis"], "71": ["pps_code"],
           "74": ["principal_procedure_code", "principal_procedure_date"],
           "76": ["attending_npi", "attending_last", "attending_first"],
           "77": ["operating_npi", "operating_last", "operating_first"]}
    out = [(box, 0, h[key]) for box, keys in one.items() for key in keys]
    for name, box in LISTS.items():
        out += [(box.box_of(k), 0, value) for k, item in enumerate(h[name]) for value in item.values()]
    for i, line in enumerate(ln["service_lines"]):
        out += [("lines", i // LINES_PER_PAGE, value) for value in line.values()]
    out += [("lines", n_pages - 1, ln[key]) for key in ("total_dollars", "total_cents", "total_non_covered_dollars")]
    return [(box, page, text) for box, page, text in out if text.strip()]


def test_every_printed_value_lies_inside_its_box():
    claim_ids = [c for c in dev_ub04_claim_ids() if has_text_layer(c)]
    misplaced, checked = [], 0
    for claim_id in claim_ids:
        pdf = pdfium.PdfDocument(str(pdf_path(claim_id)))
        texts = {}
        for box, page, text in _where(printed(claim_id), len(pdf)):
            if (box, page) not in texts:
                r = region(box)
                bounded = pdf[page].get_textpage().get_text_bounded(left=r.x0, bottom=PAGE_H - r.bottom,
                                                                    right=r.x1, top=PAGE_H - r.top)
                texts[(box, page)] = "".join(bounded.split())  # spacing differs; compare without it
            checked += 1
            if "".join(text.split()) not in texts[(box, page)]:
                misplaced.append((claim_id, box, page, text))
        pdf.close()
    assert len(claim_ids) == 24 and checked > 2400 and not misplaced


def test_template_matches_the_page_size_of_every_dev_claim():
    for claim_id in dev_ub04_claim_ids():
        pdf = pdfium.PdfDocument(str(pdf_path(claim_id)))
        assert all(tuple(round(v) for v in page.get_size()) == (PAGE_W, PAGE_H) for page in pdf), claim_id
        pdf.close()


def test_boxes_lie_on_the_page():
    for r in [*BOXES.values(), LINES]:
        assert 0 <= r.x0 < r.x1 <= PAGE_W and 0 <= r.top < r.bottom <= PAGE_H


def test_every_question_names_a_box_on_the_map():
    assert {box for box, _, _, _ in HEADER_ITEMS.values()} <= set(BOXES) | {"lines"}
    assert {box.box_of(k) for box in LISTS.values() for k in range(box.slots)} <= set(BOXES)


def _drawn(fields: dict, monkeypatch) -> tuple[list, list]:
    """What the form's drawing code puts on page 1 of a claim: (labels, values), each a list of
    (text, x, baseline) in points from the top-left."""
    import io

    from reportlab.pdfgen.canvas import Canvas

    from generator.render import ub04 as render
    labels, values = [], []

    class Recorder(render.Sheet):
        def label(self, x, top, text, size=5.0, bold=False):
            labels.append((text, x, top + size))
            super().label(x, top, text, size, bold)

        def text(self, x, baseline_top, s, *args, **kwargs):
            if s not in (None, ""):
                values.append((str(s), x, baseline_top))
            super().text(x, baseline_top, s, *args, **kwargs)

    monkeypatch.setattr(render, "Sheet", Recorder)
    render.draw_page(Canvas(io.BytesIO(), pagesize=(PAGE_W, PAGE_H)), fields, fields["service_lines"][:LINES_PER_PAGE],
                     1, 1, True)
    return labels, values


def _label_of(labels: list, x: float, baseline: float, wanted) -> str:
    """The label of the box a value is drawn in: the nearest label (`wanted(text)` true) at its left
    and on or above its line; the nearest line first, then the nearest to the left."""
    return min((baseline - lb, x - lx, text) for text, lx, lb in labels
               if wanted(text) and lx <= x and lb <= baseline + 1)[2]


def _every_slot_filled(fields: dict) -> dict:
    """A claim's fields with every list filled to its last slot, with values found nowhere else."""
    fields = copy.deepcopy(fields)
    fields["value_codes"] = [{"code": f"Q{k}", "amount": 1.0 + k} for k in range(LISTS["value_codes"].slots)]
    fields["payers"] = [{**fields["payers"][0], "name": f"PAYER NUMBER {k}"} for k in range(3)]
    fields["insureds"] = [{**fields["insureds"][0], "unique_id": f"UNIQUEID{k}"} for k in range(3)]
    fields["other_diagnoses"] = [{"code": f"Z{k:02d}.9", "poa": "Y"} for k in range(LISTS["other_diagnoses"].slots)]
    fields["other_procedures"] = [{"code": f"0PROC{k}", "date": "2026-01-02"} for k in range(5)]
    fields["other_providers"] = [{"qualifier": "DN", "npi": f"99999999{k:02d}", "last": "X", "first": "Y"}
                                 for k in range(2)]
    return fields


def test_every_slot_label_in_the_questions_is_the_label_printed_on_that_box(monkeypatch):
    from generator.render.common import nodot
    dx_labels = set("ABCDEFGHIJKLMNOPQ") | {"67"}
    physicians = region("78").__class__("", region("78").x0, region("78").top, region("79").x1, region("79").bottom)
    # list -> (where it is, the value to find, which labels count, the label printed for slot `label`)
    lists = {
        "value_codes": (region("39-41"), lambda item: item["code"], None, None),
        "payers": (region("50-55"), lambda item: item["name"], lambda t: t in ("A", "B", "C"), lambda lb: lb),
        "insureds": (region("58-62"), lambda item: item["unique_id"], lambda t: t in ("A", "B", "C"), lambda lb: lb),
        "other_diagnoses": (region("66-67"), lambda item: nodot(item["code"]), lambda t: t in dx_labels,
                            lambda lb: lb),
        "other_procedures": (region("74"), lambda item: item["code"], lambda t: t.endswith("PROCEDURE"),
                             lambda lb: f"{lb}. OTHER PROCEDURE"),
        "other_providers": (physicians, lambda item: item["npi"],
                            lambda t: t.endswith(("ATTENDING", "OPERATING", "OTHER")), lambda lb: f"{lb} OTHER"),
    }
    digital = [c for c in dev_ub04_claim_ids() if has_text_layer(c)]
    claims = [json.loads(ground_truth_path(c).read_text(encoding="utf-8"))["fields"] for c in digital]
    claims.append(_every_slot_filled(claims[0]))
    for n, fields in enumerate(claims):
        labels, values = _drawn(fields, monkeypatch)
        for name, (r, value_of, wanted, printed_label) in lists.items():
            for k, item in enumerate(fields[name]):
                if not value_of(item):
                    continue
                at = [(x, b) for text, x, b in values
                      if text == value_of(item) and r.x0 <= x <= r.x1 and r.top <= b <= r.bottom
                      and (name != "value_codes" or (x - 288) % 102 < 22)]  # a code, not cents: CODE is 22 pt
                assert len(at) == 1, (n, name, k, at)
                x, b = at[0]
                expected = LISTS[name].labels.split()[k]
                if name == "value_codes":  # 39 to 41 over the columns, a to d at the left of the rows
                    column = _label_of(labels, x, b, lambda t: t.endswith("VALUE CODES"))[:2]
                    row = _label_of(labels, x, b, lambda t: t in ("a", "b", "c", "d"))
                    assert column + row == expected, (n, name, k)
                else:
                    assert _label_of(labels, x, b, wanted) == printed_label(expected), (n, name, k)
        if n == len(claims) - 1:  # the made-up claim: every slot of every list was checked
            assert all(len(fields[name]) == LISTS[name].slots for name in lists)


# =============================================================================
# 2. Crops: margins that survive a scan, and sizes the API won't shrink
# =============================================================================

ALL_BOXES = [*BOXES, "lines"]


@pytest.mark.parametrize("box", ALL_BOXES)
def test_scan_margin_covers_the_worst_turn_shift_and_scale(box):
    from intake.crops import MAX_SCALE, MAX_SHIFT_IN, MAX_SKEW_DEG
    r = region(box)
    left, top, right, bottom = crop_rect(r, scanned=True)
    shift = MAX_SHIFT_IN * 72
    for angle in (-MAX_SKEW_DEG, 0, MAX_SKEW_DEG):
        for dx in (-shift, shift):
            for dy in (-shift, shift):
                for scale in (1 - MAX_SCALE, 1 + MAX_SCALE):
                    for x in (r.x0, r.x1):
                        for y in (r.top, r.bottom):
                            nx, ny = _moved(x, y, angle, dx, dy, scale)
                            assert left <= nx <= right and top <= ny <= bottom


@pytest.mark.parametrize("scanned", [False, True])
def test_every_crop_is_sharp_and_within_the_api_image_limits(scanned):
    for box in ALL_BOXES:
        rect = crop_rect(region(box), scanned)
        dpi = crop_dpi(rect)
        w, h = round((rect[2] - rect[0]) / 72 * dpi), round((rect[3] - rect[1]) / 72 * dpi)
        assert fits(w, h) and dpi == 300, (box, dpi)  # even the whole table fits at full resolution


# =============================================================================
# 3. From a flagged value to a question
# =============================================================================


@pytest.mark.parametrize("path, target", [
    ("billing_provider.address.zip", ("header", "billing_provider")),
    ("billing_provider.npi", ("header", "billing_provider.npi")),  # FL56, not FL1
    ("patient.name.last", ("header", "patient.name")),
    ("statement_period.from", ("header", "statement_period")),
    ("admitting_diagnosis", ("header", "admitting_diagnosis")),
    ("principal_diagnosis.poa", ("header", "principal_diagnosis")),
    ("principal_procedure", ("header", "principal_procedure")),
    ("operating_provider", ("header", "operating_provider")),
    ("total_charges", ("header", "total_charges")),
    ("other_diagnoses[4].code", ("item", "other_diagnoses", 4)),
    ("other_procedures[0]", ("item", "other_procedures", 0)),
    ("other_providers[1].npi", ("item", "other_providers", 1)),
    ("value_codes[11].amount", ("item", "value_codes", 11)),
    ("value_codes[12].amount", None),  # a 13th value code cannot be on the form
    ("value_codes", ("list", "value_codes")),
    ("payers", ("list", "payers")),
    ("other_providers", None),  # FL78 and FL79 are two boxes: asked one by one
    ("service_lines[23].total_charges", ("column", "total", 1)),
    ("service_lines[0].modifiers", ("column", "hcpcs_rate", 0)),
    ("service_lines[3].hcpcs_rate", ("column", "hcpcs_rate", 0)),  # where a conversion problem points
    ("service_lines[0].line_number", None),  # numbered by code, not read
    ("service_lines", None),
])
def test_flagged_path_to_question(path, target):
    assert _target(path) == target


def first_raw(claim_id: str) -> tuple[dict, int]:
    return filled_raw(printed(claim_id)), len(pdfium.PdfDocument(str(pdf_path(claim_id))))


def test_a_total_flag_asks_line_23_on_the_last_page_and_every_charge_page_by_page():
    raw, n_pages = first_raw(TWO_PAGES)
    n_lines = len(raw["lines"]["service_lines"])
    assert n_pages == 2 and LINES_PER_PAGE < n_lines
    flag = Flag("total", ["total_charges"] + [f"service_lines[{i}].total_charges" for i in range(n_lines)], "")
    items = plan_items([flag], raw, n_pages)
    assert [(i.target, i.box, i.page, i.rows) for i in items] == [
        (("header", "total_charges"), "lines", 1, 0),
        (("column", "total", 0), "lines", 0, LINES_PER_PAGE),
        (("column", "total", 1), "lines", 1, n_lines - LINES_PER_PAGE),
    ]


def test_asking_a_whole_list_replaces_its_items():
    raw, n_pages = first_raw(TWO_PAGES)
    flags = [Flag("code_shapes", ["value_codes[1].code"], ""), Flag("order", ["value_codes"], "")]
    assert [i.target for i in plan_items(flags, raw, n_pages)] == [("list", "value_codes")]


def test_the_questions_name_the_neighbouring_box():
    raw, n_pages = first_raw(OUTPATIENT)
    flags = [Flag("x", [path], "") for path in ("admitting_diagnosis", "principal_diagnosis.poa",
                                                 "other_diagnoses[0].code", "other_providers[0].npi",
                                                 "operating_provider")]
    what = {item.target: item.what for item in plan_items(flags, raw, n_pages)}
    assert "Box 70 PATIENT REASON DX" in what[("header", "admitting_diagnosis")]
    assert "Box 66 (DX)" in what[("header", "principal_diagnosis")]
    assert "Box 66 (DX)" in what[("item", "other_diagnoses", 0)]
    assert "Box 81CC" in what[("item", "other_providers", 0)] and "row labelled 78" in what[
        ("item", "other_providers", 0)]
    assert "78 and 79 OTHER" in what[("header", "operating_provider")]


def test_a_column_is_asked_for_all_22_rows_with_their_numbers():
    raw, n_pages = first_raw(INPATIENT)
    item, = plan_items([Flag("x", ["service_lines[2].units"], "")], raw, n_pages)
    assert item.target == ("column", "units", 0) and item.rows == len(raw["lines"]["service_lines"])
    assert "exactly 22 items" in item.what and "row number" in item.what


# =============================================================================
# 4. The re-read with a fake client
# =============================================================================


def truthful_answers(plan, raw: dict) -> dict:
    """What a perfect re-reader answers: each item as printed in `raw` (filled_raw of the form)."""
    answers = {}
    for k, item in enumerate(plan.items, start=1):
        kind = item.target[0]
        if kind == "header":
            _, part, keys, _ = HEADER_ITEMS[item.target[1]]
            value = raw[part][keys[0]] if len(keys) == 1 else {key: raw[part][key] for key in keys}
        elif kind == "list":
            value = raw["header"][item.target[1]]
        elif kind == "item":
            _, name, index = item.target
            items = raw["header"][name]
            value = items[index] if index < len(items) else {key: "" for key in LISTS[name].item_type.model_fields}
        else:
            _, column, page = item.target
            lines = raw["lines"]["service_lines"][page * LINES_PER_PAGE:(page + 1) * LINES_PER_PAGE]
            value = []
            for row in range(LINES_PER_PAGE):
                line = lines[row] if row < len(lines) else None
                if column in MONEY_COLUMNS:
                    value.append({"row": str(row + 1), "dollars": line[f"{column}_dollars"] if line else "",
                                  "cents": line[f"{column}_cents"] if line else ""})
                else:
                    value.append({"row": str(row + 1), "value": line[column] if line else ""})
        answers[f"item_{k}"] = value
    return answers


class FakeClient:
    """Stands in for anthropic.Anthropic(): returns a fixed reply text."""

    def __init__(self, text: str = "{}", stop_reason: str = "end_turn"):
        self.text, self.stop_reason, self.requests = text, stop_reason, []
        self.beta = self.messages = self

    def create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(model=request["model"], stop_reason=self.stop_reason,
                               usage=SimpleNamespace(input_tokens=2_000, output_tokens=300),
                               content=[SimpleNamespace(type="text", text=self.text)])


def first_reading(raw: dict):
    claim, problems = to_ub04_claim(RawUb04Claim.model_validate(raw))
    return claim, problems, run_ub04_checks(claim, problems)


def reread_with(claim_id: str, raw: dict, answer_raw: dict | None = None, edit=None, **fake):
    """Re-read the first reading `raw`; the fake client answers as printed in `answer_raw` (default: the
    real claim), then `edit` may change the answers."""
    claim, problems, flags = first_reading(raw)
    plan = plan_reread(claim_id, flags, raw)
    answers = truthful_answers(plan, filled_raw(answer_raw or printed(claim_id)))
    if edit:
        edit(plan, answers)
    client = FakeClient(fake.pop("text", None) or json.dumps(answers), **fake)
    return reread_ub04_claim(client, claim_id, raw, claim, problems, flags), client


def misread(claim_id: str, change) -> dict:
    raw = printed(claim_id)
    change(raw)
    return raw


def statuses(result) -> list[tuple[str, str]]:
    return [(o.flag.rule, o.status) for o in result.outcomes]


def test_errors_printed_on_the_claim_are_confirmed_and_kept():
    result, _ = reread_with(PRINTED_ERRORS, printed(PRINTED_ERRORS))
    assert statuses(result) == [("required", "confirmed"), ("room_days", "confirmed"), ("room_days", "confirmed")]
    assert result.claim == load_ub04_answer_key(PRINTED_ERRORS)  # nothing "fixed"
    assert [f.rule for f in result.flags] == ["required", "room_days", "room_days"]  # the flags stay for a person


def test_fl70_read_as_the_admitting_diagnosis_is_fixed():
    raw = misread(OUTPATIENT, lambda r: r["header"].update(admitting_diagnosis="S0181XA"))
    result, _ = reread_with(OUTPATIENT, raw)
    assert statuses(result) == [("inpatient_boxes", "changed")]
    assert result.claim == load_ub04_answer_key(OUTPATIENT) and result.flags == []


def test_an_extra_diagnosis_at_the_end_is_removed():
    raw = misread(INPATIENT, lambda r: r["header"]["other_diagnoses"].append({"code": "0", "poa": ""}))
    result, _ = reread_with(INPATIENT, raw)
    assert statuses(result) == [("diagnosis_format", "changed")]
    assert result.outcomes[0].second == {f"other_diagnoses[{len(printed(INPATIENT)['header']['other_diagnoses'])}]"
                                         ".code": REMOVED}
    assert result.claim == load_ub04_answer_key(INPATIENT) and result.flags == []


def test_fl81cc_read_as_an_other_physician_is_removed():
    def change(r):
        r["header"]["other_providers"].append({"qualifier": "B3", "npi": "282N00000X", "last": "", "first": ""})
    raw = misread(OUTPATIENT, change)
    result, _ = reread_with(OUTPATIENT, raw)
    assert {rule for rule, status in statuses(result)} == {"npi", "other_provider_qualifier"}
    assert {status for _, status in statuses(result)} == {"changed"}
    assert result.claim == load_ub04_answer_key(OUTPATIENT) and result.flags == []


def test_a_box_read_from_a_neighbour_and_blank_on_the_form_becomes_blank_as_a_whole():
    def change(r):  # FL81CC's taxonomy code read as the principal procedure of an outpatient bill
        r["header"].update(principal_procedure_code="282N00000X")
    raw = misread(OUTPATIENT, change)
    result, _ = reread_with(OUTPATIENT, raw)
    assert statuses(result) == [("procedure_format", "changed"), ("inpatient_boxes", "changed")]
    assert result.outcomes[0].second == {"principal_procedure.code": None}
    assert result.claim.principal_procedure is None and result.claim == load_ub04_answer_key(OUTPATIENT)


def test_fl78_read_as_the_operating_physician_is_cleared():
    def change(r):  # FL78's referring doctor copied into FL77
        doctor = r["header"]["other_providers"][0]
        r["header"].update(operating_npi=doctor["npi"], operating_last=doctor["last"], operating_first=doctor["first"])
    raw = misread(IMAGING, change)
    assert [f.rule for f in first_reading(raw)[2]] == ["operating_physician"]
    result, _ = reread_with(IMAGING, raw)
    assert statuses(result) == [("operating_physician", "changed")]
    assert result.claim.operating_provider is None and result.claim == load_ub04_answer_key(IMAGING)


def test_two_extra_items_at_the_end_are_both_removed():
    def change(r):
        r["header"]["other_diagnoses"] += [{"code": "0", "poa": ""}, {"code": "0 ", "poa": " "}]  # spaces: blank
    raw = misread(INPATIENT, change)
    result, _ = reread_with(INPATIENT, raw)
    assert statuses(result) == [("diagnosis_format", "changed"), ("diagnosis_format", "changed")]
    assert result.claim == load_ub04_answer_key(INPATIENT) and result.flags == []


def test_a_box_answered_with_spaces_only_is_blank():
    raw = misread(INPATIENT, lambda r: r["header"]["other_diagnoses"].append({"code": "0", "poa": ""}))

    def spaces(plan, answers):
        answers["item_1"] = {"code": "  ", "poa": " "}
    result, _ = reread_with(INPATIENT, raw, edit=spaces)
    assert statuses(result) == [("diagnosis_format", "changed")] and result.claim == load_ub04_answer_key(INPATIENT)


def test_a_value_inside_a_box_blank_on_the_form_clears_the_whole_box():
    raw = misread(OUTPATIENT, lambda r: r["header"].update(operating_npi="1234567890"))  # FL77 is blank
    assert [(f.rule, f.paths) for f in first_reading(raw)[2]] == [("npi", ["operating_provider.npi"])]
    result, _ = reread_with(OUTPATIENT, raw)
    assert statuses(result) == [("npi", "changed")]
    assert result.claim.operating_provider is None and result.claim == load_ub04_answer_key(OUTPATIENT)


def test_an_item_flag_is_answered_by_asking_its_whole_list():
    def change(r):  # value codes out of order (D5 before A8), and a code read short
        codes = r["header"]["value_codes"]
        codes[1], codes[3] = codes[3], codes[1]
        codes[1]["code"] = "D"
    raw = misread(TWO_PAGES, change)
    flags = first_reading(raw)[2]
    assert {f.rule for f in flags} == {"code_shapes", "order"}
    result, _ = reread_with(TWO_PAGES, raw)
    assert {status for _, status in statuses(result)} == {"changed"}
    assert result.claim == load_ub04_answer_key(TWO_PAGES) and result.flags == []


def test_a_conversion_problem_in_a_removed_item_goes_with_it():
    raw = misread(INPATIENT, lambda r: r["header"]["other_procedures"].append({"code": "0", "date": "1X"}))
    assert [f.rule for f in first_reading(raw)[2]] == [UNREADABLE, "procedure_format"]
    result, _ = reread_with(INPATIENT, raw)
    assert statuses(result) == [(UNREADABLE, "changed"), ("procedure_format", "changed")]
    assert result.claim == load_ub04_answer_key(INPATIENT) and result.flags == []


def test_a_removal_that_would_take_away_a_value_no_check_flagged_goes_to_a_person():
    raw = misread(INPATIENT, lambda r: r["header"]["value_codes"].append(
        {"code": "8X", "amount_dollars": "X", "amount_cents": ""}))  # only the amount is flagged
    assert [f.rule for f in first_reading(raw)[2]] == [UNREADABLE]
    result, _ = reread_with(INPATIENT, raw)
    assert statuses(result) == [(UNREADABLE, "unstable")] and result.claim == first_reading(raw)[0]


def test_a_whole_list_read_shorter_goes_to_a_person():
    raw = misread(INPATIENT, lambda r: r["header"]["value_codes"].append(
        {"code": "0", "amount_dollars": "X", "amount_cents": ""}))
    flags = first_reading(raw)[2]
    assert [f.rule for f in flags] == [UNREADABLE, "code_shapes", "order"]
    result, client = reread_with(INPATIENT, raw)
    assert len(client.requests[0]["output_config"]["format"]["schema"]["properties"]) == 1  # the whole list
    assert {status for _, status in statuses(result)} == {"unstable"} and result.claim == first_reading(raw)[0]


def test_a_whole_list_read_empty_goes_to_a_person():
    def swap(r):  # D5 before A8: out of order, so the whole list is asked
        codes = r["header"]["value_codes"]
        codes[1], codes[3] = codes[3], codes[1]
    raw = misread(TWO_PAGES, swap)

    def empty(plan, answers):
        answers["item_1"] = []
    result, _ = reread_with(TWO_PAGES, raw, edit=empty)
    assert statuses(result) == [("order", "unstable")] and result.claim == first_reading(raw)[0]


def _blank_answer(target):
    """An edit for reread_with: the answer to the question about `target` comes back blank."""
    def edit(plan, answers):
        k = next(k for k, item in enumerate(plan.items, 1) if item.target == target)
        value = answers[f"item_{k}"]
        if isinstance(value, dict):
            answers[f"item_{k}"] = {key: "" for key in value}
        elif isinstance(value, list):
            answers[f"item_{k}"] = [{key: (v if key == "row" else "") for key, v in row.items()} for row in value]
        else:
            answers[f"item_{k}"] = ""
    return edit


def test_a_printed_error_read_blank_by_mistake_is_not_fixed():
    # claim_0053's room units are printed wrong; a re-read that misses one of them makes the room
    # check go quiet (nothing to add up), but the units are required: "required" fires instead.
    result, _ = reread_with(PRINTED_ERRORS, printed(PRINTED_ERRORS), edit=_blank_answer(("column", "units", 0)))
    assert statuses(result) == [("required", "confirmed"), ("room_days", "unstable"), ("room_days", "unstable")]
    assert result.claim == load_ub04_answer_key(PRINTED_ERRORS)


def test_a_physician_row_read_blank_by_mistake_keeps_the_names():
    raw = misread(INPATIENT, lambda r: r["header"].update(attending_npi="1234567890"))  # fails the check digit
    assert [(f.rule, f.paths) for f in first_reading(raw)[2]] == [("npi", ["attending_provider.npi"])]
    result, _ = reread_with(INPATIENT, raw, edit=_blank_answer(("header", "attending_provider")))
    assert statuses(result) == [("npi", "unstable")] and result.claim == first_reading(raw)[0]


def test_a_box_blanked_as_a_whole_may_not_take_away_a_value_no_check_flagged(monkeypatch):
    # The same case with the "required" check left out: the second safety rule alone keeps the names.
    from intake import reread_ub04 as module
    raw = misread(INPATIENT, lambda r: r["header"].update(attending_npi="1234567890"))
    monkeypatch.setattr(module, "run_ub04_checks",
                        lambda claim, problems: [f for f in run_ub04_checks(claim, problems) if f.rule != "required"])
    result, _ = reread_with(INPATIENT, raw, edit=_blank_answer(("header", "attending_provider")))
    assert statuses(result) == [("npi", "unstable")] and result.claim == first_reading(raw)[0]


def test_a_change_must_hold_on_the_final_claim_too():
    # The first reading moved the room units up a row: line 1 got line 0's units (no check sees it:
    # its rate was missed too), line 0 is blank. The re-read of the units column gets both right, and
    # on the second reading the rooms add up; but the final claim takes only the flagged value, and
    # there 2 + 2 room days don't fill a 3-day stay. The right value alone leaves the claim wrong.
    def shift(r):
        lines = r["lines"]["service_lines"]
        lines[0]["units"], lines[1]["units"], lines[1]["hcpcs_rate"] = "", lines[0]["units"], ""
    raw = misread(TWO_ROOMS, shift)
    assert [(f.rule, f.paths) for f in first_reading(raw)[2]] == [("required", ["service_lines[0].units"])]
    result, _ = reread_with(TWO_ROOMS, raw)
    assert statuses(result) == [("required", "unstable")] and result.claim == first_reading(raw)[0]

    def shift_with_rate(r):  # with the rate read, the rate check flags line 1 as well: both fixed
        lines = r["lines"]["service_lines"]
        lines[0]["units"], lines[1]["units"] = "", lines[0]["units"]
    result, _ = reread_with(TWO_ROOMS, misread(TWO_ROOMS, shift_with_rate))
    assert statuses(result) == [("required", "changed"), ("rate", "changed")]
    assert result.claim == load_ub04_answer_key(TWO_ROOMS) and result.flags == []


def test_an_item_is_never_removed_from_the_middle_of_a_list():
    # Two extra diagnoses at the end, both blank on the form; the second one's flag is not changed
    # (its POA is flagged too, and that answer is made unusable), so the first may not go either:
    # the second would move up into its slot.
    def change(r):
        r["header"]["other_diagnoses"] += [{"code": "0", "poa": ""}, {"code": "0", "poa": "X"}]
    raw = misread(INPATIENT, change)
    rules = [(f.rule, f.paths) for f in first_reading(raw)[2]]
    n = len(printed(INPATIENT)["header"]["other_diagnoses"])
    assert (f"other_diagnoses[{n}].code" in str(rules)) and (f"other_diagnoses[{n + 1}].poa" in str(rules))
    result, _ = reread_with(INPATIENT, raw)
    assert {status for _, status in statuses(result)} == {"changed"}  # all blank on the form: both go
    assert result.claim == load_ub04_answer_key(INPATIENT)

    from intake import reread_ub04 as module
    first = first_reading(raw)[0].model_dump(mode="json")
    second = copy.deepcopy(first)
    del second["other_diagnoses"][n:]
    outcomes = [FlagOutcome(Flag("diagnosis_format", [f"other_diagnoses[{n}].code"], ""), "changed", {}, {}),
                FlagOutcome(Flag("poa", [f"other_diagnoses[{n + 1}].poa"], ""), "unstable", {}, {}),
                FlagOutcome(Flag("diagnosis_format", [f"other_diagnoses[{n + 1}].code"], ""), "changed", {}, {})]
    removed = {("other_diagnoses", n), ("other_diagnoses", n + 1)}
    final, _, gone, not_applied = module.apply_changes(first, second, outcomes, removed)
    assert not_applied == {2}  # item n+1 has a flag that was not changed: it stays
    outcomes[2].status = "unstable"
    final, _, gone, not_applied = module.apply_changes(first, second, outcomes, removed)
    assert not_applied == {0}  # now item n is in the middle: it stays too


def test_an_item_with_another_flag_that_was_not_changed_stays():
    # Both checks point at the same code; one is changed, the other is not: the item stays.
    from intake import reread_ub04 as module
    first = {"other_diagnoses": [{"code": "I10", "poa": "Y"}, {"code": "0", "poa": ""}]}
    second = {"other_diagnoses": [{"code": "I10", "poa": "Y"}]}
    path = "other_diagnoses[1].code"
    outcomes = [FlagOutcome(Flag("diagnosis_format", [path], ""), "changed", {}, {}),
                FlagOutcome(Flag("other", [path], ""), "unstable", {}, {})]
    removed = {("other_diagnoses", 1)}
    assert module.apply_changes(first, second, outcomes, removed)[3] == {0}
    outcomes[1].status = "changed"
    final, _, gone, not_applied = module.apply_changes(first, second, outcomes, removed)
    assert not_applied == set() and gone == removed and final == second


def test_blank_rows_of_the_first_reading_do_not_shift_the_questions():
    def change(r):  # a blank row in the raw list (dropped by the converter), then an extra item
        r["header"]["other_diagnoses"] += [{"code": "", "poa": ""}, {"code": "0", "poa": ""}]
    raw = misread(INPATIENT, change)
    result, _ = reread_with(INPATIENT, raw)
    assert statuses(result) == [("diagnosis_format", "changed")] and result.claim == load_ub04_answer_key(INPATIENT)


def test_value_at():
    assert value_at({"principal_procedure": None}, "principal_procedure.code") == ("principal_procedure", None)
    assert value_at({"a": [{"b": 1}]}, "a[0].b") == ("a[0].b", 1)
    assert value_at({"a": [{"b": 1}]}, "a[1].b") == ("a[1].b", MISSING)  # no such item
    assert value_at({"x": {"name": None}}, "x.name.last") == ("x.name", None)


def test_a_blank_box_in_the_middle_of_a_list_goes_to_a_person():
    def change(r):  # two items added after the real ones: only the first is flagged
        r["header"]["other_diagnoses"] += [{"code": "0", "poa": ""}, {"code": "R51", "poa": "Y"}]
    raw = misread(INPATIENT, change)
    result, _ = reread_with(INPATIENT, raw)
    assert statuses(result) == [("diagnosis_format", "not re-read")]  # slot blank, but R51 comes after it
    assert result.claim == first_reading(raw)[0]  # nothing removed, nothing changed


def test_a_list_item_that_is_on_the_form_is_never_removed_by_a_blank_answer_in_the_middle():
    raw = filled_raw(printed(TWO_PAGES))
    items = [reread_ub04.list_item("other_diagnoses", 0)]
    answers = SimpleNamespace(item_1=LISTS["other_diagnoses"].item_type(code="", poa=""))
    second, failed, removed = apply_answers(raw, items, answers)
    assert len(raw["header"]["other_diagnoses"]) > 1  # item 0 has items after it
    assert removed == set() and failed == {("item", "other_diagnoses", 0)} and second == raw


def test_a_misread_line_charge_is_fixed_through_the_total_check():
    raw = misread(INPATIENT, lambda r: r["lines"]["service_lines"][2].update(total_dollars="706"))  # 760.38
    result, _ = reread_with(INPATIENT, raw)
    assert statuses(result) == [("total", "changed")]
    assert result.claim == load_ub04_answer_key(INPATIENT)


def test_the_same_misread_again_is_confirmed_and_not_changed():
    raw = misread(INPATIENT, lambda r: r["lines"]["service_lines"][2].update(total_dollars="706"))
    result, _ = reread_with(INPATIENT, raw, answer_raw=raw)
    assert statuses(result) == [("total", "confirmed")] and result.claim == first_reading(raw)[0]


def test_a_new_value_that_still_fails_is_unstable_and_not_changed():
    raw = misread(INPATIENT, lambda r: r["lines"]["service_lines"][2].update(total_dollars="706"))
    other = misread(INPATIENT, lambda r: r["lines"]["service_lines"][2].update(total_dollars="700"))
    result, _ = reread_with(INPATIENT, raw, answer_raw=other)
    assert statuses(result) == [("total", "unstable")] and result.claim == first_reading(raw)[0]


def test_a_column_with_misnumbered_rows_is_not_used():
    raw = misread(INPATIENT, lambda r: r["lines"]["service_lines"][2].update(total_dollars="706"))

    def skip_a_row(plan, answers):
        k = next(k for k, item in enumerate(plan.items, 1) if item.target[0] == "column")
        answers[f"item_{k}"] = answers[f"item_{k}"][1:] + [{"row": "23", "dollars": "", "cents": ""}]
    result, _ = reread_with(INPATIENT, raw, edit=skip_a_row)
    assert statuses(result) == [("total", "not re-read")] and result.claim == first_reading(raw)[0]


def test_an_unreadable_value_is_compared_by_what_was_read():
    raw = misread(INPATIENT, lambda r: r["header"].update(statement_through="1112 6"))
    claim, problems, flags = first_reading(raw)
    assert flags[0].rule == UNREADABLE
    result, _ = reread_with(INPATIENT, raw)
    assert statuses(result) == [(UNREADABLE, "changed")]
    assert result.claim == load_ub04_answer_key(INPATIENT)


def test_an_unreadable_value_read_the_same_way_again_is_confirmed_and_another_way_unstable():
    raw = misread(INPATIENT, lambda r: r["header"].update(statement_through="1112 6"))
    result, _ = reread_with(INPATIENT, raw, answer_raw=raw)
    assert statuses(result) == [(UNREADABLE, "confirmed")]
    other = misread(INPATIENT, lambda r: r["header"].update(statement_through="1112 7"))
    result, _ = reread_with(INPATIENT, raw, answer_raw=other)
    assert statuses(result) == [(UNREADABLE, "unstable")] and result.claim == first_reading(raw)[0]


def test_the_question_is_blind():
    raw = misread(OUTPATIENT, lambda r: r["header"].update(admitting_diagnosis="S0181XA"))
    _, client = reread_with(OUTPATIENT, raw)
    request = json.dumps(client.requests[0])
    assert "S0181XA" not in request and "S01.81XA" not in request and "inpatient" not in request.lower()


def test_a_cut_off_reply_leaves_everything_to_a_person():
    raw = misread(OUTPATIENT, lambda r: r["header"].update(admitting_diagnosis="S0181XA"))
    result, _ = reread_with(OUTPATIENT, raw, stop_reason="max_tokens")
    assert statuses(result) == [("inpatient_boxes", "not re-read")] and "max_tokens" in result.error
    assert result.claim == first_reading(raw)[0]


def test_a_reply_that_breaks_the_schema_leaves_everything_to_a_person():
    raw = misread(OUTPATIENT, lambda r: r["header"].update(admitting_diagnosis="S0181XA"))
    result, _ = reread_with(OUTPATIENT, raw, text='{"item_1": 5}')
    assert statuses(result) == [("inpatient_boxes", "not re-read")] and "schema" in result.error


def test_decide_flag_with_a_removed_item():
    flag = Flag("diagnosis_format", ["other_diagnoses[2].code"], "")
    first = {"other_diagnoses": [{"code": "A"}, {"code": "B"}, {"code": "0"}]}
    second = {"other_diagnoses": [{"code": "A"}, {"code": "B"}]}
    removed = {("other_diagnoses", 2)}
    reread = {"other_diagnoses[2].code"}
    def decide(second_flags, reread, removed):
        return decide_flag(flag, first, second, second_flags, reread, removed, first_flags=[flag]).status
    assert decide([], reread, removed) == "changed"
    assert decide([], reread, set()) == "unstable"  # gone, but not removed
    assert decide([], set(), removed) == "not re-read"
    assert decide([Flag("diagnosis_format", ["other_diagnoses"], "")], reread, removed) == "unstable"


def test_decide_flag_with_a_new_flag_of_another_check_on_the_same_box():
    flag = Flag("npi", ["attending_provider.npi"], "")
    first = {"attending_provider": {"npi": "1234567890", "last": "TRAN"}}
    second = {"attending_provider": {"npi": "1234567893", "last": ""}}
    reread = {"attending_provider.npi"}

    def decide(second_flags, first_flags=(flag,)):
        return decide_flag(flag, first, second, second_flags, reread, set(), first_flags=list(first_flags)).status
    assert decide([]) == "changed"
    assert decide([Flag("required", ["attending_provider.last"], "")]) == "unstable"  # same box (FL76)
    assert decide([Flag("required", ["operating_provider.last"], "")]) == "changed"   # another box
    old = Flag("required", ["attending_provider.last"], "")
    assert decide([old], first_flags=(flag, old)) == "changed"  # it fired on the first reading too


def test_the_setup_fingerprint_covers_a_whole_list_replacing_its_slots():
    first_raw, n_pages = reread_ub04._made_up_first_reading(INPATIENT)
    whole = {("list", name) for name, box in LISTS.items() if box.box}
    plans = [{item.target for item in plan_items(flags, first_raw, n_pages)}
             for flags in reread_ub04.every_question_flags(n_pages)]
    assert any(whole <= targets and not {t for t in targets if t[0] == "item" and LISTS[t[1]].box}
               and ("item", "other_providers", 1) in targets for targets in plans)


def test_prompt_fingerprint_changes_with_any_word(monkeypatch):
    before = reread_ub04.prompt_fingerprint()
    box = LISTS["other_diagnoses"]
    monkeypatch.setitem(LISTS, "other_diagnoses", type(box)(box.item_type, box.slots, box.labels,
                                                            box.one + " ", box.all, box.box))
    assert reread_ub04.prompt_fingerprint() != before


def test_a_scanned_claim_gets_the_scan_margin_and_a_digital_one_does_not():
    for claim_id, scanned in ((FAX, True), (OUTPATIENT, False)):
        plan = reread_ub04.build_plan(claim_id, [reread_ub04.header_item("admitting_diagnosis", 1)])
        (box, page, crop), = plan.crops
        assert (box, page) == ("69", 0) and crop.rect == crop_rect(region("69"), scanned)


# =============================================================================
# 5. Saved re-reads: when they still count, replaying them, and grading
# =============================================================================


def _saved_job(tmp_path, monkeypatch, claim_id: str, first_raw: dict, *, stale_status=None):
    """A Step 6 job for `first_raw`, with its re-read saved the way the runner saves it."""
    from dataclasses import asdict

    from intake import step6_run_reread_ub04 as runner
    monkeypatch.setattr(runner, "STEP6_UB04_DIR", tmp_path)
    claim, problems, flags = first_reading(first_raw)
    record = {"raw": first_raw, "claim": claim.model_dump(mode="json"), "problems": [asdict(p) for p in problems]}
    job = runner.Job("sonnet_image_low", claim_id, record, flags)
    result, _ = reread_with(claim_id, first_raw)
    saved = {"run": job.run, "claim_id": claim_id, "error": result.error, "served_model": result.served_model,
             "input_tokens": result.input_tokens, "output_tokens": result.output_tokens, "cost": result.cost,
             "seconds": 1.0, "questions": result.questions, "answers": result.answers,
             "outcomes": [{**runner.outcome_json(o), **({"status": stale_status} if stale_status else {})}
                          for o in result.outcomes],
             "claim": result.claim.model_dump(mode="json"),
             "flags": [{"rule": f.rule, "paths": f.paths, "message": f.message} for f in result.flags]}
    runner.saved_path(job).parent.mkdir(parents=True, exist_ok=True)
    runner.saved_path(job).write_text(json.dumps(saved), encoding="utf-8")
    return runner, job


def _extra_diagnosis(r):
    r["header"]["other_diagnoses"].append({"code": "0", "poa": ""})


def test_a_saved_re_read_counts_only_if_it_answered_todays_questions(tmp_path, monkeypatch):
    runner, job = _saved_job(tmp_path, monkeypatch, INPATIENT, misread(INPATIENT, _extra_diagnosis))
    assert runner.up_to_date(job)
    flag = job.flags[0]
    job.flags = [Flag(flag.rule, flag.paths, "reworded message")]
    assert runner.up_to_date(job)  # the same box is asked: a new wording does not make it stale
    job.flags = [flag, Flag("zip_state", ["patient.address.state", "patient.address.zip"], "")]
    assert not runner.up_to_date(job)  # a new check points at a box the saved re-read never asked about
    job.flags = [flag, Flag("poa", [flag.paths[0].replace("code", "poa")], "same slot again")]
    assert runner.up_to_date(job)  # a second flag on a box already asked: the saved answers cover it
    runner.saved_path(job).unlink()
    assert not runner.up_to_date(job)  # nothing saved


def test_a_saved_re_read_is_stale_when_a_question_is_worded_differently(tmp_path, monkeypatch):
    runner, job = _saved_job(tmp_path, monkeypatch, INPATIENT, misread(INPATIENT, _extra_diagnosis))
    assert runner.up_to_date(job)
    box = LISTS["other_diagnoses"]
    monkeypatch.setitem(LISTS, "other_diagnoses", type(box)(box.item_type, box.slots, box.labels,
                                                            box.one.replace("slot", "cell"), box.all, box.box))
    assert not runner.up_to_date(job)


def test_a_saved_re_read_is_decided_again_by_todays_code(tmp_path, monkeypatch):
    runner, job = _saved_job(tmp_path, monkeypatch, INPATIENT, misread(INPATIENT, _extra_diagnosis),
                             stale_status="unstable")
    replayed = runner.current(job)
    assert [o["status"] for o in replayed["outcomes"]] == ["changed"]  # not the stale "unstable"
    assert replayed["claim"] == load_ub04_answer_key(INPATIENT).model_dump(mode="json") and replayed["flags"] == []


def test_a_saved_failure_replays_as_not_re_read(tmp_path, monkeypatch):
    runner, job = _saved_job(tmp_path, monkeypatch, INPATIENT, misread(INPATIENT, _extra_diagnosis))
    path = runner.saved_path(job)
    saved = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**saved, "answers": None, "error": "the reply was cut off"}), encoding="utf-8")
    replayed = runner.current(job)
    assert [o["status"] for o in replayed["outcomes"]] == ["not re-read"]
    assert replayed["error"] == "the reply was cut off"


def outcome(status, first, second, paths, rule="diagnosis_format"):
    return {"rule": rule, "paths": paths, "message": "", "status": status, "first": first, "second": second}


def test_grade_counts_a_correct_removal_as_fixed_and_a_wrong_one_as_harm():
    key = load_ub04_answer_key(INPATIENT)
    n = len(key.other_diagnoses)
    extra = f"other_diagnoses[{n}].code"
    real = f"other_diagnoses[{n - 1}].code"
    saved = {"run": "haiku_pdf_low", "claim_id": INPATIENT, "outcomes": [
        outcome("changed", {extra: "0"}, {extra: REMOVED}, [extra]),
        outcome("changed", {real: key.other_diagnoses[n - 1].code}, {real: REMOVED}, [real]),
        outcome("confirmed", {extra: "0"}, {extra: "0"}, [extra]),
        outcome("not re-read", {extra: "0"}, {extra: MISSING}, [extra]),
    ]}
    assert [(g.misread, g.result) for g in grade(saved)] == [
        (True, "fixed"), (False, "wrongly fixed"), (True, "same misread again"), (True, "not re-read")]


def test_harm_is_counted_over_the_whole_claim():
    key = load_ub04_answer_key(INPATIENT).model_dump(mode="json")
    assert harmed(INPATIENT, key, key) == []
    blanked = copy.deepcopy(key)
    blanked["attending_provider"] = None  # the NPI was flagged, but the names went too
    assert {v.path for v in harmed(INPATIENT, key, blanked)} == {
        "attending_provider.npi", "attending_provider.last", "attending_provider.first"}
    shorter = copy.deepcopy(key)
    shorter["other_diagnoses"] = []  # an item that is on the form, removed
    assert [v.path for v in harmed(INPATIENT, key, shorter)] == ["other_diagnoses[0].code", "other_diagnoses[0].poa"]
    wrong_first = copy.deepcopy(key)
    wrong_first["other_diagnoses"][0]["code"] = "D64.8"  # read wrong, then removed: not harm, still wrong
    shorter_poa = {v.path for v in harmed(INPATIENT, wrong_first, shorter)}
    assert shorter_poa == {"other_diagnoses[0].poa"}


def test_grade_counts_an_unreadable_value_as_a_misread_even_where_the_form_is_blank():
    path = "total_non_covered_charges"  # stored as None both ways: the form is blank, the reading was garbled
    assert load_ub04_answer_key(OUTPATIENT).total_non_covered_charges is None
    saved = {"run": "haiku_pdf_low", "claim_id": OUTPATIENT, "outcomes": [
        outcome("changed", {path: None}, {path: None}, [path], rule=UNREADABLE)]}
    assert [(g.misread, g.result) for g in grade(saved)] == [(True, "fixed")]


def test_grade_counts_a_box_cleared_as_a_whole_as_fixed():
    path = "principal_procedure.code"  # the answer key has no principal procedure (FL74 blank)
    saved = {"run": "haiku_pdf_medium", "claim_id": OUTPATIENT, "outcomes": [
        outcome("changed", {path: "282N00000X"}, {path: None}, [path], rule="procedure_format")]}
    assert [(g.misread, g.result, g.truth) for g in grade(saved)] == [(True, "fixed", {path: None})]
