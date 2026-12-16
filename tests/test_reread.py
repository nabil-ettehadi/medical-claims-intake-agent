"""Tests for Step 6: the box map, the crops and their margins, and the blind
re-read with its decision rules. No API calls: a fake client answers.

The fake client answers like a perfect reader (the claim as printed), or
repeats a given misread, or fails, so each decision rule can be tested on
a real claim.
"""

import json
import math
from types import SimpleNamespace

import pypdfium2 as pdfium
import pytest

from intake import reread
from intake.checks import UNREADABLE, Flag, run_checks
from intake.checks import run_checks as checks_run  # the real checks, when a test replaces run_checks
from intake.config import dev_cms1500_claim_ids, ground_truth_path, has_text_layer, pdf_path
from intake.crops import (DIGITAL_MARGIN_IN, MAX_EDGE, MAX_IMAGE_TOKENS, MAX_SCALE, MAX_SHIFT_IN, MAX_SKEW_DEG,
                          crop_box, crop_dpi, crop_rect, fits, image_tokens, is_scanned, margin_in)
from intake.form_layout import (BOX24_COLUMNS, BOXES, LAST_PAGE_BOXES, LINES_PER_PAGE, PAGE_H, PAGE_W, Region,
                                box24_column)
from intake.normalize import to_claim
from intake.raw_schema import RawCms1500Claim
from intake.reread import (HEADER_ITEMS, MISSING, _target, decide_flag, get_at, plan_items, plan_reread,
                           reread_claim, set_at)
from intake.schema import load_answer_key
from intake.step6_run_reread import grade
from tests.test_normalize import printed_as_on_form

CLEAN = "claim_0006"        # digital, 1 page, 3 lines, diagnoses L57.0 D49.2 L82.1, no planted issue
PRINTED_ERRORS = "claim_0034"  # printed with a blank insured ID and a wrong total (planted)
TWO_PAGES = "claim_0038"    # digital, 2 pages, 9 lines
SCANNED = "claim_0248"      # heavy scan


def printed(claim_id: str) -> dict:
    """The claim exactly as printed on the form, in the raw (as-read) format."""
    fields = json.loads(ground_truth_path(claim_id).read_text(encoding="utf-8"))["fields"]
    return printed_as_on_form(fields).model_dump()


# =============================================================================
# 1. The box map: every printed value lies inside its box (digital dev claims)
# =============================================================================


def _where(raw: dict, n_pages: int) -> list[tuple[str, int, str]]:
    """(box, page, printed text) for the typed values of one claim."""
    out = [("carrier", 0, raw["payer"]["name"]), ("1a", 0, raw["insured"]["id"]), ("4", 0, raw["insured"]["name"]),
           ("11", 0, raw["insured"]["policy_group_or_feca_number"]), ("11a", 0, raw["insured"]["date_of_birth"]),
           ("11c", 0, raw["insured"]["insurance_plan_name"]), ("2", 0, raw["patient"]["name"]),
           ("3", 0, raw["patient"]["date_of_birth"]), ("26", 0, raw["patient"]["account_number"]),
           ("17", 0, raw["referring_provider"]["name"]), ("17", 0, raw["referring_provider"]["npi"]),
           ("25", 0, raw["federal_tax_id"]["number"]), ("32", 0, raw["service_facility"]["name"]),
           ("32", 0, raw["service_facility"]["npi"]), ("33", 0, raw["billing_provider"]["name"]),
           ("33", 0, raw["billing_provider"]["npi"]), ("33", 0, raw["billing_provider"]["phone"]),
           ("28", n_pages - 1, raw["total_charge_dollars"]), ("29", n_pages - 1, raw["amount_paid_dollars"])]
    out += [("5", 0, raw["patient"]["address"][k]) for k in ("street", "city", "state", "zip")]
    out += [("21", 0, code) for code in raw["diagnosis_codes"]]
    for i, line in enumerate(raw["service_lines"]):
        page = i // LINES_PER_PAGE
        for field in ("date_from", "date_to", "place_of_service", "procedure_code", "diagnosis_pointers",
                      "units", "rendering_provider_npi"):
            out.append((f"24:{field}", page, line[field]))
        out.append(("24:charges", page, line["charge_dollars"]))
        out += [("24:modifiers", page, m) for m in line["modifiers"]]
    return [(box, page, text) for box, page, text in out if text.strip()]


def _region(box: str) -> Region:
    return box24_column(box[3:]) if box.startswith("24:") else BOXES[box]


def test_every_printed_value_lies_inside_its_box():
    claim_ids = [c for c in dev_cms1500_claim_ids() if has_text_layer(c)]
    misplaced, checked = [], 0
    for claim_id in claim_ids:
        pdf = pdfium.PdfDocument(str(pdf_path(claim_id)))
        texts = {}
        for box, page, text in _where(printed(claim_id), len(pdf)):
            if (box, page) not in texts:
                r = _region(box)
                bounded = pdf[page].get_textpage().get_text_bounded(left=r.x0, bottom=PAGE_H - r.bottom,
                                                                    right=r.x1, top=PAGE_H - r.top)
                texts[(box, page)] = "".join(bounded.split())  # spacing differs; compare without it
            checked += 1
            if "".join(text.split()) not in texts[(box, page)]:
                misplaced.append((claim_id, box, page, text))
        pdf.close()
    assert checked > 1500 and not misplaced


def test_template_matches_the_page_size_of_every_dev_claim():
    for claim_id in dev_cms1500_claim_ids():
        pdf = pdfium.PdfDocument(str(pdf_path(claim_id)))
        assert all(tuple(round(v) for v in page.get_size()) == (PAGE_W, PAGE_H) for page in pdf), claim_id
        pdf.close()


def test_boxes_lie_on_the_page():
    for region in [*BOXES.values(), *(box24_column(c) for c in BOX24_COLUMNS)]:
        assert 0 <= region.x0 < region.x1 <= PAGE_W and 0 <= region.top < region.bottom <= PAGE_H


# =============================================================================
# 2. Crops: margins that survive a scan, and sizes the API won't shrink
# =============================================================================

ALL_REGIONS = list(BOXES) + [f"24:{c}" for c in BOX24_COLUMNS]


def _moved(x, y, angle_deg, dx, dy, scale):
    """Where a point lands after a scan turns the page about its centre, scales it and shifts it."""
    cx, cy, a = PAGE_W / 2, PAGE_H / 2, math.radians(angle_deg)
    u, v = (x - cx) * scale, (y - cy) * scale
    nx, ny = cx + u * math.cos(a) - v * math.sin(a) + dx, cy + u * math.sin(a) + v * math.cos(a) + dy
    return min(max(nx, 0), PAGE_W), min(max(ny, 0), PAGE_H)  # a printed mark never leaves the sheet


@pytest.mark.parametrize("box", ALL_REGIONS)
def test_scan_margin_covers_the_worst_turn_shift_and_scale(box):
    region = _region(box)
    left, top, right, bottom = crop_rect(region, scanned=True)
    shift = MAX_SHIFT_IN * 72
    for angle in (-MAX_SKEW_DEG, -MAX_SKEW_DEG / 2, 0, MAX_SKEW_DEG / 2, MAX_SKEW_DEG):
        for dx in (-shift, 0, shift):
            for dy in (-shift, 0, shift):
                for scale in (1 - MAX_SCALE, 1, 1 + MAX_SCALE):
                    for x in (region.x0, region.x1):
                        for y in (region.top, region.bottom):
                            nx, ny = _moved(x, y, angle, dx, dy, scale)
                            assert left <= nx <= right and top <= ny <= bottom


def test_scan_margin_is_small_near_the_middle_and_largest_at_the_corners():
    margins = {box: margin_in(_region(box), scanned=True) for box in ALL_REGIONS}
    assert 0.2 <= min(margins.values()) and max(margins.values()) <= 0.5
    assert margins["33"] > margins["24:charges"]  # box 33 reaches the corner; box 24 sits mid-page


def test_digital_margin_is_small_and_the_same_everywhere():
    assert {margin_in(_region(box), scanned=False) for box in ALL_REGIONS} == {DIGITAL_MARGIN_IN}


@pytest.mark.parametrize("scanned", [False, True])
def test_every_crop_is_sharp_and_within_the_api_image_limits(scanned):
    for box in ALL_REGIONS:
        rect = crop_rect(_region(box), scanned)
        dpi = crop_dpi(rect)
        width, height = round((rect[2] - rect[0]) / 72 * dpi), round((rect[3] - rect[1]) / 72 * dpi)
        assert dpi == 300 and fits(width, height), box


def test_a_crop_too_big_for_the_limits_gets_a_lower_resolution_that_fits():
    whole_page = (0, 0, PAGE_W, PAGE_H)
    dpi = crop_dpi(whole_page)
    assert dpi < 300 and fits(round(8.5 * dpi), round(11 * dpi))


def test_image_limits():
    assert image_tokens(28, 28) == 1 and image_tokens(29, 28) == 2
    assert fits(MAX_EDGE, 28) and not fits(MAX_EDGE + 1, 28)
    assert not fits(2000, 2000) and image_tokens(2000, 2000) > MAX_IMAGE_TOKENS


def test_crop_renders_the_expected_size():
    crop = crop_box(pdf_path(CLEAN), 0, BOXES["1a"], scanned=False)
    left, top, right, bottom = crop.rect
    assert crop.png[:8] == b"\x89PNG\r\n\x1a\n" and crop.dpi == 300
    # PDFium rounds each edge to a whole pixel, so allow 2 pixels
    assert abs(crop.width - (right - left) / 72 * 300) <= 2 and abs(crop.height - (bottom - top) / 72 * 300) <= 2


def test_scanned_claims_are_recognized():
    assert not is_scanned(pdf_path(CLEAN)) and is_scanned(pdf_path(SCANNED))


# =============================================================================
# 3. From flags to questions
# =============================================================================


@pytest.mark.parametrize("path, target", [
    ("insured.id", ("header", "insured.id")),
    ("patient.name.last", ("header", "patient.name")),
    ("patient.address.zip", ("header", "patient.address")),
    ("billing_provider.address.state", ("header", "billing_provider")),  # a zip_state flag: box 33
    ("service_facility.address.zip", ("header", "service_facility")),
    ("payer.address.state", ("header", "payer")),
    ("billing_provider.npi", ("header", "billing_provider")),
    ("payer.name", ("header", "payer")),
    ("total_charge", ("header", "total_charge")),
    ("diagnosis_codes[2]", ("diagnosis", 2)),
    ("diagnosis_codes", ("diagnoses",)),
    ("service_lines[1].charges", ("column", "charges", 0)),
    ("service_lines[7].diagnosis_pointers", ("column", "diagnosis_pointers", 1)),
    ("service_lines", None),  # no lines at all: nothing to zoom into, a person decides
])
def test_flagged_path_to_question(path, target):
    assert _target(path) == target


def test_every_header_item_has_a_box_on_the_map():
    assert all(box in BOXES for box, *_ in HEADER_ITEMS.values())


def test_a_total_flag_asks_for_box_28_on_the_last_page_and_every_charge():
    raw = printed(TWO_PAGES)
    n = len(raw["service_lines"])
    flag = Flag("total", ["total_charge"] + [f"service_lines[{i}].charges" for i in range(n)], "")
    items = plan_items([flag], raw, n_pages=2)
    assert [(i.box, i.page, i.rows) for i in items] == [("28", 1, 0), ("24:charges", 0, 6), ("24:charges", 1, n - 6)]
    assert "28" in LAST_PAGE_BOXES


def test_asking_for_all_of_box_21_replaces_single_slots():
    flags = [Flag("diagnosis_format", ["diagnosis_codes[1]"], ""),
             Flag("pointers", ["service_lines[0].diagnosis_pointers", "diagnosis_codes"], "")]
    items = plan_items(flags, printed(CLEAN), n_pages=1)
    assert [i.target for i in items] == [("column", "diagnosis_pointers", 0), ("diagnoses",)]


# =============================================================================
# 4. The re-read with a fake client
# =============================================================================


def truthful_answers(plan, raw: dict) -> dict:
    """What a perfect re-reader answers: each item as printed in `raw`."""
    answers = {}
    for k, item in enumerate(plan.items, start=1):
        kind = item.target[0]
        if kind == "header":
            location = HEADER_ITEMS[item.target[1]][1]
            if location[0] in ("total_charge", "amount_paid"):
                value = {"dollars": raw[f"{location[0]}_dollars"], "cents": raw[f"{location[0]}_cents"]}
            else:
                value = raw
                for key in location:
                    value = value[key]
        elif kind == "diagnoses":
            value = raw["diagnosis_codes"]
        elif kind == "diagnosis":
            value = raw["diagnosis_codes"][item.target[1]]
        else:
            _, name, page = item.target
            lines = raw["service_lines"][page * LINES_PER_PAGE:(page + 1) * LINES_PER_PAGE]
            blank = {"dollars": "", "cents": ""} if name == "charges" else [] if name == "modifiers" else ""
            value = [{"dollars": ln["charge_dollars"], "cents": ln["charge_cents"]} if name == "charges"
                     else ln[name] for ln in lines] + [blank] * (LINES_PER_PAGE - len(lines))
        answers[f"item_{k}"] = value
    return answers


class FakeClient:
    """Stands in for anthropic.Anthropic(): returns a fixed reply text."""

    def __init__(self, text: str = "{}", stop_reason: str = "end_turn"):
        self.text, self.stop_reason, self.requests = text, stop_reason, []
        self.beta = self.messages = self  # client.beta.messages.create(...)

    def create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(model=request["model"], stop_reason=self.stop_reason,
                               usage=SimpleNamespace(input_tokens=2_000, output_tokens=300),
                               content=[SimpleNamespace(type="text", text=self.text)])


def first_reading(raw: dict):
    claim, problems = to_claim(RawCms1500Claim.model_validate(raw))
    return claim, problems, run_checks(claim, problems)


def reread_with(claim_id: str, first_raw: dict, answer_raw: dict | None = None, **fake):
    """Re-read `first_raw`; the fake client answers as printed in `answer_raw` (default: the real claim)."""
    claim, problems, flags = first_reading(first_raw)
    plan = plan_reread(claim_id, flags, first_raw)
    text = fake.pop("text", None) or json.dumps(truthful_answers(plan, answer_raw or printed(claim_id)))
    client = FakeClient(text, **fake)
    return reread_claim(client, claim_id, first_raw, claim, problems, flags), client


def misread(claim_id: str, change) -> dict:
    raw = printed(claim_id)
    change(raw)
    return raw


def wrong_diagnosis(raw):  # "L57.0" read as "157.0": a letter read as a digit
    raw["diagnosis_codes"][0] = "1" + raw["diagnosis_codes"][0][1:]


def test_errors_printed_on_the_claim_are_confirmed_and_kept():
    result, _ = reread_with(PRINTED_ERRORS, printed(PRINTED_ERRORS))
    assert {(o.flag.rule, o.status) for o in result.outcomes} == {("required", "confirmed"), ("total", "confirmed")}
    assert result.claim == load_answer_key(PRINTED_ERRORS)          # nothing "fixed"
    assert {f.rule for f in result.flags} == {"required", "total"}  # the flags stay for a person


def test_a_misread_fixed_by_the_re_read_is_changed():
    result, _ = reread_with(CLEAN, misread(CLEAN, wrong_diagnosis))
    assert [(o.flag.rule, o.status) for o in result.outcomes] == [("diagnosis_format", "changed")]
    assert result.outcomes[0].first == {"diagnosis_codes[0]": "157.0"}
    assert result.outcomes[0].second == {"diagnosis_codes[0]": "L57.0"}
    assert result.claim == load_answer_key(CLEAN) and result.flags == []


def test_the_same_misread_again_is_confirmed_and_not_changed():
    first = misread(CLEAN, wrong_diagnosis)
    result, _ = reread_with(CLEAN, first, answer_raw=first)
    assert [o.status for o in result.outcomes] == ["confirmed"]
    assert result.claim.diagnosis_codes[0] == "157.0" and [f.rule for f in result.flags] == ["diagnosis_format"]


def test_a_new_value_that_still_fails_is_unstable_and_not_changed():
    other = misread(CLEAN, lambda raw: raw["diagnosis_codes"].__setitem__(0, "5570"))
    result, _ = reread_with(CLEAN, misread(CLEAN, wrong_diagnosis), answer_raw=other)
    assert [o.status for o in result.outcomes] == ["unstable"]
    assert result.claim.diagnosis_codes[0] == "157.0"


def test_a_misread_line_charge_is_fixed_through_the_total_check():
    first = misread(CLEAN, lambda raw: raw["service_lines"][1].__setitem__("charge_dollars", "248"))  # 243 -> 248
    result, client = reread_with(CLEAN, first)
    assert [(o.flag.rule, o.status) for o in result.outcomes] == [("total", "changed")]
    assert result.claim == load_answer_key(CLEAN)
    images = [b for b in client.requests[0]["messages"][0]["content"] if b["type"] == "image"]
    assert len(images) == 2  # box 28 and the charges column


def test_an_unreadable_value_is_compared_by_what_was_read():
    def bad_date(text):
        return lambda raw: raw["service_lines"][0].__setitem__("date_from", text)

    first = misread(CLEAN, bad_date("13 45 26"))
    fixed, _ = reread_with(CLEAN, first)
    same, _ = reread_with(CLEAN, first, answer_raw=first)
    different, _ = reread_with(CLEAN, first, answer_raw=misread(CLEAN, bad_date("14 45 26")))
    assert [o.flag.rule for o in fixed.outcomes] == [UNREADABLE]
    assert [o.status for o in fixed.outcomes] == ["changed"] and fixed.claim == load_answer_key(CLEAN)
    assert [o.status for o in same.outcomes] == ["confirmed"]
    assert [o.status for o in different.outcomes] == ["unstable"]


def test_an_unreadable_value_re_read_as_a_clean_blank_is_changed():
    """A stray mark read in a blank box: both readings store None, but only the first was unreadable."""
    assert load_answer_key(CLEAN).amount_paid is None  # box 29 is blank on this claim
    first = misread(CLEAN, lambda raw: raw.update(amount_paid_dollars="3", amount_paid_cents=""))
    result, _ = reread_with(CLEAN, first)
    assert [(o.flag.rule, o.status) for o in result.outcomes] == [(UNREADABLE, "changed")]
    assert result.claim == load_answer_key(CLEAN) and result.flags == []


def test_the_question_is_blind():
    """The request never shows the first reading, the check, or its message."""
    first = misread(CLEAN, wrong_diagnosis)
    _, _, flags = first_reading(first)
    request = plan_reread(CLEAN, flags, first).request
    texts = [request["system"], json.dumps(request["output_config"])]
    texts += [b["text"] for b in request["messages"][0]["content"] if b["type"] == "text"]
    told = " ".join(texts)
    for secret in ["157", flags[0].message, flags[0].rule, "diagnosis_codes[0]", "L57"]:
        assert secret not in told
    assert "slot A." in told  # it is told which box to read, nothing more


def test_a_cut_off_reply_leaves_everything_to_a_person():
    first = misread(CLEAN, wrong_diagnosis)
    result, _ = reread_with(CLEAN, first, stop_reason="max_tokens")
    assert "max_tokens" in result.error and [o.status for o in result.outcomes] == ["not re-read"]
    assert result.claim.diagnosis_codes[0] == "157.0" and result.cost > 0


def test_a_reply_that_breaks_the_schema_leaves_everything_to_a_person():
    result, _ = reread_with(CLEAN, misread(CLEAN, wrong_diagnosis), text='{"item_1": 5}')
    assert "schema" in result.error and [o.status for o in result.outcomes] == ["not re-read"]


def test_a_column_with_the_wrong_number_of_rows_is_not_used():
    first = misread(CLEAN, lambda raw: raw["service_lines"][1].__setitem__("charge_dollars", "248"))
    claim, problems, flags = first_reading(first)
    plan = plan_reread(CLEAN, flags, first)
    answers = truthful_answers(plan, printed(CLEAN))
    answers["item_2"] = answers["item_2"][:3]  # 3 rows instead of 6
    result = reread_claim(FakeClient(json.dumps(answers)), CLEAN, first, claim, problems, flags)
    assert [o.status for o in result.outcomes] == ["not re-read"]
    assert result.claim.service_lines[1].charges == 248


# =============================================================================
# 5. The decision rule alone, and the helpers
# =============================================================================


def test_decide_flag():
    flag = Flag("npi", ["billing_provider.npi"], "")
    first = {"billing_provider": {"npi": "1234567890"}}
    same, new = first, {"billing_provider": {"npi": "1234567893"}}
    path = {"billing_provider.npi"}

    def decide(second, second_flags, reread=path, first_flags=(flag,)):
        return decide_flag(flag, first, second, second_flags, reread, first_flags=list(first_flags)).status
    assert decide(same, [flag]) == "confirmed"
    assert decide(new, []) == "changed"
    assert decide(new, [flag]) == "unstable"
    assert decide(new, [], set()) == "not re-read"
    assert decide({"billing_provider": {}}, []) == "unstable"  # no second value
    required = Flag("required", ["billing_provider.npi"], "")
    assert decide(new, [required]) == "unstable"  # a check that did not fire before fires on the value
    assert decide(new, [required], first_flags=(flag, required)) == "changed"  # it fired before too
    assert decide(new, [Flag("required", ["billing_provider.phone"], "")]) == "changed"  # another value


def test_a_box_read_blank_by_mistake_is_not_a_fix():
    # A blank NPI passes the NPI check (nothing to check), but the box is required.
    first_raw = misread(CLEAN, lambda raw: raw["billing_provider"].update(npi="1234567890"))
    blank = misread(CLEAN, lambda raw: raw["billing_provider"].update(npi=""))
    result, _ = reread_with(CLEAN, first_raw, blank)
    assert [(o.flag.rule, o.status) for o in result.outcomes] == [("npi", "unstable")]
    assert result.claim == first_reading(first_raw)[0]


def test_a_check_that_fired_on_the_first_reading_too_does_not_stop_a_fix(monkeypatch):
    # A stand-in for a check that fires on every reading of this claim, on the misread value: it is
    # not new, so it says nothing against the fix.
    import sys

    from intake import reread as module
    always = Flag("always", ["diagnosis_codes[0]"], "fires on every reading")
    for where in (module, sys.modules[__name__]):  # the re-read's checks, and first_reading()'s
        monkeypatch.setattr(where, "run_checks", lambda claim, problems: [*checks_run(claim, problems), always])
    result, _ = reread_with(CLEAN, misread(CLEAN, wrong_diagnosis))
    assert [(o.flag.rule, o.status) for o in result.outcomes] == [
        ("diagnosis_format", "changed"), ("always", "unstable")]  # the stand-in itself still fires
    assert result.claim == load_answer_key(CLEAN)


def test_a_change_must_hold_on_the_final_claim_too():
    # Line 1's charge is unreadable and line 2's is misread (no check sees it: the total can't be
    # added up). The re-read of the charge column gets both right, and with every answer in place
    # the total adds up; but the final claim takes only the flagged value, and there the total is
    # wrong. The right value alone leaves the claim wrong: a person decides.
    def two_wrong(raw):
        raw["service_lines"][0]["charge_dollars"], raw["service_lines"][1]["charge_dollars"] = "", "999"
    first_raw = misread(CLEAN, two_wrong)
    assert [(f.rule, f.paths) for f in first_reading(first_raw)[2]] == [(UNREADABLE, ["service_lines[0].charges"])]
    result, _ = reread_with(CLEAN, first_raw)
    assert [(o.flag.rule, o.status) for o in result.outcomes] == [(UNREADABLE, "unstable")]
    assert result.claim == first_reading(first_raw)[0]

    result, _ = reread_with(CLEAN, misread(CLEAN, lambda raw: raw["service_lines"][0].update(charge_dollars="")))
    assert [(o.flag.rule, o.status) for o in result.outcomes] == [(UNREADABLE, "changed")]  # alone: fixed
    assert result.claim == load_answer_key(CLEAN) and result.flags == []


def test_get_and_set_at():
    data = {"a": [{"b": 1}, {"b": 2}], "c": None}
    assert get_at(data, "a[1].b") == 2 and get_at(data, "a[5].b") == MISSING and get_at(data, "c.d") == MISSING
    set_at(data, "a[0].b", 9, {})
    set_at(data, "c.d", 0, {"c": {"d": 7}})  # parent missing: copied whole from the source
    assert data == {"a": [{"b": 9}, {"b": 2}], "c": {"d": 7}}


def test_prompt_fingerprint_changes_with_any_word(monkeypatch):
    before = reread.prompt_fingerprint()
    assert before == reread.prompt_fingerprint()
    monkeypatch.setattr(reread, "SYSTEM_PROMPT", reread.SYSTEM_PROMPT + " ")
    assert reread.prompt_fingerprint() != before


# =============================================================================
# 6. Grading the re-reads against the answer keys (Step 6 report)
# =============================================================================


def test_grade_counts_the_harm_we_must_never_see():
    truth = load_answer_key(CLEAN)
    saved = {"run": "haiku_pdf_low", "claim_id": CLEAN, "outcomes": [
        # a misread fixed
        {"rule": "diagnosis_format", "paths": ["diagnosis_codes[0]"], "status": "changed",
         "first": {"diagnosis_codes[0]": "157.0"}, "second": {"diagnosis_codes[0]": "L57.0"}},
        # a value read correctly, then "fixed" into a wrong one
        {"rule": "npi", "paths": ["billing_provider.npi"], "status": "changed",
         "first": {"billing_provider.npi": truth.billing_provider.npi},
         "second": {"billing_provider.npi": "1234567893"}},
        # a value read correctly and confirmed
        {"rule": "required", "paths": ["insured.id"], "status": "confirmed",
         "first": {"insured.id": truth.insured.id}, "second": {"insured.id": truth.insured.id}},
        # a stray mark that could not be converted, in a box that is blank: a misread, even
        # though its stored value (None) equals the blank answer key
        {"rule": UNREADABLE, "paths": ["amount_paid"], "status": "changed",
         "first": {"amount_paid": None}, "second": {"amount_paid": None}},
    ]}
    for outcome in saved["outcomes"]:
        outcome.setdefault("message", "")
    graded = grade(saved)
    assert [(g.misread, g.result, g.correct_changed) for g in graded] == [
        (True, "fixed", 0), (False, "wrongly fixed", 1), (False, "confirmed", 0), (True, "fixed", 0)]


# =============================================================================
# Saved re-reads: when they still count, and replaying them with today's code
# =============================================================================


def _saved_job(tmp_path, monkeypatch, first_raw: dict, answer_raw: dict | None = None, *, stale_status=None):
    """A Step 6 job for `first_raw`, with its re-read saved the way the runner saves it."""
    from dataclasses import asdict

    from intake import step6_run_reread as runner
    monkeypatch.setattr(runner, "STEP6_DIR", tmp_path)
    claim, problems, flags = first_reading(first_raw)
    record = {"raw": first_raw, "claim": claim.model_dump(mode="json"), "problems": [asdict(p) for p in problems]}
    job = runner.Job("haiku_image_low", CLEAN, record, flags)
    result, _ = reread_with(CLEAN, first_raw, answer_raw)
    saved = {"run": job.run, "claim_id": CLEAN, "error": result.error, "served_model": result.served_model,
             "input_tokens": result.input_tokens, "output_tokens": result.output_tokens, "cost": result.cost,
             "seconds": 1.0, "answers": result.answers,
             "outcomes": [{**runner.outcome_json(o), **({"status": stale_status} if stale_status else {})}
                          for o in result.outcomes],
             "claim": result.claim.model_dump(mode="json"),
             "flags": [{"rule": f.rule, "paths": f.paths, "message": f.message} for f in result.flags]}
    runner.saved_path(job).parent.mkdir(parents=True, exist_ok=True)
    runner.saved_path(job).write_text(json.dumps(saved), encoding="utf-8")
    return runner, job


def test_a_saved_re_read_counts_only_if_it_answered_todays_questions(tmp_path, monkeypatch):
    runner, job = _saved_job(tmp_path, monkeypatch, misread(CLEAN, wrong_diagnosis))
    assert runner.up_to_date(job)
    flag = job.flags[0]
    job.flags = [Flag(flag.rule, flag.paths, "reworded message")]
    assert runner.up_to_date(job)  # the same box is asked: a new wording does not make it stale
    job.flags = [flag, Flag("zip_state", ["payer.address.state", "payer.address.zip"], "ZIP 30374 is in GA")]
    assert not runner.up_to_date(job)  # a new check points at a box the saved re-read never asked about
    job.flags = [flag, Flag("npi", ["diagnosis_codes[0]"], "same box again")]
    assert runner.up_to_date(job)  # a second flag on a box already asked: the saved answers cover it
    runner.saved_path(job).unlink()
    assert not runner.up_to_date(job)  # nothing saved


def test_a_saved_re_read_is_decided_again_by_todays_code(tmp_path, monkeypatch):
    runner, job = _saved_job(tmp_path, monkeypatch, misread(CLEAN, wrong_diagnosis), stale_status="unstable")
    replayed = runner.current(job)
    assert [o["status"] for o in replayed["outcomes"]] == ["changed"]  # not the stale "unstable"
    assert replayed["claim"]["diagnosis_codes"][0] == "L57.0" and replayed["flags"] == []


def test_a_saved_failure_replays_as_not_re_read(tmp_path, monkeypatch):
    runner, job = _saved_job(tmp_path, monkeypatch, misread(CLEAN, wrong_diagnosis))
    path = runner.saved_path(job)
    saved = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**saved, "answers": None, "error": "the reply was cut off"}), encoding="utf-8")
    replayed = runner.current(job)
    assert [o["status"] for o in replayed["outcomes"]] == ["not re-read"] and replayed["error"] == "the reply was cut off"


def test_step7_uses_the_replayed_decision_and_refuses_a_stale_re_read(tmp_path, monkeypatch):
    from intake import step7_run_review
    runner, job = _saved_job(tmp_path, monkeypatch, misread(CLEAN, wrong_diagnosis), stale_status="unstable")
    claim, flags, outcomes, cost = step7_run_review.finished(job.run, CLEAN, job.record)
    assert [o.status for o in outcomes] == ["changed"] and flags == [] and cost > 0
    assert claim.diagnosis_codes[0] == "L57.0"
    first_raw = misread(CLEAN, lambda raw: (wrong_diagnosis(raw), raw["payer"]["address"].update(
        city_state_zip=raw["payer"]["address"]["city_state_zip"].replace(" GA ", " CA "))))
    _, other = _saved_job(tmp_path / "other", monkeypatch, misread(CLEAN, wrong_diagnosis))
    record = {**other.record, "raw": first_raw}
    record["claim"] = first_reading(first_raw)[0].model_dump(mode="json")  # now also a zip_state flag
    with pytest.raises(SystemExit, match="no Step 6 re-read for its current flags"):
        step7_run_review.finished(other.run, CLEAN, record)
