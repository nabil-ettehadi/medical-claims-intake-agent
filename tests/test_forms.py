"""Telling the two claim forms apart (forms.py), before any LLM call.

The form decides which prompts, schema and box map read a claim, so a wrong
form would give a confident reading of the wrong boxes. Two things must hold:
every dev claim is sorted right, and a page that is not a claim form, or that
cannot be told for sure, is never sorted into one (it goes to a person).
"""

import io
import json
import random

import numpy as np
import pypdfium2 as pdfium
import pytest
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import RectangleObject
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from generator.other_pages import KINDS
from generator.page_changes import CHANGES
from generator.render.scan import degrade_pdf
from intake import forms, pipeline
from intake.config import MODEL, UB04_EFFORT, UB04_VIEW, manifest, pdf_path
from intake.extractor_ub04 import Ub04ExtractionResult
from intake.forms import CMS1500, MIN_MARGIN, MIN_SIMILARITY, UB04, FormGuess, detect_form
from intake.review import REVIEW
from tests.pictures import measured_pictures

DEV = {claim_id: row for claim_id, row in manifest().items() if row["split"] == "dev"}
DIGITAL_CMS, DIGITAL_UB = "claim_0170", "claim_0023"
SCANNED_CMS, SCANNED_UB = "claim_0248", "claim_0201"


@measured_pictures
def test_the_saved_reference_pictures_are_the_ones_the_digital_dev_claims_make():
    saved = json.loads(forms.TEMPLATES_PATH.read_text(encoding="utf-8"))
    assert saved["claims"] == {CMS1500: 36, UB04: 24}
    built = forms.build_templates()
    for form in forms.FORMS:
        for part, shape in (("rows", (792,)), ("columns", (612,)), ("grid", (88, 68))):
            assert forms.templates()[form][part].shape == shape
            assert np.allclose(forms.templates()[form][part], built[form][part], atol=1e-5)  # saved rounded to 6 places


@pytest.mark.parametrize("claim_id", sorted(DEV))
def test_every_dev_claim_is_sorted_right(claim_id):
    row = DEV[claim_id]
    guess = detect_form(pdf_path(claim_id))
    assert guess.form == row["form_type"], guess.reason
    if row["source"] == "digital":
        assert guess.method == "title and picture" and guess.title == row["form_type"]
    else:
        assert guess.method == "picture" and guess.title is None


@pytest.mark.parametrize("claim_id", ["claim_0238", "claim_0252"])  # the faxes with the smallest margins
@pytest.mark.parametrize("change", sorted(CHANGES))
def test_a_claim_is_still_sorted_right_when_its_page_arrives_changed(claim_id, change):
    scores = forms.image_scores(CHANGES[change](forms.page_picture(pdf_path(claim_id))))
    assert forms.clear_form(scores) == DEV[claim_id]["form_type"], scores


# =============================================================================
# The title in the text layer: only in its place
# =============================================================================


@pytest.mark.parametrize("pieces, found", [
    ([("HEALTH INSURANCE CLAIM FORM", 92, 70)], [CMS1500]),
    ([("HEALTH INSURANCE", 92, 70), ("CLAIM FORM", 230, 70)], [CMS1500]),  # in two pieces
    ([("HEALTH INSURANCE CLAIM FORM", 92, 400)], []),                        # in the middle of the page
    ([("UB-04 CMS-1450", 18, 717)], [UB04]),
    ([("UB-04 CMS-1450", 300, 717)], []),                                    # at the bottom, not at the left
    ([("Re: corrected UB-04 CMS-1450 claim", 72, 100)], []),                 # a cover letter
    ([("GROUP SUB-0417", 18, 717)], []),                                     # "UB-04" inside another word
    ([("HEALTH INSURANCE CLAIM FORM", 92, 70), ("UB-04 CMS-1450", 18, 717)], [CMS1500, UB04]),
])
def test_a_title_counts_only_where_its_form_prints_it(pieces, found):
    assert forms.titles_in_place(pieces) == found


def _title_place(text, title):
    """(x, y) of the first and of the last letter of a title in a page's characters."""
    letters = "".join(character for character, _, _ in text)
    start = letters.upper().find("".join(title.split()))
    assert start >= 0, f"{title} is not in the text layer"
    end = start + len("".join(title.split())) - 1
    return text[start][1:], text[end][1:]


def test_the_text_layer_says_where_each_character_is():
    pages = forms.read_pages(pdf_path(DIGITAL_CMS))
    assert len(pages) == 3
    for page in pages:  # every page of this claim is a whole form, with its title (the middle of the letters)
        assert _title_place(page.text, "HEALTH INSURANCE CLAIM FORM") == ((96, 66), (290, 66))
    assert _title_place(forms.read_pages(pdf_path(DIGITAL_UB))[0].text, "UB-04 CMS-1450") == ((20, 715), (64, 715))
    assert forms.read_pages(pdf_path(SCANNED_CMS))[0].text == []  # a scan has no text layer


def _over(source, path, draw):
    """Page 1 of source with something drawn over it (draw(canvas) on a letter page), saved as path."""
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(612, 792), invariant=1)
    draw(canvas)
    canvas.showPage()
    canvas.save()
    writer = PdfWriter()
    page = writer.add_page(PdfReader(source).pages[0])  # the page must belong to the writer before merging
    page.merge_page(PdfReader(io.BytesIO(buffer.getvalue())).pages[0])
    writer.write(path)
    return path


def _text(text, x, y_from_top, size=10, invisible=False):
    """A line of text to draw; invisible like the text layer a scanner's OCR adds."""
    def draw(canvas):
        line = canvas.beginText(x, 792 - y_from_top)
        line.setFont("Helvetica", size)
        if invisible:
            line.setTextRenderMode(3)
        line.textLine(text)
        canvas.drawText(line)
    return draw


def test_other_words_on_a_claim_do_not_change_its_form(tmp_path):
    pdf = _over(pdf_path(DIGITAL_CMS), tmp_path / "group.pdf", _text("GROUP SUB-0417", 30, 717, size=8))
    assert detect_form(pdf).form == CMS1500


def test_a_text_layer_with_both_titles_does_not_decide(tmp_path):
    pdf = _over(pdf_path(DIGITAL_UB), tmp_path / "both.pdf", _text("HEALTH INSURANCE CLAIM FORM", 92, 70, size=12))
    guess = detect_form(pdf)
    assert guess.form is None and "both form titles" in guess.reason


def test_a_title_the_picture_contradicts_does_not_decide(tmp_path):
    # a scanned UB-04 whose (invisible) text layer says CMS-1500
    title = _text("HEALTH INSURANCE CLAIM FORM", 92, 70, invisible=True)
    pdf = _over(pdf_path(SCANNED_UB), tmp_path / "ocr.pdf", title)
    guess = detect_form(pdf)
    assert guess.form is None and guess.title == CMS1500
    assert guess.reason.startswith("the title on page 1 says CMS-1500, but page 1 looks like a UB-04")


def test_a_cover_letter_with_a_title_is_not_a_claim_form(tmp_path):
    lines = [_text("HEALTH INSURANCE CLAIM FORM enclosed for the patient below", 72, 100)]
    lines += [_text("Please find the corrected claim attached, with the records you requested.", 72, 130 + 15 * i)
              for i in range(30)]
    blank = tmp_path / "blank.pdf"
    _blank_page(blank)
    pdf = _over(blank, tmp_path / "cover.pdf", lambda canvas: [draw(canvas) for draw in lines])
    guess = detect_form(pdf)
    assert guess.form is None and guess.title == CMS1500 and "does not look clearly like one" in guess.reason


def _flattened_with_title(claim_id, path, title, x, y_from_top):
    """A dev claim's page 1 as a picture (no text layer of its own), with an invisible title drawn
    inside a reusable drawing (a Form XObject) and placed at (x, y_from_top): templates are often made so."""
    document = pdfium.PdfDocument(str(pdf_path(claim_id)))
    image = document[0].render(scale=150 / 72).to_pil().convert("L")
    document.close()
    canvas = Canvas(str(path), pagesize=(612, 792), invariant=1)
    canvas.drawImage(ImageReader(image), 0, 0, 612, 792)
    canvas.beginForm("title")
    line = canvas.beginText(0, 0)  # where the drawing starts: the placement below moves it
    line.setFont("Helvetica-Bold", 12)
    line.setTextRenderMode(3)
    line.textLine(title)
    canvas.drawText(line)
    canvas.endForm()
    canvas.saveState()
    canvas.translate(x, 792 - y_from_top)
    canvas.doForm("title")
    canvas.restoreState()
    canvas.showPage()
    canvas.save()
    return path


@pytest.mark.parametrize("claim_id, title, x, y_from_top, form", [
    (DIGITAL_CMS, "HEALTH INSURANCE CLAIM FORM", 92, 70, CMS1500),  # placed where the form prints it
    (DIGITAL_UB, "UB-04 CMS-1450", 18, 717, UB04),
    (DIGITAL_UB, "UB-04 CMS-1450", 18, 88, None),                   # placed at the top: not where a UB-04 has it
])
def test_a_title_inside_a_reused_drawing_is_found_where_it_is_placed(tmp_path, claim_id, title, x, y_from_top, form):
    pdf = _flattened_with_title(claim_id, tmp_path / "xobject.pdf", title, x, y_from_top)
    guess = detect_form(pdf)
    assert guess.form == form and guess.method == "title and picture", guess.reason
    if form is None:
        assert "no form title where a claim form prints it" in guess.reason


def test_a_page_cut_smaller_than_its_sheet_is_read_as_shown(tmp_path):
    # the page shows only part of a larger sheet (CropBox inside MediaBox): picture and text both as shown.
    # The form is moved up 100 points on a taller sheet, so that neither the sheet's top (992) nor a
    # letter page's (792) is the top of what is shown (892).
    writer = PdfWriter()
    page = writer.add_page(PdfReader(pdf_path(DIGITAL_CMS)).pages[0])
    page.add_transformation(Transformation().translate(0, 100))
    page.mediabox = RectangleObject([0, 0, 612, 992])
    page.cropbox = RectangleObject([0, 100, 612, 892])
    pdf = tmp_path / "cropped.pdf"
    writer.write(pdf)
    guess = detect_form(pdf)
    assert guess.form == CMS1500 and guess.method == "title and picture", guess.reason


def test_a_page_stored_sideways_and_shown_upright_is_read_as_shown(tmp_path):
    # the page's drawing is turned a quarter to the left, and the PDF turns the page back (/Rotate 90)
    writer = PdfWriter()
    page = writer.add_page(PdfReader(pdf_path(DIGITAL_CMS)).pages[0])
    page.add_transformation(Transformation().rotate(90).translate(792, 0))
    page.mediabox = RectangleObject([0, 0, 792, 612])
    page.cropbox = RectangleObject([0, 0, 792, 612])
    page.rotate(90)
    pdf = tmp_path / "sideways.pdf"
    writer.write(pdf)
    guess = detect_form(pdf)
    assert guess.form == CMS1500 and guess.method == "title and picture", guess.reason


# =============================================================================
# Every page: the whole claim is read with the form's box map
# =============================================================================


def _bundle(path, *sources):
    """A PDF of the given pages: (a PDF, its page index) each."""
    writer = PdfWriter()
    for source, index in sources:
        writer.add_page(PdfReader(source).pages[index])
    writer.write(path)
    return path


def test_a_page_of_the_other_form_after_page_1_goes_to_a_person(tmp_path):
    pdf = _bundle(tmp_path / "mixed.pdf", (pdf_path(DIGITAL_CMS), 0), (pdf_path(DIGITAL_UB), 0))
    guess = detect_form(pdf)
    assert guess.form is None and guess.title == CMS1500
    assert guess.reason.startswith("page 1 is a CMS-1500, but page 2 is not clearly one: the title "
                                   '"UB-04 CMS-1450" is in place on page 2, and it looks like a UB-04')
    scans = _bundle(tmp_path / "mixed_scans.pdf", (pdf_path(SCANNED_UB), 0), (pdf_path(SCANNED_CMS), 0))
    guess = detect_form(scans)
    assert guess.form is None and guess.reason.startswith(
        "page 1 is a UB-04, but page 2 is not clearly one: page 2 looks like a CMS-1500")


def test_a_letter_after_the_claim_goes_to_a_person(tmp_path):
    letter = tmp_path / "letter.pdf"
    _other_page("letter", "digital")(letter)
    pdf = _bundle(tmp_path / "with_letter.pdf", (pdf_path(DIGITAL_UB), 0), (letter, 0))
    guess = detect_form(pdf)
    assert guess.form is None and guess.reason.startswith("page 1 is a UB-04, but page 2 is not clearly one: "
                                                          "the text layer of page 2 has no form title")


def test_a_blank_page_after_the_claim_is_allowed(tmp_path):
    blank = tmp_path / "blank.pdf"
    _blank_page(blank)
    pdf = _bundle(tmp_path / "with_blank.pdf", (pdf_path(SCANNED_CMS), 0), (blank, 0))
    guess = detect_form(pdf)
    assert guess.form == CMS1500 and guess.method == "picture"


# =============================================================================
# Pages that are not claim forms, or not readable: a person decides
# =============================================================================


def _blank_page(path):
    canvas = Canvas(str(path), pagesize=(612, 792), invariant=1)
    canvas.showPage()
    canvas.save()


def _no_page(path):
    with open(path, "wb") as file:
        PdfWriter().write(file)


def _turned(claim_id: str, angle: int):
    """A dev claim's page 1 as a picture at 150 dpi, turned (upside down: 180, sideways: 90)."""
    def make(path):
        document = pdfium.PdfDocument(str(pdf_path(claim_id)))
        image = document[0].render(scale=150 / 72).to_pil().convert("RGB")
        document.close()
        image.rotate(angle, expand=True).save(path, "PDF", resolution=150)
    return make


def _digital_upside_down(path):
    """A digital CMS-1500 turned upside down by the PDF itself (/Rotate 180): its text layer is still there."""
    writer = PdfWriter()
    writer.add_page(PdfReader(pdf_path(DIGITAL_CMS)).pages[0])
    writer.pages[0].rotate(180)
    writer.write(path)


def _other_page(kind: str, capture: str):
    """The first page of a kind from generator/other_pages.py, as a digital PDF or faxed."""
    def make(path):
        draw, _count = KINDS[kind]
        clean = path.with_name("clean.pdf")
        draw(clean, random.Random(f"{kind}-0"))  # the same seed as make_pages gives page 0
        if capture == "digital":
            path.write_bytes(clean.read_bytes())
        else:
            data, _ = degrade_pdf(clean.read_bytes(), "fax", "heavy", key=f"test-{kind}", sent="12/14/2026 10:02",
                                  sender="LAKESIDE ORTHO", phone="(253) 555-0177")
            path.write_bytes(data)
    return make


NOT_CLAIM_FORMS = {
    "blank page": _blank_page,
    "no page": _no_page,
    "CMS-1500 scan upside down": _turned(SCANNED_CMS, 180),
    "UB-04 scan upside down": _turned(SCANNED_UB, 180),
    "CMS-1500 scan sideways": _turned("claim_0209", 90),
    "UB-04 scan sideways": _turned("claim_0224", 90),
    "digital CMS-1500 upside down": _digital_upside_down,
    **{f"{kind}, {capture}": _other_page(kind, capture) for kind in KINDS for capture in ("digital", "faxed")},
}


@pytest.mark.parametrize("name", sorted(NOT_CLAIM_FORMS))
def test_a_page_that_is_not_a_claim_form_is_not_recognized(tmp_path, name):
    pdf = tmp_path / "page.pdf"
    NOT_CLAIM_FORMS[name](pdf)
    guess = detect_form(pdf)
    assert guess.form is None and guess.reason
    pdf.unlink()  # and the file is not left open (on Windows an open file cannot be deleted)


def test_a_damaged_pdf_goes_to_a_person(tmp_path):
    pdf = tmp_path / "damaged.pdf"
    pdf.write_bytes(b"%PDF-1.4 not really a PDF")
    guess = detect_form(pdf)
    assert guess.form is None and guess.reason.startswith("the PDF could not be read")
    pdf.unlink()
    with pytest.raises(FileNotFoundError):  # a missing file is a mistake in the run, not a claim to review
        detect_form(tmp_path / "missing.pdf")


def test_a_claim_with_a_damaged_drawing_goes_to_a_person(tmp_path):
    data = pdf_path(DIGITAL_CMS).read_bytes()
    start = data.find(b"stream", data.find(b"/ASCII85Decode")) + len(b"stream\n") + 10
    pdf = tmp_path / "one_byte.pdf"
    pdf.write_bytes(data[:start] + b"~" + data[start + 1:])  # a character ASCII85 does not allow
    guess = detect_form(pdf)
    assert guess.form is None and guess.reason == "page 1 is blank"


def test_any_failure_to_read_the_file_goes_to_a_person(monkeypatch):
    def fail(pdf, first_only=False):
        raise ValueError("Non-Ascii85 digit found: ~")
    monkeypatch.setattr(forms, "read_pages", fail)
    guess = detect_form(pdf_path(DIGITAL_CMS))
    assert guess.form is None and guess.reason == "the PDF could not be read (ValueError: Non-Ascii85 digit found: ~)"


@pytest.mark.parametrize("claim_id", [DIGITAL_CMS, DIGITAL_UB, SCANNED_UB])
def test_a_damaged_copy_of_a_claim_is_never_sorted_as_the_other_form(tmp_path, claim_id):
    data, rng = pdf_path(claim_id).read_bytes(), random.Random(claim_id)
    for copy in range(6):  # one byte changed at random, the same bytes every run
        damaged = bytearray(data)
        damaged[rng.randrange(len(damaged))] = rng.randrange(256)
        pdf = tmp_path / f"copy_{copy}.pdf"
        pdf.write_bytes(bytes(damaged))
        assert detect_form(pdf).form in (None, DEV[claim_id]["form_type"])


# =============================================================================
# The thresholds, the margin, the saved pictures
# =============================================================================


def test_the_thresholds():
    assert (MIN_SIMILARITY, MIN_MARGIN) == (0.45, 0.25)


@pytest.mark.parametrize("scores, recognized", [
    ({CMS1500: 0.5, UB04: 0.25}, True),                 # just enough (the thresholds below, exactly)
    ({CMS1500: 0.5, UB04: 0.25 + 1e-9}, False),         # a hair too close
    ({CMS1500: 0.5 - 1e-9, UB04: 0.0}, False),          # not like either form
])
def test_the_thresholds_are_applied_to_the_unrounded_scores(monkeypatch, scores, recognized):
    monkeypatch.setattr(forms, "MIN_SIMILARITY", 0.5)  # numbers a computer holds exactly
    monkeypatch.setattr(forms, "MIN_MARGIN", 0.25)
    monkeypatch.setattr(forms, "image_scores", lambda image: scores)
    guess = detect_form(pdf_path(SCANNED_CMS))  # a scan: the picture alone decides
    assert (guess.form == CMS1500) is recognized and (guess.form is None) is not recognized


def test_the_margin_is_the_gap_between_the_two_forms():
    assert FormGuess(UB04, "picture", "", {CMS1500: 0.41, UB04: 0.75}).margin == pytest.approx(0.34)
    assert FormGuess(None, "picture", "").margin is None


def test_the_saved_pictures_are_read_again_after_a_reset(tmp_path, monkeypatch):
    saved = json.loads(forms.TEMPLATES_PATH.read_text(encoding="utf-8"))
    saved["templates"][CMS1500]["rows"][0] = 123.0
    changed = tmp_path / "form_templates.json"
    changed.write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(forms, "TEMPLATES_PATH", changed)
    forms.templates.cache_clear()
    try:
        assert forms.templates()[CMS1500]["rows"][0] == 123.0
    finally:
        monkeypatch.undo()
        forms.templates.cache_clear()
    assert forms.templates()[CMS1500]["rows"][0] != 123.0


# =============================================================================
# In the pipeline: nothing is read unless the form is known and read by the agent
# =============================================================================


class NoApiClient:
    def __init__(self):
        self.beta = self.messages = self

    def create(self, **request):
        raise AssertionError("nothing should be read")


def test_a_claim_whose_form_is_not_recognized_goes_to_a_person_unread(tmp_path, monkeypatch):
    pdf = tmp_path / "cover.pdf"
    _other_page("letter", "digital")(pdf)
    monkeypatch.setattr(pipeline, "pdf_path", lambda claim_id: pdf)
    result = pipeline.process_claim(NoApiClient(), "claim_letter")
    assert result.decision == REVIEW and result.extraction is None and result.claim is None
    assert result.review.items[0].reason.startswith("form not recognized")
    out = pipeline.to_json(result)
    assert out["form"] is None and out["claim"] is None and out["cost"] == 0
    sheet = pipeline.write_review_sheet("claim_letter", result.review, tmp_path / "sheet", form=result.form.form)
    assert "form not recognized" in sheet.read_text(encoding="utf-8")


def test_a_ub04_is_read_with_the_ub04_steps_and_its_chosen_setup(monkeypatch):
    asked = {}

    def cut_off(client, claim_id, **setup):
        asked.update(setup)
        return Ub04ExtractionResult(claim_id, setup["view"], error="the reply was cut off")

    monkeypatch.setattr(pipeline, "extract_ub04_claim", cut_off)
    monkeypatch.setattr(pipeline, "extract_claim", lambda *a, **k: pytest.fail("a UB-04 read as a CMS-1500"))
    result = pipeline.process_claim(NoApiClient(), DIGITAL_UB)
    assert asked == {"view": UB04_VIEW, "effort": UB04_EFFORT, "model": MODEL}
    assert result.decision == REVIEW and "could not be read" in result.review.items[0].reason
    assert pipeline.to_json(result)["form"] == UB04
