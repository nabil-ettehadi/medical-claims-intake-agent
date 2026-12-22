"""Tests for intake/front_door.py and the 837 decide step (review.review_electronic_claim,
pipeline.process_x12_claim). Dev claims only; no API calls.

The PDF route is tested with a client that records the request it is asked to send and then stops:
what the LLM model would receive shows which file the route read, at no cost.
"""

import base64
import ctypes
import hashlib
import io
import json
import struct
import sys
import threading
import zlib

from pathlib import Path

import numpy as np
import pypdf
import pypdfium2 as pdfium
import pytest
from PIL import Image, TiffImagePlugin
from PIL.PngImagePlugin import PngInfo

from intake.checks import run_checks
from intake import front_door, pipeline, verify, verify_ub04
from intake.config import REPO_ROOT, claim_file, dev_claim_ids, manifest, pdf_path
from intake.forms import CMS1500, FormGuess
from intake.front_door import LETTER, MARK, PDF_FILE, PICTURE, X12_FILE, picture_pdf, process_file, sniff
from intake.pipeline import IMAGE, PDF, SCANNED_PDF, X12, to_json, write_x12_review_sheet
from intake.review import ACCEPT, CLAIM_PROBLEM, FILE_PROBLEM, HIGH, LOW, REVIEW, ClaimReview, review_electronic_claim
from intake.schema import Cms1500Claim
from intake.schema_ub04 import Ub04Claim
from intake.x12_reader import FileProblem, read_837

X12_DIR = REPO_ROOT / "data" / "x12"
DEV = dev_claim_ids()
ROWS = manifest()


def text_of(claim_id: str) -> str:
    return (X12_DIR / f"{claim_id}.837").read_text(encoding="ascii")


def truth(claim_id: str) -> dict:
    fields = json.loads((X12_DIR / f"{claim_id}.json").read_text(encoding="utf-8"))["fields"]
    model = Cms1500Claim if fields["form_type"] == "CMS-1500" else Ub04Claim
    return model.model_validate(fields).model_dump(mode="json")


def segments_of(text: str) -> list[str]:
    return [line.removesuffix("~") for line in text.splitlines() if line]


def file_of(segments: list[str]) -> bytes:
    """Segments back to a file, with SE01 recounted."""
    segments = list(segments)
    st = next(i for i, s in enumerate(segments) if s.startswith("ST*"))
    se = next(i for i, s in enumerate(segments) if s.startswith("SE*"))
    parts = segments[se].split("*")
    parts[1] = str(se - st + 1)
    segments[se] = "*".join(parts)
    return "".join(f"{s}~\n" for s in segments).encode("ascii")


def first_dev(predicate) -> str:
    return next(c for c in DEV if predicate(c))


CLEAN_P = first_dev(lambda c: "005010X222A1" in text_of(c)
                    and not json.loads((X12_DIR / f"{c}.json").read_text())["metadata"]["planted_issues"])
CLEAN_I = first_dev(lambda c: "005010X223A2" in text_of(c)
                    and not json.loads((X12_DIR / f"{c}.json").read_text())["metadata"]["planted_issues"])
DIGITAL_CMS = first_dev(lambda c: ROWS[c]["form_type"] == "CMS-1500" and ROWS[c]["source"] == "digital")
SCANNED_CMS = first_dev(lambda c: ROWS[c]["form_type"] == "CMS-1500" and ROWS[c]["source"] == "scan"
                        and ROWS[c]["page_count"] == "1")
FAX_TWO_PAGES = first_dev(lambda c: ROWS[c]["source"] == "fax" and ROWS[c]["page_count"] == "2")
FAX_STANDARD = first_dev(lambda c: ROWS[c]["source"] == "fax" and ROWS[c]["degradation"] == "heavy")


def two_claims(name_of_second: str = "SECOND") -> bytes:
    """CLEAN_P with a second claim for the same subscriber."""
    segs = segments_of(text_of(CLEAN_P))
    clm = segs.index(next(s for s in segs if s.startswith("CLM*")))
    second = ["*".join(["CLM", name_of_second, *s.split("*")[2:]]) if s.startswith("CLM*") else s
              for s in segs[clm:-3]]
    return file_of(segs[:-3] + second + segs[-3:])


# =============================================================================
# 1. What a file is
# =============================================================================


def test_sniff_goes_by_the_content():
    x12 = text_of(CLEAN_P).encode("ascii")
    assert sniff(x12) == X12_FILE
    assert sniff(b"\xef\xbb\xbf\r\n" + x12) == X12_FILE       # the reader allows these before the ISA too
    pdf = pdf_path(DIGITAL_CMS).read_bytes()
    assert sniff(pdf) == PDF_FILE
    assert sniff(b"junk before the header\n" + pdf) == PDF_FILE
    for start in (b"II*\x00", b"MM\x00*", b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff\xe0"):
        assert sniff(start + b"\x00" * 64) == PICTURE
    for other in (b"", b"hello", b"GS*HC*...", b"PK\x03\x04zip"):
        assert sniff(other) is None
    note = PngInfo()
    note.add_text("Comment", "%PDF-1.7 in a picture's own text")
    assert sniff(png(Image.new("L", (85, 110), 255), pnginfo=note)) == PICTURE


# =============================================================================
# 2. An 837 file: no LLM model, one result per claim
# =============================================================================


@pytest.mark.parametrize("claim_id", [CLEAN_P, CLEAN_I])
def test_a_clean_837_claim_is_accepted_with_every_value_high(claim_id, tmp_path):
    path = tmp_path / f"{claim_id}.837"
    path.write_bytes((X12_DIR / f"{claim_id}.837").read_bytes())
    [result] = process_file(path, folder=tmp_path / "sheets")
    out = to_json(result)
    assert out["claim_id"] == claim_id and out["decision"] == ACCEPT and out["cost"] == 0
    assert out["source"] == ("837P" if claim_id == CLEAN_P else "837I")
    assert out["form"] == json.loads((X12_DIR / f"{claim_id}.json").read_text())["fields"]["form_type"]
    assert out["claim"] == truth(claim_id) and out["review_items"] == []
    assert set(out["confidence"].values()) == {HIGH}
    values_of = verify.values_of if claim_id == CLEAN_P else verify_ub04.values_of   # a value per box
    assert set(out["confidence"]) == set(values_of(result.claim))
    clm01 = next(s for s in segments_of(text_of(claim_id)) if s.startswith("CLM*")).split("*")[1]
    assert out["x12"] == {"format": out["source"], "claim_in_file": 1, "clm01": clm01}
    assert not (tmp_path / "sheets").exists()                  # no review sheet for an accepted claim


def test_an_837_batch_gives_one_result_per_claim(tmp_path):
    path = tmp_path / "batch.837"
    path.write_bytes(two_claims())
    results = process_file(path)
    assert [r.claim_id for r in results] == ["batch#1", "batch#2"]
    assert [to_json(r)["x12"]["claim_in_file"] for r in results] == [1, 2]
    assert to_json(results[1])["x12"]["clm01"] == "SECOND"
    assert all(r.decision == ACCEPT for r in results)


def test_a_broken_envelope_sends_every_claim_of_the_file_to_a_person(tmp_path):
    segs = segments_of(two_claims().decode("ascii"))
    i = next(n for n, s in enumerate(segs) if s.startswith("GE*"))
    segs[i] = "GE*1*999"                                        # the group's control number does not match
    path = tmp_path / "batch.837"
    path.write_bytes("".join(f"{s}~\n" for s in segs).encode("ascii"))
    results = process_file(path, folder=tmp_path / "sheets")
    assert len(results) == 2
    for result in results:
        assert result.decision == REVIEW
        [item] = result.review.items
        assert item.kind == FILE_PROBLEM and "GE02" in item.reason
        assert set(item.paths) == set(result.review.confidence)        # it concerns every value
        assert set(result.review.confidence.values()) == {LOW}
        sheet = (tmp_path / "sheets" / result.claim_id / "review.md").read_text(encoding="utf-8")
        assert "GE*1*999" in sheet                                       # the sheet shows where


@pytest.mark.parametrize("change, words", [
    (lambda t: t.replace("005010X222A1", "005010X224A2"), "837D"),
    (lambda t: t.replace("*00501*", "*00401*", 1), "5010"),
    (lambda t: t[: t.index("~") + 1], "functional group (GS)"),
])
def test_an_x12_file_with_no_claim_to_read_goes_to_a_person(change, words, tmp_path):
    path = tmp_path / "file.txt"
    path.write_bytes(change(text_of(CLEAN_P)).encode("ascii"))
    [result] = process_file(path, folder=tmp_path / "sheets")
    out = to_json(result)
    assert out["claim_id"] == "file" and out["source"] == X12 and out["decision"] == REVIEW
    assert out["claim"] is None and out["confidence"] == {} and "x12" not in out
    assert out["review_items"] and all(i["kind"] == FILE_PROBLEM for i in out["review_items"])
    assert any(words in i["reason"] for i in out["review_items"])
    assert (tmp_path / "sheets" / "file" / "review.md").exists()


@pytest.mark.parametrize("data", [b"", b"hello", b"PK\x03\x04 a zip file"])
def test_a_file_that_is_not_recognized_goes_to_a_person(data, tmp_path):
    path = tmp_path / "notes.dat"
    path.write_bytes(data)
    [result] = process_file(path)
    out = to_json(result)
    assert out["source"] is None and out["decision"] == REVIEW and out["claim"] is None
    [item] = out["review_items"]
    assert item["kind"] == FILE_PROBLEM and "not recognized" in item["reason"]


# =============================================================================
# 3. The 837 decide step
# =============================================================================


def read_one(claim_id: str):
    f = read_837((X12_DIR / f"{claim_id}.837").read_bytes())
    return f.claims[0]


def test_a_file_problem_without_paths_makes_every_value_low():
    x12 = read_one(CLEAN_P)
    review = review_electronic_claim(x12.claim, run_checks(x12.claim), [FileProblem("cut short", [], 40)])
    assert review.decision == REVIEW and set(review.confidence.values()) == {LOW}
    assert review.items[0].segments == [40]


def test_a_file_problem_with_paths_makes_only_those_values_low():
    x12 = read_one(CLEAN_P)
    review = review_electronic_claim(x12.claim, [], [FileProblem("bad ID", ["insured.id"], 16)])
    assert review.low == ["insured.id"]
    assert [i.kind for i in review.items] == [FILE_PROBLEM]


def test_a_failing_check_is_a_claim_problem():
    x12 = read_one(CLEAN_P)
    claim = x12.claim.model_copy(update={"total_charge": x12.claim.total_charge + 50})
    review = review_electronic_claim(claim, run_checks(claim), [])
    assert review.decision == REVIEW and {i.kind for i in review.items} == {CLAIM_PROBLEM}
    assert "total_charge" in review.low


def test_a_value_the_reader_left_blank_is_one_file_problem_not_also_a_blank_box():
    x12 = read_one("claim_0034")                                 # NM108 MI without the member ID
    flags = run_checks(x12.claim)
    assert any(f.rule == "required" and f.paths[0] == "insured.id" for f in flags)
    review = review_electronic_claim(x12.claim, flags, x12.problems)
    about_id = [i for i in review.items if "insured.id" in i.paths]
    assert [i.kind for i in about_id] == [FILE_PROBLEM]


def test_the_837_review_sheet_shows_the_segments(tmp_path):
    read = read_837((X12_DIR / "claim_0034.837").read_bytes())
    x12 = read.claims[0]
    review = review_electronic_claim(x12.claim, run_checks(x12.claim), x12.problems)
    sheet = write_x12_review_sheet("claim_0034", review, tmp_path, x12=x12, segments=read.segments)
    text = sheet.read_text(encoding="utf-8")
    assert "NM1*IL*1*" in text and "CLM*" in text and "SV1*" in text
    assert write_x12_review_sheet("x", review_electronic_claim(x12.claim, [], []), tmp_path / "x", x12=x12,
                                  segments=read.segments) is None                  # accepted: no sheet


# =============================================================================
# 4. A PDF or a picture: the PDF route, reading the file it was given
# =============================================================================


class Stop(Exception):
    pass


class RecordingClient:
    """Records the first request to the LLM model and stops there: nothing is sent."""

    def __init__(self):
        self.requests = []

    @property
    def beta(self):
        return self

    @property
    def messages(self):
        return self

    def create(self, **request):
        self.requests.append(request)
        raise Stop


def sent_pdf(client: RecordingClient) -> bytes:
    block = client.requests[0]["messages"][0]["content"][0]
    assert block["type"] == "document"
    return base64.b64decode(block["source"]["data"])


def test_a_pdf_from_anywhere_takes_the_pdf_route_and_is_what_is_sent(tmp_path):
    path = tmp_path / "from_a_clinic.pdf"
    path.write_bytes(pdf_path(DIGITAL_CMS).read_bytes())
    client = RecordingClient()
    with pytest.raises(Stop):
        process_file(path, client)
    assert sent_pdf(client) == path.read_bytes()
    assert pdf_path("from_a_clinic") != path                     # the claim id is released afterwards


def test_a_pdf_or_a_picture_needs_the_llm_client(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(pdf_path(DIGITAL_CMS).read_bytes())
    with pytest.raises(ValueError, match="client"):
        process_file(path)


def secured(source: Path, target: Path) -> Path:
    """A copy of a PDF secured with no password to open it (RC4, which pypdf writes without another library)."""
    writer = pypdf.PdfWriter(clone_from=pypdf.PdfReader(source))
    writer.encrypt(user_password="", owner_password="owner", algorithm="RC4-128")
    writer.write(target)
    return target


def test_a_secured_pdf_goes_to_a_person_with_no_llm_call(tmp_path):
    path = secured(pdf_path(DIGITAL_CMS), tmp_path / "secured.pdf")
    client = RecordingClient()
    [result] = process_file(path, client, folder=tmp_path / "out")
    out = to_json(result)
    assert client.requests == [] and out["source"] == PDF and out["decision"] == REVIEW and out["claim"] is None
    [item] = out["review_items"]
    assert item["kind"] == FILE_PROBLEM and "secured (encrypted)" in item["reason"]
    assert (tmp_path / "out" / "secured" / "review.md").exists()


def test_a_picture_takes_the_pdf_route_as_a_pdf_of_its_pixels(tmp_path):
    x = list(pypdf.PdfReader(pdf_path(SCANNED_CMS)).pages[0]["/Resources"]["/XObject"].values())[0].get_object()
    path = tmp_path / "scan.jpg"
    path.write_bytes(x._data)                                    # the scanner's JPEG
    client = RecordingClient()
    with pytest.raises(Stop):
        process_file(path, client, folder=tmp_path / "out")
    made = tmp_path / "out" / "scan" / "scan.pdf"
    assert sent_pdf(client) == made.read_bytes()
    assert same_pixels(pdf_path(SCANNED_CMS), made, [0])


def test_the_result_says_where_the_claim_came_from(tmp_path, monkeypatch):
    seen = {}

    def fake_process_claim(client, claim_id, progress):
        from intake.pipeline import IntakeResult
        from intake.review import ClaimReview
        seen[claim_id] = pdf_path(claim_id)
        return IntakeResult(claim_id, None, [], None, None, ClaimReview(ACCEPT, [], {}), None, SCANNED_PDF)

    monkeypatch.setattr("intake.front_door.process_claim", fake_process_claim)
    picture = tmp_path / "page.png"
    Image.new("L", (850, 1100), 255).save(picture)
    [result] = process_file(picture, client=object())
    assert result.source == IMAGE and seen["page"].suffix == ".pdf" and not seen["page"].exists()
    pdf = tmp_path / "claim.pdf"
    pdf.write_bytes(pdf_path(DIGITAL_CMS).read_bytes())
    [result] = process_file(pdf, client=object())
    assert result.source == SCANNED_PDF and seen["claim"] == pdf   # what the PDF route said, unchanged
    assert PDF == "PDF"


def test_claim_file_points_one_claim_id_at_a_file_for_a_while(tmp_path):
    default = pdf_path("claim_0006")
    with claim_file("claim_0006", tmp_path / "x.pdf"):
        assert pdf_path("claim_0006") == tmp_path / "x.pdf"
        assert pdf_path("claim_0007") != tmp_path / "x.pdf"
        with pytest.raises(ValueError):
            with claim_file("claim_0006", tmp_path / "y.pdf"):
                pass
    assert pdf_path("claim_0006") == default
    with pytest.raises(RuntimeError):
        with claim_file("claim_0006", tmp_path / "x.pdf"):
            raise RuntimeError
    assert pdf_path("claim_0006") == default


# =============================================================================
# 5. A picture made a PDF: every pixel unchanged
# =============================================================================


def render(pdf, scale: float = 1.0) -> list[np.ndarray]:
    doc = pdfium.PdfDocument(str(pdf))
    pages = [np.asarray(doc[i].render(scale=scale, grayscale=True).to_pil().convert("L")) for i in range(len(doc))]
    doc.close()
    return pages


def same_pixels(original, made, pages: list[int]) -> bool:
    a, b = render(original), render(made)
    return len(b) == len(pages) and all(a[i].shape == b[k].shape and (a[i] == b[k]).all()
                                        for k, i in enumerate(pages))


@pytest.mark.parametrize("claim_id", [FAX_TWO_PAGES, FAX_STANDARD])
def test_a_fax_tiff_becomes_the_same_pages(claim_id, tmp_path):
    reader = pypdf.PdfReader(pdf_path(claim_id))
    frames = [page.images[0].image for page in reader.pages]       # black and white: decoded exactly
    dpi = (round(frames[0].width / 8.5), round(frames[0].height / 11))
    buf = io.BytesIO()
    frames[0].save(buf, "TIFF", compression="group4", dpi=dpi, save_all=True, append_images=frames[1:])
    made = tmp_path / "fax.pdf"
    assert picture_pdf(buf.getvalue(), made) is None
    assert [tuple(map(float, p.mediabox[2:])) for p in pypdf.PdfReader(made).pages] == [LETTER] * len(frames)
    assert same_pixels(pdf_path(claim_id), made, list(range(len(frames))))


def test_a_jpeg_goes_into_the_pdf_unchanged(tmp_path):
    x = list(pypdf.PdfReader(pdf_path(SCANNED_CMS)).pages[0]["/Resources"]["/XObject"].values())[0].get_object()
    made = tmp_path / "scan.pdf"
    assert picture_pdf(x._data, made) is None
    y = list(pypdf.PdfReader(made).pages[0]["/Resources"]["/XObject"].values())[0].get_object()
    stream = b"".join(y._data.split())
    assert base64.a85decode(stream.removesuffix(b"~>")) == x._data
    assert same_pixels(pdf_path(SCANNED_CMS), made, [0])


def png16_rgb(width: int, height: int) -> bytes:
    """A white 16-bit color PNG (Pillow cannot write one)."""
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    rows = b"".join(b"\x00" + b"\xff" * (width * 6) for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def png(image: Image.Image, **save) -> bytes:
    buf = io.BytesIO()
    image.save(buf, "PNG", **save)
    return buf.getvalue()


def test_a_picture_with_no_resolution_goes_on_a_letter_page_only_if_it_has_that_shape(tmp_path):
    made = tmp_path / "a.pdf"
    assert picture_pdf(png(Image.new("L", (1275, 1650), 255)), made) is None
    assert tuple(map(float, pypdf.PdfReader(made).pages[0].mediabox[2:])) == LETTER
    square = tmp_path / "b.pdf"
    reason = picture_pdf(png(Image.new("L", (1000, 1000), 255)), square)
    assert "not the shape of a letter page" in reason and not square.exists()


def test_every_page_is_a_letter_page_whatever_resolution_the_picture_claims(tmp_path):
    # Pillow gives a JPEG whose EXIF has no resolution 72 dpi: the page is still letter (crops assume it)
    exif = Image.Exif()
    exif[0x010F] = "ACME SCANNER"
    buf = io.BytesIO()
    Image.new("L", (1275, 1650), 255).save(buf, "JPEG", exif=exif)
    assert Image.open(io.BytesIO(buf.getvalue())).info["dpi"] == (72, 72)
    made = tmp_path / "a.pdf"
    assert picture_pdf(buf.getvalue(), made) is None
    assert tuple(map(float, pypdf.PdfReader(made).pages[0].mediabox[2:])) == LETTER
    square = tmp_path / "b.pdf"                                   # 10 x 10 inches: not a claim form's page
    reason = picture_pdf(png(Image.new("L", (1000, 1000), 255), dpi=(100, 100)), square)
    assert "not the shape of a letter page" in reason and not square.exists()


def test_a_transparent_background_becomes_white(tmp_path):
    picture = Image.new("RGBA", (850, 1100), (0, 0, 0, 0))
    picture.paste((10, 20, 30, 255), (100, 100, 200, 200))
    made = tmp_path / "a.pdf"
    assert picture_pdf(png(picture), made) is None
    page = render(made, 100 / 72)[0]
    assert page[500, 500] == 255 and page[150, 150] < 40


@pytest.mark.parametrize("data, words", [
    (b"\x89PNG\r\n\x1a\n" + b"\x00" * 40, "could not be read"),
    (b"\xff\xd8\xff\xe0 not a jpeg", "could not be read"),
    (png(Image.new("I;16", (850, 1100))), "16 bits"),
    (png16_rgb(850, 1100), "16 bits"),                       # Pillow opens it as 8-bit RGB
])
def test_a_picture_that_cannot_be_made_a_pdf_is_refused(data, words, tmp_path):
    made = tmp_path / "a.pdf"
    reason = picture_pdf(data, made)
    assert reason and words in reason and not made.exists() and " at 0x" not in reason   # no address in memory


def test_a_refused_picture_goes_to_a_person(tmp_path):
    path = tmp_path / "photo.png"
    path.write_bytes(png(Image.new("L", (1000, 1000), 255)))
    [result] = process_file(path, client=RecordingClient(), folder=tmp_path / "out")
    assert result.source == IMAGE and result.decision == REVIEW and result.review.items[0].kind == FILE_PROBLEM
    assert (tmp_path / "out" / "photo" / "review.md").exists()


# =============================================================================
# 6. Odd files, reruns and names in use
# =============================================================================


def test_a_damaged_pdf_goes_to_a_person_with_a_review_sheet(tmp_path):
    path = tmp_path / "damaged.pdf"
    path.write_bytes(pdf_path(DIGITAL_CMS).read_bytes()[:3000])
    client = RecordingClient()
    [result] = process_file(path, client, folder=tmp_path / "out")
    assert result.decision == REVIEW and "could not be read" in result.review.items[0].reason
    assert client.requests == []                                    # nothing was sent
    assert (tmp_path / "out" / "damaged" / "review.md").exists()


def test_an_unrecognized_scanned_pdf_says_it_was_scanned(tmp_path):
    noise = Image.fromarray(((np.random.default_rng(0).random((1650, 1275)) > 0.5) * 255).astype(np.uint8))
    pdf = tmp_path / "noise.pdf"
    assert picture_pdf(png(noise), pdf) is None
    [result] = process_file(pdf, RecordingClient())
    assert result.form.form is None and result.source == SCANNED_PDF


def test_a_jpeg_that_does_not_decode_is_refused(tmp_path):
    x = list(pypdf.PdfReader(pdf_path(SCANNED_CMS)).pages[0]["/Resources"]["/XObject"].values())[0].get_object()
    half = x._data[: len(x._data) // 2]                              # the header is fine; the pixels stop
    made = tmp_path / "a.pdf"
    reason = picture_pdf(half, made)
    assert "could not be read" in reason and not made.exists()
    path = tmp_path / "half.jpg"
    path.write_bytes(half)
    [result] = process_file(path, RecordingClient())
    assert result.decision == REVIEW and result.source == IMAGE


def test_a_tiff_preview_is_not_a_page(tmp_path):
    buf = io.BytesIO()
    with TiffImagePlugin.AppendingTiffWriter(buf, True) as tiff:
        Image.new("1", (1734, 2156), 1).save(tiff, "TIFF", dpi=(204, 196), compression="group4")
        tiff.newFrame()
        Image.new("L", (170, 220), 255).save(tiff, "TIFF", tiffinfo={254: 1})   # NewSubfileType 1: a preview
        tiff.newFrame()
    made = tmp_path / "a.pdf"
    assert picture_pdf(buf.getvalue(), made) is None and len(pypdf.PdfReader(made).pages) == 1


def test_a_check_on_a_value_survives_a_file_problem_about_a_whole_part():
    x12 = read_one(CLEAN_P)
    lines = [line.model_copy(update={"charges": None}) for line in x12.claim.service_lines]
    claim = x12.claim.model_copy(update={"service_lines": lines})
    whole = FileProblem("CLM05 is '21:A:1'", ["service_lines"], 23)        # about all the lines, not the charges
    review = review_electronic_claim(claim, run_checks(claim), [whole])
    assert any(i.kind == CLAIM_PROBLEM and "service_lines[0].charges" in i.paths for i in review.items)


def test_blank_charges_reach_the_reviewer_with_a_broken_clm05(tmp_path):
    segs = segments_of(text_of(CLEAN_P))
    segs = ["*".join(p[:2] + [""] + p[3:]) if (p := s.split("*"))[0] == "SV1" else s for s in segs]
    segs = ["*".join(p[:5] + ["21:A:1"] + p[6:]) if (p := s.split("*"))[0] == "CLM" else s for s in segs]
    path = tmp_path / "c.837"
    path.write_bytes(file_of(segs))
    [result] = process_file(path)
    n = len(result.claim.service_lines)
    assert all(any(f"service_lines[{i}].charges" in item.paths for item in result.review.items) for i in range(n))
    assert any(i.kind == FILE_PROBLEM and "CLM05" in i.reason for i in result.review.items)


def test_a_rerun_replaces_what_an_earlier_file_with_the_name_left(tmp_path):
    path, out = tmp_path / "acct.837", tmp_path / "out"
    path.write_bytes((X12_DIR / "claim_0034.837").read_bytes())
    assert process_file(path, folder=out)[0].decision == REVIEW and (out / "acct" / "review.md").exists()
    path.write_bytes((X12_DIR / f"{CLEAN_P}.837").read_bytes())
    assert process_file(path, folder=out)[0].decision == ACCEPT and not (out / "acct").exists()


def test_a_name_in_use_is_refused_before_anything_is_written(tmp_path):
    out = tmp_path / "out"
    (out / "scan").mkdir(parents=True)
    (out / "scan" / "theirs.txt").write_text("the other file's")
    picture = tmp_path / "scan.png"
    picture.write_bytes(png(Image.new("L", (850, 1100), 255)))
    with claim_file("scan", tmp_path / "other.pdf"):                   # another file named scan, in process
        with pytest.raises(ValueError, match="in use"):
            process_file(picture, RecordingClient(), folder=out)
    assert (out / "scan" / "theirs.txt").exists() and not (out / "scan" / "scan.pdf").exists()


def test_claim_ids_are_reserved_one_thread_at_a_time(tmp_path):
    start, done, holders, refused = threading.Barrier(8), threading.Event(), [], []

    def take():
        start.wait()
        try:
            with claim_file("same", tmp_path / "x.pdf"):
                holders.append(1)
                done.wait(timeout=10)
        except ValueError:
            refused.append(1)
            if len(refused) == 7:
                done.set()

    threads = [threading.Thread(target=take) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    assert holders == [1] and len(refused) == 7
    assert pdf_path("same") != tmp_path / "x.pdf"                    # released afterwards


# =============================================================================
# 7. Names, folders and numbers, after the second review
# =============================================================================

PLANTED_BREAK = (X12_DIR / "claim_0034.837").read_bytes()   # a file problem: it goes to a person, with a sheet


@pytest.mark.parametrize("file_name", ["...837", "..837", "...txt", "acct#2.837", "acct .837"])
def test_a_name_that_cannot_be_a_claim_id_is_refused_and_nothing_is_removed(file_name, tmp_path):
    inbox, out = tmp_path / "inbox", tmp_path / "out"
    inbox.mkdir()
    (out / "other").mkdir(parents=True)
    (out / "other" / "review.md").write_text("another claim's")
    (tmp_path / "precious.txt").write_text("not the agent's")
    path = inbox / file_name
    path.write_bytes(PLANTED_BREAK)
    with pytest.raises(ValueError, match="cannot be a claim id"):
        process_file(path, folder=out)
    assert (out / "other" / "review.md").exists() and (tmp_path / "precious.txt").exists()
    assert sorted(p.name for p in out.iterdir()) == ["other"]


def test_a_file_inside_a_folder_its_results_replace_is_refused(tmp_path):
    out = tmp_path / "out"
    (out / "acct").mkdir(parents=True)
    path = out / "acct" / "acct.837"
    path.write_bytes(PLANTED_BREAK)
    with pytest.raises(ValueError, match="a folder its results replace"):
        process_file(path, folder=out)
    assert path.exists()


@pytest.mark.parametrize("data", [PLANTED_BREAK, b"not a claim file"])
def test_every_route_refuses_a_name_in_use_whatever_its_case(data, tmp_path):
    out = tmp_path / "out"
    (out / "dup").mkdir(parents=True)
    (out / "dup" / "dup.pdf").write_bytes(b"the PDF of a picture named dup, in process")
    path = tmp_path / "dup.837"
    path.write_bytes(data)
    with claim_file("DUP", out / "dup" / "dup.pdf"):
        with pytest.raises(ValueError, match="in use"):
            process_file(path, folder=out)
    assert (out / "dup" / "dup.pdf").exists()


def test_a_rerun_removes_the_folders_of_every_claim_the_file_had_and_no_other(tmp_path):
    path, out = tmp_path / "acct.837", tmp_path / "out"
    for other in ("acctx", "acct#1x", "acct_2"):      # other files' folders
        (out / other).mkdir(parents=True)
    broken_batch = two_claims().replace(b"IEA*1*", b"IEA*2*")   # a broken envelope: both claims to a person
    assert broken_batch != two_claims()

    def run(data):
        path.write_bytes(data)
        process_file(path, folder=out)
        return sorted(p.name for p in out.iterdir())

    assert run(broken_batch) == ["acct#1", "acct#1x", "acct#2", "acct_2", "acctx"]
    assert run(PLANTED_BREAK) == ["acct", "acct#1x", "acct_2", "acctx"]
    assert run(broken_batch) == ["acct#1", "acct#1x", "acct#2", "acct_2", "acctx"]
    assert run((X12_DIR / f"{CLEAN_P}.837").read_bytes()) == ["acct#1x", "acct_2", "acctx"]


def test_something_in_the_way_of_the_results_is_refused_and_nothing_is_removed(tmp_path):
    out = tmp_path / "out"
    (out / "acct#1").mkdir(parents=True)
    (out / "acct").write_text("a file, not a folder")
    path = tmp_path / "acct.837"
    path.write_bytes(PLANTED_BREAK)
    with pytest.raises(ValueError, match="in the way"):
        process_file(path, folder=out)
    assert (out / "acct").read_text() == "a file, not a folder" and (out / "acct#1").is_dir()


@pytest.mark.parametrize("claim_id, segment, element", [(CLEAN_P, "SV1", 4), (CLEAN_P, "SV1", 2),
                                                         (CLEAN_I, "SV2", 3), (CLEAN_I, "CLM", 2)])
def test_a_number_too_long_goes_to_a_person_and_the_json_stays_strict(claim_id, segment, element, tmp_path):
    segs = [("*".join(p[:element] + ["9" * 400] + p[element + 1:]) if (p := s.split("*"))[0] == segment else s)
            for s in segments_of(text_of(claim_id))]
    path = tmp_path / "long.837"
    path.write_bytes(file_of(segs))
    [result] = process_file(path)
    assert result.decision == REVIEW
    json.dumps(to_json(result), allow_nan=False)


def test_a_missing_address_is_one_item_not_also_each_blank_box(tmp_path):
    segs = segments_of(text_of(CLEAN_I))
    i = segs.index(next(s for s in segs if s.startswith("NM1*85*")))
    assert segs[i + 1].startswith("N3*") and segs[i + 2].startswith("N4*")
    del segs[i + 1: i + 3]
    path = tmp_path / "c.837"
    path.write_bytes(file_of(segs))
    [result] = process_file(path)
    about_address = [item for item in result.review.items
                     if any(p.startswith("billing_provider.address") for p in item.paths)]
    assert [item.kind for item in about_address] == [FILE_PROBLEM]


def test_a_folder_the_front_door_did_not_make_is_never_removed(tmp_path):
    out = tmp_path / "out"                                 # say, a folder that already held other things
    (out / "archive").mkdir(parents=True)
    (out / "archive" / "notes.txt").write_text("someone's notes")
    path = tmp_path / "archive.837"
    path.write_bytes(PLANTED_BREAK)
    with pytest.raises(ValueError, match="not a folder this agent made"):
        process_file(path, folder=out)
    assert (out / "archive" / "notes.txt").exists()


def test_a_marked_folder_holding_a_file_the_agent_did_not_write_is_never_removed(tmp_path):
    path, out = tmp_path / "acct.837", tmp_path / "out"
    path.write_bytes(PLANTED_BREAK)
    process_file(path, folder=out)
    (out / "acct" / "notes.txt").write_text("a reviewer's notes")
    with pytest.raises(ValueError, match="notes.txt, which this agent did not write"):
        process_file(path, folder=out)
    assert sorted(p.name for p in (out / "acct").iterdir()) == [MARK, "notes.txt", "review.md"]


def test_a_folder_whose_name_differs_only_in_case_is_never_taken_or_removed(tmp_path, monkeypatch):
    """On a disk that ignores case, where the system's own names do not (macOS): Acct is acct."""
    monkeypatch.setattr(front_door.os.path, "normcase", lambda name: name)
    path, out = tmp_path / "acct.837", tmp_path / "out"
    (out / "Acct").mkdir(parents=True)
    (out / "Acct" / "notes.txt").write_text("someone's notes")
    path.write_bytes(PLANTED_BREAK)
    with pytest.raises(ValueError, match="but for case"):
        front_door.old_folders(out, "acct")
    with pytest.raises(ValueError):          # on Windows check_name sees it first: out/acct resolves to out/Acct
        process_file(path, folder=out)
    assert [p.name for p in (out / "Acct").iterdir()] == ["notes.txt"]


@pytest.mark.parametrize("name", ["a\nb.837", "b\udc80.pdf"])
def test_a_name_with_a_control_character_or_no_valid_text_is_refused_unread(name, tmp_path):
    with pytest.raises(ValueError, match="control character"):
        process_file(tmp_path / name)                      # the file does not exist: it is not even read


def test_a_review_sheet_that_cannot_be_written_gives_back_the_result(tmp_path, monkeypatch):
    def full_disk(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(front_door, "write_review_sheet", full_disk)
    monkeypatch.setattr(front_door, "process_claim", lambda client, name, progress: pipeline.IntakeResult(
        name, None, [], None, None, ClaimReview(REVIEW, [], {}), FormGuess(CMS1500, "test", "a stand-in")))
    path = tmp_path / "acct.pdf"
    path.write_bytes(b"%PDF-1.4 a stand-in")
    with pytest.raises(front_door.NotWritten) as error:
        process_file(path, client=object(), folder=tmp_path / "out")
    assert [r.claim_id for r in error.value.results] == ["acct"] and isinstance(error.value.__cause__, OSError)


def test_a_claim_folder_lists_the_files_the_agent_wrote_in_it(tmp_path):
    path = tmp_path / "acct.837"
    path.write_bytes(PLANTED_BREAK)
    process_file(path, folder=tmp_path / "out")
    sheet = tmp_path / "out" / "acct" / "review.md"
    assert (tmp_path / "out" / "acct" / MARK).read_text(encoding="utf-8").splitlines() == [
        front_door.MARK_NOTE, f"{hashlib.sha256(sheet.read_bytes()).hexdigest()}  review.md"]


def test_a_claim_folder_an_earlier_version_made_is_left_alone(tmp_path):
    folder = tmp_path / "out" / "acct"
    folder.mkdir(parents=True)
    (folder / MARK).write_text("Made by the claim intake front door: removed when a file with this name is processed "
                               "again.\n", encoding="utf-8")
    (folder / "review.md").write_text("an earlier sheet")
    path = tmp_path / "acct.837"
    path.write_bytes(PLANTED_BREAK)
    with pytest.raises(front_door.Refused, match="an earlier version of the agent made it"):
        process_file(path, folder=tmp_path / "out")
    assert (folder / "review.md").read_text() == "an earlier sheet"


def test_a_file_the_agent_writes_only_on_another_route_is_a_persons(tmp_path):
    path = tmp_path / "acct.837"
    path.write_bytes(PLANTED_BREAK)
    process_file(path, folder=tmp_path / "out")
    (tmp_path / "out" / "acct" / "acct.pdf").write_bytes(b"%PDF-1.4 marked up")   # an 837 claim has no such PDF
    with pytest.raises(front_door.Refused, match="acct.pdf, which this agent did not write"):
        process_file(path, folder=tmp_path / "out")
    assert (tmp_path / "out" / "acct" / "acct.pdf").read_bytes() == b"%PDF-1.4 marked up"


def test_the_front_door_marks_the_folders_it_makes(tmp_path):
    path, out = tmp_path / "acct.837", str(tmp_path / "out")      # a folder may be given as a str
    path.write_bytes(PLANTED_BREAK)
    process_file(path, folder=out)
    assert sorted(p.name for p in (tmp_path / "out" / "acct").iterdir()) == [MARK, "review.md"]


def short_name(path) -> str | None:
    """Windows' 8.3 name for an existing path, if the volume makes them."""
    if sys.platform != "win32":
        return None
    buffer = ctypes.create_unicode_buffer(260)
    ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, 260)
    name = Path(buffer.value).name
    return name if name and name != Path(path).name else None


def test_a_short_name_for_another_claims_folder_is_refused(tmp_path):
    out = tmp_path / "out"
    first = tmp_path / "longclaimname.837"
    first.write_bytes(PLANTED_BREAK)
    process_file(first, folder=out)
    short = short_name(out / "longclaimname")
    if short is None:
        pytest.skip("this volume makes no short names")
    other = tmp_path / f"{short}.txt"
    other.write_bytes(b"not a claim file")
    with pytest.raises(ValueError, match="a folder of its own"):
        process_file(other, folder=out)
    assert (out / "longclaimname" / "review.md").read_text(encoding="utf-8").startswith("# Review: longclaimname")
