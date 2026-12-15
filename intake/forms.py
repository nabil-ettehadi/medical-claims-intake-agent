"""Which claim form is it? The first step for every claim, before any LLM call.

    python -m intake.forms templates   # rebuild form_templates.json from the digital dev claims (free)
    python -m intake.forms check       # dev claims and other pages: results/form_detection_dev.md (free)

The agent reads a CMS-1500 (a professional claim: a doctor's office) and a
UB-04 (an institutional claim: a hospital, also called the CMS-1450) with
different prompts, schemas and box maps, so it must first know which form it
holds. Code decides, page by page:

  picture   the ink of the page is compared with a reference picture of each
            form (the average page 1 of that form's digital dev claims).
            The page is cleaned and lined up with the form first: a scan or a
            fax may have dark edges, be a little crooked, moved or shrunk.
            The better match wins only if it is a good match AND clearly
            better than the other form (the margin).
  title     a digital PDF has a text layer. It must have the form's title
            where that form prints it ("HEALTH INSURANCE CLAIM FORM" across
            the top of a CMS-1500, "UB-04 CMS-1450" at the bottom left of a
            UB-04), and the picture must agree with the title.

Page 1 decides the form, and every later page must be the same form (a blank
page is allowed: the back of a scanned sheet), because the whole claim is read
with that form's box map.

Anything else goes to a person as "form not recognized": a page that looks
like neither form or could be either, a title that the picture contradicts, a
text layer without a title, a blank page 1, a cover letter, a page upside down,
a claim with a page of another form or a letter after it, a file that cannot
be read. Both forms are letter-size pages, so the page size cannot tell them
apart.
"""

import argparse
import ctypes
import json
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from functools import cache
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageFilter

from intake.config import REPO_ROOT, manifest, pdf_path
from intake.pdf_views import _PDFIUM_LOCK

CMS1500, UB04 = "CMS-1500", "UB-04"
FORMS = (CMS1500, UB04)
PAGE_W, PAGE_H = 612, 792  # a letter page, in points (1/72 inch)
TEMPLATES_PATH = Path(__file__).with_name("form_templates.json")

# =============================================================================
# 1. The title in the text layer
# =============================================================================
# Where each form prints its title: (title, left, right, top, bottom) in
# points from the top-left corner of the page. The title sits about 66 points
# from the top on a CMS-1500 and about 715 on a UB-04 (the middle of its
# letters); the bands leave room for a page printed a little off. A title
# anywhere else does not count (a cover letter that says "Re: UB-04 CMS-1450
# claim" is not a UB-04).

TITLES = {
    CMS1500: ("HEALTH INSURANCE CLAIM FORM", 0, PAGE_W, 0, 160),
    UB04: ("UB-04 CMS-1450", 0, 200, 640, PAGE_H),
}


def page_text(page: pdfium.PdfPage) -> list[tuple[str, float, float]]:
    """The characters of a page's text layer as (character, x, y), in the order the PDF draws them:
    the middle of each character, in points from the top-left corner of the page as it is shown,
    on a letter page like the picture. PDFium places them (the same engine that draws the
    picture): through drawings reused on the page, the page's crop box and its turn (/Rotate).
    Empty for a scan or a fax (no text layer)."""
    characters = []
    x, y = ctypes.c_int(), ctypes.c_int()
    textpage = page.get_textpage()
    try:
        for index in range(textpage.count_chars()):
            character = chr(pdfium_c.FPDFText_GetUnicode(textpage.raw, index))
            if character.isspace() or not character.isprintable():
                continue
            left, bottom, right, top = textpage.get_charbox(index, loose=True)  # loose: the whole line height
            pdfium_c.FPDF_PageToDevice(page.raw, 0, 0, PAGE_W, PAGE_H, 0, (left + right) / 2, (bottom + top) / 2,
                                       ctypes.byref(x), ctypes.byref(y))
            characters.append((character, float(x.value), float(y.value)))
    finally:
        textpage.close()
    return characters


def _squeezed(text: str) -> str:
    """Capitals without spaces, so that a title drawn in pieces still matches."""
    return "".join(text.split()).upper()


def titles_in_place(pieces: list[tuple[str, float, float]]) -> list[str]:
    """The forms whose title is printed where that form prints it. pieces: (text, x, y), characters
    or longer pieces, in the order the PDF draws them."""
    found = []
    for form, (title, left, right, top, bottom) in TITLES.items():
        inside = "".join(text for text, x, y in pieces if left <= x < right and top <= y < bottom)
        if _squeezed(title) in _squeezed(inside):
            found.append(form)
    return found


# =============================================================================
# 2. The picture of a page: where the ink is
# =============================================================================
# A page is drawn at 72 dpi: one pixel per point, 612 x 792 on a letter page.

NOISE = 32     # darkness (0 to 255) that paper grain, scanner noise or fax speckle can reach: never ink
EDGE_MAX = 36  # points: dark bands up to half an inch deep at the edges are removed
ANGLES = sorted(np.round(np.arange(-4.0, 4.01, 0.2), 1), key=abs)  # degrees tried when straightening, 0 first


@dataclass
class Page:
    picture: Image.Image                     # in shades of grey, one pixel per point, stretched to letter
    text: list[tuple[str, float, float]]     # its text layer (see page_text); empty for a scan or a fax


def read_pages(pdf: Path, first_only: bool = False) -> list[Page]:
    """Every page of the PDF (or only page 1), as code sees it. Empty: the PDF has no page."""
    data = Path(pdf).read_bytes()  # PDFium opens it from memory: a file it fails to open can stay locked
    pages = []
    with _PDFIUM_LOCK:  # PDFium is not thread-safe (see pdf_views.py)
        document = pdfium.PdfDocument(data)
        try:
            for index in range(min(len(document), 1) if first_only else len(document)):
                page = document[index]
                picture = page.render(scale=1, grayscale=True).to_pil().convert("L")
                pages.append(Page(picture.resize((PAGE_W, PAGE_H)), page_text(page)))
        finally:
            document.close()
    return pages


def page_picture(pdf: Path) -> Image.Image | None:
    """Page 1 as a picture (see Page). None: the PDF has no page."""
    pages = read_pages(pdf, first_only=True)
    return pages[0].picture if pages else None


def _brightest_around(page: np.ndarray, size: int = 9) -> np.ndarray:
    """The brightest value in the size x size square around each pixel (along the rows, then the columns)."""
    reach = size // 2
    padded = np.pad(page, reach, mode="edge")
    height, width = page.shape
    across = padded[:, :width].copy()
    for k in range(1, size):
        np.maximum(across, padded[:, k:k + width], out=across)
    around = across[:height].copy()
    for k in range(1, size):
        np.maximum(around, across[k:k + height], out=around)
    return around


def ink_of(image: Image.Image) -> np.ndarray:
    """Where the ink is: True or False for each pixel.

    The darkness of a pixel is how much darker it is than the paper around it
    (the brightest value nearby, smoothed): so a scan's grey paper is not ink.
    Ink is darker than NOISE, and at least half as dark as the page's typical
    ink (the median darkness of its dark pixels). The median, not the darkest
    pixel: a black stamp or barcode on a faded scan must not hide the form's
    grey print.
    """
    page = np.asarray(image)
    brightest = Image.fromarray(_brightest_around(page))
    background = np.asarray(brightest.filter(ImageFilter.GaussianBlur(8)), dtype=float)
    darkness = np.clip(background - page, 0, None)
    dark = darkness[darkness > NOISE]
    if dark.size == 0:  # a blank page
        return np.zeros(page.shape, dtype=bool)
    return darkness > max(NOISE, 0.5 * float(np.median(dark)))


def remove_dark_edges(image: Image.Image) -> tuple[Image.Image, float]:
    """(the page with the dark bands at its edges painted the paper's grey, that grey).

    A scanner lid or a fax leaves dark bands at the edges: rows or columns, from
    the edge inward, that are mostly darker than 60% of the paper's grey (the
    paper is what most of a page is: its median grey).
    """
    page = np.asarray(image).copy()
    paper = float(np.median(page))
    dark = page < 0.6 * paper
    depths = []
    for lines in (dark, dark[::-1], dark.T, dark.T[::-1]):  # from the top, the bottom, the left, the right
        share = lines.mean(axis=1)
        depth = 0
        while depth < EDGE_MAX and share[depth] >= 0.5:
            depth += 1
        depths.append(depth)
    top, bottom, left, right = depths
    page[:top] = paper
    page[PAGE_H - bottom:] = paper
    page[:, :left] = paper
    page[:, PAGE_W - right:] = paper
    return Image.fromarray(page), paper


def straighten_angle(ink: np.ndarray) -> float:
    """The small turn, in degrees, that makes the page straight. Straight, the ink lines up in rows:
    the totals of the rows are then the most uneven (the sum of their squares is the largest)."""
    picture = Image.fromarray(ink.astype(np.uint8) * 255)
    best_angle, best_score = 0.0, -1.0
    for angle in ANGLES:  # 0 first: a tie keeps the smaller turn
        rows = np.asarray(picture.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0), dtype=float)
        score = float((rows.sum(axis=1) ** 2).sum())
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def clean_ink(image: Image.Image) -> np.ndarray:
    """The ink of a page as 0/1 numbers, its dark edges removed and the page straightened."""
    image, paper = remove_dark_edges(image)
    ink = ink_of(image)
    angle = straighten_angle(ink)
    if angle:
        image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=int(paper))  # corners: paper
        ink = ink_of(image)
    return ink.astype(float)


# =============================================================================
# 3. Lining the page up with a form, and comparing
# =============================================================================
# A page may be moved (up to an inch) or printed smaller or larger (86% to
# 106%). The rows of the page are lined up with the rows of the form by their
# ink: the totals of the rows go up and down with the form's lines and text.
# The same for the columns. Then the ink of the lined-up page is compared with
# the form, square by square.

SCALES = np.round(np.arange(0.86, 1.0601, 0.01), 2)
SHIFT = 72  # points
CELL = 9    # points per square of the ink grid (1/8 inch): a grid of 88 x 68 squares
BLUR = 2.0  # points: the ink is blurred a little first, so that a line a point away still matches


def profile(ink: np.ndarray, axis: int) -> np.ndarray:
    """The share of ink in each row (axis 1) or each column (axis 0), smoothed a little."""
    x = np.arange(-6, 7)
    kernel = np.exp(-x ** 2 / (2 * 1.5 ** 2))
    return np.convolve(ink.mean(axis=axis), kernel / kernel.sum(), mode="same")


def best_fit(page_profile: np.ndarray, form_profile: np.ndarray) -> tuple[float, float]:
    """(scale, shift): where the form's rows (or columns) are on the page. Form position t is
    page position scale * t + shift; the pair under which the page's profile goes up and down
    most like the form's wins (a correlation)."""
    t = np.arange(len(form_profile), dtype=float)
    form = form_profile - form_profile.mean()
    form = form / np.linalg.norm(form)
    positions = np.arange(len(page_profile))
    best, best_score = (1.0, 0.0), -2.0
    for scale in SCALES:
        for shift in range(-SHIFT, SHIFT + 1):
            values = np.interp(scale * t + shift, positions, page_profile, left=0.0, right=0.0)
            values = values - values.mean()
            length = np.linalg.norm(values)
            if length == 0:
                continue
            score = float((values * form).sum() / length)
            if score > best_score:
                best, best_score = (float(scale), float(shift)), score
    return best


def ink_grid(ink: np.ndarray, sx: float = 1.0, dx: float = 0.0, sy: float = 1.0, dy: float = 0.0) -> np.ndarray | None:
    """The ink lined up with a form (form point (x, y) is page point (sx * x + dx, sy * y + dy)),
    blurred and averaged over squares of CELL points: 88 x 68 numbers, centred and scaled to
    length 1 (None: no ink)."""
    picture = Image.fromarray((ink * 255).astype(np.uint8))
    if (sx, dx, sy, dy) != (1.0, 0.0, 1.0, 0.0):
        picture = picture.transform((PAGE_W, PAGE_H), Image.Transform.AFFINE, (sx, 0, dx, 0, sy, dy),
                                    resample=Image.Resampling.BILINEAR, fillcolor=0)
    blurred = np.asarray(picture.filter(ImageFilter.GaussianBlur(BLUR)), dtype=float)
    rows, columns = PAGE_H // CELL, PAGE_W // CELL
    grid = blurred[: rows * CELL, : columns * CELL].reshape(rows, CELL, columns, CELL).mean(axis=(1, 3))
    grid -= grid.mean()
    length = np.linalg.norm(grid)
    return grid / length if length > 0 else None


# =============================================================================
# 4. The reference pictures (form_templates.json)
# =============================================================================


def dev_digital_claims() -> dict[str, list[str]]:
    """form -> its digital dev claims: the claims the reference pictures are made from."""
    rows = manifest()
    return {form: sorted(c for c, r in rows.items() if r["split"] == "dev" and r["form_type"] == form
                         and r["source"] == "digital") for form in FORMS}


def build_templates() -> dict[str, dict[str, np.ndarray]]:
    """The reference picture of each form, from page 1 of its digital dev claims: the average ink
    of each row and of each column (to line a page up), and the average ink grid (to compare)."""
    built = {}
    for form, claim_ids in dev_digital_claims().items():
        inks = [clean_ink(page_picture(pdf_path(claim_id))) for claim_id in claim_ids]
        grid = np.mean([ink_grid(ink) for ink in inks], axis=0)
        built[form] = {"rows": np.mean([profile(ink, 1) for ink in inks], axis=0),
                       "columns": np.mean([profile(ink, 0) for ink in inks], axis=0),
                       "grid": grid / np.linalg.norm(grid)}
    return built


@cache
def templates() -> dict[str, dict[str, np.ndarray]]:
    """The saved reference pictures (read once; templates.cache_clear() reads them again)."""
    saved = json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))["templates"]
    return {form: {part: np.array(values) for part, values in saved[form].items()} for form in FORMS}


# =============================================================================
# 5. The decision
# =============================================================================
# Set from pages of two kinds (python -m intake.forms check): the dev claims,
# which must be recognized, and 336 pages that are not claim forms (letters,
# tables, other boxed forms, fax covers, memos; clean, scanned and faxed:
# generator/other_pages.py), which must not be. Such a page can look a little
# like a claim form (similarity up to 0.55: lines of text, margins), but about
# as much like both forms: its margin is at most 0.18. A dev claim's margin is
# at least 0.41, and still 0.32 when the page is moved, shrunk, turned, edged
# in black, stamped or written on (generator/page_changes.py). The margin
# threshold is about halfway; the similarity threshold is a second guard, well
# below every claim (0.58).

MIN_SIMILARITY = 0.45  # the better match must look like a claim form ...
MIN_MARGIN = 0.25      # ... and clearly more like that form than like the other


def clear_form(scores: dict[str, float]) -> str | None:
    """The form a page clearly looks like (similar enough, and by a wide enough margin), or None."""
    if len(scores) != len(FORMS):
        return None
    best, other = sorted(FORMS, key=lambda form: scores[form], reverse=True)
    return best if scores[best] >= MIN_SIMILARITY and scores[best] - scores[other] >= MIN_MARGIN else None


@dataclass
class FormGuess:
    form: str | None                                        # CMS-1500, UB-04, or None: a person decides
    method: str                                             # "picture" (a scan or a fax) or "title and picture"
    reason: str                                             # in words, for the review sheet
    scores: dict[str, float] = field(default_factory=dict)  # how much page 1 looks like each form
    title: str | None = None                                # the form whose title page 1 has in place

    @property
    def margin(self) -> float | None:
        if len(self.scores) != 2:
            return None
        high, low = sorted(self.scores.values(), reverse=True)
        return high - low


def image_scores(image: Image.Image) -> dict[str, float]:
    """How much a page picture looks like each form, once lined up with that form: the similarity
    of the two ink grids (a correlation: 1 = the same picture, 0 = unrelated). Empty: a blank page."""
    ink = clean_ink(image)
    if not ink.any():
        return {}
    rows, columns = profile(ink, 1), profile(ink, 0)
    scores = {}
    for form, template in templates().items():
        sy, dy = best_fit(rows, template["rows"])
        sx, dx = best_fit(columns, template["columns"])
        grid = ink_grid(ink, sx, dx, sy, dy)
        scores[form] = float((grid * template["grid"]).sum()) if grid is not None else 0.0
    return scores


def page_verdict(scores: dict[str, float], text: list, number: int) -> tuple[str | None, str, str | None]:
    """(form or None, the reason in words, the form whose title is in place) for one page, from its
    picture scores (empty: a blank page) and its text layer."""
    page = f"page {number}"
    if not scores:
        return None, f"{page} is blank", None
    best, other = sorted(FORMS, key=lambda form: scores[form], reverse=True)
    words = f"similarity {scores[best]:.2f} with a {best}, {scores[other]:.2f} with a {other}"
    clear = clear_form(scores) is not None

    if not text:  # a scan or a fax: the picture decides
        if clear:
            return best, f"{page} looks like a {best} ({words})", None
        return None, f"{page} does not look clearly like either claim form ({words})", None

    titles = titles_in_place(text)  # a text layer: it must have one title, in place, and the picture must agree
    if len(titles) != 1:
        found = "no form title where a claim form prints it" if not titles else "both form titles"
        return None, f"the text layer of {page} has {found} ({words})", None
    title = titles[0]
    if clear and best == title:
        in_place = f'the title "{TITLES[title][0]}" is in place on {page}'
        return title, f"{in_place}, and it looks like a {title} ({words})", title
    looks = f"looks like a {best}" if clear else "does not look clearly like one"
    return None, f"the title on {page} says {title}, but {page} {looks} ({words})", title


def detect_form(pdf: Path) -> FormGuess:
    """CMS-1500, UB-04, or not recognized (form None): page 1 decides, and every later page must be
    the same form (a blank page is allowed)."""
    if not Path(pdf).exists():
        raise FileNotFoundError(pdf)
    try:
        pages = read_pages(pdf)
    except Exception as error:  # a damaged file: whatever stops it being read, a person looks at it
        return FormGuess(None, "picture", f"the PDF could not be read ({type(error).__name__}: {error})")
    if not pages:
        return FormGuess(None, "picture", "the PDF has no page")
    method = "title and picture" if pages[0].text else "picture"
    scores = image_scores(pages[0].picture)
    form, reason, title = page_verdict(scores, pages[0].text, 1)
    if form is None:
        return FormGuess(None, method, reason, scores, title)
    for number, page in enumerate(pages[1:], start=2):
        later_scores = image_scores(page.picture)
        if not later_scores:  # a blank page carries nothing to read
            continue
        later, later_reason, _ = page_verdict(later_scores, page.text, number)
        if later != form:
            return FormGuess(None, method, f"page 1 is a {form}, but page {number} is not clearly one: {later_reason}",
                             scores, title)
    return FormGuess(form, method, reason, scores, title)


# =============================================================================
# 6. Commands (free)
# =============================================================================


def cmd_templates(_args) -> None:
    built, claims = build_templates(), dev_digital_claims()
    about = ("Reference pictures of the two claim forms, from page 1 of the digital dev claims of each form: "
             f"the average share of ink in each row ({PAGE_H}) and each column ({PAGE_W}), smoothed, and the "
             f"average ink grid ({PAGE_H // CELL} rows x {PAGE_W // CELL} columns of {CELL}-point squares, "
             "centred, length 1). Rebuild: python -m intake.forms templates")
    saved = {"about": about, "claims": {form: len(claims[form]) for form in FORMS},
             "templates": {form: {part: np.round(values, 6).tolist() for part, values in built[form].items()}
                           for form in FORMS}}
    TEMPLATES_PATH.write_text(json.dumps(saved, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    templates.cache_clear()
    print(f"Saved {TEMPLATES_PATH.name}: " + ", ".join(f"{form} from {len(claims[form])} claims" for form in FORMS))


def other_pages(folder: Path) -> list[tuple[str, str, Path]]:
    """Pages that are not claim forms, as (kind, capture, path): every page clean, and every other
    page also scanned and faxed, mildly and heavily, the way the claims are."""
    from generator.other_pages import make_pages  # the generator is needed only for this check
    from generator.render.scan import degrade_pdf

    pages = []
    for kind, number, path in make_pages(folder):
        pages.append((kind, "digital", path))
        if number % 2:
            continue
        for source in ("scan", "fax"):
            for severity in ("mild", "heavy"):
                data, _ = degrade_pdf(path.read_bytes(), source, severity, key=f"other-{kind}-{number}",
                                      sent="12/14/2026 10:02", sender="LAKESIDE ORTHO", phone="(253) 555-0177")
                copy = path.with_name(f"{path.stem}_{source}_{severity}.pdf")
                copy.write_bytes(data)
                pages.append((kind, f"{source} {severity}", copy))
    return pages


def own_margin(scores: dict[str, float], form: str) -> float:
    """How much more a page looks like form than like the other form (negative: less)."""
    if len(scores) != len(FORMS):
        return 0.0
    return scores[form] - max(value for other, value in scores.items() if other != form)


def cmd_check(_args) -> None:
    """Sort every dev claim (and look at the later pages of the claims with more than one); the dev
    claims closest to the line, changed in the ways a page can arrive; and pages that are not claim
    forms. Write results/form_detection_dev.md."""
    from generator.page_changes import CHANGES  # the generator is needed only for this check

    wrong = []
    claims = defaultdict(list)  # (form, capture) -> [(claim_id, guess)]
    for claim_id, row in sorted(manifest().items()):
        if row["split"] != "dev":
            continue
        guess = detect_form(pdf_path(claim_id))
        claims[(row["form_type"], row["source"])].append((claim_id, guess))
        if guess.form != row["form_type"]:
            wrong.append(f"{claim_id} ({row['form_type']}, {row['source']} {row['degradation']}): {guess.reason}")

    later = defaultdict(list)  # (form, capture) -> [(claim_id, scores of a page after page 1)]
    for (form, capture), group in claims.items():
        for claim_id, _ in group:
            for page in read_pages(pdf_path(claim_id))[1:]:
                later[(form, capture)].append((claim_id, image_scores(page.picture)))

    hardest = [(claim_id, form) for (form, _), group in sorted(claims.items())  # 4 per form and capture
               for claim_id, guess in sorted(group, key=lambda item: own_margin(item[1].scores, form))[:4]]
    changed = defaultdict(list)  # change -> [(form, scores)]
    for claim_id, form in hardest:
        picture = page_picture(pdf_path(claim_id))
        for name, change in CHANGES.items():
            scores = image_scores(change(picture))
            changed[name].append((form, scores))
            if clear_form(scores) != form:
                wrong.append(f"{claim_id} ({form}), {name}: the picture says {clear_form(scores) or 'neither form'}")

    others = defaultdict(list)  # kind -> [guess]
    with tempfile.TemporaryDirectory() as folder:
        for kind, capture, path in other_pages(Path(folder)):
            guess = detect_form(path)
            others[kind].append(guess)
            if guess.form is not None:
                wrong.append(f"a {kind} page ({capture}) was sorted as a {guess.form}: {guess.reason}")

    n_claims = sum(len(group) for group in claims.values())
    right = sum(guess.form == form for (form, _), group in claims.items() for _, guess in group)
    n_changed = sum(len(group) for group in changed.values())
    changed_right = sum(clear_form(scores) == form for group in changed.values() for form, scores in group)
    n_other = sum(len(group) for group in others.values())
    refused = sum(guess.form is None for group in others.values() for guess in group)
    lines = [
        "# Form detection on the dev set",
        "",
        "Before any LLM call, code sorts every claim into CMS-1500 or UB-04 (intake/forms.py). The ink "
        "of page 1, cleaned (dark edges removed, straightened) and lined up with each form (moved up to an inch, "
        "printed at 86% to 106%), is compared with a reference picture of each form, made from the digital dev "
        f"claims. The better match wins if its similarity is at least {MIN_SIMILARITY:.2f} and it beats the other "
        f"form by at least {MIN_MARGIN:.2f} (the margin). A digital PDF must also carry the form's title where "
        "that form prints it, and the picture must agree. Every later page must be the same form, the same way "
        "(a blank page is allowed). Anything else goes to a person: form not recognized.",
        "",
        f"Generated by `python -m intake.forms check` on {date.today().isoformat()}. Dev claims only; the eval "
        "claims are sorted in the final run.",
        "",
        f"**{right} of {n_claims} dev claims sorted right. Changed in the ways a page can arrive, the dev claims "
        f"closest to the line are still sorted right in {changed_right} of {n_changed} pictures. {refused} of "
        f"{n_other} pages that are not claim forms sent to a person.**",
        "",
        "## Dev claims",
        "",
        "| Form | Capture | Claims | Sorted right | Smallest similarity with its form | Smallest margin |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (form, capture), group in sorted(claims.items()):
        lines.append(f"| {form} | {capture} | {len(group)} | {sum(guess.form == form for _, guess in group)} | "
                     f"{min(guess.scores.get(form, 0.0) for _, guess in group):.3f} | "
                     f"{min(own_margin(guess.scores, form) for _, guess in group):.3f} |")
    lines += [
        "",
        "Later pages of the dev claims with more than one page, each looked at the same way as page 1:",
        "",
        "| Form | Capture | Claims with more than one page | Later pages | Smallest similarity with its form "
        "| Smallest margin |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (form, capture), group in sorted(later.items()):
        if group:
            lines.append(f"| {form} | {capture} | {len({claim_id for claim_id, _ in group})} | {len(group)} | "
                         f"{min(scores.get(form, 0.0) for _, scores in group):.3f} | "
                         f"{min(own_margin(scores, form) for _, scores in group):.3f} |")
    lines += [
        "",
        "## Dev claims changed in the ways a page can arrive",
        "",
        f"The {len(hardest)} dev claims with the smallest margins (4 of each form and capture), each changed by "
        "generator/page_changes.py: moved, shrunk, turned, with dark bands at the edges, a barcode, a stamp, "
        "handwriting. The picture alone decides.",
        "",
        "| Change | Pictures | Sorted right | Smallest similarity with its form | Smallest margin |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, group in changed.items():
        lines.append(f"| {name} | {len(group)} | {sum(clear_form(scores) == form for form, scores in group)} | "
                     f"{min(scores.get(form, 0.0) for form, scores in group):.3f} | "
                     f"{min(own_margin(scores, form) for form, scores in group):.3f} |")
    lines += [
        "",
        "## Pages that are not claim forms",
        "",
        "Made up by generator/other_pages.py, in many layouts. Every page is checked as a digital PDF, and every "
        "other page also scanned and faxed, mildly and heavily, the way the claims are.",
        "",
        "| Kind | Pages | Sorted as a claim form | Largest similarity | Largest margin |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind, group in others.items():
        scores = [guess.scores for guess in group if guess.scores]
        lines.append(f"| {kind} | {len(group)} | {sum(guess.form is not None for guess in group)} | "
                     f"{max((max(s.values()) for s in scores), default=0.0):.3f} | "
                     f"{max((max(s.values()) - min(s.values()) for s in scores), default=0.0):.3f} |")
    lines += ["", "A page that is not a claim form can look a little like one (lines of text, margins), but about "
              "as much like both forms: the margin is what tells them apart."]
    if wrong:
        lines += ["", "## Not sorted right", ""] + [f"- {w}" for w in wrong]
    out = REPO_ROOT / "results" / "form_detection_dev.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("templates", help="rebuild form_templates.json from the digital dev claims (free)")
    commands.add_parser("check", help="sort every dev claim and pages that are not claim forms (free)")
    args = parser.parse_args()
    {"templates": cmd_templates, "check": cmd_check}[args.command](args)


if __name__ == "__main__":
    main()
