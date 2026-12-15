"""Building block 6b: cut a close-up of one box out of a claim page.

    crop_box(pdf_path, page_index, region, scanned)  ->  Crop (PNG bytes + size)

On a digital PDF every box is exactly where the template (form_layout.py)
says, so a small margin is enough. On a scan or a fax it is not: the sheet
may be tilted, shifted, and slightly scaled. The margin must cover the worst
case, or the value could fall outside the crop.

How far can a point move? Turning the page by an angle a about its centre
moves a point at distance r from the centre by 2 * r * sin(a / 2), about
r * a: little near the middle, most at the corners. A shift moves every point equally; a scale
error moves points in proportion to their distance from the centre. So the
margin is computed per box, from its corner farthest from the centre:

    margin = shift + r * (2 * sin(skew / 2) + scale) + context

With the worst case of our scanned claims (2 degrees, 0.15 inch) and 1% for
scale, that is about 0.2 inch near the middle of the page and 0.5 inch at
the corners: enough for the worst case, without showing half the form.
"""

import io
import math
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium

from intake.form_layout import PAGE_H, PAGE_W, Region
from intake.pdf_views import _PDFIUM_LOCK, extract_text_pages

# =============================================================================
# 1. The margin
# =============================================================================

MAX_SKEW_DEG = 2.0    # the most a scanned or faxed page is turned
MAX_SHIFT_IN = 0.15   # the most it is moved, in inches
MAX_SCALE = 0.01      # 1% size error (real scanners; our scan model keeps the size)
CONTEXT_IN = 0.05     # a little room around the box
DIGITAL_MARGIN_IN = 0.10  # digital PDFs: positions are exact, the margin is only for context


def margin_in(region: Region, scanned: bool) -> float:
    """The margin around a box, in inches."""
    if not scanned:
        return DIGITAL_MARGIN_IN
    cx, cy = PAGE_W / 2, PAGE_H / 2
    farthest = max(math.hypot(x - cx, y - cy) for x in (region.x0, region.x1) for y in (region.top, region.bottom))
    r = farthest / 72  # points -> inches
    return MAX_SHIFT_IN + r * (2 * math.sin(math.radians(MAX_SKEW_DEG) / 2) + MAX_SCALE) + CONTEXT_IN


def crop_rect(region: Region, scanned: bool) -> tuple[float, float, float, float]:
    """The area to cut out, in points from the top-left: the box plus its margin, kept on the page."""
    m = margin_in(region, scanned) * 72
    return (max(0.0, region.x0 - m), max(0.0, region.top - m),
            min(PAGE_W, region.x1 + m), min(PAGE_H, region.bottom + m))


def is_scanned(pdf_path: Path) -> bool:
    """A scanned or faxed claim is page images only: its PDF has no text layer."""
    return not any(page.strip() for page in extract_text_pages(pdf_path))


# =============================================================================
# 2. Image size: what the API accepts without shrinking it
# =============================================================================
# Claude Opus 5.5 reads images up to 2576 pixels on the long edge and 4784
# "visual tokens" (one token per 28 x 28 pixel tile). A larger image is
# shrunk by the API, which would undo the zoom. So we pick the sharpest
# resolution that fits, up to 300 dpi.

CROP_DPI = 300
MAX_EDGE = 2576
MAX_IMAGE_TOKENS = 4784


def image_tokens(width: int, height: int) -> int:
    return math.ceil(width / 28) * math.ceil(height / 28)


def fits(width: int, height: int) -> bool:
    return (math.ceil(width / 28) * 28 <= MAX_EDGE and math.ceil(height / 28) * 28 <= MAX_EDGE
            and image_tokens(width, height) <= MAX_IMAGE_TOKENS)


def crop_dpi(rect: tuple[float, float, float, float]) -> int:
    """The highest resolution (at most CROP_DPI) at which the crop fits the API's limits."""
    w_in, h_in = (rect[2] - rect[0]) / 72, (rect[3] - rect[1]) / 72
    dpi = CROP_DPI
    while dpi > 72 and not fits(round(w_in * dpi), round(h_in * dpi)):
        dpi -= 6
    return dpi


# =============================================================================
# 3. Rendering the crop
# =============================================================================


@dataclass
class Crop:
    png: bytes
    width: int
    height: int
    dpi: int
    rect: tuple[float, float, float, float]  # what was cut out, points from the top-left

    @property
    def tokens(self) -> int:
        return image_tokens(self.width, self.height)


def crop_box(pdf_path: Path, page_index: int, region: Region, scanned: bool) -> Crop:
    """Render one box of one page (0-based) as a PNG close-up."""
    rect = crop_rect(region, scanned)
    dpi = crop_dpi(rect)
    with _PDFIUM_LOCK:  # PDFium is not thread-safe (see pdf_views.py)
        pdf = pdfium.PdfDocument(str(pdf_path))
        page = pdf[page_index]
        width, height = page.get_size()
        # PDFium's crop = how much to cut from each side (left, bottom, right, top), in points
        image = page.render(scale=dpi / 72, crop=(rect[0], height - rect[3], width - rect[2], rect[1])).to_pil()
        pdf.close()
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")  # in colour: red form labels stand apart from black typed values
    return Crop(buffer.getvalue(), image.width, image.height, dpi, rect)
