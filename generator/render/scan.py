"""Turn a clean claim PDF into a scanned or faxed copy: an image-only PDF.

Paper claims still reach payers and billing offices through scanners and fax
machines. Such a document has no text layer: a reader sees only pixels, with
the defects of the device that captured them. Two capture types are modelled:

    scan  an office scanner: grayscale, 150-200 dpi, JPEG-compressed, with lens
          blur, sensor noise, uneven lighting and worn toner
    fax   a fax machine: black and white only, 204 x 196 dpi ("fine" mode) or
          204 x 98 dpi ("standard" mode), with transmission speckle, broken
          strokes, noisy scan lines and the header line the sending machine
          prints at the top of every page

Each comes in three severities (mild, moderate, heavy). Even "heavy" is
calibrated so that a trained biller can still read every value on the form,
and skew and shift never push a mark off the sheet or under the fax header:
the answer key stays the truth for every document.

Pipeline for each page:
    render at 300 dpi -> fade the ink -> blur -> skew and shift the page
    -> resample to the device resolution -> uneven lighting -> sensor noise
    -> scan: JPEG  |  fax: black-and-white threshold, speckle, dropouts,
                          noisy lines, header line

Every random choice comes from a generator seeded with the claim's key, so the
same claim always gives a byte-identical PDF.
"""

import hashlib
import io

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SOURCES = ("scan", "fax")
SEVERITIES = ("mild", "moderate", "heavy")
WORK_DPI = 300           # pages are rendered at this resolution before degrading
MARGIN_IN = 0.03         # after skew and shift, every mark stays this far (inches) from the edges
HEADER_IN = 0.16         # height of the fax header strip at the top of the page (inches)

# Defect strength for each capture type and severity.
#   dpi        output resolution (horizontal, vertical)
#   skew       largest page rotation in degrees (drawn uniformly in +-skew)
#   shift      largest page shift in inches (the sheet is not placed exactly)
#   blur       Gaussian blur radius in pixels at 300 dpi (focus, paper contact)
#   fade       gray level that black ink is lifted to (worn toner, light copy)
#   shading    brightness at the darkest edge of the page (uneven lighting)
#   noise      sensor noise, standard deviation in gray levels (0-255)
#   jpeg       JPEG quality of the stored scan (lower = more block artifacts)
#   threshold  fax only: gray level below which a pixel prints black
#   speckle    fax only: share of white pixels turned black (line noise)
#   dropout    fax only: share of black pixels turned white (broken strokes)
#   streaks    fax only: number of noisy scan lines (transmission errors)
PROFILES = {
    ("scan", "mild"): dict(dpi=(200, 200), skew=0.5, shift=0.05, blur=0.8, fade=10, shading=0.97,
                           noise=4, jpeg=75),
    ("scan", "moderate"): dict(dpi=(150, 150), skew=1.2, shift=0.10, blur=1.3, fade=35, shading=0.90,
                               noise=9, jpeg=40),
    ("scan", "heavy"): dict(dpi=(150, 150), skew=2.0, shift=0.15, blur=1.7, fade=55, shading=0.84,
                            noise=14, jpeg=25),
    ("fax", "mild"): dict(dpi=(204, 196), skew=0.5, shift=0.05, blur=0.7, fade=0, shading=1.0,
                          noise=6, threshold=150, speckle=0.0002, dropout=0.00, streaks=0),
    ("fax", "moderate"): dict(dpi=(204, 196), skew=1.2, shift=0.10, blur=0.9, fade=0, shading=0.97,
                              noise=12, threshold=165, speckle=0.0008, dropout=0.02, streaks=2),
    ("fax", "heavy"): dict(dpi=(204, 98), skew=1.8, shift=0.15, blur=0.9, fade=0, shading=0.95,
                           noise=12, threshold=165, speckle=0.0010, dropout=0.02, streaks=4),
}


def _rng(key: str) -> np.random.Generator:
    """A random generator seeded from a text key (stable across runs and machines)."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))


def placement(page: Image.Image, skew: float, shift: float, rng: np.random.Generator,
              top_in: float = MARGIN_IN) -> tuple[float, tuple[int, int]]:
    """A random skew angle and shift (in pixels) that keep every mark on the page.

    The angle is drawn in +-skew degrees. The shift is drawn in +-shift inches,
    narrowed so that every mark, once rotated and shifted, stays MARGIN_IN from
    the left, right and bottom edges and top_in from the top (below a fax
    header). Without this, a printed value could slide off the sheet or under
    the header, and the answer key would no longer match what can be read.
    A form printed almost edge to edge cannot be skewed as far: its angle is
    reduced until it fits, as a crooked sheet is straightened by the guides.
    """
    angle = float(rng.uniform(-skew, skew))
    marks = page.point(lambda v: 255 if v < 200 else 0)          # 255 wherever something is printed
    margin, limit = MARGIN_IN * WORK_DPI, shift * WORK_DPI
    while True:
        turned = marks.rotate(angle, expand=True)                 # rotated about the centre, nothing cut off
        left, top, right, bottom = turned.getbbox()
        ox, oy = (turned.width - page.width) / 2, (turned.height - page.height) / 2
        # the shifts that keep the rotated marks inside the margins, in page pixels
        x_low, x_high = margin - (left - ox), page.width - margin - (right - ox)
        y_low, y_high = top_in * WORK_DPI - (top - oy), page.height - margin - (bottom - oy)
        if x_low <= x_high and y_low <= y_high:
            break
        if abs(angle) < 0.01:
            raise ValueError("the page content does not fit inside the margins")
        angle *= 0.8

    def draw(low: float, high: float) -> int:  # a shift within [low, high], preferably within +-limit
        lo, hi = max(-limit, low), min(limit, high)
        return round(float(rng.uniform(lo, hi))) if lo <= hi else round(min(max(0.0, low), high))

    return angle, (draw(x_low, x_high), draw(y_low, y_high))


def _capture(page: Image.Image, p: dict, rng: np.random.Generator, inches: tuple,
             top_in: float = MARGIN_IN) -> np.ndarray:
    """Optical part shared by scanner and fax: a grayscale float array at the device resolution.

    `inches` is the page size; the output has exactly inches x dpi pixels.
    """
    if p["fade"]:  # black ink becomes dark gray: 0 -> fade, 255 stays 255
        page = page.point(lambda v: round(p["fade"] + v * (255 - p["fade"]) / 255))
    page = page.filter(ImageFilter.GaussianBlur(p["blur"]))
    angle, shift = placement(page, p["skew"], p["shift"], rng, top_in)
    page = page.rotate(angle, resample=Image.Resampling.BICUBIC, translate=shift, fillcolor=255)
    size = (round(inches[0] * p["dpi"][0]), round(inches[1] * p["dpi"][1]))
    arr = np.asarray(page.resize(size, Image.Resampling.LANCZOS), dtype=np.float64)
    if p["shading"] < 1.0:  # light falls off linearly toward one random edge
        ys, xs = np.mgrid[0:arr.shape[0], 0:arr.shape[1]]
        theta = float(rng.uniform(0, 2 * np.pi))
        ramp = xs / arr.shape[1] * np.cos(theta) + ys / arr.shape[0] * np.sin(theta)
        ramp = (ramp - ramp.min()) / (ramp.max() - ramp.min())
        arr = arr * (1.0 - (1.0 - p["shading"]) * ramp)
    return arr + rng.normal(0.0, p["noise"], arr.shape)


def _scan_page(page: Image.Image, p: dict, rng: np.random.Generator, inches: tuple) -> Image.Image:
    return Image.fromarray(np.clip(_capture(page, p, rng, inches), 0, 255).round().astype(np.uint8), mode="L")


def _fax_page(page: Image.Image, p: dict, rng: np.random.Generator, inches: tuple,
              header: str) -> Image.Image:
    arr = _capture(page, p, rng, inches, top_in=HEADER_IN + 0.04)  # content stays below the header
    black = arr < p["threshold"]
    black |= rng.random(black.shape) < p["speckle"]                 # line noise
    black &= ~(rng.random(black.shape) < p["dropout"])              # broken strokes
    for _ in range(p["streaks"]):                                   # a noisy scan line
        row = int(rng.integers(0, black.shape[0]))
        start = int(rng.integers(0, black.shape[1] // 2))
        end = start + int(rng.integers(black.shape[1] // 8, black.shape[1] // 2))
        black[row, start:end] = rng.random(end - start) < 0.5
    img = Image.fromarray(np.where(black, 0, 255).astype(np.uint8), mode="L").convert("1", dither=None)
    # The sending machine prints its header crisply above the page content. It is
    # drawn with square pixels, then squeezed to the vertical resolution
    # ("standard" mode has half as many lines per inch as "fine" mode).
    dx, dy = p["dpi"]
    band = Image.new("L", (img.width, round(HEADER_IN * dx)), 255)
    font = ImageFont.load_default(size=round(7 / 72 * dx))
    ImageDraw.Draw(band).text((round(0.25 * dx), round(0.03 * dx)), header, fill=0, font=font)
    band = band.resize((img.width, round(band.height * dy / dx)), Image.Resampling.BOX)
    img.paste(band.point(lambda v: 0 if v < 128 else 255).convert("1", dither=None), (0, 0))
    return img


def fax_header(sent: str, sender: str, phone: str, page: int, pages: int) -> str:
    """The header line a fax machine prints, e.g. '03/12/2026 09:41  FROM: ACME CLINIC  (208)5550131  P.001/002'."""
    return f"{sent}  FROM: {sender[:28]:<28}  {phone.replace(' ', '')}  P.{page:03d}/{pages:03d}"


def degrade_pdf(clean_pdf: bytes, source: str, severity: str, key: str,
                sent: str = "", sender: str = "", phone: str = "") -> tuple[bytes, dict]:
    """Return an image-only PDF of `clean_pdf` as captured by a scanner or fax, plus what was done.

    `key` seeds every random choice (use the claim's own key). For a fax, `sent`
    (a date and time), `sender` and `phone` fill the header line.
    """
    p = PROFILES[(source, severity)]
    rng = _rng(f"{key}:{source}:{severity}")
    pdf = pdfium.PdfDocument(clean_pdf)
    try:
        clean = [pdf[i].render(scale=WORK_DPI / 72, grayscale=True).to_pil().convert("L")
                 for i in range(len(pdf))]
        inches = [tuple(v / 72 for v in pdf[i].get_size()) for i in range(len(pdf))]  # 72 points per inch
    finally:
        pdf.close()
    if source == "scan":
        pages = [_scan_page(img, p, rng, size) for img, size in zip(clean, inches)]
        options = {"quality": p["jpeg"]}
    else:
        pages = [_fax_page(img, p, rng, size, fax_header(sent, sender, phone, i, len(clean)))
                 for i, (img, size) in enumerate(zip(clean, inches), start=1)]
        options = {}
    out = io.BytesIO()
    pages[0].save(out, "PDF", save_all=True, append_images=pages[1:], dpi=p["dpi"],
                  title=None, creationDate=None, modDate=None, **options)  # no timestamps: reproducible
    return out.getvalue(), {"source": source, "severity": severity, "dpi": list(p["dpi"])}
