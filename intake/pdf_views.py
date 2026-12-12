"""Building block 1: the loader.

Turns a claim PDF into the "views" a language model can read:

    View             What the model gets                Function
    ---------------  ---------------------------------  ----------------------
    text, plain      the characters, in drawing order   extract_text_pages(..., "plain")
    text, layout     the characters, spaced like page   extract_text_pages(..., "layout")
    page images      a picture of each page (PNG)       render_page_images(...)
    the PDF itself   the raw file; Claude reads both    read_pdf_bytes(...)
                     its text and an image of each page

Section 4 packs a view into "content blocks", the format the API expects.
Nothing here calls the model. This is plain, deterministic code: the same
PDF always gives the same output.
"""

import base64
import io
import logging
import threading
from pathlib import Path

import pypdfium2 as pdfium  # renders PDF pages to images (Google's PDFium engine)
from pypdf import PdfReader  # reads the text stored inside a PDF

# pypdf logs a warning when it meets rotated text. The CMS-1500 has two
# vertical labels in its right margin ("PATIENT AND INSURED INFORMATION"...),
# so the warning appears on every claim. We silence it to keep output readable.
logging.getLogger("pypdf").setLevel(logging.ERROR)


# =============================================================================
# 1. The raw file
# =============================================================================


def read_pdf_bytes(pdf_path: Path) -> bytes:
    """The PDF file exactly as stored on disk.

    Used when we send the whole PDF to Claude and let the API do the
    reading (Claude's PDF support extracts the text AND renders each page
    to an image on Anthropic's side).
    """
    return Path(pdf_path).read_bytes()


# =============================================================================
# 2. Text extraction
# =============================================================================


def extract_text_pages(pdf_path: Path, mode: str = "plain") -> list[str]:
    """The text of each page, one string per page.

    A "text-based" PDF (like ours) stores every character together with its
    x/y position on the page. pypdf reads those characters back. The mode
    decides how they are put back together:

    - "plain":  in the order they were drawn. Fast, but text from different
                boxes on the same line gets glued together, and a checkbox
                "X" ends up next to whichever label was drawn near it.
    - "layout": pypdf places characters on a grid using their x/y position,
                so columns and gaps survive. Closer to what a person sees.

    A scanned paper claim has NO stored text (it's just a photo of a page),
    so this view would come back empty. Real insurers then need OCR first.
    """
    if mode not in ("plain", "layout"):
        raise ValueError(f"mode must be 'plain' or 'layout', got {mode!r}")
    reader = PdfReader(pdf_path)
    return [page.extract_text(extraction_mode=mode) for page in reader.pages]


# =============================================================================
# 3. Page images
# =============================================================================


# PDFium (the C library inside pypdfium2) is NOT thread-safe: two threads
# rendering at the same time can crash the whole program, silently (found in
# Step 4, which extracts 4 claims at once). So rendering takes turns: one PDF
# at a time. It takes milliseconds, so the API calls still run in parallel.
_PDFIUM_LOCK = threading.Lock()


def render_page_images(pdf_path: Path, dpi: int = 144) -> list[bytes]:
    """A PNG picture of each page, one bytes object per page.

    This is what a fax or a scanner would give us, minus the blur and the
    skew. dpi = dots (pixels) per inch: our pages are 8.5 x 11 inches, so
    144 dpi gives about 1224 x 1584 pixels. Higher dpi = sharper small print,
    but more image tokens (cost). Very large images are scaled down by the
    API anyway, so there is no point going much higher.
    """
    scale = dpi / 72  # PDF coordinates are in points: 72 points = 1 inch
    images = []
    with _PDFIUM_LOCK:  # one thread at a time inside PDFium (see above)
        pdf = pdfium.PdfDocument(str(pdf_path))
        for page in pdf:
            pil_image = page.render(scale=scale).to_pil()  # a Pillow image object
            buffer = io.BytesIO()                          # an in-memory "file"
            pil_image.save(buffer, format="PNG")
            images.append(buffer.getvalue())
        pdf.close()
    return images


# =============================================================================
# 4. Packing a view into content blocks for the API
# =============================================================================
# A user message is a list of "content blocks". Text goes in a "text" block,
# a picture in an "image" block, a PDF in a "document" block. Binary files
# (PNG, PDF) are sent as base64: a way of writing bytes as plain letters so
# they fit inside JSON. (Used by Step 1b and by the extractor.)

VIEWS = ["plain", "layout", "image", "pdf"]
TEXT_VIEWS = ("plain", "layout")  # these need a text layer: not for scanned or faxed claims


def to_base64(data: bytes) -> str:
    return base64.standard_b64encode(data).decode("ascii")


def content_blocks(pdf_path: Path, view: str) -> list[dict]:
    """The claim as API content blocks, in the chosen view."""
    if view in TEXT_VIEWS:
        pages = extract_text_pages(pdf_path, mode=view)
        if not any(page.strip() for page in pages):
            raise ValueError(f"{pdf_path.name} has no text layer (a scanned or faxed claim): "
                             "use the image or pdf view")
        text = "\n\n".join(f"=== Page {i} ===\n{p}" for i, p in enumerate(pages, start=1))
        # XML-style tags tell the LLM model clearly where the claim starts and ends.
        return [{"type": "text", "text": f"<claim>\n{text}\n</claim>"}]

    if view == "image":
        return [
            {"type": "image",
             "source": {"type": "base64", "media_type": "image/png", "data": to_base64(png)}}
            for png in render_page_images(pdf_path)  # one image block per page
        ]

    if view == "pdf":
        # The API's PDF support extracts the text AND an image of every page,
        # so the LLM model gets both views at once.
        return [
            {"type": "document",
             "source": {"type": "base64", "media_type": "application/pdf",
                        "data": to_base64(read_pdf_bytes(pdf_path))}}
        ]

    raise ValueError(f"unknown view {view!r}; choose one of {VIEWS}")
