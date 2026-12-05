"""Shared drawing helpers for the claim-form renderers.

Forms are drawn with reportlab. The form "skeleton" (boxes and labels) is
drawn in the red drop-out ink used on the official OCR-scannable forms; the
claim data is typed in black Courier, like a practice-management system
printing onto pre-printed forms. All text is real (selectable) PDF text.

Coordinates in the renderers are given from the TOP-left corner of the page
(like reading a form), and converted here to reportlab's bottom-left origin.
"""

import datetime as dt

from reportlab.lib.colors import Color, black
from reportlab.lib.pagesizes import letter

PAGE_W, PAGE_H = letter
RED = Color(0.82, 0.16, 0.18)
SHADE = Color(1.0, 0.92, 0.92)
LABEL_FONT = "Helvetica"
LABEL_BOLD = "Helvetica-Bold"
DATA_FONT = "Courier"


class Sheet:
    """Thin wrapper around a reportlab canvas using top-left coordinates."""

    def __init__(self, canvas):
        self.c = canvas

    def y(self, top):
        return PAGE_H - top

    # ---- skeleton (red) -------------------------------------------------
    def rect(self, x, top, w, h, fill=None, width=0.5):
        self.c.setStrokeColor(RED)
        self.c.setLineWidth(width)
        if fill is not None:
            self.c.setFillColor(fill)
            self.c.rect(x, self.y(top + h), w, h, stroke=1, fill=1)
        else:
            self.c.rect(x, self.y(top + h), w, h, stroke=1, fill=0)

    def hline(self, x1, x2, top, width=0.5, dash=None):
        self.c.setStrokeColor(RED)
        self.c.setLineWidth(width)
        if dash:
            self.c.setDash(*dash)
        self.c.line(x1, self.y(top), x2, self.y(top))
        if dash:
            self.c.setDash()

    def vline(self, x, top1, top2, width=0.5, dash=None):
        self.c.setStrokeColor(RED)
        self.c.setLineWidth(width)
        if dash:
            self.c.setDash(*dash)
        self.c.line(x, self.y(top1), x, self.y(top2))
        if dash:
            self.c.setDash()

    def label(self, x, top, text, size=5.0, bold=False):
        self.c.setFillColor(RED)
        self.c.setFont(LABEL_BOLD if bold else LABEL_FONT, size)
        self.c.drawString(x, self.y(top + size), text)

    def label_right(self, x, top, text, size=5.0, bold=False):
        self.c.setFillColor(RED)
        self.c.setFont(LABEL_BOLD if bold else LABEL_FONT, size)
        self.c.drawRightString(x, self.y(top + size), text)

    def box(self, x, top, w, h, label=None, size=5.0, fill=None):
        self.rect(x, top, w, h, fill=fill)
        if label:
            self.label(x + 1.5, top + 1.2, label, size=size)

    def checkbox(self, x, top, size=6.0, checked=False):
        self.rect(x, top, size, size)
        if checked:
            self.text(x + 0.9, top + size - 0.6, "X", size=size + 0.5)

    # ---- data (black) ---------------------------------------------------
    def text(self, x, baseline_top, s, size=8.5, font=DATA_FONT):
        if s is None or s == "":
            return
        self.c.setFillColor(black)
        self.c.setFont(font, size)
        self.c.drawString(x, self.y(baseline_top), str(s))

    def text_fit(self, x, baseline_top, s, max_width, size=8.5, font=DATA_FONT, min_size=4.5):
        """Draw text, shrinking the font so it never overflows its box (never truncates)."""
        if s is None or s == "":
            return
        from reportlab.pdfbase.pdfmetrics import stringWidth
        while size > min_size and stringWidth(str(s), font, size) > max_width:
            size -= 0.25
        self.text(x, baseline_top, s, size=size, font=font)

    def text_right(self, x, baseline_top, s, size=8.5, font=DATA_FONT):
        if s is None or s == "":
            return
        self.c.setFillColor(black)
        self.c.setFont(font, size)
        self.c.drawRightString(x, self.y(baseline_top), str(s))

    def vertical_label(self, x, top, text, size=5.5):
        self.c.saveState()
        self.c.setFillColor(RED)
        self.c.setFont(LABEL_BOLD, size)
        self.c.translate(x, self.y(top))
        self.c.rotate(90)
        self.c.drawString(0, 0, text)
        self.c.restoreState()


# ---------------------------------------------------------------------------
# value formatting (how values are printed - the answer key stays normalized)
# ---------------------------------------------------------------------------
def d_parts(iso_date):
    if not iso_date:
        return None
    return dt.date.fromisoformat(iso_date)


def fmt_mmddyy(iso_date, sep=" "):
    d = d_parts(iso_date)
    return None if d is None else f"{d.month:02d}{sep}{d.day:02d}{sep}{d.year % 100:02d}"


def fmt_mmddyyyy(iso_date, sep=" "):
    d = d_parts(iso_date)
    return None if d is None else f"{d.month:02d}{sep}{d.day:02d}{sep}{d.year:04d}"


def split_money(x):
    """1234.5 -> ('1234', '50') - forms print dollars and cents in separate columns."""
    if x is None:
        return None, None
    cents = int(round(x * 100))
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return f"{sign}{cents // 100}", f"{cents % 100:02d}"


def nodot(code):
    """ICD-10 codes are printed without the decimal point on claim forms."""
    return code.replace(".", "") if code else code


def name_lfm(name, commas=True):
    """LAST SUFFIX, FIRST, MI (NUCC convention)."""
    if not name:
        return None
    if isinstance(name, str):      # e.g. "SAME" in CMS-1500 item 9 (Medigap)
        return name
    last = name["last"] + (f" {name['suffix']}" if name.get("suffix") else "")
    parts = [last, name["first"]]
    if name.get("middle_initial"):
        parts.append(name["middle_initial"])
    return ", ".join(parts) if commas else " ".join(parts)


def phone_parts(p):
    """'(614) 555-0123' -> ('614', '5550123')"""
    if not p:
        return None, None
    area = p[1:4]
    rest = p[6:].replace("-", "")
    return area, rest
