"""Pages that are not claim forms, to check the form detector (intake/forms.py) against.

A claims inbox receives more than claims: cover letters, fax cover sheets, lab
results, payment ledgers, other boxed forms (enrollment, prior authorization),
memos. None of them may be sorted into a claim form. These pages are made up
here in many layouts, seeded so that they are the same every time; forms.py
also scans and faxes them like the claims (render/scan.py). They are not part
of the dataset in data/.

    pages = make_pages(folder)   # [(kind, number, path), ...]: one PDF per page
"""

import random
from pathlib import Path

from reportlab.pdfgen.canvas import Canvas

PAGE_W, PAGE_H = 612, 792  # a letter page, in points (1/72 inch); y counts up from the bottom in reportlab

WORDS = ("claim account balance payment received statement notice service provider coverage member benefit "
         "review appeal request records authorization denied approved schedule therapy visit procedure office "
         "please call questions regarding enclosed attached copy summary date amount due policy plan group").split()


def words(r: random.Random, n_chars: int) -> str:
    """Made-up text of about n_chars characters."""
    text = ""
    while len(text) < n_chars:
        text += r.choice(WORDS) + " "
    return text[:n_chars].rstrip()


def _canvas(path: Path) -> Canvas:
    return Canvas(str(path), pagesize=(PAGE_W, PAGE_H), invariant=1)  # invariant: the same bytes every time


def letter(path: Path, r: random.Random) -> None:
    """A business letter: margins, letterhead, font size and line spacing vary."""
    c = _canvas(path)
    top, side, bottom = r.uniform(0.6, 2.0) * 72, r.uniform(0.5, 1.3) * 72, r.uniform(0.6, 1.5) * 72
    size, spacing = r.choice([9, 10, 10.5, 11, 12]), r.uniform(1.15, 1.5)
    y = PAGE_H - top
    if r.random() < 0.6:  # a letterhead
        c.setFont("Times-Bold", r.choice([14, 16, 18]))
        c.drawString(side, y, "Lakeside Orthopedic Associates")
        c.setFont("Times-Roman", 8)
        c.drawString(side, y - 13, "4410 Harbor Road, Unit 2, Tacoma WA 98402   Tel (253) 555-0177")
        if r.random() < 0.7:
            c.setLineWidth(r.choice([0.5, 1, 2]))
            c.line(side, y - 20, PAGE_W - side, y - 20)
        y -= 48
    c.setFont("Times-Roman", size)
    width = int((PAGE_W - 2 * side) / (size * 0.48))  # characters per line
    line = 0
    while y - line * size * spacing > bottom:
        if r.random() > 0.1:  # one line in ten is left empty (paragraphs)
            n_chars = width if r.random() > 0.15 else r.randint(10, width)  # some lines end early
            c.drawString(side, y - line * size * spacing, words(r, n_chars))
        line += 1
    if r.random() < 0.5:  # a signature line
        c.line(side, bottom + 30, side + 160, bottom + 30)
    c.showPage()
    c.save()


def table(path: Path, r: random.Random) -> None:
    """A table (lab results, a payment history, an invoice): columns, row height, rules and shading vary."""
    c = _canvas(path)
    left, right = r.uniform(30, 60), PAGE_W - r.uniform(30, 60)
    top = PAGE_H - r.uniform(60, 160)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(left, PAGE_H - 45, r.choice(["LABORATORY RESULTS", "PAYMENT HISTORY", "INVOICE", "LEDGER"]))
    n_columns = r.randint(3, 7)
    edges = sorted([left] + [r.uniform(left + 30, right - 30) for _ in range(n_columns - 1)] + [right])
    row_height = r.choice([12, 14, 16, 18, 20, 24])
    n_rows = int((top - r.uniform(60, 200)) / row_height)
    ruled, shaded = r.random() < 0.7, r.random() < 0.4
    c.setFont("Helvetica", min(8, row_height - 5))
    for row in range(n_rows):
        y = top - row * row_height
        if shaded and row % 2:
            c.setFillGray(0.88)
            c.rect(left, y - row_height, right - left, row_height, fill=1, stroke=0)
            c.setFillGray(0)
        if ruled:
            c.line(left, y, right, y)
        for x0, x1 in zip(edges, edges[1:]):
            c.drawString(x0 + 3, y - row_height + 4, words(r, max(3, int((x1 - x0) / 5) - 2)).upper())
    if ruled:
        c.line(left, top - n_rows * row_height, right, top - n_rows * row_height)
        if r.random() < 0.8:  # column rules too
            for x in edges:
                c.line(x, top, x, top - n_rows * row_height)
    c.showPage()
    c.save()


def box_form(path: Path, r: random.Random) -> None:
    """Another boxed form (enrollment, prior authorization, intake): rows of labelled boxes, some filled in."""
    c = _canvas(path)
    left, right = r.uniform(18, 45), PAGE_W - r.uniform(18, 45)
    y = PAGE_H - r.uniform(40, 110)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(left, y + 12, r.choice(["ENROLLMENT APPLICATION", "PRIOR AUTHORIZATION REQUEST", "PATIENT INTAKE",
                                         "REFERRAL FORM", "CREDENTIALING FORM"]))
    bottom = r.uniform(30, 120)
    c.setFont("Helvetica", 5.5)
    while y > bottom + 20:
        height = r.choice([14, 18, 22, 24, 28, 36])
        n_boxes = r.randint(1, 5)
        edges = sorted([left] + [r.uniform(left + 20, right - 20) for _ in range(n_boxes - 1)] + [right])
        for x0, x1 in zip(edges, edges[1:]):
            c.rect(x0, y - height, x1 - x0, height)
            c.drawString(x0 + 2, y - 6, words(r, max(4, int((x1 - x0) / 4) - 4)).upper())  # the box label
            if r.random() < 0.6:  # a typed value
                c.setFont("Courier", 8)
                c.drawString(x0 + 6, y - height + 4, words(r, max(3, int((x1 - x0) / 6) - 3)).upper())
                c.setFont("Helvetica", 5.5)
        if r.random() < 0.15:  # a shaded band before the next section
            y -= height + 12
            c.setFillGray(0.8)
            c.rect(left, y, right - left, 12, fill=1, stroke=0)
            c.setFillGray(0)
        else:
            y -= height
    c.showPage()
    c.save()


def fax_cover(path: Path, r: random.Random) -> None:
    """A fax cover sheet: a big title, To / From / Re lines, a comments box."""
    c = _canvas(path)
    c.setFont("Helvetica-Bold", r.choice([28, 36, 44]))
    c.drawString(54, PAGE_H - 110, r.choice(["FAX", "Facsimile", "FAX COVER"]))
    c.setFont("Helvetica", 12)
    y = PAGE_H - 180
    for label in ["To:", "From:", "Fax:", "Phone:", "Date:", "Pages:", "Re:"]:
        c.drawString(54, y, label)
        c.line(130, y - 2, 558, y - 2)
        c.drawString(140, y + 1, words(r, 30))
        y -= 30
    if r.random() < 0.7:
        c.rect(54, 120, 504, y - 140)
        c.drawString(60, y - 30, "Comments:")
        for line in range(r.randint(0, 6)):
            c.drawString(62, y - 50 - 14 * line, words(r, 80))
    c.setFont("Helvetica", 7)
    c.drawString(54, 80, words(r, 140))  # the confidentiality notice
    c.showPage()
    c.save()


def memo(path: Path, r: random.Random) -> None:
    """A memo: a header box (to, from, date, subject) and paragraphs."""
    c = _canvas(path)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(54, 720, "MEMORANDUM")
    c.setFont("Helvetica", 10)
    c.rect(54, 610, 504, 90)
    for i, label in enumerate(["TO", "FROM", "DATE", "SUBJECT"]):
        c.drawString(62, 684 - 20 * i, f"{label}: {words(r, 50)}")
        c.line(54, 676 - 20 * i, 558, 676 - 20 * i)
    for line in range(r.randint(10, 40)):
        c.drawString(54, 580 - 13 * line, words(r, 95))
    c.showPage()
    c.save()


def two_columns(path: Path, r: random.Random) -> None:
    """Small print in two columns (a policy, an explanation of benefits)."""
    c = _canvas(path)
    size = r.choice([6, 7, 8])
    c.setFont("Helvetica", size)
    for column in range(2):
        for line in range(int(700 / (size * 1.25))):
            c.drawString(40 + column * 280, 750 - line * size * 1.25, words(r, int(250 / (size * 0.5))))
    c.showPage()
    c.save()


def stamp(path: Path, r: random.Random) -> None:
    """An almost empty page: a RECEIVED stamp and a box."""
    c = _canvas(path)
    c.setLineWidth(3)
    c.rect(r.uniform(50, 350), r.uniform(100, 600), 180, 60)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(70, 700, "RECEIVED")
    c.showPage()
    c.save()


KINDS = {  # kind -> (how to draw it, how many pages)
    "letter": (letter, 40),
    "table": (table, 24),
    "box form": (box_form, 30),
    "fax cover": (fax_cover, 6),
    "memo": (memo, 6),
    "two columns": (two_columns, 4),
    "stamp": (stamp, 2),
}


def make_pages(folder: Path) -> list[tuple[str, int, Path]]:
    """Write every page as a one-page PDF in folder: [(kind, number, path), ...]."""
    folder.mkdir(parents=True, exist_ok=True)
    pages = []
    for kind, (draw, count) in KINDS.items():
        for number in range(count):
            path = folder / f"{kind.replace(' ', '_')}_{number:02d}.pdf"
            draw(path, random.Random(f"{kind}-{number}"))  # its own seed: the same page every time
            pages.append((kind, number, path))
    return pages
